"""AlphaPoker residual policy + symlog value + range-tracking + move-anticipation network."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alphapoker.engine.actions import NUM_ACTIONS
from alphapoker.engine.cards import (
    CANONICAL_HAND_COUNT,
    CANONICAL_PROPS_169,
    COMBO_CARDS_MASK_1326_52,
    COMBO_TO_CLASS_1326_169,
)

from .features import MAX_OPPONENTS, OBS_DIM, OBS_DIM_V1, symexp, symlog


class PreNormResBlock(nn.Module):
    """Pre-norm residual MLP block with SiLU activation."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm1(x)))
        h = self.fc2(self.norm2(h))
        return x + h


class LegacyPokerAlphaNetV1(nn.Module):
    """Exact v1 network architecture (obs_dim=312) for loading legacy checkpoints."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM_V1,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        num_actions: int = NUM_ACTIONS,
    ) -> None:
        super().__init__()
        self.model_version = 1
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.num_actions = num_actions

        self.input_norm = nn.LayerNorm(obs_dim)
        self.input_proj = nn.Linear(obs_dim, hidden_dim)
        self.blocks = nn.ModuleList([PreNormResBlock(hidden_dim) for _ in range(num_blocks)])

        self.policy_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.SiLU(),
            nn.Linear(128, num_actions),
        )
        self.value_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.win_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.silu(self.input_proj(self.input_norm(obs)))
        for block in self.blocks:
            x = block(x)
        logits = self.policy_head(x)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask, -1e9)
        value_symlog = self.value_head(x).squeeze(-1)
        win_logit = self.win_head(x).squeeze(-1)
        return logits, value_symlog, win_logit

    def predict(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        device = next(self.parameters()).device
        with torch.inference_mode():
            obs_t = torch.from_numpy(obs).to(device=device, dtype=torch.float32).unsqueeze(0)
            mask_t = torch.from_numpy(legal_mask).to(device=device, dtype=torch.bool).unsqueeze(0)
            logits, val_sym, win_logit = self.forward(obs_t, mask_t)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            val_bb = float(symexp(float(val_sym.item())))
            win_prob = float(torch.sigmoid(win_logit).item())
        return probs, val_bb, win_prob

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class PokerAlphaNet(nn.Module):
    """Multi-head v2 AlphaPoker network with explicit opponent range tracking and move anticipation."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        hidden_dim: int = 320,
        num_blocks: int = 4,
        num_actions: int = NUM_ACTIONS,
    ) -> None:
        super().__init__()
        self.model_version = 2
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.num_actions = num_actions
        self.num_opp_slots = MAX_OPPONENTS
        self.opp_feat_dim = 32

        # Static canonical card-removal and property tables
        self.register_buffer(
            "combo_cards_mask",
            torch.from_numpy(COMBO_CARDS_MASK_1326_52.astype(np.bool_)),
            persistent=False,
        )
        self.register_buffer(
            "combo_to_class",
            torch.from_numpy(COMBO_TO_CLASS_1326_169.astype(np.float32)),
            persistent=False,
        )
        self.register_buffer(
            "canonical_props",
            torch.from_numpy(CANONICAL_PROPS_169.astype(np.float32)),
            persistent=False,
        )

        # Shared residual trunk
        self.input_norm = nn.LayerNorm(obs_dim)
        self.input_proj = nn.Linear(obs_dim, hidden_dim)
        self.blocks = nn.ModuleList([PreNormResBlock(hidden_dim) for _ in range(num_blocks)])
        self.trunk_norm = nn.LayerNorm(hidden_dim)

        # Opponent 169-class range tracking head
        self.opp_range_head = nn.Sequential(
            nn.LayerNorm(hidden_dim + self.opp_feat_dim),
            nn.Linear(hidden_dim + self.opp_feat_dim, 256),
            nn.SiLU(),
            nn.Linear(256, CANONICAL_HAND_COUNT),
        )

        # Range belief encoder (probs[169] + props_summary[16] -> 64)
        self.range_encoder = nn.Sequential(
            nn.Linear(CANONICAL_HAND_COUNT + CANONICAL_PROPS_169.shape[1], 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
        )

        # Opponent move-anticipation head explicitly conditioned on inferred range_emb
        self.opp_move_head = nn.Sequential(
            nn.LayerNorm(hidden_dim + self.opp_feat_dim + 64),
            nn.Linear(hidden_dim + self.opp_feat_dim + 64, 160),
            nn.SiLU(),
            nn.Linear(160, num_actions),
        )

        # Pooled active opponent belief context [B, 128] (64 mean + 64 max)
        self.belief_slot_proj = nn.Sequential(
            nn.Linear(64 + num_actions, 64),
            nn.SiLU(),
        )

        fused_dim = hidden_dim + 128
        self.policy_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 192),
            nn.SiLU(),
            nn.Linear(192, num_actions),
        )
        self.value_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 192),
            nn.SiLU(),
            nn.Linear(192, 1),
        )
        self.win_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

        # Neutralize 7-raise vs 1-fold vs 1-call bucket imbalance at initialization
        with torch.no_grad():
            init_bias = torch.tensor(
                [0.0, 0.5, -0.5, -0.5, -0.5, -0.5, -0.7, -0.8, -1.6],
                dtype=torch.float32,
            )
            if num_actions == len(init_bias):
                self.policy_head[-1].bias.copy_(init_bias)

    def _extract_blockers_and_active(
        self,
        obs: torch.Tensor,
        blocker_mask: torch.Tensor | None,
        opp_active_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Derive card-removal blocker masks, log combo priors, opp slots, and active masks."""
        bsz = obs.shape[0]
        device = obs.device

        dead_cards = (obs[:, 0:52] + obs[:, 52:104]) > 0.5  # [B, 52]
        combo_alive = (dead_cards.float() @ self.combo_cards_mask.float().t()) == 0.0  # [B, 1326]
        legal_counts = combo_alive.float() @ self.combo_to_class  # [B, 169]

        if blocker_mask is None:
            b_mask = (legal_counts > 0.0).unsqueeze(1).expand(-1, self.num_opp_slots, -1)
        else:
            b_mask = blocker_mask.to(device=device, dtype=torch.bool)
            if b_mask.ndim == 2:
                b_mask = b_mask.unsqueeze(1).expand(-1, self.num_opp_slots, -1)

        log_prior = torch.log(legal_counts.clamp(min=1.0)).unsqueeze(1)  # [B, 1, 169]

        if obs.shape[1] >= 168 + self.num_opp_slots * self.opp_feat_dim:
            opp_slots = obs[:, 168 : 168 + self.num_opp_slots * self.opp_feat_dim].view(
                bsz, self.num_opp_slots, self.opp_feat_dim
            )
        else:
            opp_slots = torch.zeros(
                bsz, self.num_opp_slots, self.opp_feat_dim, device=device, dtype=obs.dtype
            )

        if opp_active_mask is None:
            act_mask = (
                (opp_slots[:, :, 0] > 0.5)
                & (opp_slots[:, :, 1] > 0.5)
                & (opp_slots[:, :, 2] < 0.5)
            )
        else:
            act_mask = opp_active_mask.to(device=device, dtype=torch.bool)
            if act_mask.ndim == 1:
                act_mask = act_mask.unsqueeze(0).expand(bsz, -1)

        return b_mask, log_prior, opp_slots, act_mask

    def forward_full(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        blocker_mask: torch.Tensor | None = None,
        opp_active_mask: torch.Tensor | None = None,
        override_range_probs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full belief-tracking forward pass returning policy, value, win, range, and move heads."""
        x = F.silu(self.input_proj(self.input_norm(obs)))
        for block in self.blocks:
            x = block(x)
        h = self.trunk_norm(x)  # [B, H]

        b_mask, log_prior, opp_slots, act_mask = self._extract_blockers_and_active(
            obs, blocker_mask, opp_active_mask
        )
        h_exp = h.unsqueeze(1).expand(-1, self.num_opp_slots, -1)  # [B, 7, H]

        opp_in = torch.cat([h_exp, opp_slots], dim=-1)  # [B, 7, H + 32]
        raw_range_logits = self.opp_range_head(opp_in)  # [B, 7, 169]
        opp_range_logits = (raw_range_logits + log_prior).masked_fill(~b_mask, -1e9)
        opp_range_probs = F.softmax(opp_range_logits, dim=-1) * b_mask.float()
        prob_sums = opp_range_probs.sum(dim=-1, keepdim=True)
        opp_range_probs = torch.where(
            prob_sums > 0.0, opp_range_probs / prob_sums.clamp(min=1e-12), opp_range_probs
        )

        if override_range_probs is not None:
            used_range_probs = override_range_probs.to(
                device=obs.device, dtype=opp_range_probs.dtype
            )
            if used_range_probs.ndim == 2:
                used_range_probs = used_range_probs.unsqueeze(0)
        else:
            used_range_probs = opp_range_probs

        prop_summary = used_range_probs @ self.canonical_props  # [B, 7, 16]
        range_emb = self.range_encoder(
            torch.cat([used_range_probs, prop_summary], dim=-1)
        )  # [B, 7, 64]

        opp_move_in = torch.cat([h_exp, opp_slots, range_emb], dim=-1)  # [B, 7, H + 32 + 64]
        opp_move_logits = self.opp_move_head(opp_move_in)  # [B, 7, 9]
        opp_move_probs = F.softmax(opp_move_logits, dim=-1)

        # Pool active opponent beliefs into belief_ctx [B, 128]
        slot_ctx = self.belief_slot_proj(torch.cat([range_emb, opp_move_probs], dim=-1))  # [B, 7, 64]
        active_f = act_mask.unsqueeze(-1).float()  # [B, 7, 1]
        active_cnt = active_f.sum(dim=1)  # [B, 1]
        mean_pool = (slot_ctx * active_f).sum(dim=1) / active_cnt.clamp(min=1.0)
        has_active = active_cnt > 0.0
        max_pool = slot_ctx.masked_fill(~act_mask.unsqueeze(-1), -1e9).max(dim=1).values
        max_pool = torch.where(has_active, max_pool, torch.zeros_like(max_pool))
        belief_ctx = torch.cat([mean_pool, max_pool], dim=-1)  # [B, 128]

        fused = torch.cat([h, belief_ctx], dim=-1)
        logits = self.policy_head(fused)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask, -1e9)
        value_symlog = self.value_head(fused).squeeze(-1)
        win_logit = self.win_head(fused).squeeze(-1)

        return {
            "logits": logits,
            "value_symlog": value_symlog,
            "win_logit": win_logit,
            "opp_range_logits": opp_range_logits,
            "opp_range_probs": used_range_probs,
            "opp_move_logits": opp_move_logits,
            "opp_move_probs": opp_move_probs,
        }

    def forward(
        self,
        obs: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (policy_logits, value_symlog, win_logit)."""
        out = self.forward_full(obs, legal_mask=legal_mask)
        return out["logits"], out["value_symlog"], out["win_logit"]

    def predict(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        """Single-state inference returning (action_probs[9], value_bb, win_prob)."""
        device = next(self.parameters()).device
        with torch.inference_mode():
            obs_t = torch.from_numpy(obs).to(device=device, dtype=torch.float32).unsqueeze(0)
            mask_t = torch.from_numpy(legal_mask).to(device=device, dtype=torch.bool).unsqueeze(0)
            logits, val_sym, win_logit = self.forward(obs_t, mask_t)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            val_bb = float(symexp(float(val_sym.item())))
            win_prob = float(torch.sigmoid(win_logit).item())
        return probs, val_bb, win_prob

    def predict_beliefs(
        self,
        obs: np.ndarray,
        legal_mask: np.ndarray,
        blocker_mask: np.ndarray | None = None,
        opp_active_mask: np.ndarray | None = None,
        override_range_probs: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
        """Single-state belief inference returning (probs[9], val_bb, win_prob, opp_ranges[7,169], opp_moves[7,9])."""
        device = next(self.parameters()).device
        with torch.inference_mode():
            obs_t = torch.from_numpy(obs).to(device=device, dtype=torch.float32).unsqueeze(0)
            mask_t = torch.from_numpy(legal_mask).to(device=device, dtype=torch.bool).unsqueeze(0)
            b_t = (
                torch.from_numpy(np.asarray(blocker_mask, dtype=np.bool_)).to(device).unsqueeze(0)
                if blocker_mask is not None
                else None
            )
            a_t = (
                torch.from_numpy(np.asarray(opp_active_mask, dtype=np.bool_)).to(device).unsqueeze(0)
                if opp_active_mask is not None
                else None
            )
            o_t = (
                torch.from_numpy(np.asarray(override_range_probs, dtype=np.float32))
                .to(device)
                .unsqueeze(0)
                if override_range_probs is not None
                else None
            )
            out = self.forward_full(
                obs_t,
                legal_mask=mask_t,
                blocker_mask=b_t,
                opp_active_mask=a_t,
                override_range_probs=o_t,
            )
            probs = F.softmax(out["logits"], dim=-1).squeeze(0).cpu().numpy()
            val_bb = float(symexp(float(out["value_symlog"].item())))
            win_prob = float(torch.sigmoid(out["win_logit"]).item())
            opp_ranges = out["opp_range_probs"].squeeze(0).cpu().numpy()
            opp_moves = out["opp_move_probs"].squeeze(0).cpu().numpy()
        return probs, val_bb, win_prob, opp_ranges, opp_moves

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def save_checkpoint(
    model: PokerAlphaNet | LegacyPokerAlphaNetV1,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save network weights and training metadata atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "arch": {
            "model_version": int(getattr(model, "model_version", 2)),
            "obs_dim": int(model.obs_dim),
            "hidden_dim": int(model.hidden_dim),
            "num_blocks": int(model.num_blocks),
            "num_actions": int(model.num_actions),
        },
        "metadata": {
            "timestamp": time.time(),
            **(metadata or {}),
        },
    }
    tmp_path = target.with_suffix(".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)
    return target


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[PokerAlphaNet | LegacyPokerAlphaNetV1, dict[str, Any]]:
    """Load network weights and metadata cleanly for both v1 (obs_dim=312) and v2 checkpoints."""
    payload = torch.load(path, map_location=device, weights_only=False)
    arch = payload.get("arch", {})
    obs_dim = int(arch.get("obs_dim", OBS_DIM))
    model_version = arch.get("model_version")
    is_v1 = (model_version == 1) or (model_version is None and obs_dim == OBS_DIM_V1)

    if is_v1:
        model: PokerAlphaNet | LegacyPokerAlphaNetV1 = LegacyPokerAlphaNetV1(
            obs_dim=obs_dim,
            hidden_dim=int(arch.get("hidden_dim", 256)),
            num_blocks=int(arch.get("num_blocks", 3)),
            num_actions=int(arch.get("num_actions", NUM_ACTIONS)),
        ).to(device)
    else:
        model = PokerAlphaNet(
            obs_dim=obs_dim,
            hidden_dim=int(arch.get("hidden_dim", 320)),
            num_blocks=int(arch.get("num_blocks", 4)),
            num_actions=int(arch.get("num_actions", NUM_ACTIONS)),
        ).to(device)

    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, dict(payload.get("metadata", {}))


__all__ = [
    "LegacyPokerAlphaNetV1",
    "PokerAlphaNet",
    "PreNormResBlock",
    "load_checkpoint",
    "save_checkpoint",
    "symexp",
    "symlog",
]
