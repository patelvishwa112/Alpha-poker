"""Pure self-play RL trainer with batched parallel rollouts, HOF+recent league, and ISMCTS."""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from alphapoker.engine.actions import ActionID, NUM_ACTIONS
from alphapoker.engine.cards import canonical_hand_index
from alphapoker.engine.table import PokerTable, TableConfig
from alphapoker.mcts.ismcts import DeterminizedISMCTS
from alphapoker.model.features import encode_observation, symlog
from alphapoker.model.network import PokerAlphaNet, save_checkpoint


def _build_curriculum_configs() -> dict[str, tuple[TableConfig, str]]:
    """Pure self-play domain-randomized scenarios matching all 12 casino conditions."""
    return {
        "random_budget_casino": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=25,
                max_buyin_bb=250,
                stop_loss_pct=0.70,
                take_profit_pct=2.5,
                random_exit_prob=0.05,
                rejoin_prob=0.45,
            ),
            "mixed_league",
        ),
        "random_gamblers": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=30,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.04,
                rejoin_prob=0.40,
            ),
            "noisy_self",
        ),
        "calling_stations": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=40,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.04,
                rejoin_prob=0.40,
            ),
            "passive_self",
        ),
        "lag_maniacs": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=40,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.04,
                rejoin_prob=0.40,
            ),
            "maniac_self",
        ),
        "tag_sharks": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=50,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.03,
                rejoin_prob=0.40,
            ),
            "tight_league",
        ),
        "heads_up_duel": (
            TableConfig(
                num_seats=2,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=40,
                max_buyin_bb=150,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.03,
                rejoin_prob=0.50,
            ),
            "mixed_league",
        ),
        "short_stack_turbo": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=20,
                max_buyin_bb=45,
                stop_loss_pct=0.50,
                take_profit_pct=2.0,
                random_exit_prob=0.10,
                rejoin_prob=0.50,
            ),
            "mixed_league",
        ),
        "deep_stack_sticky": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=150,
                max_buyin_bb=350,
                stop_loss_pct=0.85,
                take_profit_pct=0.0,
                random_exit_prob=0.0,
                rejoin_prob=0.0,
            ),
            "mixed_league",
        ),
        "high_roller_millions": (
            TableConfig(
                num_seats=6,
                small_blind=5000,
                big_blind=10000,
                min_buyin_bb=10,
                max_buyin_bb=300,
                log_uniform_buyin=True,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.04,
                rejoin_prob=0.40,
            ),
            "mixed_league",
        ),
        "any_budget_random_stakes": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=5,
                max_buyin_bb=50,
                log_uniform_buyin=True,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.05,
                rejoin_prob=0.45,
            ),
            "mixed_league",
        ),
        "gto_pro_sharks": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=50,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.03,
                rejoin_prob=0.40,
            ),
            "tight_league",
        ),
        "exploitative_pro_sharks": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=50,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.03,
                rejoin_prob=0.40,
            ),
            "mixed_league",
        ),
        "mixed_heterogeneous": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=5,
                max_buyin_bb=500,
                log_uniform_buyin=True,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.04,
                rejoin_prob=0.45,
            ),
            "mixed_league",
        ),
        "micro_5bb_pushfold": (
            TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=5,
                max_buyin_bb=12,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.05,
                rejoin_prob=0.45,
            ),
            "mixed_league",
        ),
        "high_roller_deep_300bb": (
            TableConfig(
                num_seats=6,
                small_blind=5000,
                big_blind=10000,
                min_buyin_bb=200,
                max_buyin_bb=350,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.04,
                rejoin_prob=0.40,
            ),
            "mixed_league",
        ),
    }


def _personality_bias(kind: str) -> np.ndarray:
    """Logit bias vectors for self-play personality diversity (purely neural, zero heuristics)."""
    bias = np.zeros(NUM_ACTIONS, dtype=np.float32)
    if kind == "passive_self":
        bias[ActionID.FOLD] = -2.2
        bias[ActionID.CHECK_CALL] = 2.2
        bias[2:8] = -1.2
        bias[ActionID.ALL_IN] = -1.8
    elif kind == "maniac_self":
        bias[ActionID.FOLD] = -0.6
        bias[ActionID.CHECK_CALL] = -0.15
        bias[2:8] = 0.75
        bias[ActionID.ALL_IN] = 0.45
    elif kind == "hyper_aggro_self":
        bias[ActionID.FOLD] = -1.1
        bias[ActionID.CHECK_CALL] = -0.4
        bias[2:8] = 1.25
        bias[ActionID.ALL_IN] = 0.65
    elif kind == "tight_self":
        bias[ActionID.FOLD] = 0.60
        bias[ActionID.CHECK_CALL] = 0.20
        bias[ActionID.RAISE_50] = 0.30
        bias[ActionID.RAISE_75] = 0.35
        bias[ActionID.RAISE_100] = 0.25
        bias[ActionID.ALL_IN] = -0.35
    return bias


def _macro_entropy(probs: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Macro-category entropy (Fold, Check/Call, Raise) + 0.20 * conditional sizing entropy."""
    legal_probs = torch.where(legal_mask, probs, torch.zeros_like(probs))
    p_fold = legal_probs[:, 0]
    p_call = legal_probs[:, 1]
    p_raise = legal_probs[:, 2:].sum(dim=-1)
    macro_ent = -(
        p_fold * torch.log(p_fold + 1e-8)
        + p_call * torch.log(p_call + 1e-8)
        + p_raise * torch.log(p_raise + 1e-8)
    )
    raise_cond = legal_probs[:, 2:] / (p_raise.unsqueeze(-1) + 1e-8)
    sizing_ent = -(raise_cond * torch.log(raise_cond + 1e-8)).sum(dim=-1) * p_raise
    return (macro_ent + 0.20 * sizing_ent).mean()


@dataclass
class TrainConfig:
    """Configuration for pure self-play training (zero external data)."""

    ppo_iters: int = 60
    hands_per_iter: int = 512
    num_parallel_envs: int = 64
    mcts_iters: int = 12
    mcts_hands_per_iter: int = 96
    mcts_determinizations: int = 4
    mcts_sims_per_det: int = 10
    eval_every: int = 10
    eval_hands: int = 180
    lr_ppo: float = 2.0e-4
    lr_mcts: float = 5e-6
    ppo_epochs: int = 3
    mcts_epochs: int = 1
    batch_size: int = 512
    clip_eps: float = 0.2
    target_kl: float = 0.025
    entropy_start: float = 0.026
    entropy_end: float = 0.012
    league_snapshot_every: int = 5
    max_league_size: int = 16
    max_hof_size: int = 16
    mcts_buffer_size: int = 4096
    mcts_kl_coef: float = 0.15
    gae_gamma: float = 1.0
    gae_lambda: float = 0.92
    cohort_size: int = 3
    behavior_explore_eps: float = 0.025
    anchor_kl_coef: float = 0.0
    checkpoint_dir: str = "checkpoints"
    seed: int = 2026
    device: str = "auto"


class SelfPlayTrainer:
    """Trains PokerAlphaNet strictly from scratch via multi-hand casino self-play."""

    def __init__(
        self,
        model: PokerAlphaNet | None = None,
        config: TrainConfig | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        self.config = config or TrainConfig()
        self.ckpt_dir = Path(checkpoint_dir or self.config.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        if self.device.type == "cpu":
            torch.set_num_threads(4)

        self.model = (model or PokerAlphaNet()).to(self.device)
        self.rng = np.random.default_rng(self.config.seed)

        self.curriculum_configs = _build_curriculum_configs()
        self.curriculum_weights: dict[str, float] = {k: 1.0 for k in self.curriculum_configs}
        if "mixed_heterogeneous" in self.curriculum_weights:
            self.curriculum_weights["mixed_heterogeneous"] = 2.0

        self.hof_league: list[PokerAlphaNet] = []
        self.recent_league: list[PokerAlphaNet] = []
        self._hof_insert_cursor = 0

        # Persistent rolling MCTS buffers (hero decision samples + opponent-turn observer samples)
        buf_cap = max(512, int(self.config.mcts_buffer_size))
        self.mcts_buffer: deque[tuple[Any, ...]] = deque(maxlen=buf_cap)
        self.mcts_obs_buffer: deque[tuple[Any, ...]] = deque(maxlen=buf_cap)

        self.history: list[dict[str, Any]] = []
        self.iteration = 0
        self.total_hands = 0
        self.best_score = (-1, -1e9, -1e9)  # (scenarios_passed, min_bb100, overall_bb100)
        self.elo = 1000.0
        self.model_stage = "Untrained"
        self._ppo_optimizer: torch.optim.AdamW | None = None
        self._anchor_model: PokerAlphaNet | None = None

        self._load_existing_metrics()
        if self.config.anchor_kl_coef > 0.0:
            self.set_anchor_model(self.model)

    def set_anchor_model(self, model: PokerAlphaNet) -> None:
        """Freeze a reference anchor policy used for gentle KL stabilization in PPO."""
        anc = copy.deepcopy(model).to(self.device)
        anc.eval()
        for p in anc.parameters():
            p.requires_grad_(False)
        self._anchor_model = anc

    @property
    def league(self) -> list[PokerAlphaNet]:
        """Combined Hall-of-Fame + recent self-play opponent pool."""
        return self.hof_league + self.recent_league

    def _load_existing_metrics(self) -> None:
        metrics_path = self.ckpt_dir / "metrics.json"
        if metrics_path.exists():
            try:
                data = json.loads(metrics_path.read_text())
                if isinstance(data, list) and data:
                    self.history = data
                    last = data[-1]
                    self.iteration = int(last.get("iteration", 0))
                    self.total_hands = int(last.get("total_hands", 0))
                    self.elo = float(last.get("elo", 1000.0))
                    self.model_stage = str(last.get("stage", "Trained"))
                    for row in data:
                        au = row.get("audit")
                        if au:
                            sc = (
                                int(au.get("scenarios_passed", 0)),
                                float(au.get("min_bb_per_100", -1e9)),
                                float(au.get("overall_bb_per_100", -1e9)),
                            )
                            if sc > self.best_score:
                                self.best_score = sc
            except Exception:
                pass
        pool_path = self.ckpt_dir / "league_pool.pt"
        if pool_path.exists():
            try:
                payload = torch.load(pool_path, map_location="cpu", weights_only=True)
                for key_name, target_list in (("hof", self.hof_league), ("recent", self.recent_league)):
                    for sd in payload.get(key_name, []):
                        net = PokerAlphaNet().to(self.device)
                        net.load_state_dict(sd, strict=True)
                        net.eval()
                        for p in net.parameters():
                            p.requires_grad_(False)
                        target_list.append(net)
            except Exception:
                pass

    def _save_league_pool(self) -> None:
        try:
            payload = {
                "hof": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.hof_league],
                "recent": [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.recent_league],
            }
            torch.save(payload, self.ckpt_dir / "league_pool.pt")
        except Exception:
            pass

    def snapshot_to_league(self, is_champion: bool = False) -> None:
        """Snapshot current model into recent pool and optionally permanent Hall-of-Fame."""
        if len(self.hof_league) == 0 and self.iteration > 0:
            # Bootstrap loose/early pure-neural diversity on first snapshot of a resumed run
            for _ in range(2):
                early = PokerAlphaNet().to(self.device)
                early.eval()
                for p in early.parameters():
                    p.requires_grad_(False)
                self.hof_league.append(early)

        snap = copy.deepcopy(self.model).to(self.device)
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)

        self.recent_league.append(snap)
        max_rec = max(1, int(self.config.max_league_size))
        if len(self.recent_league) > max_rec:
            self.recent_league = self.recent_league[-max_rec:]

        max_hof = max(1, int(self.config.max_hof_size))
        should_add_hof = (
            len(self.hof_league) == 0
            or is_champion
            or (self.iteration % max(15, self.config.league_snapshot_every * 4) == 0)
        )
        if should_add_hof:
            hof_snap = copy.deepcopy(snap).to(self.device)
            hof_snap.eval()
            for p in hof_snap.parameters():
                p.requires_grad_(False)
            if len(self.hof_league) < max_hof:
                self.hof_league.append(hof_snap)
            elif max_hof >= 3:
                # Preserve earliest milestone slots (0..1) and rotate remaining slots
                slot = 2 + (self._hof_insert_cursor % (max_hof - 2))
                self._hof_insert_cursor += 1
                self.hof_league[slot] = hof_snap
        if is_champion or (self.iteration % 20 == 0):
            self._save_league_pool()

    def _sample_cohort(self) -> list[PokerAlphaNet]:
        """Sample 2-4 opponent models from HOF + recent pools to keep CPU batches large."""
        pool = self.hof_league + self.recent_league
        if not pool:
            return []
        target_k = min(len(pool), max(2, min(4, int(self.config.cohort_size))))
        # Weight evenly between HOF and recent pool when both non-empty
        weights = []
        n_hof = len(self.hof_league)
        n_rec = len(self.recent_league)
        for idx in range(len(pool)):
            if idx < n_hof:
                weights.append(0.5 / max(1, n_hof))
            else:
                weights.append(0.5 / max(1, n_rec))
        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr /= w_arr.sum()
        chosen_idx = self.rng.choice(len(pool), size=target_k, replace=False, p=w_arr)
        return [pool[int(i)] for i in chosen_idx]

    def _sample_scenario_key(self) -> str:
        keys = list(self.curriculum_weights.keys())
        weights = np.array([max(0.1, self.curriculum_weights[k]) for k in keys], dtype=np.float64)
        weights /= weights.sum()
        return str(self.rng.choice(keys, p=weights))

    def _assign_seat_roles(
        self,
        table: PokerTable,
        style_mode: str,
        cohort_len: int,
    ) -> dict[int, tuple[int, bool, np.ndarray, float]]:
        """Assign seat policies: (cohort_idx [-1=current], is_learner, bias[9], temp).

        Every opponent is a pure self-play neural agent with logit/temperature-only diversity.
        """
        n_seats = table.config.num_seats
        num_learners = max(1, n_seats // 2)
        learner_seats = set(self.rng.choice(n_seats, size=num_learners, replace=False).tolist())
        assignments: dict[int, tuple[int, bool, np.ndarray, float]] = {}

        zero_bias = np.zeros(NUM_ACTIONS, dtype=np.float32)

        def _pick_net(cur_prob: float) -> int:
            if cohort_len <= 0 or float(self.rng.random()) < cur_prob:
                return -1
            return int(self.rng.integers(0, cohort_len))

        for s_idx in range(n_seats):
            if s_idx in learner_seats:
                assignments[s_idx] = (-1, True, zero_bias, 1.0)
                continue

            if style_mode == "noisy_self":
                assignments[s_idx] = (_pick_net(0.35), False, zero_bias, float(self.rng.uniform(2.3, 3.3)))
            elif style_mode == "passive_self":
                assignments[s_idx] = (
                    _pick_net(0.30),
                    False,
                    _personality_bias("passive_self"),
                    float(self.rng.uniform(1.30, 1.65)),
                )
            elif style_mode == "maniac_self":
                b_kind = "hyper_aggro_self" if self.rng.random() < 0.35 else "maniac_self"
                assignments[s_idx] = (
                    _pick_net(0.35),
                    False,
                    _personality_bias(b_kind),
                    float(self.rng.uniform(1.05, 1.35)),
                )
            elif style_mode == "tight_league":
                bias = _personality_bias("tight_self") if self.rng.random() < 0.65 else zero_bias
                assignments[s_idx] = (_pick_net(0.30), False, bias, 0.78)
            else:
                # mixed_league: 45% unperturbed HOF/recent/current, 15% tight, 22% agg/hyper-agg, 18% passive/high-ent
                roll = float(self.rng.random())
                if roll < 0.45:
                    assignments[s_idx] = (_pick_net(0.35), False, zero_bias, float(self.rng.uniform(0.95, 1.15)))
                elif roll < 0.60:
                    assignments[s_idx] = (_pick_net(0.35), False, _personality_bias("tight_self"), 0.85)
                elif roll < 0.74:
                    assignments[s_idx] = (_pick_net(0.35), False, _personality_bias("maniac_self"), 1.15)
                elif roll < 0.82:
                    assignments[s_idx] = (_pick_net(0.35), False, _personality_bias("hyper_aggro_self"), 1.25)
                elif roll < 0.92:
                    assignments[s_idx] = (_pick_net(0.35), False, _personality_bias("passive_self"), 1.40)
                else:
                    assignments[s_idx] = (_pick_net(0.45), False, zero_bias, float(self.rng.uniform(2.3, 3.2)))

        return assignments

    def _collect_ppo_selfplay_batched(self, num_hands: int) -> dict[str, Any]:
        """Run N parallel casino tables with cohort batching, GAE, and range/move target logging."""
        self.model.eval()
        cohort = self._sample_cohort()
        cohort_len = len(cohort)
        num_envs = max(4, min(self.config.num_parallel_envs, num_hands))

        tables: list[PokerTable] = []
        style_modes: list[str] = []
        seat_roles: list[dict[int, tuple[int, bool, np.ndarray, float]]] = []
        hands_in_session: list[int] = []
        # Each hero step: (obs, mask, action, logp, is_w, val_bb, event_idx, active_opp_seats)
        hand_trajs: list[dict[int, list[tuple[np.ndarray, np.ndarray, int, float, float, float, int, list[int]]]]] = []
        # All actions in hand: (actor_seat, action, legal_mask)
        hand_events: list[list[tuple[int, int, np.ndarray]]] = []
        # Opponent-turn observer samples: (obs_seat, actor_seat, opp_slot, obs_from_observer, actor_mask, action)
        opp_turn_pending: list[list[tuple[int, int, int, np.ndarray, np.ndarray, int]]] = []

        def init_env(idx: int | None = None) -> None:
            sc_key = self._sample_scenario_key()
            cfg, mode = self.curriculum_configs[sc_key]
            if sc_key == "any_budget_random_stakes":
                scales = [
                    (1, 2, 5, 12),
                    (1, 2, 5, 50),
                    (5, 10, 10, 200),
                    (50, 100, 10, 200),
                    (5000, 10000, 10, 300),
                ]
                sb, bigb, lo_bb, hi_bb = scales[int(self.rng.integers(0, len(scales)))]
                cfg = TableConfig(
                    num_seats=6,
                    small_blind=sb,
                    big_blind=bigb,
                    min_buyin_bb=lo_bb,
                    max_buyin_bb=hi_bb,
                    log_uniform_buyin=True,
                    stop_loss_pct=0.75,
                    take_profit_pct=2.5,
                    random_exit_prob=0.05,
                    rejoin_prob=0.45,
                )
            t = PokerTable(cfg)
            if sc_key == "mixed_heterogeneous":
                specs = [
                    {"buyin": int(self.rng.choice((10, 1000, 20000, 3000000)))}
                    for _ in range(cfg.num_seats)
                ]
                t.start_session(self.rng, seat_specs=specs)
            else:
                t.start_session(self.rng)
            t.start_hand(self.rng)
            roles = self._assign_seat_roles(t, mode, cohort_len)
            trajs: dict[int, list[Any]] = {s: [] for s in range(cfg.num_seats)}
            if idx is None:
                tables.append(t)
                style_modes.append(mode)
                seat_roles.append(roles)
                hands_in_session.append(1)
                hand_trajs.append(trajs)
                hand_events.append([])
                opp_turn_pending.append([])
            else:
                tables[idx] = t
                style_modes[idx] = mode
                seat_roles[idx] = roles
                hands_in_session[idx] = 1
                hand_trajs[idx] = trajs
                hand_events[idx] = []
                opp_turn_pending[idx] = []

        for _ in range(num_envs):
            init_env()

        obs_list: list[np.ndarray] = []
        mask_list: list[np.ndarray] = []
        act_list: list[int] = []
        logp_list: list[float] = []
        is_w_list: list[float] = []
        val_pred_list: list[float] = []
        ret_list: list[float] = []
        adv_list: list[float] = []
        win_list: list[float] = []
        opp_active_list: list[np.ndarray] = []
        opp_range_list: list[np.ndarray] = []
        opp_move_valid_list: list[np.ndarray] = []
        opp_move_legal_list: list[np.ndarray] = []
        opp_move_tgt_list: list[np.ndarray] = []

        # Opponent-turn observer samples (for in-distribution L_move & L_range)
        obs_obs_list: list[np.ndarray] = []
        obs_slot_list: list[int] = []
        obs_legal_list: list[np.ndarray] = []
        obs_act_list: list[int] = []
        obs_cls_list: list[int] = []

        hands_done = 0
        vpip_sum = 0
        pfr_sum = 0
        seat_hands = 0
        call_actions = 0
        agg_actions = 0
        total_learner_actions = 0

        gamma = float(self.config.gae_gamma)
        lam = float(self.config.gae_lambda)

        while hands_done < num_hands:
            batches: dict[int, list[tuple[int, int, np.ndarray, np.ndarray]]] = {}
            for e_idx, t in enumerate(tables):
                if t.hand_over:
                    continue
                actor = t.current_seat
                net_idx, _, _, _ = seat_roles[e_idx][actor]
                obs = encode_observation(t, actor)
                mask = t.legal_action_mask(actor)
                batches.setdefault(net_idx, []).append((e_idx, actor, obs, mask))

            if not batches:
                break

            with torch.inference_mode():
                for net_idx, items in batches.items():
                    net = self.model if net_idx == -1 else cohort[net_idx]
                    obs_np = np.asarray([it[2] for it in items], dtype=np.float32)
                    mask_np = np.asarray([it[3] for it in items], dtype=bool)
                    obs_t = torch.from_numpy(obs_np).to(self.device)
                    mask_t = torch.from_numpy(mask_np).to(self.device)

                    logits_t, val_sym_t, _ = net(obs_t, mask_t)
                    logits_np = logits_t.cpu().numpy()
                    val_sym_np = val_sym_t.cpu().numpy()

                    for row_i, (e_idx, actor, obs, mask) in enumerate(items):
                        _, is_learner, bias, temp = seat_roles[e_idx][actor]
                        raw_logits = logits_np[row_i].astype(np.float64)
                        if not is_learner:
                            raw_logits = (raw_logits + bias.astype(np.float64)) / max(0.2, temp)

                        legal_idx = [a for a in range(NUM_ACTIONS) if mask[a]]
                        masked_l = np.array([raw_logits[a] for a in legal_idx], dtype=np.float64)
                        masked_l -= np.max(masked_l)
                        exp_l = np.exp(masked_l)
                        probs_legal = exp_l / np.sum(exp_l)

                        if is_learner and self.config.behavior_explore_eps > 0.0 and len(legal_idx) > 1:
                            eps_b = float(self.config.behavior_explore_eps)
                            macro_u = np.zeros(len(legal_idx), dtype=np.float64)
                            n_raise_l = sum(1 for a in legal_idx if a >= 2)
                            for li, aid_l in enumerate(legal_idx):
                                if aid_l == ActionID.FOLD or aid_l == ActionID.CHECK_CALL:
                                    macro_u[li] = 1.0
                                elif n_raise_l > 0:
                                    macro_u[li] = 1.0 / n_raise_l
                            macro_u /= np.sum(macro_u)
                            probs_sample = (1.0 - eps_b) * probs_legal + eps_b * macro_u
                        else:
                            probs_sample = probs_legal

                        chosen_pos = int(self.rng.choice(len(legal_idx), p=probs_sample))
                        action = legal_idx[chosen_pos]

                        t = tables[e_idx]
                        n_seats = t.config.num_seats
                        ev_idx = len(hand_events[e_idx])
                        hand_events[e_idx].append((actor, action, mask))

                        # Record one strictly zero-leakage observer sample from an active learner != actor
                        active_learners = [
                            s_i
                            for s_i in range(n_seats)
                            if s_i != actor
                            and seat_roles[e_idx][s_i][1]
                            and t.seats[s_i].in_hand
                            and not t.seats[s_i].folded
                        ]
                        if active_learners:
                            obs_seat = active_learners[ev_idx % len(active_learners)]
                            opp_slot = ((actor - obs_seat) % n_seats) - 1
                            if 0 <= opp_slot < 7:
                                obs_from_observer = encode_observation(t, obs_seat)
                                opp_turn_pending[e_idx].append(
                                    (obs_seat, actor, opp_slot, obs_from_observer, mask, action)
                                )

                        if is_learner:
                            total_learner_actions += 1
                            if action == ActionID.CHECK_CALL:
                                call_actions += 1
                            elif action >= 2:
                                agg_actions += 1

                            pi_old_a = max(1e-8, float(probs_legal[chosen_pos]))
                            mu_a = max(1e-8, float(probs_sample[chosen_pos]))
                            logp = float(math.log(pi_old_a))
                            is_w = float(min(1.25, pi_old_a / mu_a))
                            vs = max(-15.0, min(15.0, float(val_sym_np[row_i])))
                            val_bb = math.copysign(math.expm1(abs(vs)), vs)
                            active_opp_seats = [
                                s_i
                                for s_i in range(n_seats)
                                if s_i != actor and t.seats[s_i].in_hand and not t.seats[s_i].folded
                            ]
                            hand_trajs[e_idx][actor].append(
                                (obs, mask, action, logp, is_w, val_bb, ev_idx, active_opp_seats)
                            )

                        t.step(action, record_log=False)

                        if t.hand_over:
                            hands_done += 1
                            self.total_hands += 1
                            bb = float(max(1, t.config.big_blind))

                            # Post-hand only: map each seated in-hand player's actual canonical class
                            seat_classes: dict[int, int] = {}
                            for s_i in range(n_seats):
                                st_i = t.seats[s_i]
                                if st_i.in_hand and st_i.hole is not None:
                                    seat_classes[s_i] = canonical_hand_index(st_i.hole[0], st_i.hole[1])

                            ev_list = hand_events[e_idx]
                            for s_idx in range(n_seats):
                                st = t.seats[s_idx]
                                if not st.in_hand:
                                    continue
                                _, s_learner, _, _ = seat_roles[e_idx][s_idx]
                                if not s_learner:
                                    continue

                                seat_hands += 1
                                if st.did_vpip:
                                    vpip_sum += 1
                                if st.did_pfr:
                                    pfr_sum += 1

                                # Unified bb target across all stack depths (D1 fix)
                                delta_bb = float(np.clip(st.hand_delta / bb, -350.0, 350.0))
                                won = 1.0 if st.hand_delta > 0 else 0.0

                                traj = hand_trajs[e_idx][s_idx]
                                if traj:
                                    # Within-hand GAE (gamma=1.0, lam=0.92)
                                    t_len = len(traj)
                                    advs = [0.0] * t_len
                                    next_val = 0.0
                                    gae = 0.0
                                    for t_step in range(t_len - 1, -1, -1):
                                        r_t = delta_bb if t_step == (t_len - 1) else 0.0
                                        v_t = float(np.clip(traj[t_step][5], -350.0, 350.0))
                                        delta_t = r_t + gamma * next_val - v_t
                                        gae = delta_t + gamma * lam * gae
                                        advs[t_step] = gae
                                        next_val = v_t

                                    for t_step, (o, m, a, lp, iw, vp, ev_pos, act_opps) in enumerate(traj):
                                        opp_act = np.zeros(7, dtype=bool)
                                        opp_rng = np.zeros(7, dtype=np.int64)
                                        opp_mv_v = np.zeros(7, dtype=bool)
                                        opp_mv_l = np.zeros((7, NUM_ACTIONS), dtype=bool)
                                        opp_mv_t = np.zeros(7, dtype=np.int64)
                                        act_opp_set = set(act_opps)

                                        for k in range(1, min(8, n_seats)):
                                            opp_seat = (s_idx + k) % n_seats
                                            slot = k - 1
                                            if opp_seat in act_opp_set and opp_seat in seat_classes:
                                                opp_act[slot] = True
                                                opp_rng[slot] = seat_classes[opp_seat]
                                                for nxt_actor, nxt_act, nxt_mask in ev_list[ev_pos + 1 :]:
                                                    if nxt_actor == opp_seat:
                                                        opp_mv_v[slot] = True
                                                        opp_mv_t[slot] = nxt_act
                                                        opp_mv_l[slot] = nxt_mask
                                                        break

                                        obs_list.append(o)
                                        mask_list.append(m)
                                        act_list.append(a)
                                        logp_list.append(lp)
                                        is_w_list.append(iw)
                                        val_pred_list.append(vp)
                                        ret_list.append(delta_bb)
                                        adv_list.append(advs[t_step])
                                        win_list.append(won)
                                        opp_active_list.append(opp_act)
                                        opp_range_list.append(opp_rng)
                                        opp_move_valid_list.append(opp_mv_v)
                                        opp_move_legal_list.append(opp_mv_l)
                                        opp_move_tgt_list.append(opp_mv_t)

                            # Finalize post-hand opponent-turn observer samples
                            for _obs_seat, actor_s, opp_slot, obs_o, act_m, act_a in opp_turn_pending[e_idx]:
                                if actor_s in seat_classes:
                                    obs_obs_list.append(obs_o)
                                    obs_slot_list.append(opp_slot)
                                    obs_legal_list.append(act_m)
                                    obs_act_list.append(act_a)
                                    obs_cls_list.append(seat_classes[actor_s])

                            if hands_done < num_hands:
                                if hands_in_session[e_idx] >= 36:
                                    init_env(e_idx)
                                else:
                                    t.apply_between_hand_lifecycle(self.rng)
                                    new_roles = self._assign_seat_roles(t, style_modes[e_idx], cohort_len)
                                    for s_idx in range(n_seats):
                                        if t.seats[s_idx].occupied and t.seats[s_idx].stats.hands_played == 0:
                                            seat_roles[e_idx][s_idx] = new_roles[s_idx]
                                    if not t.start_hand(self.rng):
                                        init_env(e_idx)
                                    else:
                                        hands_in_session[e_idx] += 1
                                        hand_trajs[e_idx] = {s: [] for s in range(n_seats)}
                                        hand_events[e_idx] = []
                                        opp_turn_pending[e_idx] = []

        call_rate = call_actions / float(max(1, total_learner_actions))
        af = (agg_actions + 1.0) / float(call_actions + 1.0)

        return {
            "obs": np.asarray(obs_list, dtype=np.float32),
            "mask": np.asarray(mask_list, dtype=bool),
            "act": np.asarray(act_list, dtype=np.int64),
            "logp": np.asarray(logp_list, dtype=np.float32),
            "is_w": np.asarray(is_w_list, dtype=np.float32),
            "val_pred": np.asarray(val_pred_list, dtype=np.float32),
            "ret": np.asarray(ret_list, dtype=np.float32),
            "adv": np.asarray(adv_list, dtype=np.float32),
            "win": np.asarray(win_list, dtype=np.float32),
            "opp_active": np.asarray(opp_active_list, dtype=bool),
            "opp_range": np.asarray(opp_range_list, dtype=np.int64),
            "opp_move_valid": np.asarray(opp_move_valid_list, dtype=bool),
            "opp_move_legal": np.asarray(opp_move_legal_list, dtype=bool),
            "opp_move_tgt": np.asarray(opp_move_tgt_list, dtype=np.int64),
            "obs_obs": np.asarray(obs_obs_list, dtype=np.float32) if obs_obs_list else np.zeros((0, 560), dtype=np.float32),
            "obs_slot": np.asarray(obs_slot_list, dtype=np.int64),
            "obs_legal": np.asarray(obs_legal_list, dtype=bool) if obs_legal_list else np.zeros((0, NUM_ACTIONS), dtype=bool),
            "obs_act": np.asarray(obs_act_list, dtype=np.int64),
            "obs_cls": np.asarray(obs_cls_list, dtype=np.int64),
            "vpip": vpip_sum / max(1, seat_hands),
            "pfr": pfr_sum / max(1, seat_hands),
            "call_rate": call_rate,
            "af": af,
        }

    def _ppo_update(self, batch: dict[str, Any], optimizer: torch.optim.Optimizer, entropy_coef: float) -> dict[str, float]:
        n = len(batch["act"])
        if n < 32:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "win_loss": 0.0,
                "range_loss": 0.0,
                "move_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
            }

        obs_t = torch.from_numpy(batch["obs"]).to(self.device)
        mask_t = torch.from_numpy(batch["mask"]).to(self.device)
        act_t = torch.from_numpy(batch["act"]).to(self.device)
        old_logp_t = torch.from_numpy(batch["logp"]).to(self.device)
        is_w_np = batch["is_w"] if "is_w" in batch else np.ones(n, dtype=np.float32)
        is_w_t = torch.from_numpy(is_w_np).to(self.device)
        opp_active_t = torch.from_numpy(batch["opp_active"]).to(self.device)
        opp_range_t = torch.from_numpy(batch["opp_range"]).to(self.device)
        opp_move_valid_t = torch.from_numpy(batch["opp_move_valid"]).to(self.device)
        opp_move_legal_t = torch.from_numpy(batch["opp_move_legal"]).to(self.device)
        opp_move_tgt_t = torch.from_numpy(batch["opp_move_tgt"]).to(self.device)

        n_obs = len(batch["obs_act"])
        has_obs_turn = n_obs >= 16
        if has_obs_turn:
            obs_obs_t = torch.from_numpy(batch["obs_obs"]).to(self.device)
            obs_slot_t = torch.from_numpy(batch["obs_slot"]).to(self.device)
            obs_legal_t = torch.from_numpy(batch["obs_legal"]).to(self.device)
            obs_act_t = torch.from_numpy(batch["obs_act"]).to(self.device)
            obs_cls_t = torch.from_numpy(batch["obs_cls"]).to(self.device)

        ret_np = np.clip(batch["ret"], -350.0, 350.0)
        val_pred_np = np.clip(batch["val_pred"], -350.0, 350.0)
        gae_adv = batch["adv"] if "adv" in batch and len(batch["adv"]) == n else (ret_np - val_pred_np)
        gae_std = float(np.std(gae_adv))
        if gae_std > 1e-6:
            gae_adv = (gae_adv - float(np.mean(gae_adv))) / (gae_std + 1e-6)

        ret_sym_np = symlog(ret_np).astype(np.float32)
        val_sym_np = symlog(val_pred_np).astype(np.float32)
        sym_adv = ret_sym_np - val_sym_np
        sym_std = float(np.std(sym_adv))
        if sym_std > 1e-6:
            sym_adv = (sym_adv - float(np.mean(sym_adv))) / (sym_std + 1e-6)

        adv_np = np.clip(0.75 * gae_adv + 0.25 * sym_adv, -5.0, 5.0).astype(np.float32)
        adv_t = torch.from_numpy(adv_np).to(self.device)
        ret_sym_t = torch.from_numpy(ret_sym_np).to(self.device)
        win_t = torch.from_numpy(batch["win"]).to(self.device)

        self.model.train()
        bs = min(self.config.batch_size, n)
        p_losses, v_losses, w_losses, r_losses, m_losses, entropies, kls = [], [], [], [], [], [], []

        for _ in range(self.config.ppo_epochs):
            perm = self.rng.permutation(n)
            epoch_kls = []
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                if len(idx) < 16:
                    continue
                idx_t = torch.from_numpy(idx).to(self.device, dtype=torch.long)

                out = self.model.forward_full(obs_t[idx_t], legal_mask=mask_t[idx_t])
                logits = out["logits"]
                val_sym = out["value_symlog"]
                win_logit = out["win_logit"]

                log_probs = F.log_softmax(logits, dim=-1)
                probs = torch.exp(log_probs)
                entropy = _macro_entropy(probs, mask_t[idx_t])

                new_logp = log_probs.gather(1, act_t[idx_t].unsqueeze(1)).squeeze(1)
                log_ratio = torch.clamp(new_logp - old_logp_t[idx_t], -8.0, 8.0)
                ratio = torch.exp(log_ratio)
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                epoch_kls.append(approx_kl)

                surr1 = ratio * adv_t[idx_t]
                surr2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * adv_t[idx_t]
                p_loss = -(is_w_t[idx_t] * torch.min(surr1, surr2)).mean()

                v_loss = F.smooth_l1_loss(val_sym, ret_sym_t[idx_t])
                w_loss = F.binary_cross_entropy_with_logits(win_logit, win_t[idx_t])

                # Auxiliary range & move losses on hero steps
                act_slots = opp_active_t[idx_t]
                if act_slots.any():
                    r_loss_hero = F.cross_entropy(
                        out["opp_range_logits"][act_slots],
                        opp_range_t[idx_t][act_slots],
                    )
                else:
                    r_loss_hero = torch.tensor(0.0, device=self.device)

                mv_slots = opp_move_valid_t[idx_t]
                if mv_slots.any():
                    masked_mv_logits = out["opp_move_logits"].masked_fill(~opp_move_legal_t[idx_t], -1e9)
                    m_loss_hero = F.cross_entropy(
                        masked_mv_logits[mv_slots],
                        opp_move_tgt_t[idx_t][mv_slots],
                    )
                else:
                    m_loss_hero = torch.tensor(0.0, device=self.device)

                # In-distribution opponent-turn observer samples (H3 fix)
                if has_obs_turn:
                    o_bs = min(len(idx), n_obs)
                    o_idx = torch.from_numpy(
                        self.rng.choice(n_obs, size=o_bs, replace=False)
                    ).to(self.device, dtype=torch.long)
                    out_obs = self.model.forward_full(obs_obs_t[o_idx])
                    b_ar = torch.arange(o_bs, device=self.device)
                    sel_s = obs_slot_t[o_idx]
                    r_logits_o = out_obs["opp_range_logits"][b_ar, sel_s]
                    m_logits_o = out_obs["opp_move_logits"][b_ar, sel_s].masked_fill(
                        ~obs_legal_t[o_idx], -1e9
                    )
                    r_loss_obs = F.cross_entropy(r_logits_o, obs_cls_t[o_idx])
                    m_loss_obs = F.cross_entropy(m_logits_o, obs_act_t[o_idx])
                    r_loss = 0.5 * (r_loss_hero + r_loss_obs)
                    m_loss = 0.5 * (m_loss_hero + m_loss_obs)
                else:
                    r_loss = r_loss_hero
                    m_loss = m_loss_hero

                if self._anchor_model is not None and self.config.anchor_kl_coef > 0.0:
                    with torch.no_grad():
                        anc_logits, _, _ = self._anchor_model(obs_t[idx_t], mask_t[idx_t])
                        anc_logp = F.log_softmax(anc_logits, dim=-1)
                        anc_p = torch.exp(anc_logp)
                    kl_anc = torch.where(
                        mask_t[idx_t],
                        anc_p * (anc_logp - log_probs),
                        torch.zeros_like(log_probs),
                    ).sum(dim=-1).mean()
                else:
                    kl_anc = torch.tensor(0.0, device=self.device)

                loss = (
                    p_loss
                    + 0.5 * v_loss
                    + 0.25 * w_loss
                    + 0.55 * r_loss
                    + 0.35 * m_loss
                    + float(self.config.anchor_kl_coef) * kl_anc
                    - entropy_coef * entropy
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                p_losses.append(float(p_loss.item()))
                v_losses.append(float(v_loss.item()))
                w_losses.append(float(w_loss.item()))
                r_losses.append(float(r_loss.item()))
                m_losses.append(float(m_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(approx_kl)

            if epoch_kls and float(np.mean(epoch_kls)) > self.config.target_kl:
                break

        return {
            "policy_loss": round(float(np.mean(p_losses)) if p_losses else 0.0, 4),
            "value_loss": round(float(np.mean(v_losses)) if v_losses else 0.0, 4),
            "win_loss": round(float(np.mean(w_losses)) if w_losses else 0.0, 4),
            "range_loss": round(float(np.mean(r_losses)) if r_losses else 0.0, 4),
            "move_loss": round(float(np.mean(m_losses)) if m_losses else 0.0, 4),
            "entropy": round(float(np.mean(entropies)) if entropies else 0.0, 4),
            "approx_kl": round(float(np.mean(kls)) if kls else 0.0, 4),
        }

    def _collect_mcts_selfplay(self, num_hands: int) -> dict[str, Any]:
        """Play AlphaZero ISMCTS self-play sessions on CPU copy and record range/move targets."""
        cpu_model = copy.deepcopy(self.model).to("cpu")
        cpu_model.eval()
        mcts = DeterminizedISMCTS(
            model=cpu_model,
            num_determinizations=self.config.mcts_determinizations,
            sims_per_det=self.config.mcts_sims_per_det,
            c_puct=1.5,
            dirichlet_alpha=0.3,
            dirichlet_eps=0.08,
        )

        hands_done = 0
        vpip_sum = 0
        pfr_sum = 0
        seat_hands = 0
        collected = 0

        while hands_done < num_hands:
            sc_key = self._sample_scenario_key()
            cfg, _ = self.curriculum_configs[sc_key]
            bb = float(cfg.big_blind)
            table = PokerTable(cfg)
            table.start_session(self.rng)
            session_hands = min(16, num_hands - hands_done)

            for _ in range(session_hands):
                if not table.start_hand(self.rng):
                    table.apply_between_hand_lifecycle(self.rng)
                    continue

                n_seats = cfg.num_seats
                hand_samples: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, int, list[int]]]] = {
                    s_idx: [] for s_idx in range(n_seats)
                }
                events_in_hand: list[tuple[int, int, np.ndarray]] = []
                obs_pending: list[tuple[int, int, np.ndarray, np.ndarray, int]] = []

                step_idx = 0
                while not table.hand_over:
                    actor = table.current_seat
                    mask = table.legal_action_mask(actor)
                    obs = encode_observation(table, actor)
                    temp = 1.0 if (table.street == 0 and step_idx < 6) else 0.35
                    decision = mcts.search(table, actor, self.rng, temperature=temp)
                    ev_pos = len(events_in_hand)
                    events_in_hand.append((actor, decision.action, mask))

                    active_opps = [
                        s_i
                        for s_i in range(n_seats)
                        if s_i != actor and table.seats[s_i].in_hand and not table.seats[s_i].folded
                    ]
                    hand_samples[actor].append((obs, mask, decision.mcts_policy, ev_pos, active_opps))

                    if active_opps:
                        obs_seat = active_opps[ev_pos % len(active_opps)]
                        opp_slot = ((actor - obs_seat) % n_seats) - 1
                        if 0 <= opp_slot < 7:
                            obs_pending.append(
                                (actor, opp_slot, encode_observation(table, obs_seat), mask, decision.action)
                            )

                    table.step(decision.action, record_log=False)
                    step_idx += 1

                hands_done += 1
                self.total_hands += 1

                seat_classes: dict[int, int] = {}
                for s_i in range(n_seats):
                    st_i = table.seats[s_i]
                    if st_i.in_hand and st_i.hole is not None:
                        seat_classes[s_i] = canonical_hand_index(st_i.hole[0], st_i.hole[1])

                for s_idx in range(n_seats):
                    st = table.seats[s_idx]
                    if not st.in_hand:
                        continue
                    seat_hands += 1
                    if st.did_vpip:
                        vpip_sum += 1
                    if st.did_pfr:
                        pfr_sum += 1
                    delta_bb = float(np.clip(st.hand_delta / bb, -350.0, 350.0))
                    won = 1.0 if delta_bb > 0 else 0.0
                    for obs, mask, mcts_pol, ev_pos, act_opps in hand_samples[s_idx]:
                        opp_act = np.zeros(7, dtype=bool)
                        opp_rng = np.zeros(7, dtype=np.int64)
                        opp_mv_v = np.zeros(7, dtype=bool)
                        opp_mv_l = np.zeros((7, NUM_ACTIONS), dtype=bool)
                        opp_mv_t = np.zeros(7, dtype=np.int64)
                        act_set = set(act_opps)
                        for k in range(1, min(8, n_seats)):
                            opp_seat = (s_idx + k) % n_seats
                            slot = k - 1
                            if opp_seat in act_set and opp_seat in seat_classes:
                                opp_act[slot] = True
                                opp_rng[slot] = seat_classes[opp_seat]
                                for nxt_actor, nxt_act, nxt_mask in events_in_hand[ev_pos + 1 :]:
                                    if nxt_actor == opp_seat:
                                        opp_mv_v[slot] = True
                                        opp_mv_t[slot] = nxt_act
                                        opp_mv_l[slot] = nxt_mask
                                        break
                        self.mcts_buffer.append(
                            (obs, mask, mcts_pol, delta_bb, won, opp_act, opp_rng, opp_mv_v, opp_mv_l, opp_mv_t)
                        )
                        collected += 1

                for actor_s, opp_slot, obs_o, act_m, act_a in obs_pending:
                    if actor_s in seat_classes:
                        self.mcts_obs_buffer.append((obs_o, opp_slot, act_m, act_a, seat_classes[actor_s]))

                table.apply_between_hand_lifecycle(self.rng)

        return {
            "collected": collected,
            "vpip": vpip_sum / max(1, seat_hands),
            "pfr": pfr_sum / max(1, seat_hands),
        }

    def _mcts_update(
        self,
        optimizer: torch.optim.Optimizer,
        ppo_anchor: PokerAlphaNet | None = None,
    ) -> dict[str, float]:
        n = len(self.mcts_buffer)
        if n < 16:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "win_loss": 0.0,
                "range_loss": 0.0,
                "move_loss": 0.0,
                "kl_anchor": 0.0,
                "entropy": 0.0,
            }

        buf = list(self.mcts_buffer)
        obs_t = torch.from_numpy(np.asarray([b[0] for b in buf], dtype=np.float32)).to(self.device)
        mask_t = torch.from_numpy(np.asarray([b[1] for b in buf], dtype=bool)).to(self.device)
        pol_t = torch.from_numpy(np.asarray([b[2] for b in buf], dtype=np.float32)).to(self.device)
        ret_np = np.clip(np.asarray([b[3] for b in buf], dtype=np.float32), -350.0, 350.0)
        ret_sym_t = torch.from_numpy(symlog(ret_np).astype(np.float32)).to(self.device)
        win_t = torch.from_numpy(np.asarray([b[4] for b in buf], dtype=np.float32)).to(self.device)
        opp_active_t = torch.from_numpy(np.asarray([b[5] for b in buf], dtype=bool)).to(self.device)
        opp_range_t = torch.from_numpy(np.asarray([b[6] for b in buf], dtype=np.int64)).to(self.device)
        opp_mv_v_t = torch.from_numpy(np.asarray([b[7] for b in buf], dtype=bool)).to(self.device)
        opp_mv_l_t = torch.from_numpy(np.asarray([b[8] for b in buf], dtype=bool)).to(self.device)
        opp_mv_t_t = torch.from_numpy(np.asarray([b[9] for b in buf], dtype=np.int64)).to(self.device)

        n_obs = len(self.mcts_obs_buffer)
        has_obs = n_obs >= 16
        if has_obs:
            obuf = list(self.mcts_obs_buffer)
            obs_o_t = torch.from_numpy(np.asarray([b[0] for b in obuf], dtype=np.float32)).to(self.device)
            obs_slot_t = torch.from_numpy(np.asarray([b[1] for b in obuf], dtype=np.int64)).to(self.device)
            obs_legal_t = torch.from_numpy(np.asarray([b[2] for b in obuf], dtype=bool)).to(self.device)
            obs_act_t = torch.from_numpy(np.asarray([b[3] for b in obuf], dtype=np.int64)).to(self.device)
            obs_cls_t = torch.from_numpy(np.asarray([b[4] for b in obuf], dtype=np.int64)).to(self.device)

        self.model.train()
        bs = min(self.config.batch_size, n)
        kl_coef = float(self.config.mcts_kl_coef)
        p_losses, v_losses, w_losses, r_losses, m_losses, kl_losses, entropies = [], [], [], [], [], [], []

        for _ in range(self.config.mcts_epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                if len(idx) < 16:
                    continue
                idx_t = torch.from_numpy(idx).to(self.device, dtype=torch.long)

                out = self.model.forward_full(obs_t[idx_t], legal_mask=mask_t[idx_t])
                logits = out["logits"]
                val_sym = out["value_symlog"]
                win_logit = out["win_logit"]

                log_probs = F.log_softmax(logits, dim=-1)
                probs = torch.exp(log_probs)
                legal_lp = torch.where(mask_t[idx_t], log_probs, torch.zeros_like(log_probs))
                p_loss = -(pol_t[idx_t] * legal_lp).sum(dim=-1).mean()
                entropy = _macro_entropy(probs, mask_t[idx_t])

                v_loss = F.smooth_l1_loss(val_sym, ret_sym_t[idx_t])
                w_loss = F.binary_cross_entropy_with_logits(win_logit, win_t[idx_t])

                act_slots = opp_active_t[idx_t]
                if act_slots.any():
                    r_loss_h = F.cross_entropy(out["opp_range_logits"][act_slots], opp_range_t[idx_t][act_slots])
                else:
                    r_loss_h = torch.tensor(0.0, device=self.device)

                mv_slots = opp_mv_v_t[idx_t]
                if mv_slots.any():
                    masked_mv = out["opp_move_logits"].masked_fill(~opp_mv_l_t[idx_t], -1e9)
                    m_loss_h = F.cross_entropy(masked_mv[mv_slots], opp_mv_t_t[idx_t][mv_slots])
                else:
                    m_loss_h = torch.tensor(0.0, device=self.device)

                if has_obs:
                    o_bs = min(len(idx), n_obs)
                    o_idx = torch.from_numpy(
                        self.rng.choice(n_obs, size=o_bs, replace=False)
                    ).to(self.device, dtype=torch.long)
                    out_obs = self.model.forward_full(obs_o_t[o_idx])
                    b_ar = torch.arange(o_bs, device=self.device)
                    sel_s = obs_slot_t[o_idx]
                    r_loss_o = F.cross_entropy(out_obs["opp_range_logits"][b_ar, sel_s], obs_cls_t[o_idx])
                    m_loss_o = F.cross_entropy(
                        out_obs["opp_move_logits"][b_ar, sel_s].masked_fill(~obs_legal_t[o_idx], -1e9),
                        obs_act_t[o_idx],
                    )
                    r_loss = 0.5 * (r_loss_h + r_loss_o)
                    m_loss = 0.5 * (m_loss_h + m_loss_o)
                else:
                    r_loss = r_loss_h
                    m_loss = m_loss_h

                if ppo_anchor is not None and kl_coef > 0.0:
                    with torch.no_grad():
                        anc_logits, _, _ = ppo_anchor(obs_t[idx_t], mask_t[idx_t])
                        anc_logp = F.log_softmax(anc_logits, dim=-1)
                        anc_p = torch.exp(anc_logp)
                    kl_term = torch.where(
                        mask_t[idx_t],
                        anc_p * (anc_logp - log_probs),
                        torch.zeros_like(log_probs),
                    ).sum(dim=-1).mean()
                else:
                    kl_term = torch.tensor(0.0, device=self.device)

                loss = (
                    p_loss
                    + 0.5 * v_loss
                    + 0.25 * w_loss
                    + 0.55 * r_loss
                    + 0.35 * m_loss
                    + kl_coef * kl_term
                    - 0.005 * entropy
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                p_losses.append(float(p_loss.item()))
                v_losses.append(float(v_loss.item()))
                w_losses.append(float(w_loss.item()))
                r_losses.append(float(r_loss.item()))
                m_losses.append(float(m_loss.item()))
                kl_losses.append(float(kl_term.item()))
                entropies.append(float(entropy.item()))

                if float(kl_term.item()) > 0.015:
                    break
            if kl_losses and float(np.mean(kl_losses)) > 0.015:
                break

        return {
            "policy_loss": round(float(np.mean(p_losses)) if p_losses else 0.0, 4),
            "value_loss": round(float(np.mean(v_losses)) if v_losses else 0.0, 4),
            "win_loss": round(float(np.mean(w_losses)) if w_losses else 0.0, 4),
            "range_loss": round(float(np.mean(r_losses)) if r_losses else 0.0, 4),
            "move_loss": round(float(np.mean(m_losses)) if m_losses else 0.0, 4),
            "kl_anchor": round(float(np.mean(kl_losses)) if kl_losses else 0.0, 4),
            "entropy": round(float(np.mean(entropies)) if entropies else 0.0, 4),
        }

    def run_audit_on_cpu(
        self,
        hands_per_scenario: int = 240,
        use_mcts: bool = False,
        seed: int = 5000,
        num_determinizations: int = 8,
        sims_per_det: int = 20,
    ) -> dict[str, Any]:
        """Run the 12-condition stress-test audit cleanly on CPU (fast batch=1 inference)."""
        from .auditor import audit_model

        cpu_model = copy.deepcopy(self.model).to("cpu")
        cpu_model.eval()
        return audit_model(
            cpu_model,
            hands_per_scenario=hands_per_scenario,
            use_mcts=use_mcts,
            num_determinizations=num_determinizations,
            sims_per_det=sims_per_det,
            seed=seed,
        )

    def _update_elo_and_save(
        self,
        eval_result: dict[str, Any] | None,
        audit_result: dict[str, Any] | None,
        stage: str,
    ) -> bool:
        improved_best = False
        if audit_result:
            overall = float(audit_result["overall_bb_per_100"])
            self.elo = float(
                audit_result.get(
                    "legacy_audit_elo",
                    round(max(600.0, 1000.0 + overall * 2.5), 1),
                )
            )
            score_tuple = (
                int(audit_result["scenarios_passed"]),
                float(audit_result["min_bb_per_100"]),
                overall,
            )
            if score_tuple > self.best_score:
                self.best_score = score_tuple
                improved_best = True
                save_checkpoint(
                    self.model,
                    self.ckpt_dir / "best.pt",
                    metadata={
                        "iteration": self.iteration,
                        "total_hands": self.total_hands,
                        "elo": self.elo,
                        "stage": stage,
                        "eval": eval_result,
                        "audit": audit_result,
                    },
                )
                self.snapshot_to_league(is_champion=True)
                if self.config.anchor_kl_coef > 0.0:
                    self.set_anchor_model(self.model)
        elif eval_result:
            mixed = float(eval_result["vs_mixed"]["bb_per_100"])
            rand = float(eval_result["vs_random"]["bb_per_100"])
            tag = float(eval_result["vs_tag"]["bb_per_100"])
            composite = 0.25 * rand + 0.50 * mixed + 0.25 * tag
            self.elo = round(max(600.0, 1000.0 + composite * 2.5), 1)
            score_tuple = (0, mixed, composite)
            if score_tuple > self.best_score:
                self.best_score = score_tuple
                improved_best = True
                save_checkpoint(
                    self.model,
                    self.ckpt_dir / "best.pt",
                    metadata={
                        "iteration": self.iteration,
                        "total_hands": self.total_hands,
                        "elo": self.elo,
                        "stage": stage,
                        "eval": eval_result,
                    },
                )
                self.snapshot_to_league(is_champion=True)
                if self.config.anchor_kl_coef > 0.0:
                    self.set_anchor_model(self.model)

        save_checkpoint(
            self.model,
            self.ckpt_dir / "latest.pt",
            metadata={
                "iteration": self.iteration,
                "total_hands": self.total_hands,
                "elo": self.elo,
                "stage": stage,
                "eval": eval_result,
                "audit": audit_result,
            },
        )
        (self.ckpt_dir / "metrics.json").write_text(json.dumps(self.history, indent=2))
        return improved_best

    def run_ppo_steps(
        self,
        num_iters: int,
        lr: float | None = None,
        entropy_start: float | None = None,
        entropy_end: float | None = None,
        eval_every: int | None = None,
        stop_event: threading.Event | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Run `num_iters` of batched self-play PPO training."""
        from .evaluator import evaluate_model

        if not self.league:
            self.snapshot_to_league()

        target_lr = lr or self.config.lr_ppo
        if self._ppo_optimizer is None:
            self._ppo_optimizer = torch.optim.AdamW(self.model.parameters(), lr=target_lr, weight_decay=1e-4)
        else:
            for pg in self._ppo_optimizer.param_groups:
                pg["lr"] = target_lr
        opt = self._ppo_optimizer
        e0 = self.config.entropy_start if entropy_start is None else entropy_start
        e1 = self.config.entropy_end if entropy_end is None else entropy_end
        ev_step = self.config.eval_every if eval_every is None else eval_every
        t0 = time.time()

        for i in range(num_iters):
            if stop_event and stop_event.is_set():
                break
            self.iteration += 1
            self.model_stage = "Stage 1: League Self-Play PPO"
            frac = i / float(max(1, num_iters - 1))
            ent = e0 + frac * (e1 - e0)

            batch = self._collect_ppo_selfplay_batched(self.config.hands_per_iter)
            # Anti-nit and call-range exploration safeguard (SPEC Section 3.5.4)
            effective_ent = ent
            if batch["vpip"] < 0.14 or batch["call_rate"] < 0.14 or batch["af"] > 3.8:
                effective_ent = max(ent, 0.032)
            losses = self._ppo_update(batch, opt, entropy_coef=effective_ent)

            if (i + 1) % self.config.league_snapshot_every == 0:
                self.snapshot_to_league()

            ev = None
            if ev_step > 0 and (((i + 1) % ev_step == 0) or (i == num_iters - 1)):
                cpu_m = copy.deepcopy(self.model).to("cpu")
                cpu_m.eval()
                ev = evaluate_model(cpu_m, hands_per_suite=self.config.eval_hands, use_mcts=False, seed=1000 + self.iteration)

            row = {
                "iteration": self.iteration,
                "stage": self.model_stage,
                "total_hands": self.total_hands,
                "elo": self.elo,
                **losses,
                "vpip": round(float(batch["vpip"]), 4),
                "pfr": round(float(batch["pfr"]), 4),
                "call_rate": round(float(batch["call_rate"]), 4),
                "af": round(float(batch["af"]), 2),
                "elapsed_s": round(time.time() - t0, 1),
                "eval": ev,
            }
            self.history.append(row)
            self._update_elo_and_save(ev, None, self.model_stage)
            row["elo"] = self.elo
            self.history[-1]["elo"] = self.elo
            (self.ckpt_dir / "metrics.json").write_text(json.dumps(self.history, indent=2))
            if progress_cb:
                progress_cb(row)

    def run_mcts_steps(
        self,
        num_iters: int,
        lr: float | None = None,
        eval_every: int | None = None,
        stop_event: threading.Event | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Run `num_iters` of AlphaZero Determinized ISMCTS Expert Iteration with anchor KL."""
        from .evaluator import evaluate_model

        # Persistent rolling mcts_buffer (never cleared between MCTS phases)
        ppo_anchor = copy.deepcopy(self.model).to(self.device)
        ppo_anchor.eval()
        for p in ppo_anchor.parameters():
            p.requires_grad_(False)

        opt = torch.optim.AdamW(self.model.parameters(), lr=lr or self.config.lr_mcts, weight_decay=1e-4)
        ev_step = max(2, (self.config.eval_every // 2)) if eval_every is None else eval_every
        t0 = time.time()

        for j in range(num_iters):
            if stop_event and stop_event.is_set():
                break
            self.iteration += 1
            self.model_stage = "Stage 2: AlphaZero ISMCTS"

            sp = self._collect_mcts_selfplay(self.config.mcts_hands_per_iter)
            losses = self._mcts_update(opt, ppo_anchor=ppo_anchor)

            ev = None
            if ev_step > 0 and (((j + 1) % ev_step == 0) or (j == num_iters - 1)):
                cpu_m = copy.deepcopy(self.model).to("cpu")
                cpu_m.eval()
                ev = evaluate_model(
                    cpu_m,
                    hands_per_suite=self.config.eval_hands,
                    use_mcts=(j == num_iters - 1),
                    num_determinizations=6,
                    sims_per_det=12,
                    seed=2000 + self.iteration,
                )

            row = {
                "iteration": self.iteration,
                "stage": self.model_stage,
                "total_hands": self.total_hands,
                "elo": self.elo,
                **losses,
                "vpip": round(float(sp["vpip"]), 4),
                "pfr": round(float(sp["pfr"]), 4),
                "elapsed_s": round(time.time() - t0, 1),
                "eval": ev,
            }
            self.history.append(row)
            self._update_elo_and_save(ev, None, self.model_stage)
            row["elo"] = self.elo
            self.history[-1]["elo"] = self.elo
            (self.ckpt_dir / "metrics.json").write_text(json.dumps(self.history, indent=2))
            if progress_cb:
                progress_cb(row)

    def train(
        self,
        ppo_iters: int | None = None,
        mcts_iters: int | None = None,
        stop_event: threading.Event | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run standard Stage 1 + Stage 2 self-play training (used by CLI and UI)."""
        from .evaluator import evaluate_model

        n_ppo = self.config.ppo_iters if ppo_iters is None else ppo_iters
        n_mcts = self.config.mcts_iters if mcts_iters is None else mcts_iters

        if not self.history:
            cpu_m = copy.deepcopy(self.model).to("cpu")
            cpu_m.eval()
            ev0 = evaluate_model(cpu_m, hands_per_suite=self.config.eval_hands, use_mcts=False, seed=1000)
            au0 = self.run_audit_on_cpu(hands_per_scenario=120, use_mcts=False, seed=5000)
            row0 = {
                "iteration": 0,
                "stage": "Initial (Random Weights)",
                "total_hands": 0,
                "elo": au0.get("legacy_audit_elo", 1000.0),
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "range_loss": 0.0,
                "move_loss": 0.0,
                "entropy": 0.0,
                "vpip": ev0["vs_mixed"]["vpip"],
                "pfr": ev0["vs_mixed"]["pfr"],
                "elapsed_s": 0.0,
                "eval": ev0,
                "audit": au0,
            }
            self.history.append(row0)
            self._update_elo_and_save(ev0, au0, row0["stage"])
            self.snapshot_to_league()
            if progress_cb:
                progress_cb(row0)

        if n_ppo > 0:
            self.run_ppo_steps(n_ppo, stop_event=stop_event, progress_cb=progress_cb)
        if n_mcts > 0 and not (stop_event and stop_event.is_set()):
            self.run_mcts_steps(n_mcts, stop_event=stop_event, progress_cb=progress_cb)

        return {
            "iteration": self.iteration,
            "total_hands": self.total_hands,
            "elo": self.elo,
            "best_score": self.best_score,
            "stage": self.model_stage,
        }


__all__ = ["SelfPlayTrainer", "TrainConfig"]
