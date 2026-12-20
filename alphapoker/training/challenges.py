"""Gamified poker challenge personas, table presets, and inspector reasoning summaries."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alphapoker.engine.actions import ACTION_NAMES, ActionID, NUM_ACTIONS
from alphapoker.engine.cards import evaluate_cards, extract_board_relative_features, extract_card_features
from alphapoker.engine.table import PokerTable
from alphapoker.mcts.ismcts import MCTSDecision
from alphapoker.model.network import LegacyPokerAlphaNetV1, PokerAlphaNet
from alphapoker.training.baselines import (
    BaseAgent,
    CallingStationAgent,
    ExploitativeProAgent,
    GTOBalancedAgent,
    LAGAgent,
    NeuralPolicyAgent,
    RandomAgent,
    TAGAgent,
    _gto_preflop_percentile,
    _pick_legal,
    _postflop_strength,
    _preflop_strength,
    _uniform_decision,
)


class AllInBanditAgent(BaseAgent):
    """Over-betting and shove-pressure LAG boss testing bluff-catching & stack preservation."""

    name = "All-In Bandit"

    def decide(self, table: PokerTable, seat: int, rng: np.random.Generator) -> MCTSDecision:
        t0 = time.perf_counter()
        mask = table.legal_action_mask(seat)
        s = table.seats[seat]
        assert s.hole is not None
        hole = s.hole
        to_call = table.to_call(seat)
        pot_odds = to_call / float(max(1, table.pot + to_call))
        roll = float(rng.random())

        if table.street == 0:
            strength = max(_preflop_strength(hole), _gto_preflop_percentile(hole) * 0.92)
        else:
            strength = _postflop_strength(hole, table.board)

        probs = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if to_call == 0:
            if strength >= 0.72:
                action = _pick_legal(mask, (ActionID.ALL_IN, ActionID.RAISE_250, ActionID.RAISE_150, ActionID.RAISE_100))
            elif strength >= 0.48 and roll < 0.72:
                action = _pick_legal(mask, (ActionID.RAISE_150, ActionID.RAISE_250, ActionID.RAISE_100, ActionID.ALL_IN))
            elif roll < 0.36:
                action = _pick_legal(mask, (ActionID.RAISE_100, ActionID.RAISE_150, ActionID.ALL_IN))
            else:
                action = int(ActionID.CHECK_CALL)
        else:
            if strength >= 0.74:
                action = _pick_legal(mask, (ActionID.ALL_IN, ActionID.RAISE_250, ActionID.RAISE_150))
            elif strength >= 0.46 and roll < 0.44:
                action = _pick_legal(mask, (ActionID.ALL_IN, ActionID.RAISE_150, ActionID.RAISE_100))
            elif strength >= max(0.32, pot_odds + 0.08):
                action = int(ActionID.CHECK_CALL)
            elif pot_odds <= 0.25 and roll < 0.30:
                action = int(ActionID.CHECK_CALL)
            else:
                action = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)

        legal_idx = [i for i in range(NUM_ACTIONS) if mask[i]]
        if legal_idx:
            probs[legal_idx] = 0.02 / len(legal_idx)
            probs[action] += 0.98
            probs /= probs.sum()
        return _uniform_decision(mask, action, probs=probs, win_prob=float(strength), t0=t0)


class IronVaultAgent(BaseAgent):
    """Ultra-tight trapping TAG: raises premiums, slow-plays monsters, folds weak hands to 3-bets."""

    name = "Iron Vault"

    def decide(self, table: PokerTable, seat: int, rng: np.random.Generator) -> MCTSDecision:
        t0 = time.perf_counter()
        mask = table.legal_action_mask(seat)
        s = table.seats[seat]
        assert s.hole is not None
        hole = s.hole
        to_call = table.to_call(seat)
        pot_odds = to_call / float(max(1, table.pot + to_call))
        roll = float(rng.random())

        if table.street == 0:
            pct = _gto_preflop_percentile(hole)
            raises_pf = sum(1 for _as, st, aid, _ab, _aop in table.action_history if st == 0 and aid >= 2)
            if to_call == 0:
                if pct >= 0.88:
                    # Occasional limp-trap with aces/kings, mostly strong raise
                    if pct >= 0.98 and roll < 0.20:
                        action = int(ActionID.CHECK_CALL)
                    else:
                        action = _pick_legal(mask, (ActionID.RAISE_75, ActionID.RAISE_100, ActionID.RAISE_50))
                elif pct >= 0.78 and roll < 0.65:
                    action = _pick_legal(mask, (ActionID.RAISE_50, ActionID.RAISE_75))
                else:
                    action = int(ActionID.CHECK_CALL)
            else:
                if raises_pf >= 2:
                    # Facing 3-bet/4-bet: fold everything below premium vault range
                    if pct >= 0.95:
                        action = _pick_legal(mask, (ActionID.RAISE_100, ActionID.ALL_IN))
                    elif pct >= 0.89 and pot_odds <= 0.36:
                        action = int(ActionID.CHECK_CALL)
                    else:
                        action = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
                else:
                    if pct >= 0.86:
                        action = _pick_legal(mask, (ActionID.RAISE_75, ActionID.RAISE_100))
                    elif pct >= 0.74 and pot_odds <= 0.30:
                        action = int(ActionID.CHECK_CALL)
                    else:
                        action = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
            strength = pct
        else:
            strength = _postflop_strength(hole, table.board)
            score = evaluate_cards([hole[0], hole[1], *table.board])
            cat = score >> 20
            b_feats = extract_board_relative_features(hole, table.board)
            c_feats = extract_card_features(hole, table.board)
            wet = (b_feats[2] >= 0.6) or (b_feats[5] >= 0.5)
            is_monster = cat >= 2 or (cat == 1 and b_feats[7] > 0.5)
            is_tp_plus = (b_feats[6] > 0.5) or (b_feats[7] > 0.5) or (cat >= 2)
            has_strong_draw = (c_feats[19] > 0.5) and (c_feats[20] > 0.5)

            if to_call == 0:
                if is_monster:
                    # Slow-play monsters on flop/turn dry boards to trap bluffs
                    if table.street < 3 and not wet and roll < 0.55:
                        action = int(ActionID.CHECK_CALL)
                    else:
                        action = _pick_legal(mask, (ActionID.RAISE_75, ActionID.RAISE_50, ActionID.RAISE_100))
                elif is_tp_plus and roll < 0.68:
                    action = _pick_legal(mask, (ActionID.RAISE_50, ActionID.RAISE_33))
                else:
                    action = int(ActionID.CHECK_CALL)
            else:
                if is_monster:
                    if table.street < 3 and table.raises_this_street == 0 and roll < 0.45:
                        action = int(ActionID.CHECK_CALL)
                    else:
                        action = _pick_legal(mask, (ActionID.RAISE_100, ActionID.ALL_IN, ActionID.RAISE_75))
                elif is_tp_plus and (pot_odds <= 0.36 or table.raises_this_street <= 1):
                    action = int(ActionID.CHECK_CALL)
                elif has_strong_draw and table.street < 3 and pot_odds <= 0.28:
                    action = int(ActionID.CHECK_CALL)
                elif strength >= max(0.58, pot_odds + 0.22):
                    action = int(ActionID.CHECK_CALL)
                else:
                    action = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)

        probs = np.zeros(NUM_ACTIONS, dtype=np.float32)
        legal_idx = [i for i in range(NUM_ACTIONS) if mask[i]]
        if legal_idx:
            probs[legal_idx] = 0.02 / len(legal_idx)
            probs[action] += 0.98
            probs /= probs.sum()
        return _uniform_decision(mask, action, probs=probs, win_prob=float(strength), t0=t0)


@dataclass(frozen=True)
class GamifiedChallenge:
    """Definition of a gamified opponent lineup and table dynamic preset."""

    id: str
    name: str
    subtitle: str
    difficulty: str
    description: str
    recommended_seats: int
    default_buyin_bb: int
    table_overrides: dict[str, Any] = field(default_factory=dict)
    opponents: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "subtitle": self.subtitle,
            "difficulty": self.difficulty,
            "description": self.description,
            "recommended_seats": self.recommended_seats,
            "default_buyin_bb": self.default_buyin_bb,
            "table_overrides": dict(self.table_overrides),
            "opponents": [dict(o) for o in self.opponents],
        }


CHALLENGES: dict[str, GamifiedChallenge] = {
    "all_in_bandit": GamifiedChallenge(
        id="all_in_bandit",
        name="All-In Bandit",
        subtitle="Overbet Shove Boss",
        difficulty="Hard",
        description=(
            "Face an over-betting, shove-happy Bandit boss backed by loose-aggressive "
            "pressure and a sticky calling station. Tests bluff-catching and stack preservation."
        ),
        recommended_seats=6,
        default_buyin_bb=100,
        table_overrides={
            "stop_loss_pct": 0.75,
            "random_exit_prob": 0.02,
            "log_uniform_buyin": False,
            "min_buyin_bb": 60,
            "max_buyin_bb": 150,
        },
        opponents=[
            {"kind": "all_in_bandit", "name": "Bandit Boss"},
            {"kind": "lag", "name": "BlitzLAG"},
            {"kind": "station", "name": "StickySam"},
            {"kind": "lag", "name": "HyperHawk"},
            {"kind": "all_in_bandit", "name": "Bandit Enforcer"},
        ],
    ),
    "nit_fortress": GamifiedChallenge(
        id="nit_fortress",
        name="The Iron Vault",
        subtitle="Ultra-Tight Trapping Fortress",
        difficulty="Medium",
        description=(
            "Battle a tight-trapping Iron Vault boss flanked by disciplined TAG regulars "
            "who slow-play monsters and punish reckless 3-barrel bluffs."
        ),
        recommended_seats=6,
        default_buyin_bb=100,
        table_overrides={
            "stop_loss_pct": 0.50,
            "random_exit_prob": 0.02,
            "log_uniform_buyin": False,
            "min_buyin_bb": 80,
            "max_buyin_bb": 150,
        },
        opponents=[
            {"kind": "iron_vault", "name": "Vault Warden"},
            {"kind": "tag", "name": "GraniteTAG"},
            {"kind": "iron_vault", "name": "Vault Sentinel"},
            {"kind": "tag", "name": "SteelReg"},
            {"kind": "tag", "name": "MarbleNit"},
        ],
    ),
    "mirror_hydra": GamifiedChallenge(
        id="mirror_hydra",
        name="Mirror Hydra",
        subtitle="ISMCTS Clone + Pro Sharks",
        difficulty="Very Hard",
        description=(
            "Take on an ISMCTS-powered Hydra clone of AlphaPoker alongside GTO Balanced "
            "and Exploitative Pro sharks in a sticky zero-exit duel."
        ),
        recommended_seats=6,
        default_buyin_bb=100,
        table_overrides={
            "stop_loss_pct": 0.0,
            "random_exit_prob": 0.0,
            "log_uniform_buyin": False,
            "min_buyin_bb": 100,
            "max_buyin_bb": 100,
        },
        opponents=[
            {"kind": "hydra_mcts", "name": "Hydra-MCTS"},
            {"kind": "gto", "name": "GTO-Solver"},
            {"kind": "exploitative", "name": "HUD-Shark"},
            {"kind": "hydra_mcts", "name": "Hydra-Beta"},
            {"kind": "gto", "name": "GTO-Anchor"},
        ],
    ),
    "shark_gauntlet": GamifiedChallenge(
        id="shark_gauntlet",
        name="Shark Gauntlet",
        subtitle="Deep-Stack Pro Stress Test",
        difficulty="Boss",
        description=(
            "The exact vulnerability exposed in BLOG.md: 150 BB deep stacks at a sticky "
            "table of Exploitative Pro, GTO Balanced, and disciplined TAG sharks."
        ),
        recommended_seats=6,
        default_buyin_bb=150,
        table_overrides={
            "stop_loss_pct": 0.0,
            "random_exit_prob": 0.0,
            "log_uniform_buyin": False,
            "min_buyin_bb": 150,
            "max_buyin_bb": 200,
        },
        opponents=[
            {"kind": "exploitative", "name": "ApexShark"},
            {"kind": "gto", "name": "EquilibriumPro"},
            {"kind": "tag", "name": "TightReg"},
            {"kind": "exploitative", "name": "ViperHUD"},
            {"kind": "gto", "name": "NashGuard"},
        ],
    ),
    "chaos_carnival": GamifiedChallenge(
        id="chaos_carnival",
        name="Chaos Carnival",
        subtitle="Wild 5–300 BB Log-Uniform Stacks",
        difficulty="Wild",
        description=(
            "Chaotic casino ring with wild 5 BB to 300 BB log-uniform stacks against "
            "All-In Bandit, LAG, Calling Station, Random, and Exploitative Pro."
        ),
        recommended_seats=6,
        default_buyin_bb=100,
        table_overrides={
            "stop_loss_pct": 0.85,
            "random_exit_prob": 0.08,
            "log_uniform_buyin": True,
            "min_buyin_bb": 5,
            "max_buyin_bb": 300,
        },
        opponents=[
            {"kind": "all_in_bandit", "name": "CarnivalBandit"},
            {"kind": "lag", "name": "WildcardLAG"},
            {"kind": "station", "name": "CallerClown"},
            {"kind": "random", "name": "ChaosMonkey"},
            {"kind": "exploitative", "name": "RingmasterPro"},
        ],
    ),
}

CHALLENGE_ORDER: tuple[str, ...] = (
    "all_in_bandit",
    "nit_fortress",
    "mirror_hydra",
    "shark_gauntlet",
    "chaos_carnival",
)


def list_challenges() -> list[dict[str, Any]]:
    """Return all gamified challenges in canonical display order."""
    return [CHALLENGES[cid].to_dict() for cid in CHALLENGE_ORDER]


def get_challenge(challenge_id: str | None) -> GamifiedChallenge:
    """Resolve a gamified challenge by ID (defaulting to all_in_bandit if None)."""
    key = challenge_id or "all_in_bandit"
    if key not in CHALLENGES:
        raise KeyError(f"Unknown challenge_id: {key!r}")
    return CHALLENGES[key]


def make_challenge_agent(
    kind: str,
    model: PokerAlphaNet | LegacyPokerAlphaNetV1 | None = None,
    name: str | None = None,
) -> BaseAgent:
    """Instantiate an agent for a challenge or baseline kind."""
    if kind == "all_in_bandit":
        ag: BaseAgent = AllInBanditAgent()
    elif kind == "iron_vault":
        ag = IronVaultAgent()
    elif kind == "hydra_mcts":
        if model is None:
            model = PokerAlphaNet()
            model.eval()
        ag = NeuralPolicyAgent(
            model=model,
            name=name or "Hydra-MCTS",
            use_mcts=True,
            num_determinizations=6,
            sims_per_det=12,
            temperature=0.2,
        )
    elif kind == "tag":
        ag = TAGAgent()
    elif kind == "lag":
        ag = LAGAgent()
    elif kind == "station":
        ag = CallingStationAgent()
    elif kind == "random":
        ag = RandomAgent()
    elif kind == "gto":
        ag = GTOBalancedAgent()
    elif kind == "exploitative":
        ag = ExploitativeProAgent()
    else:
        if model is None:
            model = PokerAlphaNet()
            model.eval()
        ag = NeuralPolicyAgent(model=model, name=name or "AlphaPoker", use_mcts=False, temperature=0.55)
    if name:
        ag.name = name
    return ag


def build_reasoning_summary(
    decision_dict: dict[str, Any],
    actor_name: str,
    role: str,
    agent_type: str,
) -> str:
    """Build a consistent human-readable reasoning summary across neural, ISMCTS, and bot actors."""
    action_name = str(decision_dict.get("action_name") or ACTION_NAMES.get(int(decision_dict.get("action", 1)), "Check / Call"))
    dets = int(decision_dict.get("determinizations", 0) or 0)
    sims = int(decision_dict.get("simulations", 0) or 0)
    win_prob = float(decision_dict.get("win_prob", 0.5) or 0.0)
    value_bb = float(decision_dict.get("value_bb", 0.0) or 0.0)
    actions = decision_dict.get("actions") or []
    sel = next((a for a in actions if a.get("selected")), None)
    prior_p = float(sel.get("prior_prob", 0.0)) if sel else 0.0
    mcts_p = float(sel.get("mcts_prob", prior_p)) if sel else prior_p
    q_bb = float(sel.get("q_value_bb", value_bb)) if sel else value_bb
    amt = sel.get("amount") if sel else None
    amt_str = f" (${int(amt):,})" if amt is not None and int(amt) > 0 else ""

    if dets > 0:
        sims_per_det = max(1, sims // max(1, dets))
        return (
            f"{actor_name} ran {dets}×{sims_per_det} PUCT ISMCTS ({sims} sims) and selected "
            f"{action_name}{amt_str}: prior {prior_p:.0%} → search {mcts_p:.0%}, "
            f"Q={q_bb:+.2f} BB, win prob {win_prob:.1%}, EV {value_bb:+.2f} BB."
        )
    if role == "model" or agent_type == "alphapoker":
        return (
            f"{actor_name} used direct neural policy and chose {action_name}{amt_str}: "
            f"policy {prior_p:.0%}, win prob {win_prob:.1%}, EV {value_bb:+.2f} BB."
        )
    return (
        f"{actor_name} ({agent_type}) chose {action_name}{amt_str} "
        f"with estimated hand strength {win_prob:.1%}."
    )
