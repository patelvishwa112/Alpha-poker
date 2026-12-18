"""Opponent and evaluation agents (strictly never used as training data)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from alphapoker.engine.actions import ActionID, NUM_ACTIONS
from alphapoker.engine.cards import (
    evaluate_cards,
    extract_board_relative_features,
    extract_card_features,
)
from alphapoker.engine.table import PokerTable
from alphapoker.mcts.ismcts import DeterminizedISMCTS, MCTSDecision
from alphapoker.model.features import OBS_DIM, OBS_DIM_V1, encode_observation, encode_observation_v1
from alphapoker.model.network import LegacyPokerAlphaNetV1, PokerAlphaNet


class BaseAgent(ABC):
    """Base interface for all poker agents (neural and evaluation baselines)."""

    name: str = "Agent"

    @abstractmethod
    def decide(
        self,
        table: PokerTable,
        seat: int,
        rng: np.random.Generator,
    ) -> MCTSDecision:
        """Choose an action and return decision telemetry."""

    def act(self, table: PokerTable, seat: int, rng: np.random.Generator) -> int:
        return self.decide(table, seat, rng).action


def _uniform_decision(
    legal_mask: np.ndarray,
    action: int,
    probs: np.ndarray | None = None,
    win_prob: float = 0.5,
    value_bb: float = 0.0,
    t0: float = 0.0,
) -> MCTSDecision:
    legal_idx = [i for i in range(NUM_ACTIONS) if legal_mask[i]]
    if probs is None:
        probs = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if legal_idx:
            probs[legal_idx] = 1.0 / len(legal_idx)
    pol = np.zeros(NUM_ACTIONS, dtype=np.float32)
    pol[action] = 1.0
    return MCTSDecision(
        action=action,
        mcts_policy=pol,
        raw_policy=probs.astype(np.float32),
        q_values_bb=np.zeros(NUM_ACTIONS, dtype=np.float32),
        win_prob=win_prob,
        value_bb=value_bb,
        simulations=1,
        determinizations=0,
        think_ms=(time.perf_counter() - t0) * 1000.0 if t0 else 0.1,
    )


class RandomAgent(BaseAgent):
    """Uniformly random legal-action player."""

    name = "Random"

    def decide(self, table: PokerTable, seat: int, rng: np.random.Generator) -> MCTSDecision:
        t0 = time.perf_counter()
        mask = table.legal_action_mask(seat)
        legal = [i for i in range(NUM_ACTIONS) if mask[i]]
        action = int(rng.choice(legal))
        return _uniform_decision(mask, action, t0=t0)


class CallingStationAgent(BaseAgent):
    """Passive loose player that calls almost any bet and rarely raises."""

    name = "CallingStation"

    def decide(self, table: PokerTable, seat: int, rng: np.random.Generator) -> MCTSDecision:
        t0 = time.perf_counter()
        mask = table.legal_action_mask(seat)
        probs = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if mask[ActionID.CHECK_CALL]:
            probs[ActionID.CHECK_CALL] = 0.92
        if mask[ActionID.RAISE_33]:
            probs[ActionID.RAISE_33] = 0.08
        s = probs.sum()
        if s > 0:
            probs /= s
        else:
            legal = [i for i in range(NUM_ACTIONS) if mask[i]]
            probs[legal] = 1.0 / len(legal)
        action = int(rng.choice(NUM_ACTIONS, p=probs))
        return _uniform_decision(mask, action, probs=probs, t0=t0)


def _preflop_strength(hole: tuple[int, int]) -> float:
    """Simple Chen-inspired preflop strength in [0, 1] for heuristic baselines."""
    r0, s0 = hole[0] >> 2, hole[0] & 3
    r1, s1 = hole[1] >> 2, hole[1] & 3
    hi, lo = max(r0, r1), min(r0, r1)
    score = (hi + 2) / 28.0
    if r0 == r1:
        score = max(score * 2.0, 0.42 + hi * 0.04)
    if s0 == s1:
        score += 0.08
    gap = hi - lo
    if gap == 1:
        score += 0.06
    elif gap == 2:
        score += 0.03
    elif gap >= 4 and r0 != r1:
        score -= 0.07
    if hi >= 10 and lo >= 8:
        score += 0.08
    return float(max(0.0, min(1.0, score)))


def _postflop_strength(hole: tuple[int, int], board: list[int]) -> float:
    score = evaluate_cards([hole[0], hole[1], *board])
    cat = score >> 20
    base = [0.16, 0.42, 0.68, 0.80, 0.86, 0.90, 0.95, 0.98, 1.0][cat]
    feats = extract_card_features(hole, board)
    if cat == 0:
        base += 0.06 * feats[17]
    elif cat == 1:
        pair_rank = (score >> 16) & 0xF
        board_max = max(c >> 2 for c in board)
        if pair_rank > board_max:
            base += 0.16  # Overpair
        elif pair_rank == board_max:
            base += 0.10  # Top pair
        else:
            base -= 0.05  # Underpair / middle pair
    if feats[19] > 0.5:
        base += 0.14
    if feats[20] > 0.5:
        base += 0.10
    return float(max(0.0, min(1.0, base)))


class TAGAgent(BaseAgent):
    """Tight-Aggressive rule-based poker baseline."""

    name = "TAG"

    def __init__(self, looseness: float = 0.0, aggression: float = 0.0) -> None:
        self.looseness = looseness
        self.aggression = aggression

    def decide(self, table: PokerTable, seat: int, rng: np.random.Generator) -> MCTSDecision:
        t0 = time.perf_counter()
        mask = table.legal_action_mask(seat)
        s = table.seats[seat]
        assert s.hole is not None
        to_call = table.to_call(seat)
        pot_odds = to_call / float(max(1, table.pot + to_call))

        if table.street == 0:
            strength = _preflop_strength(s.hole) + self.looseness
        else:
            strength = _postflop_strength(s.hole, table.board) + self.looseness * 0.5

        strength = float(max(0.0, min(1.0, strength)))

        def pick_raise(preferred: tuple[int, ...]) -> int:
            for aid in preferred:
                if mask[aid]:
                    return aid
            if mask[ActionID.ALL_IN]:
                return int(ActionID.ALL_IN)
            return int(ActionID.CHECK_CALL)

        roll = float(rng.random())
        if to_call == 0:
            if strength >= 0.72:
                action = pick_raise((ActionID.RAISE_75, ActionID.RAISE_100, ActionID.RAISE_50))
            elif strength >= 0.52 and roll < 0.55 + self.aggression:
                action = pick_raise((ActionID.RAISE_50, ActionID.RAISE_33))
            elif roll < 0.12 + self.aggression:
                action = pick_raise((ActionID.RAISE_33, ActionID.RAISE_50))
            else:
                action = int(ActionID.CHECK_CALL)
        else:
            if strength >= 0.76 and roll < 0.75 + self.aggression:
                action = pick_raise((ActionID.RAISE_100, ActionID.RAISE_75, ActionID.ALL_IN))
            elif strength >= max(0.38, pot_odds + 0.16):
                action = int(ActionID.CHECK_CALL)
            elif pot_odds < 0.18 and strength >= 0.30 and roll < 0.4:
                action = int(ActionID.CHECK_CALL)
            else:
                action = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)

        return _uniform_decision(mask, action, win_prob=strength, t0=t0)


class LAGAgent(TAGAgent):
    """Loose-Aggressive rule-based poker baseline."""

    name = "LAG"

    def __init__(self) -> None:
        super().__init__(looseness=0.14, aggression=0.25)


def _pick_legal(mask: np.ndarray, preferred: tuple[int, ...], fallback: int = int(ActionID.CHECK_CALL)) -> int:
    for aid in preferred:
        if mask[aid]:
            return int(aid)
    if mask[fallback]:
        return int(fallback)
    legal = [i for i in range(NUM_ACTIONS) if mask[i]]
    return int(legal[0])


def _effective_stack_and_spr(table: PokerTable, seat: int) -> tuple[float, float]:
    """Compute effective stack in BB and effective SPR using strictly public stack info."""
    bb = float(max(1, table.config.big_blind))
    hero = table.seats[seat]
    opp_max = max(
        (
            s.stack + s.street_bet
            for s in table.seats
            if s.seat_idx != seat and s.in_hand and not s.folded
        ),
        default=0,
    )
    eff_chips = float(min(hero.stack + hero.street_bet, opp_max))
    eff_bb = max(0.0, eff_chips / bb)
    pot_bb = max(1.0, float(table.pot) / bb)
    return eff_bb, eff_bb / pot_bb


def _position_bonus(table: PokerTable, seat: int) -> tuple[float, bool]:
    """Return (position_strength_bonus, is_in_position_postflop) using strictly public positions."""
    n = table.config.num_seats
    active = [s.seat_idx for s in table.seats if s.in_hand and not s.folded]
    if seat == table.button_seat:
        return 0.08, True
    if seat == table.bb_seat:
        return 0.04, False
    if seat == table.sb_seat:
        return 0.01 if len(active) <= 2 else -0.02, False
    # Distance clockwise from button (1=SB, 2=BB, ..., n-1=CO)
    rel = (seat - max(0, table.button_seat)) % n
    frac_from_btn = rel / float(max(1, n - 1))
    # Closer to button (higher frac_from_btn) => better position
    bonus = -0.06 + 0.12 * frac_from_btn
    is_ip = seat == table.button_seat or (
        rel >= max(3, n - 2) and table.button_seat not in active
    )
    return bonus, is_ip


def _was_preflop_aggressor(table: PokerTable, seat: int) -> bool:
    last_raiser = -1
    for act_seat, street, aid, _amt_bb, _aop in table.action_history:
        if street == 0 and aid >= 2:
            last_raiser = act_seat
    return last_raiser == seat


def _gto_preflop_percentile(hole: tuple[int, int]) -> float:
    """Realistic NLHE 6-max preflop hand strength percentile in [0, 1] (AA=1.0, 72o~0.08)."""
    r0, s0 = hole[0] >> 2, hole[0] & 3
    r1, s1 = hole[1] >> 2, hole[1] & 3
    hi, lo = max(r0, r1), min(r0, r1)
    suited = s0 == s1
    if r0 == r1:
        # 22=0.65 .. TT=0.93, JJ=0.96, QQ=0.98, KK=0.99, AA=1.00
        return float(min(1.0, 0.65 + (hi / 12.0) * 0.35))

    gap = hi - lo
    # Base rank value (2=0 .. A=12)
    score = (hi * 1.45 + lo * 0.85) / 28.0  # AK -> ~0.98, 72 -> ~0.31
    if suited:
        score += 0.10
    if gap == 1:
        score += 0.06
    elif gap == 2:
        score += 0.03
    elif gap == 3:
        score -= 0.02
    elif gap >= 4:
        score -= 0.08
    if hi == 12 and lo >= 9:  # AJ+
        score += 0.06
    elif hi >= 10 and lo >= 9:  # Broadways KQ, KJ, QJ
        score += 0.05
    if hi == 12 and suited:  # Suited Ax wheel/value
        score += 0.05
    return float(max(0.05, min(0.975, score - 0.10)))


class GTOBalancedAgent(BaseAgent):
    """Famous-pro GTO-balanced archetype (position-aware ranges, SPR & MDF defense).

    Strictly evaluation-only and zero-leakage: inspects only `table.seats[seat].hole`
    and public table state/history.
    """

    name = "GTOBalanced"

    def decide(self, table: PokerTable, seat: int, rng: np.random.Generator) -> MCTSDecision:
        t0 = time.perf_counter()
        mask = table.legal_action_mask(seat)
        s = table.seats[seat]
        assert s.hole is not None
        hole = s.hole
        to_call = table.to_call(seat)
        pot_odds = to_call / float(max(1, table.pot + to_call))
        eff_bb, eff_spr = _effective_stack_and_spr(table, seat)
        pos_bonus, is_ip = _position_bonus(table, seat)
        roll = float(rng.random())

        if table.street == 0:
            pct = _gto_preflop_percentile(hole)
            r0, r1 = hole[0] >> 2, hole[1] >> 2
            suited = (hole[0] & 3) == (hole[1] & 3)
            is_pair = r0 == r1
            hi, lo = max(r0, r1), min(r0, r1)
            is_blocker_bluff = suited and ((hi == 12 and lo <= 3) or (hi == 11 and 7 <= lo <= 9))

            # Short-stack push/fold discipline (<= 18 BB)
            if eff_bb <= 18.0:
                shove_thresh = 0.72 - pos_bonus
                call_thresh = max(0.62, 0.56 + pot_odds * 0.65)
                if to_call == 0:
                    if pct >= shove_thresh:
                        act = _pick_legal(mask, (ActionID.ALL_IN, ActionID.RAISE_100, ActionID.RAISE_75))
                    else:
                        act = int(ActionID.CHECK_CALL)
                else:
                    if pct >= shove_thresh + 0.06:
                        act = _pick_legal(mask, (ActionID.ALL_IN, ActionID.RAISE_100))
                    elif pct >= call_thresh:
                        act = int(ActionID.CHECK_CALL)
                    else:
                        act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
                return _uniform_decision(mask, act, win_prob=pct, t0=t0)

            raises_pf = sum(1 for _as, st, aid, _ab, _aop in table.action_history if st == 0 and aid >= 2)
            facing_huge_bet = to_call > max(12.0 * table.config.big_blind, 0.35 * (s.stack + s.street_bet))

            if facing_huge_bet:
                # Facing large 4-bet/all-in jam: call off with premium pairs + AK/AQs
                jam_call = 0.88 if pot_odds <= 0.38 else 0.92
                if pct >= 0.96 and mask[ActionID.ALL_IN]:
                    act = int(ActionID.ALL_IN)
                elif pct >= jam_call:
                    act = int(ActionID.CHECK_CALL)
                else:
                    act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
                return _uniform_decision(mask, act, win_prob=pct, t0=t0)

            if raises_pf == 0:
                # Unopened / limped pot: ~18% UTG up to ~44% BTN/SB
                open_thresh = 0.72 - pos_bonus * 1.6
                if to_call == 0:
                    if pct >= open_thresh + 0.04 or (is_blocker_bluff and roll < 0.45):
                        act = _pick_legal(mask, (ActionID.RAISE_75, ActionID.RAISE_50, ActionID.RAISE_100))
                    else:
                        act = int(ActionID.CHECK_CALL)
                else:
                    if pct >= open_thresh:
                        act = _pick_legal(mask, (ActionID.RAISE_75, ActionID.RAISE_100, ActionID.RAISE_50))
                    elif pct >= open_thresh - 0.14 - (0.08 if seat == table.bb_seat else 0.0):
                        act = int(ActionID.CHECK_CALL)
                    else:
                        act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
                return _uniform_decision(mask, act, win_prob=pct, t0=t0)

            if raises_pf == 1:
                three_bet_val = 0.90 - 0.3 * pos_bonus
                call_floor = max(0.60, 0.72 - pos_bonus - (0.09 if seat == table.bb_seat else 0.0))
                if pct >= three_bet_val or (is_blocker_bluff and roll < 0.32):
                    act = _pick_legal(mask, (ActionID.RAISE_100, ActionID.RAISE_75, ActionID.ALL_IN))
                elif pct >= call_floor or (is_pair and eff_bb >= 30 and pot_odds <= 0.32) or (
                    pot_odds <= 0.24 and suited and hi - lo <= 2 and eff_bb >= 40
                ):
                    act = int(ActionID.CHECK_CALL)
                else:
                    act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
                return _uniform_decision(mask, act, win_prob=pct, t0=t0)

            # Facing 3-bet / 4-bet+
            four_bet_val = 0.955 if raises_pf == 2 else 0.975
            call_3bet = 0.84 - (0.04 if is_ip else 0.0)
            if pct >= four_bet_val or (raises_pf == 2 and suited and hi == 12 and lo == 3 and roll < 0.22):
                act = _pick_legal(mask, (ActionID.RAISE_100, ActionID.ALL_IN, ActionID.RAISE_75))
            elif pct >= call_3bet and pot_odds <= 0.42:
                act = int(ActionID.CHECK_CALL)
            else:
                act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
            return _uniform_decision(mask, act, win_prob=pct, t0=t0)

        # Postflop GTO strategy
        strength = _postflop_strength(hole, table.board)
        c_feats = extract_card_features(hole, table.board)
        b_feats = extract_board_relative_features(hole, table.board)
        has_draw = (c_feats[19] > 0.5) or (c_feats[20] > 0.5)
        is_pfa = _was_preflop_aggressor(table, seat)
        wet_board = (b_feats[2] >= 0.6) or (b_feats[5] >= 0.5)
        score = evaluate_cards([hole[0], hole[1], *table.board])
        cat = score >> 20
        is_monster = cat >= 2 or (cat == 1 and b_feats[7] > 0.5 and eff_spr <= 5.0)
        is_tp_plus = (b_feats[6] > 0.5) or (b_feats[7] > 0.5) or (cat >= 2)

        if to_call == 0:
            if is_monster:
                if not is_ip and roll < 0.14 and table.street < 3:
                    act = int(ActionID.CHECK_CALL)
                else:
                    pref = (
                        (ActionID.RAISE_75, ActionID.RAISE_100, ActionID.RAISE_50)
                        if wet_board
                        else (ActionID.RAISE_50, ActionID.RAISE_75, ActionID.RAISE_33)
                    )
                    act = _pick_legal(mask, pref)
            elif is_tp_plus:
                bet_freq = 0.80 if (is_pfa or is_ip or table.street == 3) else 0.55
                if roll < bet_freq:
                    act = _pick_legal(mask, (ActionID.RAISE_50, ActionID.RAISE_75, ActionID.RAISE_33))
                else:
                    act = int(ActionID.CHECK_CALL)
            elif has_draw and table.street < 3:
                if roll < (0.62 if is_ip or is_pfa else 0.38):
                    act = _pick_legal(mask, (ActionID.RAISE_50, ActionID.RAISE_75, ActionID.RAISE_33))
                else:
                    act = int(ActionID.CHECK_CALL)
            elif is_pfa and not wet_board and table.street == 1 and roll < 0.45:
                act = _pick_legal(mask, (ActionID.RAISE_33, ActionID.RAISE_50))
            elif b_feats[10] > 0.5 and table.street == 3 and roll < 0.25:
                act = _pick_legal(mask, (ActionID.RAISE_75, ActionID.RAISE_50))
            else:
                act = int(ActionID.CHECK_CALL)
            return _uniform_decision(mask, act, win_prob=strength, t0=t0)

        # Facing a bet postflop: MDF & SPR-aware defense
        pot_before = max(1.0, float(table.pot - to_call))
        mdf = pot_before / max(1.0, pot_before + float(to_call))
        if is_monster and (cat >= 3 or eff_spr <= 4.5 or roll < 0.72):
            act = _pick_legal(mask, (ActionID.RAISE_75, ActionID.RAISE_100, ActionID.ALL_IN))
        elif has_draw and table.street < 3 and c_feats[19] > 0.5 and c_feats[20] > 0.5 and roll < 0.45:
            act = _pick_legal(mask, (ActionID.RAISE_75, ActionID.ALL_IN, ActionID.RAISE_50))
        elif is_tp_plus and (pot_odds <= 0.42 or eff_spr <= 4.0):
            act = int(ActionID.CHECK_CALL)
        elif has_draw and table.street < 3 and pot_odds <= 0.36:
            act = int(ActionID.CHECK_CALL)
        else:
            bluff_catch_thresh = 0.48 - 0.14 * mdf + (0.06 if table.raises_this_street >= 2 else 0.0)
            if strength >= max(bluff_catch_thresh, pot_odds + 0.10):
                act = int(ActionID.CHECK_CALL)
            else:
                act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
        return _uniform_decision(mask, act, win_prob=strength, t0=t0)


class ExploitativeProAgent(BaseAgent):
    """Famous-pro exploitative archetype reading live public `PlayerTableStats`.

    Adjusts preflop opens, bluff frequencies, thin value betting, and bluff-catching
    based strictly on public `vpip`, `pfr`, `aggression_factor`, `fold_to_bet`,
    and `hands_played` (zero hole-card leakage).
    """

    name = "ExploitativePro"

    def _read_table_profile(self, table: PokerTable, seat: int) -> dict[str, float]:
        opps = [
            s for s in table.seats if s.seat_idx != seat and s.in_hand and not s.folded
        ]
        if not opps:
            opps = [s for s in table.seats if s.seat_idx != seat and s.occupied]
        if not opps:
            return {"vpip": 0.28, "pfr": 0.18, "af": 1.6, "f2b": 0.40, "max_af": 1.6, "conf": 0.0}

        weights = []
        vpips, pfrs, afs, f2bs = [], [], [], []
        for o in opps:
            w = 0.25 + 0.75 * min(1.0, o.stats.hands_played / 12.0)
            weights.append(w)
            vpips.append(o.stats.vpip)
            pfrs.append(o.stats.pfr)
            afs.append(o.stats.aggression_factor)
            f2bs.append(o.stats.fold_to_bet)

        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr /= w_arr.sum()
        return {
            "vpip": float(np.dot(w_arr, vpips)),
            "pfr": float(np.dot(w_arr, pfrs)),
            "af": float(np.dot(w_arr, afs)),
            "f2b": float(np.dot(w_arr, f2bs)),
            "max_af": float(max(afs)),
            "conf": float(min(1.0, sum(o.stats.hands_played for o in opps) / (10.0 * len(opps)))),
        }

    def decide(self, table: PokerTable, seat: int, rng: np.random.Generator) -> MCTSDecision:
        t0 = time.perf_counter()
        mask = table.legal_action_mask(seat)
        s = table.seats[seat]
        assert s.hole is not None
        hole = s.hole
        to_call = table.to_call(seat)
        pot_odds = to_call / float(max(1, table.pot + to_call))
        eff_bb, eff_spr = _effective_stack_and_spr(table, seat)
        pos_bonus, is_ip = _position_bonus(table, seat)
        prof = self._read_table_profile(table, seat)
        roll = float(rng.random())

        conf = prof["conf"]
        is_nit_table = conf > 0.20 and (prof["f2b"] >= 0.44 or prof["vpip"] <= 0.22)
        is_station_table = conf > 0.20 and (prof["vpip"] >= 0.38 and prof["f2b"] <= 0.32)
        is_maniac_table = conf > 0.20 and (prof["max_af"] >= 2.4 or (prof["af"] >= 2.0 and prof["vpip"] >= 0.34))

        if table.street == 0:
            pct = _gto_preflop_percentile(hole)
            raises_pf = sum(1 for _as, st, aid, _ab, _aop in table.action_history if st == 0 and aid >= 2)
            steal_adj = 0.08 * conf if is_nit_table else (-0.03 * conf if is_maniac_table else 0.0)

            if eff_bb <= 18.0:
                shove_thresh = 0.71 - pos_bonus - steal_adj
                if to_call == 0 and pct >= shove_thresh:
                    act = _pick_legal(mask, (ActionID.ALL_IN, ActionID.RAISE_100))
                elif to_call > 0 and pct >= shove_thresh + 0.05:
                    act = _pick_legal(mask, (ActionID.ALL_IN, ActionID.RAISE_100))
                elif to_call > 0 and pct >= max(0.60, 0.55 + pot_odds * 0.65):
                    act = int(ActionID.CHECK_CALL)
                else:
                    act = int(ActionID.FOLD) if mask[ActionID.FOLD] and to_call > 0 else int(ActionID.CHECK_CALL)
                return _uniform_decision(mask, act, win_prob=pct, t0=t0)

            facing_huge_bet = to_call > max(12.0 * table.config.big_blind, 0.35 * (s.stack + s.street_bet))
            if facing_huge_bet:
                jam_call = 0.80 if is_maniac_table else 0.90
                if pct >= 0.96 and mask[ActionID.ALL_IN]:
                    act = int(ActionID.ALL_IN)
                elif pct >= jam_call:
                    act = int(ActionID.CHECK_CALL)
                else:
                    act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
                return _uniform_decision(mask, act, win_prob=pct, t0=t0)

            if raises_pf == 0:
                open_thresh = 0.70 - pos_bonus * 1.5 - steal_adj
                if to_call == 0:
                    if pct >= open_thresh:
                        pref = (
                            (ActionID.RAISE_100, ActionID.RAISE_75)
                            if is_station_table and pct >= 0.85
                            else (ActionID.RAISE_75, ActionID.RAISE_50)
                        )
                        act = _pick_legal(mask, pref)
                    else:
                        act = int(ActionID.CHECK_CALL)
                else:
                    if pct >= open_thresh + 0.02:
                        act = _pick_legal(mask, (ActionID.RAISE_100, ActionID.RAISE_75))
                    elif pct >= open_thresh - 0.14:
                        act = int(ActionID.CHECK_CALL)
                    else:
                        act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
                return _uniform_decision(mask, act, win_prob=pct, t0=t0)

            maniac_disc = 0.07 * conf if is_maniac_table else 0.0
            nit_tax = 0.06 * conf if (is_nit_table and raises_pf >= 2) else 0.0
            if pct >= 0.90 - maniac_disc + nit_tax:
                act = _pick_legal(mask, (ActionID.RAISE_100, ActionID.RAISE_75, ActionID.ALL_IN))
            elif pct >= max(0.60, 0.72 - pos_bonus - maniac_disc + nit_tax) and pot_odds <= 0.38:
                act = int(ActionID.CHECK_CALL)
            else:
                act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
            return _uniform_decision(mask, act, win_prob=pct, t0=t0)

        # Postflop Exploitative Play
        strength = _postflop_strength(hole, table.board)
        c_feats = extract_card_features(hole, table.board)
        b_feats = extract_board_relative_features(hole, table.board)
        has_draw = (c_feats[19] > 0.5) or (c_feats[20] > 0.5)
        score = evaluate_cards([hole[0], hole[1], *table.board])
        cat = score >> 20
        is_monster = cat >= 2 or (cat == 1 and b_feats[7] > 0.5)
        is_tp_plus = (b_feats[6] > 0.5) or (b_feats[7] > 0.5) or (cat >= 2)

        if to_call == 0:
            if is_monster:
                if is_maniac_table and table.street < 3 and roll < 0.40:
                    act = int(ActionID.CHECK_CALL)
                elif is_station_table:
                    act = _pick_legal(mask, (ActionID.RAISE_100, ActionID.RAISE_75, ActionID.ALL_IN))
                else:
                    act = _pick_legal(mask, (ActionID.RAISE_75, ActionID.RAISE_50, ActionID.RAISE_100))
            elif is_tp_plus or (cat >= 1 and strength >= 0.48):
                if is_station_table:
                    act = _pick_legal(mask, (ActionID.RAISE_75, ActionID.RAISE_50))
                elif is_maniac_table and roll < 0.55:
                    act = int(ActionID.CHECK_CALL)
                elif roll < 0.72:
                    act = _pick_legal(mask, (ActionID.RAISE_50, ActionID.RAISE_33))
                else:
                    act = int(ActionID.CHECK_CALL)
            elif has_draw and table.street < 3:
                bluff_freq = 0.65 if is_nit_table else (0.18 if is_station_table else 0.48)
                if roll < bluff_freq:
                    act = _pick_legal(mask, (ActionID.RAISE_75, ActionID.RAISE_50))
                else:
                    act = int(ActionID.CHECK_CALL)
            else:
                air_bluff_freq = 0.42 if is_nit_table else (0.04 if (is_station_table or is_maniac_table) else 0.18)
                if roll < air_bluff_freq and (is_ip or _was_preflop_aggressor(table, seat)):
                    act = _pick_legal(mask, (ActionID.RAISE_50, ActionID.RAISE_75, ActionID.RAISE_33))
                else:
                    act = int(ActionID.CHECK_CALL)
            return _uniform_decision(mask, act, win_prob=strength, t0=t0)

        if is_monster:
            if is_maniac_table and table.street < 3 and eff_spr > 2.5 and roll < 0.35:
                act = int(ActionID.CHECK_CALL)
            else:
                act = _pick_legal(mask, (ActionID.RAISE_100, ActionID.RAISE_75, ActionID.ALL_IN))
        elif is_maniac_table:
            catch_thresh = max(0.32, pot_odds + 0.04)
            if is_tp_plus or strength >= catch_thresh or (has_draw and table.street < 3 and pot_odds <= 0.36):
                act = int(ActionID.CHECK_CALL)
            else:
                act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
        elif is_nit_table:
            nit_thresh = max(0.48, pot_odds + 0.18)
            if strength >= nit_thresh or (has_draw and table.street < 3 and pot_odds <= 0.28):
                act = int(ActionID.CHECK_CALL)
            else:
                act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
        else:
            thresh = max(0.40, pot_odds + 0.13)
            if is_station_table and table.raises_this_street >= 1:
                thresh += 0.08
            if is_tp_plus or strength >= thresh or (has_draw and table.street < 3 and pot_odds <= 0.32):
                act = int(ActionID.CHECK_CALL)
            else:
                act = int(ActionID.FOLD) if mask[ActionID.FOLD] else int(ActionID.CHECK_CALL)
        return _uniform_decision(mask, act, win_prob=strength, t0=t0)


class NeuralPolicyAgent(BaseAgent):
    """AlphaPoker neural agent, optionally boosted by DeterminizedISMCTS."""

    def __init__(
        self,
        model: PokerAlphaNet | LegacyPokerAlphaNetV1,
        name: str = "AlphaPoker",
        use_mcts: bool = False,
        num_determinizations: int = 8,
        sims_per_det: int = 16,
        temperature: float = 0.0,
        dirichlet_eps: float = 0.0,
    ) -> None:
        self.model = model
        self.name = name
        self.use_mcts = use_mcts
        self.temperature = temperature
        self.mcts = (
            DeterminizedISMCTS(
                model=model,
                num_determinizations=num_determinizations,
                sims_per_det=sims_per_det,
                dirichlet_eps=dirichlet_eps,
            )
            if use_mcts
            else None
        )

    def decide(
        self,
        table: PokerTable,
        seat: int,
        rng: np.random.Generator,
    ) -> MCTSDecision:
        if self.use_mcts and self.mcts is not None:
            return self.mcts.search(table, seat, rng, temperature=self.temperature)

        t0 = time.perf_counter()
        self.model.eval()
        mask = table.legal_action_mask(seat)
        obs = (
            encode_observation_v1(table, seat)
            if getattr(self.model, "obs_dim", OBS_DIM) == OBS_DIM_V1
            else encode_observation(table, seat)
        )
        probs, val_bb, win_prob = self.model.predict(obs, mask)

        legal = [i for i in range(NUM_ACTIONS) if mask[i]]
        if self.temperature <= 0.0:
            best = max(legal, key=lambda a: float(probs[a]))
            action = int(best)
        else:
            p_legal = np.array([probs[a] for a in legal], dtype=np.float64)
            p_legal = np.power(np.maximum(p_legal, 1e-12), 1.0 / self.temperature)
            p_sum = p_legal.sum()
            if p_sum <= 0 or not np.isfinite(p_sum):
                p_legal = np.full(len(legal), 1.0 / len(legal))
            else:
                p_legal /= p_sum
            action = int(rng.choice(legal, p=p_legal))

        pol = np.zeros(NUM_ACTIONS, dtype=np.float32)
        pol[action] = 1.0
        return MCTSDecision(
            action=action,
            mcts_policy=probs.astype(np.float32),
            raw_policy=probs.astype(np.float32),
            q_values_bb=np.zeros(NUM_ACTIONS, dtype=np.float32),
            win_prob=win_prob,
            value_bb=val_bb,
            simulations=1,
            determinizations=0,
            think_ms=(time.perf_counter() - t0) * 1000.0,
        )
