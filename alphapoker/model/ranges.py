"""Zero-leakage opponent canonical-range tracking and card-removal belief utilities."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from alphapoker.engine.cards import (
    CANONICAL_BASE_COUNTS_169,
    CANONICAL_HAND_COUNT,
    CANONICAL_LABELS_169,
    CANONICAL_PREFLOP_STRENGTH_169,
    CANONICAL_PROPS_169,
    canonical_hand_label,
    legal_combo_counts,
)

if TYPE_CHECKING:
    from alphapoker.engine.table import PokerTable


def _build_canonical_rank_suit_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute (r_hi[169], r_lo[169], is_suited[169]) for fast vectorized summaries."""
    r_hi = np.zeros(CANONICAL_HAND_COUNT, dtype=np.int32)
    r_lo = np.zeros(CANONICAL_HAND_COUNT, dtype=np.int32)
    is_suited = np.zeros(CANONICAL_HAND_COUNT, dtype=bool)
    for idx in range(CANONICAL_HAND_COUNT):
        if idx < 13:
            r_hi[idx] = idx
            r_lo[idx] = idx
            is_suited[idx] = False
        else:
            suited = idx < 91
            rem = idx - 13 if suited else idx - 91
            for hi in range(1, 13):
                base = (hi * (hi - 1)) // 2
                if rem < base + hi:
                    r_hi[idx] = hi
                    r_lo[idx] = rem - base
                    is_suited[idx] = suited
                    break
    return r_hi, r_lo, is_suited


_CANONICAL_R_HI, _CANONICAL_R_LO, _CANONICAL_IS_SUITED = _build_canonical_rank_suit_tables()
_CANONICAL_IS_PAIR = _CANONICAL_R_HI == _CANONICAL_R_LO
_CANONICAL_GAP = _CANONICAL_R_HI - _CANONICAL_R_LO
_LOG_BASE_COUNTS = np.log(np.maximum(CANONICAL_BASE_COUNTS_169, 1.0)).astype(np.float32)
_LOG_169 = math.log(float(CANONICAL_HAND_COUNT))


def _known_cards(hero_hole: tuple[int, int] | None, board: Sequence[int]) -> list[int]:
    known: list[int] = []
    if hero_hole is not None:
        known.append(int(hero_hole[0]))
        known.append(int(hero_hole[1]))
    for c in board:
        known.append(int(c))
    return known


def compute_blocker_prior(
    hero_hole: tuple[int, int] | None,
    board: Sequence[int],
) -> np.ndarray:
    """Return normalized surviving combo prior (float32[169]), 0.0 for blocked classes."""
    counts = legal_combo_counts(_known_cards(hero_hole, board)).astype(np.float64)
    total = float(counts.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.zeros(CANONICAL_HAND_COUNT, dtype=np.float32)
    return (counts / total).astype(np.float32)


def apply_card_removal_and_normalize(
    logits_169: np.ndarray,
    hero_hole: tuple[int, int] | None,
    board: Sequence[int],
) -> np.ndarray:
    """Apply exact card-removal mask + log(legal_combo_counts) prior and softmax.

    Classes with 0 surviving combos are masked to -1e9 and explicitly forced to 0.0
    after softmax.
    """
    logits = np.asarray(logits_169, dtype=np.float64).reshape(CANONICAL_HAND_COUNT)
    counts = legal_combo_counts(_known_cards(hero_hole, board)).astype(np.float64)
    legal = counts > 0.0
    if not np.any(legal):
        return np.zeros(CANONICAL_HAND_COUNT, dtype=np.float32)

    log_prior = np.log(np.maximum(counts, 1.0))
    adjusted = np.where(legal, logits + log_prior, -1e9)
    max_legal = float(np.max(adjusted[legal]))
    shifted = np.where(legal, adjusted - max_legal, -1e9)
    exp_vals = np.where(legal, np.exp(np.clip(shifted, -80.0, 0.0)), 0.0)
    total = float(exp_vals.sum())
    if total <= 0.0 or not np.isfinite(total):
        return (counts / float(counts.sum())).astype(np.float32)
    probs = exp_vals / total
    probs = np.where(legal, probs, 0.0)
    return probs.astype(np.float32)


def mask_probs_by_card_removal(
    probs_169: np.ndarray,
    hero_hole: tuple[int, int] | None,
    board: Sequence[int],
) -> np.ndarray:
    """Zero out blocked classes in an existing probability vector and renormalize."""
    probs = np.asarray(probs_169, dtype=np.float64).reshape(CANONICAL_HAND_COUNT)
    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = np.maximum(0.0, probs)
    counts = legal_combo_counts(_known_cards(hero_hole, board)).astype(np.float64)
    legal = counts > 0.0
    masked = np.where(legal, probs, 0.0)
    total = float(masked.sum())
    if total <= 0.0 or not np.isfinite(total):
        c_tot = float(counts.sum())
        return (counts / c_tot).astype(np.float32) if c_tot > 0.0 else np.zeros(CANONICAL_HAND_COUNT, dtype=np.float32)
    return (masked / total).astype(np.float32)


def summarize_range_beliefs(
    range_probs: np.ndarray,
    board: Sequence[int],
) -> np.ndarray:
    """Extract 10 interpretable range-belief features from canonical 169 probs and public board.

    Dimensions (float32[10]):
      [0] pair_mass               (all pocket pairs)
      [1] broadway_mass           (both ranks T..A)
      [2] suited_connector_mass   (suited, gap 1..2)
      [3] ax_mass                 (Ace-high / AA)
      [4] trash_mass              (unpaired offsuit low/disconnected)
      [5] normalized_entropy      (Shannon entropy / log(169) in [0, 1])
      [6] mean_preflop_strength   (weighted Chen-style strength in [0, 1])
      [7] board_pair_hit_mass     (postflop: pair with board or overpair; 0 preflop)
      [8] top_pair_plus_nut_mass  (postflop: top pair, overpair, or suited broadway/Ax; 0 preflop)
      [9] board_draw_connect_mass (postflop: suited or connected with board ranks; 0 preflop)
    """
    p = np.asarray(range_probs, dtype=np.float64).reshape(CANONICAL_HAND_COUNT)
    p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    p = np.maximum(0.0, p)
    s = float(p.sum())
    if s > 0.0:
        p = p / s

    out = np.zeros(10, dtype=np.float32)
    out[0] = float(np.dot(p, CANONICAL_PROPS_169[:, 0]))
    out[1] = float(np.dot(p, CANONICAL_PROPS_169[:, 2]))
    out[2] = float(np.dot(p, CANONICAL_PROPS_169[:, 3]))
    out[3] = float(np.dot(p, CANONICAL_PROPS_169[:, 4]))
    out[4] = float(np.dot(p, CANONICAL_PROPS_169[:, 6]))

    nz = p > 1e-12
    if np.any(nz):
        entropy = float(-np.sum(p[nz] * np.log(p[nz])))
        out[5] = float(np.clip(entropy / _LOG_169, 0.0, 1.0))
    out[6] = float(np.clip(np.dot(p, CANONICAL_PREFLOP_STRENGTH_169), 0.0, 1.0))

    if board:
        b_ranks = [int(c) >> 2 for c in board]
        b_rank_set = set(b_ranks)
        b_max = max(b_ranks)
        suit_counts = [0, 0, 0, 0]
        for c in board:
            suit_counts[int(c) & 3] += 1
        max_suit_cnt = max(suit_counts)

        hits_board = np.isin(_CANONICAL_R_HI, b_ranks) | np.isin(_CANONICAL_R_LO, b_ranks)
        overpair = _CANONICAL_IS_PAIR & (_CANONICAL_R_HI > b_max)
        hits_top = (_CANONICAL_R_HI == b_max) | (_CANONICAL_R_LO == b_max)

        out[7] = float(np.clip(np.sum(p[hits_board | overpair]), 0.0, 1.0))

        # Nut density: top pair, overpair, or suited Ax/broadway on 2+ flush-draw board
        flush_threat = max_suit_cnt >= 2
        nut_mask = hits_top | overpair | (_CANONICAL_IS_PAIR & hits_board)
        if flush_threat:
            nut_mask = nut_mask | (_CANONICAL_IS_SUITED & (_CANONICAL_R_HI >= 10))
        out[8] = float(np.clip(np.sum(p[nut_mask]), 0.0, 1.0))

        # Draw / board-connectivity density
        near_board = np.zeros(CANONICAL_HAND_COUNT, dtype=bool)
        for br in b_rank_set:
            near_board |= (np.abs(_CANONICAL_R_HI - br) <= 2) | (np.abs(_CANONICAL_R_LO - br) <= 2)
        draw_mask = (_CANONICAL_IS_SUITED & (flush_threat | (_CANONICAL_GAP <= 3))) | (
            (~_CANONICAL_IS_PAIR) & (_CANONICAL_GAP <= 2) & near_board
        )
        out[9] = float(np.clip(np.sum(p[draw_mask]), 0.0, 1.0))

    return out


class OpponentRangeTracker:
    """Zero-leakage tracker converting public table state + neural beliefs into per-seat ranges.

    Strict invariant: NEVER inspects `seat.hole` for `seat_idx != observer_seat` or `table.deck`.
    Works both statelessly (`track(...)`) and statefully (`reset_hand()`, `update(...)`).
    """

    def __init__(self) -> None:
        self._hand_number: int = -1
        self._seat_beliefs: dict[int, np.ndarray] = {}
        self._seat_move_probs: dict[int, np.ndarray] = {}

    def reset_hand(self, hand_number: int = -1) -> None:
        self._hand_number = hand_number
        self._seat_beliefs.clear()
        self._seat_move_probs.clear()

    def _public_prior(
        self,
        table: PokerTable,
        observer_seat: int,
        opp_seat: int,
    ) -> np.ndarray:
        """Strictly public fallback range prior modulated by public preflop/street aggression."""
        hero_hole = table.seats[observer_seat].hole
        base_prior = compute_blocker_prior(hero_hole, table.board)
        opp = table.seats[opp_seat]
        if not opp.occupied or not opp.in_hand or opp.folded:
            return base_prior

        # Use strictly public action history for light Bayesian tilt when no neural beliefs provided
        raises_by_opp = 0
        calls_by_opp = 0
        for act_seat, _st, aid, _amt_bb, _aop in table.action_history:
            if act_seat == opp_seat:
                if aid >= 2:
                    raises_by_opp += 1
                elif aid == 1:
                    calls_by_opp += 1

        if raises_by_opp == 0 and calls_by_opp == 0:
            return base_prior

        logits = np.zeros(CANONICAL_HAND_COUNT, dtype=np.float64)
        strength = CANONICAL_PREFLOP_STRENGTH_169.astype(np.float64)
        if raises_by_opp > 0:
            logits += (1.8 * min(3, raises_by_opp)) * (strength - 0.5)
        elif calls_by_opp > 0:
            logits += 0.6 * (strength - 0.4) - 0.5 * (strength > 0.92).astype(np.float64)
        return apply_card_removal_and_normalize(logits, hero_hole, table.board)

    def track(
        self,
        table: PokerTable,
        observer_seat: int,
        opp_range_probs: np.ndarray | dict[int, np.ndarray] | None = None,
        opp_move_probs: np.ndarray | dict[int, np.ndarray] | None = None,
    ) -> dict[int, np.ndarray]:
        """Compute zero-leakage card-removed `169`-dim range beliefs for active opponents.

        Args:
            table: Current `PokerTable`.
            observer_seat: Perspective seat index (only `table.seats[observer_seat].hole` is read).
            opp_range_probs: Optional neural range predictions (`[7, 169]` relative clockwise
                or `{seat_idx: float[169]}`).
            opp_move_probs: Optional neural move-anticipation predictions (`[7, 9]` or dict).

        Returns:
            Dict mapping each active non-folded opponent `seat_idx` to `float32[169]` beliefs
            suitable for `table.determinize(observer_seat, rng, opp_ranges=...)`.
        """
        if table.hand_number != self._hand_number:
            self.reset_hand(table.hand_number)

        hero_hole = table.seats[observer_seat].hole
        n_seats = table.config.num_seats
        opp_ranges: dict[int, np.ndarray] = {}

        for k in range(1, min(8, n_seats)):
            opp_idx = (observer_seat + k) % n_seats
            opp = table.seats[opp_idx]
            if not opp.occupied or not opp.in_hand or opp.folded:
                continue

            raw_belief: np.ndarray | None = None
            if isinstance(opp_range_probs, dict):
                raw_belief = opp_range_probs.get(opp_idx)
            elif opp_range_probs is not None:
                arr = np.asarray(opp_range_probs)
                if arr.ndim == 2 and (k - 1) < arr.shape[0]:
                    raw_belief = arr[k - 1]

            if raw_belief is not None:
                belief = mask_probs_by_card_removal(raw_belief, hero_hole, table.board)
            else:
                belief = self._public_prior(table, observer_seat, opp_idx)

            opp_ranges[opp_idx] = belief
            self._seat_beliefs[opp_idx] = belief

            if isinstance(opp_move_probs, dict) and opp_idx in opp_move_probs:
                self._seat_move_probs[opp_idx] = np.asarray(
                    opp_move_probs[opp_idx], dtype=np.float32
                )
            elif opp_move_probs is not None:
                m_arr = np.asarray(opp_move_probs)
                if m_arr.ndim == 2 and (k - 1) < m_arr.shape[0]:
                    self._seat_move_probs[opp_idx] = m_arr[k - 1].astype(np.float32)

        return opp_ranges

    def update(
        self,
        table: PokerTable,
        observer_seat: int,
        opp_range_probs: np.ndarray | dict[int, np.ndarray] | None = None,
        opp_move_probs: np.ndarray | dict[int, np.ndarray] | None = None,
    ) -> dict[int, np.ndarray]:
        """Stateful alias for `track(...)`."""
        return self.track(
            table=table,
            observer_seat=observer_seat,
            opp_range_probs=opp_range_probs,
            opp_move_probs=opp_move_probs,
        )

    def summarize_seat(
        self,
        range_probs: np.ndarray,
        board: Sequence[int],
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Return readable summary (top canonical labels + category masses) for one seat."""
        probs = np.asarray(range_probs, dtype=np.float32).reshape(CANONICAL_HAND_COUNT)
        feats = summarize_range_beliefs(probs, board)
        top_idx = np.argsort(-probs)[: max(1, top_k)]
        top_hands = [
            {"hand": canonical_hand_label(int(i)), "prob": round(float(probs[i]), 4)}
            for i in top_idx
            if probs[i] > 1e-4
        ]
        return {
            "top_hands": top_hands,
            "pair_mass": round(float(feats[0]), 4),
            "broadway_mass": round(float(feats[1]), 4),
            "suited_connector_mass": round(float(feats[2]), 4),
            "ax_mass": round(float(feats[3]), 4),
            "trash_mass": round(float(feats[4]), 4),
            "entropy_norm": round(float(feats[5]), 4),
            "mean_strength": round(float(feats[6]), 4),
            "board_hit_mass": round(float(feats[7]), 4),
            "nut_density": round(float(feats[8]), 4),
            "draw_density": round(float(feats[9]), 4),
        }

    def summarize_table(
        self,
        table: PokerTable,
        observer_seat: int,
        opp_ranges: dict[int, np.ndarray] | None = None,
        opp_move_probs: np.ndarray | dict[int, np.ndarray] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Build readable per-opponent belief telemetry list for Brain Inspector / diagnostics."""
        if opp_ranges is None:
            opp_ranges = self.track(
                table, observer_seat, opp_range_probs=None, opp_move_probs=opp_move_probs
            )
        n_seats = table.config.num_seats
        out: list[dict[str, Any]] = []
        for k in range(1, min(8, n_seats)):
            opp_idx = (observer_seat + k) % n_seats
            if opp_idx not in opp_ranges:
                continue
            opp = table.seats[opp_idx]
            summary = self.summarize_seat(opp_ranges[opp_idx], table.board, top_k=top_k)

            move_vec: np.ndarray | None = None
            if isinstance(opp_move_probs, dict):
                move_vec = opp_move_probs.get(opp_idx)
            elif opp_move_probs is not None:
                m_arr = np.asarray(opp_move_probs)
                if m_arr.ndim == 2 and (k - 1) < m_arr.shape[0]:
                    move_vec = m_arr[k - 1]
            elif opp_idx in self._seat_move_probs:
                move_vec = self._seat_move_probs[opp_idx]

            move_dict: dict[str, float] = {}
            if move_vec is not None:
                m_np = np.asarray(move_vec, dtype=np.float32).reshape(-1)
                if len(m_np) == 9:
                    move_dict = {
                        "fold": round(float(m_np[0]), 4),
                        "call": round(float(m_np[1]), 4),
                        "raise": round(float(np.sum(m_np[2:8])), 4),
                        "all_in": round(float(m_np[8]), 4),
                    }

            out.append(
                {
                    "seat_idx": int(opp_idx),
                    "slot": int(k - 1),
                    "name": opp.name,
                    "move_probs": move_dict,
                    **summary,
                }
            )
        return out


__all__ = [
    "CANONICAL_LABELS_169",
    "OpponentRangeTracker",
    "apply_card_removal_and_normalize",
    "compute_blocker_prior",
    "mask_probs_by_card_removal",
    "summarize_range_beliefs",
]
