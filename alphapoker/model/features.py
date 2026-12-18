"""Fixed-length observation encoders (v2: 560-dim, v1 legacy: 312-dim) and symlog transforms."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from alphapoker.engine.cards import extract_board_relative_features, extract_card_features

if TYPE_CHECKING:
    from alphapoker.engine.table import PokerTable

OBS_DIM_V1 = 312
OBS_DIM = 560
MAX_OPPONENTS = 7
MAX_ACTION_HISTORY_V1 = 8
MAX_ACTION_HISTORY = 24


def symlog(x: float | np.ndarray) -> float | np.ndarray:
    """Symmetric logarithm: sign(x) * log1p(|x|)."""
    if isinstance(x, np.ndarray):
        return np.sign(x) * np.log1p(np.abs(x))
    return math.copysign(math.log1p(abs(x)), x)


def symexp(y: float | np.ndarray) -> float | np.ndarray:
    """Inverse of symlog: sign(y) * (exp(|y|) - 1)."""
    if isinstance(y, np.ndarray):
        return np.sign(y) * np.expm1(np.abs(y))
    clamped = max(-15.0, min(15.0, float(y)))
    return math.copysign(math.expm1(abs(clamped)), clamped)


def encode_observation_v1(table: PokerTable, seat: int) -> np.ndarray:
    """Legacy observation encoder (float32[312]) retained for v1 checkpoints."""
    obs = np.zeros(OBS_DIM_V1, dtype=np.float32)
    hero = table.seats[seat]
    bb = float(max(1, table.config.big_blind))

    # [0..51] Hero hole cards one-hot
    if hero.hole is not None:
        obs[hero.hole[0]] = 1.0
        obs[hero.hole[1]] = 1.0

    # [52..103] Board cards one-hot
    for c in table.board:
        obs[52 + c] = 1.0

    # [104..125] Rule-based card/hand/draw features (22)
    if hero.hole is not None:
        obs[104:126] = extract_card_features(hero.hole, table.board)
        # [126..137] Board-relative hero & texture features (12)
        obs[126:138] = extract_board_relative_features(hero.hole, table.board)

    # [138..159] Global pot, stack, position, and session context (22)
    to_call = float(table.to_call(seat))
    opp_stacks = [
        s.stack for s in table.seats if s.seat_idx != seat and s.in_hand and not s.folded
    ]
    max_opp = float(max(opp_stacks)) if opp_stacks else 0.0
    eff_stack = float(min(hero.stack + hero.street_bet, max_opp + table.current_bet))

    active_not_folded = sum(1 for s in table.seats if s.in_hand and not s.folded)
    can_act_count = sum(1 for s in table.seats if s.in_hand and not s.folded and not s.all_in)
    any_opp_all_in = any(
        s.all_in for s in table.seats if s.seat_idx != seat and s.in_hand and not s.folded
    )
    facing_all_in = (to_call > 0.0 and any_opp_all_in) or (to_call >= hero.stack and to_call > 0.0)

    n_seats = table.config.num_seats
    rel_from_btn = (seat - max(0, table.button_seat) - 1) % n_seats
    rel_pos_norm = rel_from_btn / float(max(1, n_seats - 1))

    g = 138
    obs[g + 0] = math.tanh(math.log1p(max(0.0, table.pot / bb)) / 6.0)
    obs[g + 1] = math.tanh(math.log1p(max(0.0, to_call / bb)) / 5.0)
    obs[g + 2] = math.tanh(math.log1p(max(0.0, hero.stack / bb)) / 6.0)
    obs[g + 3] = math.tanh(math.log1p(max(0.0, eff_stack / bb)) / 6.0)
    obs[g + 4] = to_call / max(1.0, table.pot + to_call)
    obs[g + 5] = min(20.0, hero.stack / max(1.0, float(table.pot))) / 20.0
    obs[g + 6] = math.tanh(math.log1p(max(0.0, hero.total_contrib / bb)) / 5.0)
    obs[g + 7] = math.tanh(math.log1p(max(0.0, hero.street_bet / bb)) / 5.0)
    obs[g + 8] = 1.0 if seat == table.button_seat else 0.0
    obs[g + 9] = 1.0 if seat == table.sb_seat else 0.0
    obs[g + 10] = 1.0 if seat == table.bb_seat else 0.0
    obs[g + 11] = rel_pos_norm
    obs[g + 12] = active_not_folded / float(max(1, n_seats))
    obs[g + 13] = can_act_count / float(max(1, n_seats))
    obs[g + 14] = min(1.0, hero.stats.hands_played / 30.0)
    obs[g + 15] = math.tanh((hero.stack - hero.buyin) / float(max(1, hero.buyin)))
    obs[g + 16] = 1.0 if hero.can_reopen else 0.0
    obs[g + 17] = math.tanh(math.log1p(max(0.0, table.current_bet / bb)) / 5.0)
    obs[g + 18] = min(4.0, float(table.raises_this_street)) / 4.0
    obs[g + 19] = 1.0 if facing_all_in else 0.0
    obs[g + 20] = 1.0 if active_not_folded == 2 else 0.0
    obs[g + 21] = min(3.0, hero.stack / float(max(1, hero.buyin))) / 3.0

    # [160..271] Up to 7 relative opponents clockwise (7 * 16 = 112)
    base_opp = 160
    for k in range(1, min(MAX_OPPONENTS + 1, n_seats)):
        opp_idx = (seat + k) % n_seats
        opp = table.seats[opp_idx]
        if not opp.occupied:
            continue
        off = base_opp + (k - 1) * 16
        obs[off + 0] = 1.0
        obs[off + 1] = 1.0 if opp.in_hand else 0.0
        obs[off + 2] = 1.0 if opp.folded else 0.0
        obs[off + 3] = 1.0 if opp.all_in else 0.0
        obs[off + 4] = math.tanh(math.log1p(max(0.0, opp.stack / bb)) / 6.0)
        obs[off + 5] = math.tanh(math.log1p(max(0.0, opp.street_bet / bb)) / 5.0)
        obs[off + 6] = math.tanh(math.log1p(max(0.0, opp.total_contrib / bb)) / 5.0)
        obs[off + 7] = 1.0 if opp_idx == table.button_seat else 0.0
        obs[off + 8] = opp.stats.vpip
        obs[off + 9] = opp.stats.pfr
        obs[off + 10] = min(1.0, opp.stats.aggression_factor / 5.0)
        obs[off + 11] = opp.stats.fold_to_bet
        obs[off + 12] = opp.stats.wsd_rate
        obs[off + 13] = math.tanh((opp.stack - opp.buyin) / float(max(1, opp.buyin)))
        obs[off + 14] = min(1.0, opp.stats.hands_played / 30.0)
        obs[off + 15] = (opp.stats.last_action + 1) / 9.0

    # [272..311] Last 8 hand actions (8 * 5 = 40)
    base_act = 272
    recent = table.action_history[-MAX_ACTION_HISTORY_V1:]
    start_slot = MAX_ACTION_HISTORY_V1 - len(recent)
    for i, (act_seat, street, aid, amt_bb, amt_over_pot) in enumerate(recent):
        off = base_act + (start_slot + i) * 5
        rel_seat = ((act_seat - seat) % n_seats) / float(max(1, n_seats))
        obs[off + 0] = rel_seat
        obs[off + 1] = street / 3.0
        obs[off + 2] = aid / 8.0
        obs[off + 3] = math.tanh(math.log1p(max(0.0, amt_bb)) / 5.0)
        obs[off + 4] = min(3.0, max(0.0, amt_over_pot)) / 3.0

    return obs


def encode_observation(table: PokerTable, seat: int) -> np.ndarray:
    """Scale-invariant v2 observation encoder from `seat`'s perspective into float32[560].

    Strict invariants:
      - Zero-leakage: never reads `s.hole` for `s.seat_idx != seat` or `table.deck`.
      - All elements strictly bounded in [-1.0, 1.0].
      - Strictly invariant to positive scaling of blinds/stacks/bets/pot.
    """
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    hero = table.seats[seat]
    bb = float(max(1, table.config.big_blind))

    # [0..51] Hero hole cards one-hot
    if hero.hole is not None:
        obs[hero.hole[0]] = 1.0
        obs[hero.hole[1]] = 1.0

    # [52..103] Board cards one-hot
    for c in table.board:
        obs[52 + c] = 1.0

    # [104..125] Rule-based card/hand/draw features (22)
    if hero.hole is not None:
        obs[104:126] = extract_card_features(hero.hole, table.board)
        # [126..137] Board-relative hero & texture features (12)
        obs[126:138] = extract_board_relative_features(hero.hole, table.board)

    # [138..167] Global & Effective-Scale Context (30)
    pot_bb = max(0.0, float(table.pot) / bb)
    to_call = float(table.to_call(seat))
    to_call_bb = max(0.0, to_call / bb)
    hero_stack_bb = max(0.0, float(hero.stack) / bb)
    hero_contrib_bb = max(0.0, float(hero.total_contrib) / bb)
    hero_street_bet_bb = max(0.0, float(hero.street_bet) / bb)
    current_bet_bb = max(0.0, float(table.current_bet) / bb)

    eff_stack = float(
        min(
            hero.stack + hero.street_bet,
            max(
                (s.stack + s.street_bet for s in table.seats if s.seat_idx != seat and s.in_hand and not s.folded),
                default=0,
            ),
        )
    )
    eff_stack_bb = max(0.0, eff_stack / bb)

    active_not_folded = sum(1 for s in table.seats if s.in_hand and not s.folded)
    can_act_count = sum(1 for s in table.seats if s.in_hand and not s.folded and not s.all_in)
    any_opp_all_in = any(
        s.all_in for s in table.seats if s.seat_idx != seat and s.in_hand and not s.folded
    )
    facing_all_in = (to_call > 0.0 and any_opp_all_in) or (to_call >= hero.stack and to_call > 0.0)

    n_seats = table.config.num_seats
    rel_from_btn = (seat - max(0, table.button_seat) - 1) % n_seats
    rel_pos_norm = rel_from_btn / float(max(1, n_seats - 1))

    pot_denom_bb = pot_bb + to_call_bb
    pot_odds = (to_call_bb / pot_denom_bb) if (to_call_bb > 0.0 and pot_denom_bb > 0.0) else 0.0
    eff_spr_raw = eff_stack_bb / max(1.0, pot_bb)
    hero_spr_raw = hero_stack_bb / max(1.0, pot_bb)
    hero_buyin_bb = float(hero.buyin) / bb
    hero_pnl_norm = (
        math.tanh((hero_stack_bb - hero_buyin_bb) / hero_buyin_bb) if hero_buyin_bb > 0.0 else 0.0
    )
    hero_stack_buyin_norm = (
        min(3.0, hero_stack_bb / hero_buyin_bb) / 3.0 if hero_buyin_bb > 0.0 else 0.0
    )
    if eff_stack_bb > 0.0:
        call_to_eff = min(1.0, to_call_bb / eff_stack_bb)
        hero_to_eff = math.tanh(math.log1p(hero_stack_bb / eff_stack_bb) / 4.0)
    else:
        call_to_eff = 1.0 if to_call_bb > 0.0 else 0.0
        hero_to_eff = 1.0 if hero_stack_bb > 0.0 else 0.0

    hero_commit_denom = hero_stack_bb + hero_contrib_bb
    hero_commit_frac = (hero_contrib_bb / hero_commit_denom) if hero_commit_denom > 0.0 else 0.0
    if hero_stack_bb > 0.0:
        call_to_hero = min(1.0, to_call_bb / hero_stack_bb)
    else:
        call_to_hero = 1.0 if to_call_bb > 0.0 else 0.0

    g = 138
    obs[g + 0] = math.tanh(math.log1p(pot_bb) / 6.0)
    obs[g + 1] = math.tanh(math.log1p(to_call_bb) / 5.0)
    obs[g + 2] = math.tanh(math.log1p(hero_stack_bb) / 6.0)
    obs[g + 3] = math.tanh(math.log1p(eff_stack_bb) / 6.0)
    obs[g + 4] = pot_odds
    obs[g + 5] = min(20.0, eff_spr_raw) / 20.0
    obs[g + 6] = math.tanh(math.log1p(hero_contrib_bb) / 5.0)
    obs[g + 7] = math.tanh(math.log1p(hero_street_bet_bb) / 5.0)
    obs[g + 8] = 1.0 if seat == table.button_seat else 0.0
    obs[g + 9] = 1.0 if seat == table.sb_seat else 0.0
    obs[g + 10] = 1.0 if seat == table.bb_seat else 0.0
    obs[g + 11] = rel_pos_norm
    obs[g + 12] = active_not_folded / float(max(1, n_seats))
    obs[g + 13] = can_act_count / float(max(1, n_seats))
    obs[g + 14] = min(1.0, hero.stats.hands_played / 30.0)
    obs[g + 15] = hero_pnl_norm
    obs[g + 16] = 1.0 if hero.can_reopen else 0.0
    obs[g + 17] = math.tanh(math.log1p(current_bet_bb) / 5.0)
    obs[g + 18] = min(4.0, float(table.raises_this_street)) / 4.0
    obs[g + 19] = 1.0 if facing_all_in else 0.0
    obs[g + 20] = 1.0 if active_not_folded == 2 else 0.0
    obs[g + 21] = hero_stack_buyin_norm
    obs[g + 22] = math.tanh(math.log1p(eff_spr_raw) / 3.0)
    obs[g + 23] = call_to_eff
    obs[g + 24] = hero_to_eff
    obs[g + 25] = 1.0 if eff_stack_bb <= 35.0 else 0.0
    obs[g + 26] = 1.0 if eff_stack_bb >= 120.0 else 0.0
    obs[g + 27] = math.tanh(math.log1p(hero_spr_raw) / 3.0)
    obs[g + 28] = hero_commit_frac
    obs[g + 29] = call_to_hero

    # Pre-scan current-hand action history for per-seat context (zero cross-hand leakage)
    last_action_in_hand = [-1] * n_seats
    preflop_raiser = [False] * n_seats
    raises_this_street_by_seat = [0] * n_seats
    max_bet_over_pot_by_seat = [0.0] * n_seats
    cur_street = table.street

    for act_seat, act_street, aid, _amt_bb, amt_over_pot in table.action_history:
        if 0 <= act_seat < n_seats:
            last_action_in_hand[act_seat] = aid
            if act_street == 0 and aid >= 2:
                preflop_raiser[act_seat] = True
            if act_street == cur_street and aid >= 2:
                raises_this_street_by_seat[act_seat] += 1
            if amt_over_pot > max_bet_over_pot_by_seat[act_seat]:
                max_bet_over_pot_by_seat[act_seat] = float(amt_over_pot)

    # [168..391] Up to 7 relative opponents clockwise (7 * 32 = 224)
    base_opp = 168
    hero_total_avail = float(hero.stack + hero.street_bet)
    for k in range(1, min(MAX_OPPONENTS + 1, n_seats)):
        opp_idx = (seat + k) % n_seats
        opp = table.seats[opp_idx]
        if not opp.occupied:
            continue
        off = base_opp + (k - 1) * 32

        opp_stack_bb = max(0.0, float(opp.stack) / bb)
        opp_street_bet_bb = max(0.0, float(opp.street_bet) / bb)
        opp_contrib_bb = max(0.0, float(opp.total_contrib) / bb)
        opp_buyin_bb = float(opp.buyin) / bb
        opp_pnl_norm = (
            math.tanh((opp_stack_bb - opp_buyin_bb) / opp_buyin_bb) if opp_buyin_bb > 0.0 else 0.0
        )

        eff_opp_bb = max(0.0, min(hero_total_avail, float(opp.stack + opp.street_bet)) / bb)
        opp_commit_denom = opp_stack_bb + opp_contrib_bb
        opp_commit_frac = (opp_contrib_bb / opp_commit_denom) if opp_commit_denom > 0.0 else 0.0

        obs[off + 0] = 1.0
        obs[off + 1] = 1.0 if opp.in_hand else 0.0
        obs[off + 2] = 1.0 if opp.folded else 0.0
        obs[off + 3] = 1.0 if opp.all_in else 0.0
        obs[off + 4] = math.tanh(math.log1p(opp_stack_bb) / 6.0)
        obs[off + 5] = math.tanh(math.log1p(opp_street_bet_bb) / 5.0)
        obs[off + 6] = math.tanh(math.log1p(opp_contrib_bb) / 5.0)
        obs[off + 7] = 1.0 if opp_idx == table.button_seat else 0.0
        obs[off + 8] = opp.stats.vpip
        obs[off + 9] = opp.stats.pfr
        obs[off + 10] = min(1.0, opp.stats.aggression_factor / 5.0)
        obs[off + 11] = opp.stats.fold_to_bet
        obs[off + 12] = opp.stats.wsd_rate
        obs[off + 13] = opp_pnl_norm
        obs[off + 14] = min(1.0, opp.stats.hands_played / 30.0)
        obs[off + 15] = math.tanh(math.log1p(eff_opp_bb) / 6.0)
        obs[off + 16] = math.tanh(math.log1p(eff_opp_bb / max(1.0, pot_bb)) / 3.0)
        obs[off + 17] = opp_commit_frac
        obs[off + 18] = min(1.0, opp.stats.hands_played / 20.0)

        la = last_action_in_hand[opp_idx]
        if 0 <= la < 9:
            obs[off + 19 + la] = 1.0

        obs[off + 28] = 1.0 if opp.acted_this_street else 0.0
        obs[off + 29] = 1.0 if preflop_raiser[opp_idx] else 0.0
        obs[off + 30] = min(4.0, float(raises_this_street_by_seat[opp_idx])) / 4.0
        obs[off + 31] = min(3.0, max(0.0, max_bet_over_pot_by_seat[opp_idx])) / 3.0

    # [392..559] Extended hand action history (24 * 7 = 168)
    base_act = 392
    recent = table.action_history[-MAX_ACTION_HISTORY:]
    start_slot = MAX_ACTION_HISTORY - len(recent)
    for i, (act_seat, street, aid, amt_bb, amt_over_pot) in enumerate(recent):
        off = base_act + (start_slot + i) * 7
        rel_seat = ((act_seat - seat) % n_seats) / float(max(1, n_seats))
        obs[off + 0] = rel_seat
        obs[off + 1] = street / 3.0
        obs[off + 2] = aid / 8.0
        obs[off + 3] = math.tanh(math.log1p(max(0.0, amt_bb)) / 5.0)
        obs[off + 4] = min(3.0, max(0.0, amt_over_pot)) / 3.0
        obs[off + 5] = 1.0 if (street == 0 and aid >= 2) else 0.0
        obs[off + 6] = 1.0 if aid == 8 else 0.0

    return obs
