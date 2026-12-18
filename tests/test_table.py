"""Unit tests for poker table rules, side pots, lifecycle, and determinization."""

from __future__ import annotations

import math

import numpy as np

from alphapoker.engine.actions import ActionID
from alphapoker.engine.cards import (
    CANONICAL_HAND_COUNT,
    canonical_hand_index,
    card_from_str,
)
from alphapoker.engine.table import PokerTable, TableConfig
from alphapoker.model.features import (
    OBS_DIM,
    OBS_DIM_V1,
    encode_observation,
    encode_observation_v1,
)


def test_headsup_blinds_and_action_order() -> None:
    cfg = TableConfig(num_seats=2, small_blind=1, big_blind=2, min_buyin_bb=50, max_buyin_bb=50)
    table = PokerTable(cfg)
    rng = np.random.default_rng(7)
    table.start_session(rng)
    assert table.start_hand(rng)

    # In heads-up, button posts SB and acts first preflop
    assert table.sb_seat == table.button_seat
    assert table.bb_seat != table.button_seat
    assert table.current_seat == table.button_seat

    # Preflop: BTN calls, BB checks -> flop starts with BB (first after BTN)
    table.step(ActionID.CHECK_CALL, record_log=False)
    assert table.current_seat == table.bb_seat
    table.step(ActionID.CHECK_CALL, record_log=False)
    assert table.street == 1
    assert table.current_seat == table.bb_seat


def test_multiway_side_pots_and_odd_chip() -> None:
    cfg = TableConfig(num_seats=3, small_blind=1, big_blind=2)
    table = PokerTable(cfg)
    rng = np.random.default_rng(11)
    table.start_session(
        rng,
        seat_specs=[
            {"name": "P0", "buyin": 20},
            {"name": "P1", "buyin": 50},
            {"name": "P2", "buyin": 100},
        ],
    )
    table.start_hand(rng)

    # Override hole cards and deck deterministically for known showdown
    table.seats[0].hole = (card_from_str("As"), card_from_str("Ah"))  # Wins main pot (20*3 = 60)
    table.seats[1].hole = (card_from_str("Ks"), card_from_str("Kh"))  # Wins side pot (30*2 = 60)
    table.seats[2].hole = (card_from_str("Qs"), card_from_str("Qh"))  # Loses both, gets 50 back
    table.deck = [
        card_from_str("9c"),
        card_from_str("8d"),
        card_from_str("7s"),
        card_from_str("3h"),
        card_from_str("2c"),
    ]

    while not table.hand_over:
        seat = table.current_seat
        mask = table.legal_action_mask(seat)
        if mask[ActionID.ALL_IN]:
            table.step(ActionID.ALL_IN, record_log=False)
        else:
            table.step(ActionID.CHECK_CALL, record_log=False)

    assert table.seats[0].stack == 60
    assert table.seats[1].stack == 60
    assert table.seats[2].stack == 50
    assert sum(s.stack for s in table.seats) == 170


def test_short_allin_does_not_reopen_betting() -> None:
    cfg = TableConfig(num_seats=3, small_blind=1, big_blind=2)
    table = PokerTable(cfg)
    rng = np.random.default_rng(21)
    table.start_session(
        rng,
        seat_specs=[
            {"name": "BTN", "buyin": 200},
            {"name": "SB", "buyin": 14},  # Short stack
            {"name": "BB", "buyin": 200},
        ],
    )
    table.start_hand(rng)
    # Button is seat 0, SB is seat 1, BB is seat 2 -> UTG/first preflop is seat 0
    assert table.current_seat == 0

    # Seat 0 raises to 10 (raise increment = 8, min_raise becomes 8)
    table.step(ActionID.CHECK_CALL, custom_raise_to=10, record_log=False)
    assert table.current_seat == 1
    # Seat 1 shoves short all-in for 14 (increment = 4 < min_raise = 8)
    table.step(ActionID.ALL_IN, record_log=False)
    assert table.current_seat == 2
    # BB has NOT acted yet -> BB CAN still reopen/raise
    assert table.seats[2].can_reopen is True
    table.step(ActionID.CHECK_CALL, record_log=False)

    # Now action returns to Seat 0 who ALREADY acted before the short all-in -> cannot raise!
    assert table.current_seat == 0
    assert table.seats[0].can_reopen is False
    mask0 = table.legal_action_mask(0)
    assert mask0[ActionID.FOLD]
    assert mask0[ActionID.CHECK_CALL]
    assert not any(mask0[2:])


def test_chip_conservation_300_sessions_and_lifecycle() -> None:
    rng = np.random.default_rng(99)
    for n_seats in (2, 6, 8):
        cfg = TableConfig(
            num_seats=n_seats,
            small_blind=1,
            big_blind=2,
            min_buyin_bb=30,
            max_buyin_bb=150,
            stop_loss_pct=0.70,
            take_profit_pct=2.0,
            random_exit_prob=0.05,
            rejoin_prob=0.5,
        )
        for _ in range(25):
            table = PokerTable(cfg)
            table.start_session(rng)
            for _h in range(10):
                if not table.start_hand(rng):
                    table.apply_between_hand_lifecycle(rng)
                    continue
                chips_before = sum(s.stack + s.total_contrib for s in table.seats if s.occupied)
                while not table.hand_over:
                    seat = table.current_seat
                    mask = table.legal_action_mask(seat)
                    legal = [i for i in range(9) if mask[i]]
                    action = int(rng.choice(legal))
                    table.step(action, record_log=False)
                chips_after = sum(s.stack for s in table.seats if s.occupied)
                assert chips_before == chips_after
                assert sum(s.hand_delta for s in table.seats if s.in_hand) == 0
                table.apply_between_hand_lifecycle(rng)


def test_stop_loss_exit_and_rejoin_resets_stats() -> None:
    cfg = TableConfig(
        num_seats=3,
        small_blind=1,
        big_blind=2,
        stop_loss_pct=0.75,
        random_exit_prob=0.0,
        rejoin_prob=1.0,
    )
    table = PokerTable(cfg)
    rng = np.random.default_rng(5)
    table.start_session(
        rng,
        seat_specs=[
            {"name": "A", "buyin": 100},
            {"name": "B", "buyin": 100},
            {"name": "C", "buyin": 100},
        ],
    )
    old_pid = table.seats[1].player_id
    table.seats[1].stack = 20  # Lost 80% >= 75% stop loss
    table.seats[1].stats.hands_played = 18
    table.seats[1].stats.vpip_cnt = 12

    events = table.apply_between_hand_lifecycle(rng)
    assert any("stop-loss" in e for e in events)
    assert table.seats[1].occupied
    assert table.seats[1].player_id != old_pid
    assert table.seats[1].stats.hands_played == 0
    assert table.seats[1].stats.vpip_cnt == 0


def test_determinize_preserves_hero_and_never_duplicates_cards() -> None:
    cfg = TableConfig(num_seats=6)
    table = PokerTable(cfg)
    rng = np.random.default_rng(123)
    table.start_session(rng)
    table.start_hand(rng)
    hero_seat = table.current_seat
    hero_hole = table.seats[hero_seat].hole

    det = table.determinize(hero_seat, rng)
    assert det.seats[hero_seat].hole == hero_hole
    seen_cards = list(hero_hole) + list(det.board) + list(det.deck)
    for s in det.seats:
        if s.seat_idx != hero_seat and s.in_hand and not s.folded:
            assert s.hole is not None
            seen_cards.extend(s.hole)
    assert len(seen_cards) == 52
    assert len(set(seen_cards)) == 52


def test_determinize_uniform_none_preserves_counts_and_card_conservation() -> None:
    cfg = TableConfig(num_seats=6)
    table = PokerTable(cfg)
    rng = np.random.default_rng(321)
    table.start_session(rng)
    table.start_hand(rng)

    # Fold two seats and advance to flop so board has 3 cards
    hero_seat = 0
    for _ in range(3):
        s = table.current_seat
        if s in (1, 2):
            table.step(ActionID.FOLD, record_log=False)
        else:
            table.step(ActionID.CHECK_CALL, record_log=False)
    while not table.hand_over and table.street == 0:
        table.step(ActionID.CHECK_CALL, record_log=False)

    assert len(table.board) == 3
    hero_hole = table.seats[hero_seat].hole
    assert hero_hole is not None

    # Sample repeatedly with opp_ranges=None and verify zero duplicates + folded seats stay None
    aa_idx = canonical_hand_index(card_from_str("As"), card_from_str("Ah"))
    cls_counts = np.zeros(CANONICAL_HAND_COUNT, dtype=np.int64)
    sample_rng = np.random.default_rng(2026)
    for _ in range(250):
        det = table.determinize(hero_seat, sample_rng, opp_ranges=None)
        assert det.seats[hero_seat].hole == hero_hole
        assert det.board == table.board
        seen = list(hero_hole) + list(det.board) + list(det.deck)
        for s in det.seats:
            if s.seat_idx == hero_seat:
                continue
            if s.in_hand and not s.folded:
                assert s.hole is not None
                seen.extend(s.hole)
                if s.seat_idx == 3:
                    cls_counts[canonical_hand_index(s.hole[0], s.hole[1])] += 1
            else:
                assert s.hole is None
        assert len(seen) == 52
        assert len(set(seen)) == 52

    # Broad uniform coverage across canonical classes (not collapsed to a few hands)
    assert int(np.count_nonzero(cls_counts)) > 80
    assert cls_counts[aa_idx] < 20


def test_determinize_belief_sampling_and_exact_combo_normalization() -> None:
    cfg = TableConfig(num_seats=2, small_blind=1, big_blind=2)
    table = PokerTable(cfg)
    rng = np.random.default_rng(45)
    table.start_session(rng, seat_specs=[{"name": "Hero", "buyin": 200}, {"name": "Villain", "buyin": 200}])
    table.start_hand(rng)

    hero_seat = 0
    opp_seat = 1
    aa_idx = canonical_hand_index(card_from_str("As"), card_from_str("Ah"))
    kk_idx = canonical_hand_index(card_from_str("Ks"), card_from_str("Kh"))
    aks_idx = canonical_hand_index(card_from_str("As"), card_from_str("Ks"))

    # Case A: Unblocked concentrated belief {AA: 0.60, KK: 0.30, AKs: 0.10}
    table.seats[hero_seat].hole = (card_from_str("2c"), card_from_str("3d"))
    table.board = [card_from_str("4h"), card_from_str("7s"), card_from_str("9c")]
    table.deck = [
        c for c in range(52) if c not in {*table.seats[hero_seat].hole, *table.board, *table.seats[opp_seat].hole}
    ]

    belief_a = np.zeros(CANONICAL_HAND_COUNT, dtype=np.float32)
    belief_a[aa_idx] = 0.60
    belief_a[kk_idx] = 0.30
    belief_a[aks_idx] = 0.10

    counts_a = {aa_idx: 0, kk_idx: 0, aks_idx: 0, "other": 0}
    s_rng = np.random.default_rng(999)
    n_samples = 400
    for _ in range(n_samples):
        det = table.determinize(hero_seat, s_rng, opp_ranges={opp_seat: belief_a})
        oh = det.seats[opp_seat].hole
        assert oh is not None
        seen = [*table.seats[hero_seat].hole, *det.board, *oh, *det.deck]
        assert len(seen) == 52 and len(set(seen)) == 52
        c = canonical_hand_index(oh[0], oh[1])
        if c in counts_a:
            counts_a[c] += 1
        else:
            counts_a["other"] += 1

    assert counts_a["other"] <= 3
    assert 0.50 <= counts_a[aa_idx] / n_samples <= 0.70
    assert 0.21 <= counts_a[kk_idx] / n_samples <= 0.39
    assert 0.05 <= counts_a[aks_idx] / n_samples <= 0.16

    # Case B: Exact rem_class_counts normalization without double-penalizing blocked classes.
    # Hero holds (As, Ah) and board has [2d, 7c, 9s] -> surviving combos:
    #   AA = 1 combo (AcAd), AKs = 2 combos (AcKc, AdKd), KK = 6 combos.
    # With equal class belief 1/3 each, rem_class_counts normalization must yield ~1/3 each
    # (NOT naive 1:2:6 combo counts which would yield AA=11%, AKs=22%, KK=67%).
    table.seats[hero_seat].hole = (card_from_str("As"), card_from_str("Ah"))
    belief_eq = np.zeros(CANONICAL_HAND_COUNT, dtype=np.float32)
    belief_eq[aa_idx] = 1.0 / 3.0
    belief_eq[kk_idx] = 1.0 / 3.0
    belief_eq[aks_idx] = 1.0 / 3.0

    counts_eq = {aa_idx: 0, kk_idx: 0, aks_idx: 0, "other": 0}
    eq_rng = np.random.default_rng(1234)
    n_eq = 900
    for _ in range(n_eq):
        det = table.determinize(hero_seat, eq_rng, opp_ranges={opp_seat: belief_eq})
        oh = det.seats[opp_seat].hole
        assert oh is not None
        c = canonical_hand_index(oh[0], oh[1])
        if c in counts_eq:
            counts_eq[c] += 1
        else:
            counts_eq["other"] += 1

    assert counts_eq["other"] <= 5
    for cls in (aa_idx, kk_idx, aks_idx):
        freq = counts_eq[cls] / n_eq
        assert 0.27 <= freq <= 0.40, f"Class {cls} freq {freq:.3f} deviated from 1/3"


def test_determinize_zero_leakage_invariance() -> None:
    cfg = TableConfig(num_seats=4, small_blind=1, big_blind=2)
    table = PokerTable(cfg)
    rng = np.random.default_rng(88)
    table.start_session(rng)
    table.start_hand(rng)
    # Advance to flop
    while table.street == 0 and not table.hand_over:
        table.step(ActionID.CHECK_CALL, record_log=False)

    hero_seat = 0
    hero_hole = table.seats[hero_seat].hole
    assert hero_hole is not None

    # Build mutated table with opponents' hole cards & deck swapped among unseen cards
    mutated = table.clone_for_search()
    unseen = [c for c in range(52) if c not in {*hero_hole, *mutated.board}]
    unseen_rev = list(reversed(unseen))
    idx = 0
    for s in mutated.seats:
        if s.seat_idx != hero_seat and s.in_hand and not s.folded:
            s.hole = (unseen_rev[idx], unseen_rev[idx + 1])
            idx += 2
    mutated.deck = unseen_rev[idx:]

    # Beliefs for active opponents
    beliefs = {}
    for s in table.seats:
        if s.seat_idx != hero_seat and s.in_hand and not s.folded:
            b = np.full(CANONICAL_HAND_COUNT, 1.0 / CANONICAL_HAND_COUNT, dtype=np.float32)
            b[12] = 0.25
            b[11] = 0.20
            beliefs[s.seat_idx] = b

    for opp_ranges in (None, beliefs):
        det_orig = table.determinize(hero_seat, np.random.default_rng(777), opp_ranges=opp_ranges)
        det_mut = mutated.determinize(hero_seat, np.random.default_rng(777), opp_ranges=opp_ranges)
        assert det_orig.deck == det_mut.deck
        for s0, s1 in zip(det_orig.seats, det_mut.seats):
            assert s0.hole == s1.hole


def test_observation_bounds_zero_leakage_and_scale_invariance() -> None:
    assert OBS_DIM == 560
    assert OBS_DIM_V1 == 312

    # 1. Bounds and zero-leakage across random multi-street games
    rng = np.random.default_rng(5150)
    for n_seats in (2, 6, 8):
        table = PokerTable(TableConfig(num_seats=n_seats, small_blind=1, big_blind=2))
        table.start_session(rng)
        for _ in range(4):
            if not table.start_hand(rng):
                break
            while not table.hand_over:
                seat = table.current_seat
                obs_v2 = encode_observation(table, seat)
                obs_v1 = encode_observation_v1(table, seat)
                assert obs_v2.shape == (OBS_DIM,)
                assert obs_v1.shape == (OBS_DIM_V1,)
                assert obs_v2.dtype == np.float32
                assert obs_v1.dtype == np.float32
                assert np.all(np.isfinite(obs_v2)) and np.all(obs_v2 >= -1.0) and np.all(obs_v2 <= 1.0)
                assert np.all(np.isfinite(obs_v1)) and np.all(obs_v1 >= -1.0) and np.all(obs_v1 <= 1.0)

                # Zero-leakage: mutating opponent hole cards and deck must not alter obs
                clone = table.clone_for_search()
                hero_hole = clone.seats[seat].hole
                assert hero_hole is not None
                unseen = list(reversed([c for c in range(52) if c not in {*hero_hole, *clone.board}]))
                u = 0
                for os in clone.seats:
                    if os.seat_idx != seat and os.in_hand and not os.folded:
                        os.hole = (unseen[u], unseen[u + 1])
                        u += 2
                clone.deck = unseen[u:]
                assert np.array_equal(obs_v2, encode_observation(clone, seat))
                assert np.array_equal(obs_v1, encode_observation_v1(clone, seat))

                mask = table.legal_action_mask(seat)
                legal = [i for i in range(9) if mask[i]]
                table.step(int(rng.choice(legal)), record_log=False)

    # 2. Scale-invariance across $1/$2 ($10..$600) vs $5K/$10K ($50K..$3M) vs $10K/$20K ($100K..$6M)
    scales = [1, 5000, 10000]  # ($1/$2 with $10-$600) up to ($10K/$20K with $100K-$6M)
    v2_by_scale: list[np.ndarray] = []
    v1_by_scale: list[np.ndarray] = []

    for scale in scales:
        cfg = TableConfig(num_seats=4, small_blind=1 * scale, big_blind=2 * scale)
        t = PokerTable(cfg)
        t.start_session(
            np.random.default_rng(1),
            seat_specs=[
                {"name": "P0", "buyin": 10 * scale},   # $10 at 1x, $50K at 5000x
                {"name": "P1", "buyin": 200 * scale},  # $200 at 1x, $1M at 5000x
                {"name": "P2", "buyin": 600 * scale},  # $600 at 1x, $3M at 5000x
                {"name": "P3", "buyin": 150 * scale},
            ],
        )
        t.start_hand(np.random.default_rng(77))
        t.seats[0].hole = (card_from_str("As"), card_from_str("Kd"))
        t.seats[1].hole = (card_from_str("Qc"), card_from_str("Qh"))
        t.seats[2].hole = (card_from_str("9s"), card_from_str("8s"))
        t.seats[3].hole = (card_from_str("5d"), card_from_str("4d"))
        t.deck = [
            card_from_str("2h"),
            card_from_str("7c"),
            card_from_str("Jd"),
            card_from_str("Tc"),
            card_from_str("Ah"),
        ]
        # Replay proportional actions into flop
        t.step(ActionID.CHECK_CALL, custom_raise_to=6 * scale, record_log=False)  # P3 raises to 3 BB
        t.step(ActionID.CHECK_CALL, record_log=False)  # P0 calls
        t.step(ActionID.CHECK_CALL, record_log=False)  # P1 calls
        t.step(ActionID.FOLD, record_log=False)        # P2 folds
        assert t.street == 1
        actor = t.current_seat
        v2_by_scale.append(encode_observation(t, actor))
        v1_by_scale.append(encode_observation_v1(t, actor))

    for i in range(1, len(scales)):
        assert np.allclose(v2_by_scale[0], v2_by_scale[i], atol=1e-5)
        assert np.allclose(v1_by_scale[0], v1_by_scale[i], atol=1e-5)


def test_observation_zero_cross_hand_last_action_leakage_and_multiway_eff_stack() -> None:
    # 1. Zero cross-hand last_action_onehot leakage
    cfg = TableConfig(num_seats=3, small_blind=1, big_blind=2, stop_loss_pct=0.0, take_profit_pct=0.0, random_exit_prob=0.0)
    t = PokerTable(cfg)
    rng = np.random.default_rng(17)
    t.start_session(
        rng,
        seat_specs=[
            {"name": "Hero", "buyin": 200},
            {"name": "Opp1", "buyin": 40},
            {"name": "Opp2", "buyin": 120},
        ],
    )
    # Hand 1: seat 0 raises, seat 1 folds, seat 2 folds -> Opp1/Opp2 have stats.last_action != -1
    assert t.start_hand(rng)
    while not t.hand_over:
        s = t.current_seat
        if s == 0:
            t.step(ActionID.RAISE_100, record_log=False)
        else:
            t.step(ActionID.FOLD, record_log=False)
    assert t.seats[1].stats.last_action == ActionID.FOLD
    assert t.seats[2].stats.last_action == ActionID.FOLD

    # Hand 2: before opponents act in hand 2, action_history is empty
    assert t.start_hand(rng)
    assert t.action_history == []
    obs_h2_start = encode_observation(t, seat=0)
    for k in range(2):
        off = 168 + k * 32
        assert np.all(obs_h2_start[off + 19 : off + 28] == 0.0)
        assert obs_h2_start[off + 28] == 0.0  # acted_this_street
        assert obs_h2_start[off + 29] == 0.0  # preflop_raiser
        assert obs_h2_start[off + 30] == 0.0  # raises_this_street_by_seat
        assert obs_h2_start[off + 31] == 0.0  # max_bet_over_pot_by_seat

    # 2. Multiway eff_stack and eff_spr behavior
    t2 = PokerTable(cfg)
    t2.start_session(
        rng,
        seat_specs=[
            {"name": "Hero", "buyin": 200},   # 100 BB
            {"name": "Short", "buyin": 40},   # 20 BB
            {"name": "Mid", "buyin": 120},    # 60 BB
        ],
    )
    t2.start_hand(rng)
    # Place deterministic mid-flop state: pot = 10 BB ($20), hero=100 BB, Short=20 BB, Mid=60 BB
    t2.street = 1
    t2.board = [card_from_str("2c"), card_from_str("7d"), card_from_str("Js")]
    t2.pot = 20
    t2.current_bet = 0
    for s, stk in zip(t2.seats, (200, 40, 120)):
        s.stack = stk
        s.street_bet = 0
        s.folded = False
        s.in_hand = True
        s.all_in = False

    obs_multi = encode_observation(t2, seat=0)
    g = 138
    # Multiway eff_stack = min(100, max(20, 60)) = 60 BB; eff_spr = 60 / 10 = 6.0
    assert math.isclose(obs_multi[g + 3], math.tanh(math.log1p(60.0) / 6.0), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(obs_multi[g + 5], min(20.0, 6.0) / 20.0, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(obs_multi[g + 22], math.tanh(math.log1p(6.0) / 3.0), rel_tol=1e-5, abs_tol=1e-5)
    assert obs_multi[g + 25] == 0.0  # eff_stack_bb (60) > 35

    # Per-opponent eff_opp_bb differs between Short (20 BB, k=1) and Mid (60 BB, k=2)
    off_short = 168 + 0 * 32
    off_mid = 168 + 1 * 32
    assert math.isclose(obs_multi[off_short + 15], math.tanh(math.log1p(20.0) / 6.0), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(obs_multi[off_mid + 15], math.tanh(math.log1p(60.0) / 6.0), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(obs_multi[off_short + 16], math.tanh(math.log1p(2.0) / 3.0), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(obs_multi[off_mid + 16], math.tanh(math.log1p(6.0) / 3.0), rel_tol=1e-5, abs_tol=1e-5)

    # Now Mid (seat 2) folds -> eff_stack drops to min(100, 20) = 20 BB; eff_spr drops to 2.0
    t2.seats[2].folded = True
    obs_hu = encode_observation(t2, seat=0)
    assert math.isclose(obs_hu[g + 3], math.tanh(math.log1p(20.0) / 6.0), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(obs_hu[g + 5], min(20.0, 2.0) / 20.0, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(obs_hu[g + 22], math.tanh(math.log1p(2.0) / 3.0), rel_tol=1e-5, abs_tol=1e-5)
    assert obs_hu[g + 25] == 1.0  # eff_stack_bb (20) <= 35
