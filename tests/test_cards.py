"""Unit tests for hand evaluation, board-relative features, and card helpers."""

from __future__ import annotations

import itertools
from collections import Counter
import math

import numpy as np
import pytest

from alphapoker.engine.cards import (
    ALL_COMBOS_1326,
    CANONICAL_BASE_COUNTS_169,
    CANONICAL_HAND_COUNT,
    COMBO_CLASS_INDICES_1326,
    canonical_hand_combos,
    canonical_hand_index,
    canonical_hand_label,
    card_from_str,
    card_to_str,
    evaluate_cards,
    extract_board_relative_features,
    extract_card_features,
    hand_description,
    legal_combo_counts,
)


def _eval5_bruteforce(cards5: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    """Independent slow 5-card reference evaluator for parity cross-checking."""
    ranks = sorted([c >> 2 for c in cards5], reverse=True)
    suits = [c & 3 for c in cards5]
    is_flush = len(set(suits)) == 1
    unique_r = sorted(set(ranks), reverse=True)

    is_straight = False
    st_high = -1
    if len(unique_r) == 5:
        if unique_r[0] - unique_r[4] == 4:
            is_straight = True
            st_high = unique_r[0]
        elif unique_r == [12, 3, 2, 1, 0]:
            is_straight = True
            st_high = 3

    counts = Counter(ranks)
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    pattern = [g[1] for g in groups]
    ordered_ranks = tuple(g[0] for g in groups)

    if is_straight and is_flush:
        return (8, (st_high,))
    if pattern == [4, 1]:
        return (7, ordered_ranks)
    if pattern == [3, 2]:
        return (6, ordered_ranks)
    if is_flush:
        return (5, tuple(ranks))
    if is_straight:
        return (4, (st_high,))
    if pattern == [3, 1, 1]:
        return (3, ordered_ranks)
    if pattern == [2, 2, 1]:
        return (2, ordered_ranks)
    if pattern == [2, 1, 1, 1]:
        return (1, ordered_ranks)
    return (0, tuple(ranks))


def _eval7_bruteforce(cards7: list[int]) -> tuple[int, tuple[int, ...]]:
    return max(_eval5_bruteforce(comb) for comb in itertools.combinations(cards7, 5))


def test_all_categories_and_descriptions() -> None:
    cards = lambda *s: [card_from_str(x) for x in s]

    royal = evaluate_cards(cards("As", "Ks", "Qs", "Js", "Ts", "2c", "3d"))
    sf6 = evaluate_cards(cards("6h", "5h", "4h", "3h", "2h", "Ac", "Kd"))
    quads = evaluate_cards(cards("Ah", "Ad", "Ac", "As", "Kh", "2c", "3d"))
    fh_two_trips = evaluate_cards(cards("Ah", "Ad", "Ac", "Ks", "Kd", "Kc", "2s"))
    flush = evaluate_cards(cards("As", "Ts", "8s", "4s", "2s", "Kh", "Kd"))
    straight6 = evaluate_cards(cards("6c", "5d", "4h", "3s", "2c", "Ah", "Kd"))
    wheel = evaluate_cards(cards("Ac", "5d", "4h", "3s", "2c", "Kh", "Jd"))
    trips = evaluate_cards(cards("Qs", "Qd", "Qh", "Ac", "9s", "4d", "2c"))
    three_pairs = evaluate_cards(cards("As", "Ad", "Ks", "Kd", "Qs", "Qd", "2c"))
    one_pair = evaluate_cards(cards("Js", "Jd", "Ac", "9h", "4s", "3d", "2c"))
    high_card = evaluate_cards(cards("As", "Kd", "Jc", "9h", "7s", "4d", "2c"))

    ordered = [
        high_card,
        one_pair,
        three_pairs,
        trips,
        wheel,
        straight6,
        flush,
        fh_two_trips,
        quads,
        sf6,
        royal,
    ]
    for i in range(len(ordered) - 1):
        assert ordered[i] < ordered[i + 1]

    assert "Royal Flush" in hand_description(royal)
    assert "Full House" in hand_description(fh_two_trips)
    # Three pairs kicker should be Q over 2
    two_pair_low_k = evaluate_cards(cards("As", "Ad", "Ks", "Kd", "9s", "4d", "2c"))
    assert three_pairs > two_pair_low_k
    assert card_to_str(card_from_str("Td")) == "Td"


def test_random_7card_parity_against_bruteforce() -> None:
    rng = np.random.default_rng(12345)
    for _ in range(1000):
        deck = rng.permutation(52)
        h1 = deck[:7].tolist()
        h2 = deck[7:14].tolist()
        fast1, fast2 = evaluate_cards(h1), evaluate_cards(h2)
        ref1, ref2 = _eval7_bruteforce(h1), _eval7_bruteforce(h2)

        assert (fast1 >> 20) == ref1[0]
        assert (fast2 >> 20) == ref2[0]
        assert (fast1 > fast2) == (ref1 > ref2)
        assert (fast1 < fast2) == (ref1 < ref2)
        assert (fast1 == fast2) == (ref1 == ref2)


def test_feature_extractors() -> None:
    hole = (card_from_str("Ah"), card_from_str("Kh"))
    f_pre = extract_card_features(hole, [])
    assert f_pre.shape == (22,)
    assert f_pre[0] == 1.0  # preflop
    assert f_pre[15] == 1.0  # suited
    assert f_pre[16] == 1.0  # connected

    b_pre = extract_board_relative_features(hole, [])
    assert b_pre.shape == (12,)
    assert np.all(b_pre == 0.0)

    # Flop with nut flush draw + top pair + nut flush blocker
    board = [card_from_str("Ad"), card_from_str("7h"), card_from_str("2h")]
    f_flop = extract_card_features(hole, board)
    assert f_flop[1] == 1.0  # flop
    assert f_flop[19] == 1.0  # flush draw

    b_flop = extract_board_relative_features(hole, board)
    assert b_flop[6] == 1.0  # top pair
    assert b_flop[8] == 1.0  # hits board
    assert b_flop[9] == 1.0  # beats board
    assert b_flop[10] == 1.0  # nut flush blocker Ah

    # Counterfeited pocket 2s on a double-paired river board
    hole_22 = (card_from_str("2c"), card_from_str("2d"))
    board_counterfeit = [
        card_from_str("As"),
        card_from_str("Ah"),
        card_from_str("Ks"),
        card_from_str("Kh"),
        card_from_str("Qc"),
    ]
    b_river = extract_board_relative_features(hole_22, board_counterfeit)
    assert b_river[9] == 0.0  # 22 plays the board AA KK Q, does NOT beat board alone


def test_canonical_169_and_1326_bijection() -> None:
    assert CANONICAL_HAND_COUNT == 169
    assert len(ALL_COMBOS_1326) == 1326
    assert len(set(ALL_COMBOS_1326)) == 1326
    assert tuple(ALL_COMBOS_1326) == tuple(itertools.combinations(range(52), 2))

    # Every combo in 1326 maps cleanly to its canonical class and matches order-invariance
    seen_combos: list[tuple[int, int]] = []
    class_counts = [0] * CANONICAL_HAND_COUNT
    for k, (c0, c1) in enumerate(ALL_COMBOS_1326):
        assert c0 < c1
        cls = canonical_hand_index(c0, c1)
        assert 0 <= cls < CANONICAL_HAND_COUNT
        assert canonical_hand_index(c1, c0) == cls
        assert int(COMBO_CLASS_INDICES_1326[k]) == cls
        class_counts[cls] += 1

    # Verify exact partition counts: 13 pairs x 6, 78 suited x 4, 78 offsuit x 12
    for idx in range(CANONICAL_HAND_COUNT):
        combos = canonical_hand_combos(idx)
        seen_combos.extend(combos)
        if idx < 13:
            expected_count = 6
        elif idx < 91:
            expected_count = 4
        else:
            expected_count = 12
        assert len(combos) == expected_count
        assert class_counts[idx] == expected_count
        assert float(CANONICAL_BASE_COUNTS_169[idx]) == float(expected_count)
        for a, b in combos:
            assert a < b
            assert canonical_hand_index(a, b) == idx

    assert len(seen_combos) == 1326
    assert set(seen_combos) == set(ALL_COMBOS_1326)

    # Known landmark labels & indices
    aa_idx = canonical_hand_index(card_from_str("As"), card_from_str("Ah"))
    kk_idx = canonical_hand_index(card_from_str("Kd"), card_from_str("Kc"))
    aks_idx = canonical_hand_index(card_from_str("As"), card_from_str("Ks"))
    ako_idx = canonical_hand_index(card_from_str("As"), card_from_str("Kh"))
    assert aa_idx == 12
    assert kk_idx == 11
    assert canonical_hand_label(0) == "22"
    assert canonical_hand_label(aa_idx) == "AA"
    assert canonical_hand_label(13) == "32s"
    assert canonical_hand_label(aks_idx) == "AKs"
    assert canonical_hand_label(91) == "32o"
    assert canonical_hand_label(ako_idx) == "AKo"

    # Boundary validation
    with pytest.raises(ValueError):
        canonical_hand_index(0, 0)
    with pytest.raises(ValueError):
        canonical_hand_index(-1, 5)
    with pytest.raises(IndexError):
        canonical_hand_label(169)
    with pytest.raises(IndexError):
        canonical_hand_combos(-1)


def test_legal_combo_counts_card_removal() -> None:
    base = legal_combo_counts([])
    assert base.shape == (CANONICAL_HAND_COUNT,)
    assert base.dtype == np.float32
    assert float(base.sum()) == 1326.0

    aa_idx = canonical_hand_index(card_from_str("As"), card_from_str("Ah"))
    kk_idx = canonical_hand_index(card_from_str("Ks"), card_from_str("Kh"))
    aks_idx = canonical_hand_index(card_from_str("As"), card_from_str("Ks"))
    ako_idx = canonical_hand_index(card_from_str("As"), card_from_str("Kh"))

    # Holding As, Ah + board Ad leaves only Ac -> AA=0, AKs=1 (AcKc), AKo=3 (AcKs/Kh/Kd)
    known_3a = [card_from_str("As"), card_from_str("Ah"), card_from_str("Ad")]
    counts_3a = legal_combo_counts(known_3a)
    assert counts_3a[aa_idx] == 0.0
    assert counts_3a[aks_idx] == 1.0
    assert counts_3a[ako_idx] == 3.0
    assert counts_3a[kk_idx] == 6.0
    assert float(counts_3a.sum()) == float(math.comb(52 - 3, 2))

    # Holding As, Ah + board 2d leaves Ac, Ad -> AA=1 (AcAd), AKs=2 (AcKc, AdKd), AKo=6
    known_2a_2d = [card_from_str("As"), card_from_str("Ah"), card_from_str("2d")]
    counts_2a_2d = legal_combo_counts(known_2a_2d)
    assert counts_2a_2d[aa_idx] == 1.0
    assert counts_2a_2d[aks_idx] == 2.0
    assert counts_2a_2d[ako_idx] == 6.0
    assert counts_2a_2d[kk_idx] == 6.0
    assert float(counts_2a_2d.sum()) == float(math.comb(52 - 3, 2))
