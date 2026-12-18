"""Fast 5/6/7-card poker hand evaluator and card feature extraction."""

from __future__ import annotations

from typing import Sequence

import numpy as np

RANK_CHARS = "23456789TJQKA"
RANK_NAMES = [
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
    "Jack",
    "Queen",
    "King",
    "Ace",
]
RANK_PLURAL = [
    "Twos",
    "Threes",
    "Fours",
    "Fives",
    "Sixes",
    "Sevens",
    "Eights",
    "Nines",
    "Tens",
    "Jacks",
    "Queens",
    "Kings",
    "Aces",
]
SUIT_CHARS = "cdhs"
SUIT_SYMBOLS = ["♣", "♦", "♥", "♠"]
SUIT_NAMES = ["clubs", "diamonds", "hearts", "spades"]

CATEGORY_NAMES = [
    "High Card",
    "One Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
]

WHEEL_MASK = 0b1000000001111  # A-2-3-4-5


def _build_lookup_tables() -> tuple[list[int], list[int]]:
    straight_high = [-1] * 8192
    top5_packed = [0] * 8192

    for mask in range(8192):
        # Straight detection (high rank 12 down to 4, then wheel=3)
        found = -1
        for hi in range(12, 3, -1):
            window = 0b11111 << (hi - 4)
            if (mask & window) == window:
                found = hi
                break
        if found == -1 and (mask & WHEEL_MASK) == WHEEL_MASK:
            found = 3
        straight_high[mask] = found

        # Pack up to top 5 ranks into 20 bits (4 bits per rank)
        packed = 0
        count = 0
        for r in range(12, -1, -1):
            if (mask >> r) & 1:
                packed = (packed << 4) | r
                count += 1
                if count == 5:
                    break
        if count < 5:
            packed <<= 4 * (5 - count)
        top5_packed[mask] = packed

    return straight_high, top5_packed


STRAIGHT_HIGH, TOP5_PACKED = _build_lookup_tables()


def card_to_str(card: int) -> str:
    """Convert card int 0..51 to compact string like 'As' or 'Td'."""
    return f"{RANK_CHARS[card // 4]}{SUIT_CHARS[card % 4]}"


def card_from_str(text: str) -> int:
    """Parse card string like 'As', 'Td', '2c' to card int 0..51."""
    text = text.strip()
    if len(text) != 2:
        raise ValueError(f"Invalid card string: {text!r}")
    rank = RANK_CHARS.index(text[0].upper())
    suit = SUIT_CHARS.index(text[1].lower())
    return rank * 4 + suit


def card_to_dict(card: int) -> dict[str, object]:
    """Serialize card int 0..51 for JSON API / frontend SVG rendering."""
    rank = card // 4
    suit = card % 4
    return {
        "id": int(card),
        "rank": RANK_CHARS[rank],
        "suit": SUIT_CHARS[suit],
        "symbol": SUIT_SYMBOLS[suit],
        "color": "red" if suit in (1, 2) else "black",
        "label": f"{RANK_CHARS[rank]}{SUIT_CHARS[suit]}",
    }


def evaluate_cards(cards: Sequence[int]) -> int:
    """Evaluate 5, 6, or 7 cards directly in O(N) time.

    Returns an integer `(category << 20) | tiebreakers` where higher is strictly better.
    """
    n = len(cards)
    if n < 5 or n > 7:
        raise ValueError(f"evaluate_cards expects 5..7 cards, got {n}")

    rank_counts = [0] * 13
    suit_counts = [0, 0, 0, 0]
    suit_masks = [0, 0, 0, 0]
    rank_mask = 0

    for c in cards:
        r = c >> 2
        s = c & 3
        rank_counts[r] += 1
        suit_counts[s] += 1
        bit = 1 << r
        suit_masks[s] |= bit
        rank_mask |= bit

    flush_suit = -1
    for s in range(4):
        if suit_counts[s] >= 5:
            flush_suit = s
            break

    if flush_suit != -1:
        sf_high = STRAIGHT_HIGH[suit_masks[flush_suit]]
        if sf_high != -1:
            return (8 << 20) | sf_high

    quads = -1
    trips0 = -1
    trips1 = -1
    pair0 = -1
    pair1 = -1

    for r in range(12, -1, -1):
        cnt = rank_counts[r]
        if cnt == 4:
            quads = r
        elif cnt == 3:
            if trips0 == -1:
                trips0 = r
            else:
                trips1 = r
        elif cnt == 2:
            if pair0 == -1:
                pair0 = r
            elif pair1 == -1:
                pair1 = r

    if quads != -1:
        kicker = 0
        for r in range(12, -1, -1):
            if r != quads and rank_counts[r] > 0:
                kicker = r
                break
        return (7 << 20) | (quads << 16) | (kicker << 12)

    if trips0 != -1 and (trips1 != -1 or pair0 != -1):
        fh_pair = trips1 if trips1 != -1 else pair0
        return (6 << 20) | (trips0 << 16) | (fh_pair << 12)

    if flush_suit != -1:
        return (5 << 20) | TOP5_PACKED[suit_masks[flush_suit]]

    st_high = STRAIGHT_HIGH[rank_mask]
    if st_high != -1:
        return (4 << 20) | st_high

    if trips0 != -1:
        k1 = 0
        k2 = 0
        found_k = 0
        for r in range(12, -1, -1):
            if r != trips0 and rank_counts[r] > 0:
                if found_k == 0:
                    k1 = r
                    found_k = 1
                else:
                    k2 = r
                    break
        return (3 << 20) | (trips0 << 16) | (k1 << 12) | (k2 << 8)

    if pair0 != -1 and pair1 != -1:
        kicker = 0
        for r in range(12, -1, -1):
            if r != pair0 and r != pair1 and rank_counts[r] > 0:
                kicker = r
                break
        return (2 << 20) | (pair0 << 16) | (pair1 << 12) | (kicker << 8)

    if pair0 != -1:
        k1 = 0
        k2 = 0
        k3 = 0
        found_k = 0
        for r in range(12, -1, -1):
            if r != pair0 and rank_counts[r] > 0:
                if found_k == 0:
                    k1 = r
                elif found_k == 1:
                    k2 = r
                else:
                    k3 = r
                    break
                found_k += 1
        return (1 << 20) | (pair0 << 16) | (k1 << 12) | (k2 << 8) | (k3 << 4)

    return TOP5_PACKED[rank_mask]


def hand_description(score: int) -> str:
    """Human-readable hand description from an evaluate_cards score."""
    cat = score >> 20
    r0 = (score >> 16) & 0xF
    r1 = (score >> 12) & 0xF
    if cat == 8:
        hi = score & 0xF
        if hi == 12:
            return "Royal Flush"
        return f"Straight Flush ({RANK_NAMES[hi]} High)"
    if cat == 7:
        return f"Four of a Kind ({RANK_PLURAL[r0]})"
    if cat == 6:
        return f"Full House ({RANK_PLURAL[r0]} full of {RANK_PLURAL[r1]})"
    if cat == 5:
        return f"Flush ({RANK_NAMES[r0]} High)"
    if cat == 4:
        hi = score & 0xF
        return f"Straight ({RANK_NAMES[hi]} High)"
    if cat == 3:
        return f"Three of a Kind ({RANK_PLURAL[r0]})"
    if cat == 2:
        return f"Two Pair ({RANK_PLURAL[r0]} & {RANK_PLURAL[r1]})"
    if cat == 1:
        return f"Pair of {RANK_PLURAL[r0]}"
    return f"High Card ({RANK_NAMES[r0]})"


def extract_card_features(hole: tuple[int, int], board: list[int]) -> np.ndarray:
    """Compute 22 rule-based card/hand features (street, made hand, draws, texture).

    Dimensions (22):
      [0..3]   street one-hot (preflop, flop, turn, river)
      [4..12]  made-hand category one-hot (0..8)
      [13]     normalized sub-rank tiebreaker in [0, 1]
      [14..18] preflop: is_pair, is_suited, is_connected, high_rank/12, low_rank/12
      [19..21] draws & texture: flush_draw, straight_draw, board_paired
    """
    feats = np.zeros(22, dtype=np.float32)

    n_board = len(board)
    street_idx = 0 if n_board == 0 else (1 if n_board == 3 else (2 if n_board == 4 else 3))
    feats[street_idx] = 1.0

    c0, c1 = hole[0], hole[1]
    r0, s0 = c0 >> 2, c0 & 3
    r1, s1 = c1 >> 2, c1 & 3
    hi_r, lo_r = (r0, r1) if r0 >= r1 else (r1, r0)

    feats[14] = 1.0 if r0 == r1 else 0.0
    feats[15] = 1.0 if s0 == s1 else 0.0
    connected = (hi_r - lo_r <= 2 and hi_r != lo_r) or (hi_r == 12 and lo_r <= 1)
    feats[16] = 1.0 if connected else 0.0
    feats[17] = hi_r / 12.0
    feats[18] = lo_r / 12.0

    if n_board == 0:
        cat = 1 if r0 == r1 else 0
        feats[4 + cat] = 1.0
        feats[13] = (hi_r + lo_r) / 24.0
        return feats

    all_cards = [c0, c1, *board]
    score = evaluate_cards(all_cards)
    cat = score >> 20
    feats[4 + cat] = 1.0
    feats[13] = (score & 0xFFFFF) / float(0xFFFFF)

    # Draws only exist before river
    if n_board in (3, 4) and cat < 5:
        suit_counts = [0, 0, 0, 0]
        hero_suits = [0, 0, 0, 0]
        hero_suits[s0] += 1
        hero_suits[s1] += 1
        for c in all_cards:
            suit_counts[c & 3] += 1
        for s in range(4):
            if suit_counts[s] == 4 and hero_suits[s] >= 1:
                feats[19] = 1.0
                break

    if n_board in (3, 4) and cat < 4:
        rank_mask = 0
        for c in all_cards:
            rank_mask |= 1 << (c >> 2)
        # Include Ace as low bit for wheel draws (shift mask left 1 and add Ace at bit 0)
        ext_mask = (rank_mask << 1) | ((rank_mask >> 12) & 1)
        for start in range(10):  # 5-card windows from A-2-3-4-5 (0) to T-J-Q-K-A (9)
            w = (ext_mask >> start) & 0b11111
            if w.bit_count() == 4:
                feats[20] = 1.0
                break

    board_ranks = [0] * 13
    for c in board:
        board_ranks[c >> 2] += 1
    if max(board_ranks) >= 2:
        feats[21] = 1.0

    return feats


def extract_board_relative_features(hole: tuple[int, int], board: list[int]) -> np.ndarray:
    """Compute 12 board-texture and hero-vs-board relationship features.

    Dimensions (12):
      [0] board_max_rank / 12
      [1] board_min_rank / 12
      [2] board_max_suit_count / 5
      [3] board_has_pair
      [4] board_has_trips_or_more
      [5] board_connectedness
      [6] hero_hits_top_pair
      [7] hero_has_overpair
      [8] hero_hits_any_board_rank
      [9] hero_beats_board_only
      [10] hero_holds_nut_flush_blocker
      [11] hero_overcards_count / 2
    """
    feats = np.zeros(12, dtype=np.float32)
    if not board:
        return feats

    board_ranks = [c >> 2 for c in board]
    board_suits = [c & 3 for c in board]
    b_max = max(board_ranks)
    b_min = min(board_ranks)

    rank_counts = [0] * 13
    for r in board_ranks:
        rank_counts[r] += 1
    suit_counts = [0, 0, 0, 0]
    for s in board_suits:
        suit_counts[s] += 1

    max_suit_cnt = max(suit_counts)
    dom_suit = suit_counts.index(max_suit_cnt)

    feats[0] = b_max / 12.0
    feats[1] = b_min / 12.0
    feats[2] = max_suit_cnt / 5.0
    feats[3] = 1.0 if max(rank_counts) >= 2 else 0.0
    feats[4] = 1.0 if max(rank_counts) >= 3 else 0.0

    n_b = len(board_ranks)
    if n_b >= 2:
        conn_pairs = 0
        total_pairs = n_b * (n_b - 1) // 2
        for i in range(n_b):
            for j in range(i + 1, n_b):
                diff = abs(board_ranks[i] - board_ranks[j])
                if 1 <= diff <= 4:
                    conn_pairs += 1
        feats[5] = conn_pairs / float(total_pairs)

    hr0, hs0 = hole[0] >> 2, hole[0] & 3
    hr1, hs1 = hole[1] >> 2, hole[1] & 3

    feats[6] = 1.0 if (hr0 == b_max or hr1 == b_max) else 0.0
    feats[7] = 1.0 if (hr0 == hr1 and hr0 > b_max) else 0.0
    hits_any = (hr0 in board_ranks) or (hr1 in board_ranks)
    feats[8] = 1.0 if hits_any else 0.0

    if n_b == 5:
        hero_score = evaluate_cards([hole[0], hole[1], *board])
        board_score = evaluate_cards(board)
        feats[9] = 1.0 if hero_score > board_score else 0.0
    else:
        feats[9] = 1.0 if (hits_any or hr0 == hr1) else 0.0

    if max_suit_cnt >= 2 and ((hs0 == dom_suit and hr0 >= 11) or (hs1 == dom_suit and hr1 >= 11)):
        feats[10] = 1.0

    overcards = (1 if hr0 > b_max else 0) + (1 if hr1 > b_max else 0)
    feats[11] = overcards / 2.0

    return feats


# ---------------------------------------------------------------------------
# Canonical 169 starting-hand classes and 1,326 2-card combination tables
# ---------------------------------------------------------------------------

CANONICAL_HAND_COUNT = 169
NUM_COMBOS = 1326


def canonical_hand_index(c0: int, c1: int) -> int:
    """Map two distinct card ints (0..51) deterministically to canonical class 0..168.

    Layout:
      0..12   : Pocket pairs (22=0 .. AA=12, 6 combos each)
      13..90  : Suited non-pairs (32s=13 .. AKs=90, 4 combos each)
      91..168 : Offsuit non-pairs (32o=91 .. AKo=168, 12 combos each)
    """
    if c0 == c1 or not (0 <= c0 < 52 and 0 <= c1 < 52):
        raise ValueError(f"Expected two distinct cards in 0..51, got ({c0}, {c1})")
    r0, r1 = c0 >> 2, c1 >> 2
    if r0 == r1:
        return r0
    r_hi, r_lo = (r0, r1) if r0 > r1 else (r1, r0)
    tri_idx = (r_hi * (r_hi - 1)) // 2 + r_lo
    if (c0 & 3) == (c1 & 3):
        return 13 + tri_idx
    return 91 + tri_idx


def _canonical_ranks_suited(idx: int) -> tuple[int, int, bool]:
    """Decode canonical index 0..168 into (r_hi, r_lo, suited)."""
    if not (0 <= idx < CANONICAL_HAND_COUNT):
        raise IndexError(f"Canonical hand index must be in 0..168, got {idx}")
    if idx < 13:
        return idx, idx, False
    if idx < 91:
        rem = idx - 13
        suited = True
    else:
        rem = idx - 91
        suited = False
    for r_hi in range(1, 13):
        base = (r_hi * (r_hi - 1)) // 2
        if rem < base + r_hi:
            return r_hi, rem - base, suited
    raise RuntimeError(f"Unreachable canonical index: {idx}")


def _build_canonical_tables():
    labels: list[str] = [""] * CANONICAL_HAND_COUNT
    combos_by_class: list[list[tuple[int, int]]] = [[] for _ in range(CANONICAL_HAND_COUNT)]
    props = np.zeros((CANONICAL_HAND_COUNT, 16), dtype=np.float32)
    strength = np.zeros(CANONICAL_HAND_COUNT, dtype=np.float32)
    base_counts = np.zeros(CANONICAL_HAND_COUNT, dtype=np.float32)

    # Chen-style monotonic preflop hand strength normalized into [0, 1]
    _rank_pts = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0)

    for idx in range(CANONICAL_HAND_COUNT):
        r_hi, r_lo, suited = _canonical_ranks_suited(idx)
        is_pair = r_hi == r_lo
        if is_pair:
            labels[idx] = f"{RANK_CHARS[r_hi]}{RANK_CHARS[r_lo]}"
            base_counts[idx] = 6.0
        else:
            suffix = "s" if suited else "o"
            labels[idx] = f"{RANK_CHARS[r_hi]}{RANK_CHARS[r_lo]}{suffix}"
            base_counts[idx] = 4.0 if suited else 12.0

        gap = r_hi - r_lo
        is_broadway = r_hi >= 8 and r_lo >= 8
        is_suited_conn = suited and 1 <= gap <= 2
        is_ax = r_hi == 12
        is_kx = r_hi == 11
        is_trash = (not is_pair) and (not suited) and (r_hi <= 7 and gap >= 4 or (r_hi <= 6 and r_lo <= 3))

        # Preflop strength proxy in [0, 1]
        if is_pair:
            score = max(5.0, _rank_pts[r_hi] * 2.0)
        else:
            score = _rank_pts[r_hi]
            if suited:
                score += 2.0
            if gap == 1:
                score += 1.0
            elif gap == 2:
                score += 0.0
            elif gap == 3:
                score -= 1.0
            elif gap == 4:
                score -= 2.0
            elif gap >= 5:
                score -= 4.0
            if gap <= 2 and r_hi < 10:
                score += 1.0
        s_norm = float(np.clip((score + 2.0) / 22.0, 0.05, 1.0))
        strength[idx] = s_norm

        props[idx, 0] = 1.0 if is_pair else 0.0
        props[idx, 1] = 1.0 if suited else 0.0
        props[idx, 2] = 1.0 if is_broadway else 0.0
        props[idx, 3] = 1.0 if is_suited_conn else 0.0
        props[idx, 4] = 1.0 if is_ax else 0.0
        props[idx, 5] = 1.0 if is_kx else 0.0
        props[idx, 6] = 1.0 if is_trash else 0.0
        props[idx, 7] = r_hi / 12.0
        props[idx, 8] = r_lo / 12.0
        props[idx, 9] = gap / 12.0
        props[idx, 10] = 1.0 if (is_pair and r_hi >= 8) else 0.0
        props[idx, 11] = 1.0 if (is_pair and r_hi < 8) else 0.0
        props[idx, 12] = 1.0 if (suited and is_broadway) else 0.0
        props[idx, 13] = 1.0 if ((not suited) and (not is_pair) and is_broadway) else 0.0
        props[idx, 14] = base_counts[idx] / 12.0
        props[idx, 15] = s_norm

    all_combos: list[tuple[int, int]] = []
    combo_c0 = np.empty(NUM_COMBOS, dtype=np.int32)
    combo_c1 = np.empty(NUM_COMBOS, dtype=np.int32)
    combo_class = np.empty(NUM_COMBOS, dtype=np.int32)
    combo_cards_mask = np.zeros((NUM_COMBOS, 52), dtype=bool)
    combo_to_class = np.zeros((NUM_COMBOS, CANONICAL_HAND_COUNT), dtype=np.float32)

    k = 0
    for c0 in range(52):
        for c1 in range(c0 + 1, 52):
            cls = canonical_hand_index(c0, c1)
            all_combos.append((c0, c1))
            combos_by_class[cls].append((c0, c1))
            combo_c0[k] = c0
            combo_c1[k] = c1
            combo_class[k] = cls
            combo_cards_mask[k, c0] = True
            combo_cards_mask[k, c1] = True
            combo_to_class[k, cls] = 1.0
            k += 1

    return (
        tuple(labels),
        tuple(tuple(v) for v in combos_by_class),
        tuple(all_combos),
        combo_c0,
        combo_c1,
        combo_class,
        combo_cards_mask,
        combo_to_class,
        base_counts,
        props,
        strength,
    )


(
    CANONICAL_LABELS_169,
    _CANONICAL_COMBOS_169,
    ALL_COMBOS_1326,
    COMBO_C0_1326,
    COMBO_C1_1326,
    COMBO_CLASS_INDICES_1326,
    COMBO_CARDS_MASK_1326_52,
    COMBO_TO_CLASS_1326_169,
    CANONICAL_BASE_COUNTS_169,
    CANONICAL_PROPS_169,
    CANONICAL_PREFLOP_STRENGTH_169,
) = _build_canonical_tables()


def canonical_hand_label(idx: int) -> str:
    """Return compact label ('AA', 'AKs', '72o', etc.) for canonical class 0..168."""
    if not (0 <= idx < CANONICAL_HAND_COUNT):
        raise IndexError(f"Canonical hand index must be in 0..168, got {idx}")
    return CANONICAL_LABELS_169[idx]


def canonical_hand_combos(idx: int) -> tuple[tuple[int, int], ...]:
    """Return all canonical sorted (c0, c1) combos (c0 < c1) for class 0..168."""
    if not (0 <= idx < CANONICAL_HAND_COUNT):
        raise IndexError(f"Canonical hand index must be in 0..168, got {idx}")
    return _CANONICAL_COMBOS_169[idx]


def legal_combo_counts(known_cards: Sequence[int]) -> np.ndarray:
    """Count surviving unblocked 2-card combos per canonical class (float32[169])."""
    if not known_cards:
        return CANONICAL_BASE_COUNTS_169.copy()
    dead = np.zeros(52, dtype=bool)
    for c in known_cards:
        if 0 <= c < 52:
            dead[c] = True
    alive = ~(dead[COMBO_C0_1326] | dead[COMBO_C1_1326])
    return np.bincount(COMBO_CLASS_INDICES_1326[alive], minlength=CANONICAL_HAND_COUNT).astype(
        np.float32
    )
