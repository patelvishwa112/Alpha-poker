"""Multi-player No-Limit Texas Hold'em casino table engine with session lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .actions import ACTION_SHORT_NAMES, ActionID, NUM_ACTIONS, POT_FRACTIONS
from .cards import (
    CANONICAL_HAND_COUNT,
    COMBO_C0_1326,
    COMBO_C1_1326,
    COMBO_CLASS_INDICES_1326,
    card_to_dict,
    card_to_str,
    evaluate_cards,
    hand_description,
)

STREET_NAMES = ("Preflop", "Flop", "Turn", "River")

DEFAULT_NAMES = [
    "You",
    "VegasViper",
    "MonteCarlo",
    "BellagioBot",
    "MacauShark",
    "AriaAce",
    "WynnWolf",
    "RenoRex",
    "TajTitan",
]


@dataclass
class TableConfig:
    """Configuration for a multi-player casino poker table and session lifecycle."""

    num_seats: int = 6
    small_blind: int = 1
    big_blind: int = 2
    min_buyin_bb: int = 40
    max_buyin_bb: int = 200
    log_uniform_buyin: bool = False
    stop_loss_pct: float = 0.75
    take_profit_pct: float = 2.5
    random_exit_prob: float = 0.04
    rejoin_prob: float = 0.40
    max_hands_per_session: int = 50


@dataclass
class PlayerTableStats:
    """Persistent multi-hand opponent statistics accumulated at the table."""

    hands_played: int = 0
    vpip_cnt: int = 0
    pfr_cnt: int = 0
    agg_actions: int = 0
    passive_actions: int = 0
    folds_to_bet: int = 0
    faced_bet: int = 0
    wtsd: int = 0
    wsd_won: int = 0
    last_action: int = -1

    def clone(self) -> PlayerTableStats:
        return PlayerTableStats(
            hands_played=self.hands_played,
            vpip_cnt=self.vpip_cnt,
            pfr_cnt=self.pfr_cnt,
            agg_actions=self.agg_actions,
            passive_actions=self.passive_actions,
            folds_to_bet=self.folds_to_bet,
            faced_bet=self.faced_bet,
            wtsd=self.wtsd,
            wsd_won=self.wsd_won,
            last_action=self.last_action,
        )

    @property
    def vpip(self) -> float:
        # Smoothed prior: 0.28 over 3 virtual hands
        return (self.vpip_cnt + 0.28 * 3.0) / (self.hands_played + 3.0)

    @property
    def pfr(self) -> float:
        return (self.pfr_cnt + 0.16 * 3.0) / (self.hands_played + 3.0)

    @property
    def aggression_factor(self) -> float:
        return (self.agg_actions + 1.5) / (self.passive_actions + 1.5)

    @property
    def fold_to_bet(self) -> float:
        return (self.folds_to_bet + 1.2) / (self.faced_bet + 3.0)

    @property
    def wsd_rate(self) -> float:
        return (self.wsd_won + 1.0) / (self.wtsd + 2.0)


@dataclass
class SeatState:
    """State of a single seat at the casino table."""

    seat_idx: int
    occupied: bool = False
    player_id: int = 0
    name: str = ""
    agent_type: str = "ai"
    buyin: int = 0
    stack: int = 0
    stats: PlayerTableStats = field(default_factory=PlayerTableStats)

    # Per-hand state
    in_hand: bool = False
    folded: bool = False
    all_in: bool = False
    hole: tuple[int, int] | None = None
    street_bet: int = 0
    total_contrib: int = 0
    acted_this_street: bool = False
    can_reopen: bool = True
    start_stack: int = 0
    hand_delta: int = 0
    did_vpip: bool = False
    did_pfr: bool = False
    last_action_text: str = ""

    def clone(self) -> SeatState:
        return SeatState(
            seat_idx=self.seat_idx,
            occupied=self.occupied,
            player_id=self.player_id,
            name=self.name,
            agent_type=self.agent_type,
            buyin=self.buyin,
            stack=self.stack,
            stats=self.stats.clone(),
            in_hand=self.in_hand,
            folded=self.folded,
            all_in=self.all_in,
            hole=self.hole,
            street_bet=self.street_bet,
            total_contrib=self.total_contrib,
            acted_this_street=self.acted_this_street,
            can_reopen=self.can_reopen,
            start_stack=self.start_stack,
            hand_delta=self.hand_delta,
            did_vpip=self.did_vpip,
            did_pfr=self.did_pfr,
            last_action_text=self.last_action_text,
        )


class PokerTable:
    """Full No-Limit Texas Hold'em casino table supporting multi-hand sessions and ISMCTS."""

    def __init__(self, config: TableConfig | None = None) -> None:
        self.config = config or TableConfig()
        if not (2 <= self.config.num_seats <= 9):
            raise ValueError("num_seats must be between 2 and 9")

        self.seats: list[SeatState] = [SeatState(seat_idx=i) for i in range(self.config.num_seats)]
        self._next_player_id: int = 1
        self.hand_number: int = 0
        self.button_seat: int = -1
        self.sb_seat: int = -1
        self.bb_seat: int = -1

        # Current hand state
        self.deck: list[int] = []
        self.board: list[int] = []
        self.street: int = 0  # 0=Preflop, 1=Flop, 2=Turn, 3=River
        self.pot: int = 0
        self.current_bet: int = 0
        self.min_raise: int = self.config.big_blind
        self.raises_this_street: int = 0
        self.current_seat: int = -1
        self.hand_over: bool = True
        self.went_to_showdown: bool = False
        self.action_history: list[tuple[int, int, int, float, float]] = []
        self.event_log: list[str] = []
        self.showdown_pots: list[dict[str, Any]] = []
        self.winners: list[int] = []
        self.winning_hand_text: str = ""
        self.lifecycle_events: list[str] = []
        self._total_chips_start: int = 0

    def _random_buyin(self, rng: np.random.Generator) -> int:
        bb = self.config.big_blind
        lo = max(2, int(self.config.min_buyin_bb))
        hi = max(lo, int(self.config.max_buyin_bb))
        if self.config.log_uniform_buyin and hi > lo:
            log_val = float(rng.uniform(np.log(lo), np.log(hi)))
            return max(lo, min(hi, int(round(np.exp(log_val))))) * bb
        return int(rng.integers(lo, hi + 1)) * bb

    def _assign_seat(
        self,
        seat_idx: int,
        rng: np.random.Generator,
        name: str | None = None,
        agent_type: str = "ai",
        buyin: int | None = None,
    ) -> None:
        pid = self._next_player_id
        self._next_player_id += 1
        stack = int(buyin) if buyin is not None else self._random_buyin(rng)
        if name is None:
            base = DEFAULT_NAMES[seat_idx % len(DEFAULT_NAMES)]
            name = base if pid <= self.config.num_seats else f"{base} #{pid}"
        self.seats[seat_idx] = SeatState(
            seat_idx=seat_idx,
            occupied=True,
            player_id=pid,
            name=name,
            agent_type=agent_type,
            buyin=stack,
            stack=stack,
            stats=PlayerTableStats(),
        )

    def start_session(
        self,
        rng: np.random.Generator,
        seat_specs: list[dict[str, Any]] | None = None,
    ) -> None:
        """Seat initial players with heterogeneous casino buy-ins."""
        self.hand_number = 0
        self.button_seat = -1
        self.hand_over = True
        self.lifecycle_events = []
        self.event_log = []

        for i in range(self.config.num_seats):
            spec = seat_specs[i] if seat_specs and i < len(seat_specs) else {}
            if spec.get("empty", False):
                self.seats[i] = SeatState(seat_idx=i, occupied=False)
                continue
            self._assign_seat(
                i,
                rng=rng,
                name=spec.get("name"),
                agent_type=spec.get("agent_type", "ai"),
                buyin=spec.get("buyin"),
            )

    def eligible_seats(self) -> list[int]:
        """Seats occupied with enough chips to participate (stack > 0)."""
        return [s.seat_idx for s in self.seats if s.occupied and s.stack > 0]

    def _clockwise_from(self, start_seat: int, candidates: set[int]) -> list[int]:
        n = self.config.num_seats
        ordered: list[int] = []
        for offset in range(1, n + 1):
            idx = (start_seat + offset) % n
            if idx in candidates:
                ordered.append(idx)
        return ordered

    def start_hand(self, rng: np.random.Generator) -> bool:
        """Rotate dealer button, post blinds, shuffle 52-card deck, and deal hole cards."""
        eligible = self.eligible_seats()
        if len(eligible) < 2:
            self.hand_over = True
            self.current_seat = -1
            return False

        self.hand_number += 1
        elig_set = set(eligible)

        # Rotate button clockwise
        if self.button_seat < 0:
            self.button_seat = eligible[0]
        else:
            self.button_seat = self._clockwise_from(self.button_seat, elig_set)[0]

        # Clockwise order starting strictly after button, ending on button
        order = self._clockwise_from(self.button_seat, elig_set)
        if len(order) == 2:
            # Heads-up: Button posts SB and acts first preflop
            self.sb_seat = self.button_seat
            self.bb_seat = order[0]
        else:
            self.sb_seat = order[0]
            self.bb_seat = order[1]

        # Shuffle 52 cards
        deck = rng.permutation(52).tolist()
        self.deck = deck
        self.board = []
        self.street = 0
        self.pot = 0
        self.hand_over = False
        self.went_to_showdown = False
        self.action_history = []
        self.showdown_pots = []
        self.winners = []
        self.winning_hand_text = ""
        self.event_log = [f"--- Hand #{self.hand_number} (BTN: {self.seats[self.button_seat].name}) ---"]

        self._total_chips_start = sum(s.stack for s in self.seats if s.occupied)

        for s in self.seats:
            s.in_hand = s.occupied and s.stack > 0
            s.folded = not s.in_hand
            s.all_in = False
            s.hole = None
            s.street_bet = 0
            s.total_contrib = 0
            s.acted_this_street = False
            s.can_reopen = True
            s.start_stack = s.stack
            s.hand_delta = 0
            s.did_vpip = False
            s.did_pfr = False
            s.last_action_text = ""
            if s.in_hand:
                s.stats.hands_played += 1
                c0 = self.deck.pop()
                c1 = self.deck.pop()
                s.hole = (c0, c1)

        # Post Small Blind & Big Blind
        sb_player = self.seats[self.sb_seat]
        sb_amt = min(sb_player.stack, self.config.small_blind)
        sb_player.stack -= sb_amt
        sb_player.street_bet = sb_amt
        sb_player.total_contrib = sb_amt
        self.pot += sb_amt
        if sb_player.stack == 0:
            sb_player.all_in = True
        sb_player.last_action_text = f"SB {sb_amt}"

        bb_player = self.seats[self.bb_seat]
        bb_amt = min(bb_player.stack, self.config.big_blind)
        bb_player.stack -= bb_amt
        bb_player.street_bet = bb_amt
        bb_player.total_contrib = bb_amt
        self.pot += bb_amt
        if bb_player.stack == 0:
            bb_player.all_in = True
        bb_player.last_action_text = f"BB {bb_amt}"

        self.current_bet = max(sb_amt, bb_amt)
        self.min_raise = self.config.big_blind
        self.raises_this_street = 0
        self.event_log.append(
            f"{sb_player.name} posts SB ${sb_amt}, {bb_player.name} posts BB ${bb_amt}"
        )

        # Determine first preflop actor (or immediate runout if <=1 non-all-in players)
        can_act = {s.seat_idx for s in self.seats if s.in_hand and not s.folded and not s.all_in}
        if len(can_act) <= 1 and all(
            self.seats[idx].street_bet >= self.current_bet for idx in can_act
        ):
            self._runout_to_showdown()
            return True

        # First actor preflop is always clockwise after BB (in heads-up, that is BTN/SB)
        next_actors = self._clockwise_from(self.bb_seat, can_act)
        self.current_seat = next_actors[0] if next_actors else -1
        if self.current_seat == -1:
            self._runout_to_showdown()
        return True

    def to_call(self, seat: int) -> int:
        s = self.seats[seat]
        return max(0, self.current_bet - s.street_bet)

    def legal_action_amounts(self, seat: int) -> dict[int, int]:
        """Return mapping {action_id: total_street_bet_amount} for all legal actions.

        For FOLD, value is 0. For CHECK_CALL, value is additional chips to put in (`pay`).
        For RAISE_33..ALL_IN, value is the resulting `street_bet` (`raise_to`).
        """
        if self.hand_over or seat != self.current_seat:
            return {}
        s = self.seats[seat]
        if not s.in_hand or s.folded or s.all_in:
            return {}

        to_call = self.to_call(seat)
        amounts: dict[int, int] = {}

        if to_call > 0:
            amounts[ActionID.FOLD] = 0

        call_pay = min(to_call, s.stack)
        amounts[ActionID.CHECK_CALL] = call_pay

        # Raises are legal only if player has chips beyond call AND has reopen rights
        if s.stack > to_call and s.can_reopen:
            max_total = s.street_bet + s.stack
            min_total = self.current_bet + self.min_raise
            pot_after_call = self.pot + call_pay

            if max_total < min_total:
                # Stack cannot cover a full min-raise: only ALL_IN is valid
                amounts[ActionID.ALL_IN] = max_total
            else:
                seen_targets: set[int] = set()
                for action_id, frac in POT_FRACTIONS.items():
                    raise_inc = max(self.min_raise, int(round(frac * pot_after_call)))
                    target = self.current_bet + raise_inc
                    if target < min_total:
                        target = min_total
                    if target >= max_total:
                        # Collapses into ALL_IN
                        continue
                    if target not in seen_targets:
                        seen_targets.add(target)
                        amounts[action_id] = target

                amounts[ActionID.ALL_IN] = max_total

        return amounts

    def legal_action_mask(self, seat: int) -> np.ndarray:
        """Return boolean mask of length NUM_ACTIONS (9) for legal abstract actions."""
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        for aid in self.legal_action_amounts(seat):
            mask[aid] = True
        return mask

    def step(
        self,
        action_id: int,
        custom_raise_to: int | None = None,
        record_log: bool = True,
    ) -> dict[str, Any]:
        """Apply an action for `self.current_seat` and advance hand state."""
        if self.hand_over or self.current_seat < 0:
            raise RuntimeError("Cannot step on a finished hand")

        seat = self.current_seat
        s = self.seats[seat]
        amounts = self.legal_action_amounts(seat)

        if custom_raise_to is not None:
            # Validate custom human raise_to
            to_call = self.to_call(seat)
            max_total = s.street_bet + s.stack
            min_total = self.current_bet + self.min_raise
            if s.stack <= to_call or not s.can_reopen:
                raise ValueError("Raise is not legal in current state")
            target_total = int(custom_raise_to)
            if max_total < min_total:
                target_total = max_total
            else:
                target_total = max(min_total, min(max_total, target_total))
            action_id = ActionID.ALL_IN if target_total == max_total else ActionID.RAISE_100
        else:
            if action_id not in amounts:
                # Fallback gracefully if caller picked an illegal action
                if ActionID.CHECK_CALL in amounts:
                    action_id = ActionID.CHECK_CALL
                else:
                    action_id = next(iter(amounts))
            target_total = amounts[action_id]

        to_call = self.to_call(seat)
        bb = max(1, self.config.big_blind)
        pot_before = max(1, self.pot)

        if to_call > 0:
            s.stats.faced_bet += 1

        if action_id == ActionID.FOLD:
            s.folded = True
            s.acted_this_street = True
            s.stats.folds_to_bet += 1
            s.stats.last_action = ActionID.FOLD
            s.last_action_text = "Fold"
            amt_chips = 0
            if record_log:
                self.event_log.append(f"{s.name} folds")

        elif action_id == ActionID.CHECK_CALL:
            pay = target_total
            s.stack -= pay
            s.street_bet += pay
            s.total_contrib += pay
            self.pot += pay
            if s.stack == 0:
                s.all_in = True
            s.acted_this_street = True
            s.stats.last_action = ActionID.CHECK_CALL
            amt_chips = pay
            if pay > 0:
                s.stats.passive_actions += 1
                if self.street == 0 and not s.did_vpip:
                    s.did_vpip = True
                    s.stats.vpip_cnt += 1
                s.last_action_text = f"All-In {s.street_bet}" if s.all_in else f"Call {pay}"
                if record_log:
                    tag = "calls all-in" if s.all_in else "calls"
                    self.event_log.append(f"{s.name} {tag} ${pay}")
            else:
                s.last_action_text = "Check"
                if record_log:
                    self.event_log.append(f"{s.name} checks")

        else:
            # Bet / Raise / All-In
            pay = target_total - s.street_bet
            raise_inc = target_total - self.current_bet
            is_bet_opening = self.current_bet == 0
            s.stack -= pay
            s.street_bet = target_total
            s.total_contrib += pay
            self.pot += pay
            if s.stack == 0:
                s.all_in = True
            s.acted_this_street = True
            s.stats.agg_actions += 1
            s.stats.last_action = int(action_id)
            self.raises_this_street += 1
            amt_chips = pay

            if self.street == 0:
                if not s.did_vpip:
                    s.did_vpip = True
                    s.stats.vpip_cnt += 1
                if not s.did_pfr:
                    s.did_pfr = True
                    s.stats.pfr_cnt += 1

            is_full_raise = raise_inc >= self.min_raise
            if target_total > self.current_bet:
                self.current_bet = target_total
            if is_full_raise:
                self.min_raise = raise_inc
                for other in self.seats:
                    if other.seat_idx != seat and other.in_hand and not other.folded and not other.all_in:
                        other.acted_this_street = False
                        other.can_reopen = True
            elif raise_inc > 0:
                # Short incomplete all-in raise: players who already acted cannot re-open betting
                for other in self.seats:
                    if other.seat_idx != seat and other.in_hand and not other.folded and not other.all_in:
                        if other.acted_this_street:
                            other.can_reopen = False
                        other.acted_this_street = False

            if s.all_in:
                s.last_action_text = f"All-In ${target_total}"
                verb = "shoves all-in to"
            elif is_bet_opening:
                s.last_action_text = f"Bet ${target_total}"
                verb = "bets"
            else:
                s.last_action_text = f"Raise ${target_total}"
                verb = "raises to"
            if record_log:
                self.event_log.append(f"{s.name} {verb} ${target_total}")

        # Compact action tuple for neural observation encoding
        self.action_history.append(
            (
                seat,
                self.street,
                int(action_id),
                amt_chips / float(bb),
                min(3.0, amt_chips / float(pot_before)),
            )
        )

        self._advance_after_action(record_log=record_log)
        return {
            "seat": seat,
            "action_id": int(action_id),
            "action_name": ACTION_SHORT_NAMES.get(int(action_id), str(action_id)),
            "hand_over": self.hand_over,
        }

    def _advance_after_action(self, record_log: bool = True) -> None:
        in_hand_not_folded = [s for s in self.seats if s.in_hand and not s.folded]
        if len(in_hand_not_folded) == 1:
            winner = in_hand_not_folded[0]
            winner.stack += self.pot
            self.winners = [winner.seat_idx]
            self.winning_hand_text = "Uncontested Pot"
            self.showdown_pots = [
                {
                    "pot_index": 0,
                    "amount": self.pot,
                    "winners": [winner.seat_idx],
                    "eligible": [winner.seat_idx],
                    "hand_desc": "Opponents Folded",
                }
            ]
            for s in self.seats:
                if s.in_hand:
                    s.hand_delta = s.stack - s.start_stack
            self.hand_over = True
            self.current_seat = -1
            if record_log:
                self.event_log.append(f"{winner.name} wins ${self.pot} uncontested")
            return

        can_act_seats = [
            s.seat_idx for s in self.seats if s.in_hand and not s.folded and not s.all_in
        ]
        can_act_set = set(can_act_seats)

        # Check if betting round is complete
        round_done = all(
            self.seats[idx].acted_this_street and self.seats[idx].street_bet == self.current_bet
            for idx in can_act_seats
        )

        if not round_done:
            next_list = self._clockwise_from(self.current_seat, can_act_set)
            # Pick first seat that still needs to act
            for idx in next_list:
                st = self.seats[idx]
                if not st.acted_this_street or st.street_bet != self.current_bet:
                    self.current_seat = idx
                    return
            # Fallback if somehow none matched
            self.current_seat = next_list[0]
            return

        # Street betting is complete
        if len(can_act_seats) <= 1:
            # All-in runout to showdown
            self._runout_to_showdown(record_log=record_log)
            return

        if self.street >= 3:
            self._resolve_showdown(record_log=record_log)
            return

        # Advance to next street
        self.street += 1
        if self.street == 1:
            self.board.extend([self.deck.pop(), self.deck.pop(), self.deck.pop()])
        else:
            self.board.append(self.deck.pop())

        for s in self.seats:
            s.street_bet = 0
            s.acted_this_street = False
            s.can_reopen = True
            if s.in_hand and not s.folded and not s.all_in:
                s.last_action_text = ""

        self.current_bet = 0
        self.min_raise = self.config.big_blind
        self.raises_this_street = 0
        if record_log:
            board_str = " ".join(card_to_str(c) for c in self.board)
            self.event_log.append(f"*** {STREET_NAMES[self.street]}: [{board_str}] ***")

        postflop_order = self._clockwise_from(self.button_seat, can_act_set)
        self.current_seat = postflop_order[0]

    def _runout_to_showdown(self, record_log: bool = True) -> None:
        while len(self.board) < 5:
            self.board.append(self.deck.pop())
        self.street = 3
        if record_log:
            board_str = " ".join(card_to_str(c) for c in self.board)
            self.event_log.append(f"*** All-In Runout Board: [{board_str}] ***")
        self._resolve_showdown(record_log=record_log)

    def _resolve_showdown(self, record_log: bool = True) -> None:
        self.went_to_showdown = True
        in_hand_seats = [s for s in self.seats if s.in_hand]
        contenders = [s for s in in_hand_seats if not s.folded]

        scores: dict[int, int] = {}
        for s in contenders:
            s.stats.wtsd += 1
            assert s.hole is not None
            scores[s.seat_idx] = evaluate_cards([s.hole[0], s.hole[1], *self.board])

        levels = sorted({s.total_contrib for s in in_hand_seats if s.total_contrib > 0})
        prev_level = 0
        self.showdown_pots = []
        all_winners: list[int] = []
        main_hand_desc = ""

        for pot_idx, lvl in enumerate(levels):
            slice_amt = lvl - prev_level
            contributors = [s.seat_idx for s in in_hand_seats if s.total_contrib >= lvl]
            pot_slice = slice_amt * len(contributors)
            eligible = [idx for idx in contributors if not self.seats[idx].folded]
            if not eligible:
                eligible = contributors

            if len(eligible) == 1:
                win_list = eligible
                best_desc = "Uncontested Side Pot"
            else:
                best_score = max(scores[idx] for idx in eligible)
                win_list = [idx for idx in eligible if scores[idx] == best_score]
                best_desc = hand_description(best_score)

            if pot_idx == 0:
                main_hand_desc = best_desc

            base_share = pot_slice // len(win_list)
            rem = pot_slice % len(win_list)
            for idx in win_list:
                self.seats[idx].stack += base_share

            if rem > 0:
                odd_order = self._clockwise_from(self.button_seat, set(win_list))
                for idx in odd_order[:rem]:
                    self.seats[idx].stack += 1

            for idx in win_list:
                if idx not in all_winners:
                    all_winners.append(idx)

            self.showdown_pots.append(
                {
                    "pot_index": pot_idx,
                    "amount": pot_slice,
                    "winners": win_list,
                    "eligible": eligible,
                    "hand_desc": best_desc,
                }
            )
            if record_log:
                wnames = ", ".join(self.seats[idx].name for idx in win_list)
                pot_label = "Main Pot" if pot_idx == 0 else f"Side Pot #{pot_idx}"
                self.event_log.append(f"{wnames} wins {pot_label} (${pot_slice}) — {best_desc}")

            prev_level = lvl

        for s in in_hand_seats:
            s.hand_delta = s.stack - s.start_stack
            if not s.folded and s.seat_idx in all_winners:
                s.stats.wsd_won += 1

        self.winners = all_winners
        self.winning_hand_text = main_hand_desc
        self.hand_over = True
        self.current_seat = -1

    def apply_between_hand_lifecycle(
        self,
        rng: np.random.Generator,
        protect_seats: tuple[int, ...] = (),
        seat_agents: dict[int, str] | None = None,
    ) -> list[str]:
        """Enforce casino table exits (bust, stop-loss, take-profit, random) and new arrivals."""
        events: list[str] = []
        bb = self.config.big_blind
        protected = set(protect_seats)

        for s in self.seats:
            if not s.occupied:
                continue
            if s.seat_idx in protected:
                # Auto-rebuy protected seat (e.g. human hero) only if busted
                if s.stack < bb:
                    rebuy = self._random_buyin(rng)
                    s.buyin += rebuy
                    s.stack += rebuy
                    events.append(f"{s.name} rebought ${rebuy} after busting")
                continue

            loss_frac = (s.buyin - s.stack) / float(max(1, s.buyin))
            gain_frac = (s.stack - s.buyin) / float(max(1, s.buyin))

            exit_reason = ""
            if s.stack < bb:
                exit_reason = "busted out"
            elif self.config.stop_loss_pct > 0 and loss_frac >= self.config.stop_loss_pct:
                exit_reason = f"hit {int(loss_frac * 100)}% stop-loss"
            elif self.config.take_profit_pct > 0 and gain_frac >= self.config.take_profit_pct:
                exit_reason = f"cashed out +{int(gain_frac * 100)}% profit"
            elif self.config.random_exit_prob > 0 and float(rng.random()) < self.config.random_exit_prob:
                exit_reason = "left the table"

            if exit_reason:
                events.append(f"{s.name} {exit_reason} (${s.stack})")
                self.seats[s.seat_idx] = SeatState(seat_idx=s.seat_idx, occupied=False)

        # Allow new players to join empty seats
        for s in self.seats:
            if s.occupied:
                continue
            if float(rng.random()) < self.config.rejoin_prob:
                agent_t = seat_agents.get(s.seat_idx, "ai") if seat_agents else "ai"
                self._assign_seat(s.seat_idx, rng=rng, agent_type=agent_t)
                new_s = self.seats[s.seat_idx]
                events.append(f"{new_s.name} sat down at Seat {s.seat_idx + 1} with ${new_s.stack}")

        # Guarantee at least 2 players are seated so play can continue
        occupied_seats = [s.seat_idx for s in self.seats if s.occupied]
        while len(occupied_seats) < 2:
            empties = [s.seat_idx for s in self.seats if not s.occupied]
            if not empties:
                break
            idx = empties[0]
            agent_t = seat_agents.get(idx, "ai") if seat_agents else "ai"
            self._assign_seat(idx, rng=rng, agent_type=agent_t)
            new_s = self.seats[idx]
            events.append(f"{new_s.name} sat down at Seat {idx + 1} with ${new_s.stack}")
            occupied_seats.append(idx)

        self.lifecycle_events = events
        return events

    def clone_for_search(self) -> PokerTable:
        """Create a lightweight clone for ISMCTS simulation (skipping UI log strings)."""
        clone = PokerTable.__new__(PokerTable)
        clone.config = self.config
        clone.seats = [s.clone() for s in self.seats]
        clone._next_player_id = self._next_player_id
        clone.hand_number = self.hand_number
        clone.button_seat = self.button_seat
        clone.sb_seat = self.sb_seat
        clone.bb_seat = self.bb_seat
        clone.deck = self.deck.copy()
        clone.board = self.board.copy()
        clone.street = self.street
        clone.pot = self.pot
        clone.current_bet = self.current_bet
        clone.min_raise = self.min_raise
        clone.raises_this_street = self.raises_this_street
        clone.current_seat = self.current_seat
        clone.hand_over = self.hand_over
        clone.went_to_showdown = self.went_to_showdown
        clone.action_history = self.action_history.copy()
        clone.event_log = []
        clone.showdown_pots = []
        clone.winners = self.winners.copy()
        clone.winning_hand_text = ""
        clone.lifecycle_events = []
        clone._total_chips_start = self._total_chips_start
        return clone

    def determinize(
        self,
        observer_seat: int,
        rng: np.random.Generator,
        opp_ranges: dict[int, np.ndarray] | None = None,
    ) -> PokerTable:
        """Return a search-ready clone with unseen opponent hole cards & deck sampled.

        When `opp_ranges` is provided, samples each active non-folded opponent's
        hole cards without replacement weighted by `(opp_ranges[seat][c] + 1e-5) / rem_class_counts[c]`.
        Never reads any opponent's true hole cards or `self.deck`.
        """
        det = self.clone_for_search()
        obs_seat = det.seats[observer_seat]
        known: set[int] = set(det.board)
        if obs_seat.hole is not None:
            known.add(obs_seat.hole[0])
            known.add(obs_seat.hole[1])

        if opp_ranges is None:
            unseen = np.array([c for c in range(52) if c not in known], dtype=np.int64)
            rng.shuffle(unseen)
            cursor = 0

            for s in det.seats:
                if s.seat_idx == observer_seat:
                    continue
                if s.in_hand and not s.folded:
                    s.hole = (int(unseen[cursor]), int(unseen[cursor + 1]))
                    cursor += 2
                else:
                    s.hole = None

            det.deck = [int(c) for c in unseen[cursor:]]
            return det

        remaining_mask = np.ones(52, dtype=bool)
        for c in known:
            remaining_mask[c] = False

        for s in det.seats:
            if s.seat_idx == observer_seat:
                continue
            if not s.in_hand or s.folded:
                s.hole = None
                continue

            surviving_idx = np.flatnonzero(
                remaining_mask[COMBO_C0_1326] & remaining_mask[COMBO_C1_1326]
            )
            n_surv = len(surviving_idx)
            if n_surv == 0:
                raise RuntimeError("No surviving 2-card combos left during determinize()")

            if s.seat_idx in opp_ranges:
                surv_classes = COMBO_CLASS_INDICES_1326[surviving_idx]
                rem_class_counts = np.bincount(surv_classes, minlength=CANONICAL_HAND_COUNT)
                belief = np.asarray(opp_ranges[s.seat_idx], dtype=np.float64)
                belief = np.nan_to_num(belief, nan=0.0, posinf=0.0, neginf=0.0)
                belief = np.maximum(0.0, belief)
                weights = (belief[surv_classes] + 1e-5) / np.maximum(
                    1, rem_class_counts[surv_classes]
                )
                cdf = np.cumsum(weights)
                total = float(cdf[-1])
                if total > 0.0 and np.isfinite(total):
                    pick = int(np.searchsorted(cdf, float(rng.random()) * total, side="right"))
                    if pick >= n_surv:
                        pick = n_surv - 1
                else:
                    pick = int(rng.integers(0, n_surv))
            else:
                pick = int(rng.integers(0, n_surv))

            combo_idx = int(surviving_idx[pick])
            c0 = int(COMBO_C0_1326[combo_idx])
            c1 = int(COMBO_C1_1326[combo_idx])
            s.hole = (c0, c1)
            remaining_mask[c0] = False
            remaining_mask[c1] = False

        rem_cards = np.flatnonzero(remaining_mask)
        rng.shuffle(rem_cards)
        det.deck = [int(c) for c in rem_cards]
        return det

    def to_dict(self, viewer_seat: int = 0, xray: bool = False) -> dict[str, Any]:
        """Serialize full table state for JSON API and UI rendering."""
        reveal_all = xray or self.hand_over
        seats_out: list[dict[str, Any]] = []
        for s in self.seats:
            show_cards = (
                s.hole is not None
                and s.in_hand
                and (s.seat_idx == viewer_seat or (reveal_all and not s.folded))
            )
            hole_out = (
                [card_to_dict(s.hole[0]), card_to_dict(s.hole[1])]
                if show_cards and s.hole is not None
                else None
            )
            pnl = s.stack - s.buyin if s.occupied else 0
            pnl_pct = (pnl / float(max(1, s.buyin))) if s.occupied else 0.0
            seats_out.append(
                {
                    "seat_idx": s.seat_idx,
                    "occupied": s.occupied,
                    "player_id": s.player_id,
                    "name": s.name,
                    "agent_type": s.agent_type,
                    "buyin": s.buyin,
                    "stack": s.stack,
                    "pnl": pnl,
                    "pnl_pct": round(pnl_pct, 3),
                    "in_hand": s.in_hand,
                    "folded": s.folded,
                    "all_in": s.all_in,
                    "has_cards": s.hole is not None and s.in_hand and not s.folded,
                    "hole": hole_out,
                    "street_bet": s.street_bet,
                    "total_contrib": s.total_contrib,
                    "hand_delta": s.hand_delta,
                    "last_action_text": s.last_action_text,
                    "is_button": s.seat_idx == self.button_seat,
                    "is_sb": s.seat_idx == self.sb_seat,
                    "is_bb": s.seat_idx == self.bb_seat,
                    "is_turn": (not self.hand_over) and (s.seat_idx == self.current_seat),
                    "is_winner": s.seat_idx in self.winners,
                    "stats": {
                        "hands": s.stats.hands_played,
                        "vpip": round(s.stats.vpip, 3),
                        "pfr": round(s.stats.pfr, 3),
                        "af": round(s.stats.aggression_factor, 2),
                        "fold_to_bet": round(s.stats.fold_to_bet, 3),
                    },
                }
            )

        legal_amounts = (
            self.legal_action_amounts(self.current_seat)
            if not self.hand_over and self.current_seat >= 0
            else {}
        )

        # Compute min/max custom raise bounds for UI slider
        raise_bounds = None
        if not self.hand_over and self.current_seat >= 0:
            cs = self.seats[self.current_seat]
            to_call = self.to_call(self.current_seat)
            if cs.stack > to_call and cs.can_reopen:
                max_total = cs.street_bet + cs.stack
                min_total = min(max_total, self.current_bet + self.min_raise)
                raise_bounds = {"min_raise_to": min_total, "max_raise_to": max_total}

        return {
            "hand_number": self.hand_number,
            "street": self.street,
            "street_name": STREET_NAMES[self.street],
            "pot": self.pot,
            "current_bet": self.current_bet,
            "min_raise": self.min_raise,
            "big_blind": self.config.big_blind,
            "small_blind": self.config.small_blind,
            "button_seat": self.button_seat,
            "current_seat": self.current_seat,
            "hand_over": self.hand_over,
            "went_to_showdown": self.went_to_showdown,
            "board": [card_to_dict(c) for c in self.board],
            "seats": seats_out,
            "legal_actions": {str(int(k)): int(v) for k, v in legal_amounts.items()},
            "raise_bounds": raise_bounds,
            "showdown_pots": self.showdown_pots,
            "winners": self.winners,
            "winning_hand_text": self.winning_hand_text,
            "event_log": self.event_log[-40:],
            "lifecycle_events": self.lifecycle_events,
            "config": {
                "num_seats": self.config.num_seats,
                "small_blind": self.config.small_blind,
                "big_blind": self.config.big_blind,
                "stop_loss_pct": self.config.stop_loss_pct,
                "random_exit_prob": self.config.random_exit_prob,
                "rejoin_prob": self.config.rejoin_prob,
            },
        }
