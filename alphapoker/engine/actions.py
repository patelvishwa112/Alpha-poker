"""Discrete abstract action space and bet-sizing helpers for No-Limit Hold'em."""

from __future__ import annotations

from enum import IntEnum


class ActionID(IntEnum):
    """9-action abstract betting space for AlphaPoker."""

    FOLD = 0
    CHECK_CALL = 1
    RAISE_33 = 2
    RAISE_50 = 3
    RAISE_75 = 4
    RAISE_100 = 5
    RAISE_150 = 6
    RAISE_250 = 7
    ALL_IN = 8


NUM_ACTIONS = 9

ACTION_NAMES: dict[int, str] = {
    ActionID.FOLD: "Fold",
    ActionID.CHECK_CALL: "Check / Call",
    ActionID.RAISE_33: "Bet / Raise 33% Pot",
    ActionID.RAISE_50: "Bet / Raise 50% Pot",
    ActionID.RAISE_75: "Bet / Raise 75% Pot",
    ActionID.RAISE_100: "Bet / Raise 100% Pot",
    ActionID.RAISE_150: "Bet / Raise 150% Pot",
    ActionID.RAISE_250: "Bet / Raise 250% Pot",
    ActionID.ALL_IN: "All-In",
}

ACTION_SHORT_NAMES: dict[int, str] = {
    ActionID.FOLD: "Fold",
    ActionID.CHECK_CALL: "Call",
    ActionID.RAISE_33: "33%",
    ActionID.RAISE_50: "50%",
    ActionID.RAISE_75: "75%",
    ActionID.RAISE_100: "100%",
    ActionID.RAISE_150: "150%",
    ActionID.RAISE_250: "250%",
    ActionID.ALL_IN: "All-In",
}

POT_FRACTIONS: dict[int, float] = {
    ActionID.RAISE_33: 0.33,
    ActionID.RAISE_50: 0.50,
    ActionID.RAISE_75: 0.75,
    ActionID.RAISE_100: 1.00,
    ActionID.RAISE_150: 1.50,
    ActionID.RAISE_250: 2.50,
}
