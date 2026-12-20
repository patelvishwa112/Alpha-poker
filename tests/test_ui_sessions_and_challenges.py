"""Black-box acceptance tests for Milestone 1-3: challenges, multi-session XxY accounting,
seat roles, fast-forward, Side Inspector telemetry, backwards compatibility, and <dialog> UI contracts.
"""

from __future__ import annotations

import ast
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from alphapoker.engine.actions import NUM_ACTIONS, ActionID
from alphapoker.mcts.ismcts import MCTSDecision

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

EXPECTED_CHALLENGE_IDS = {
    "all_in_bandit",
    "nit_fortress",
    "mirror_hydra",
    "shark_gauntlet",
    "chaos_carnival",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pick_default_human_action(state: dict[str, Any]) -> dict[str, Any]:
    legal = state.get("legal_actions", {})
    if str(int(ActionID.CHECK_CALL)) in legal:
        return {"action_id": int(ActionID.CHECK_CALL)}
    first_id = int(next(iter(legal.keys())))
    return {"action_id": first_id}


def _play_until_hand_over(
    client: TestClient,
    state: dict[str, Any],
    human_action_fn: Any = None,
    max_steps: int = 250,
) -> dict[str, Any]:
    steps = 0
    while not state["hand_over"]:
        steps += 1
        assert steps <= max_steps, f"Hand exceeded {max_steps} actions without finishing"
        if state.get("waiting_for_human"):
            payload = (
                human_action_fn(state)
                if human_action_fn is not None
                else _pick_default_human_action(state)
            )
            resp = client.post("/api/game/action", json=payload)
            assert resp.status_code == 200, resp.text
            state = resp.json()
        else:
            resp = client.post("/api/game/step")
            assert resp.status_code == 200, resp.text
            state = resp.json()
    return state


def _assert_legal_actions_detail_complete(state: dict[str, Any]) -> None:
    detail = state.get("legal_actions_detail")
    assert isinstance(detail, list) and len(detail) == NUM_ACTIONS
    ids = [item["action_id"] for item in detail]
    assert ids == list(range(NUM_ACTIONS))
    for item in detail:
        assert isinstance(item["name"], str) and item["name"]
        assert isinstance(item["short_name"], str) and item["short_name"]
        assert isinstance(item["legal"], bool)
        assert "amount" in item


def _assert_thought_telemetry(thought: dict[str, Any], expected_role: str | None = None) -> None:
    assert thought is not None
    if expected_role is not None:
        assert thought.get("role") == expected_role
    assert isinstance(thought.get("reasoning_summary"), str)
    assert thought["reasoning_summary"].strip() != ""
    assert "actions" in thought and isinstance(thought["actions"], list)
    for act in thought["actions"]:
        assert "visit_count" in act
        assert isinstance(act["visit_count"], int) and act["visit_count"] >= 0


class _FrontendHTMLInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.dialogs: list[dict[str, str | None]] = []
        self.ids: set[str] = set()
        self.classes: set[str] = set()
        self.forbidden_attrs: list[tuple[str, str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])
        if "class" in attr_map and attr_map["class"]:
            for cls in attr_map["class"].split():
                self.classes.add(cls)
        if attr_map.get("role") == "dialog":
            self.forbidden_attrs.append((tag, "role", attr_map.get("role")))
        if "aria-modal" in attr_map:
            self.forbidden_attrs.append((tag, "aria-modal", attr_map.get("aria-modal")))
        if tag.lower() == "dialog":
            self.dialogs.append(attr_map)


# ---------------------------------------------------------------------------
# 1. Gamified Challenges Endpoint
# ---------------------------------------------------------------------------


def test_get_challenges_returns_all_five_with_metadata() -> None:
    from server.app import app

    client = TestClient(app)
    resp = client.get("/api/challenges")
    assert resp.status_code == 200
    payload = resp.json()
    challenges = payload.get("challenges")
    assert isinstance(challenges, list)
    assert len(challenges) == 5

    by_id = {c["id"]: c for c in challenges}
    assert set(by_id.keys()) == EXPECTED_CHALLENGE_IDS

    for cid, ch in by_id.items():
        assert isinstance(ch["name"], str) and ch["name"]
        assert isinstance(ch["subtitle"], str) and ch["subtitle"]
        assert isinstance(ch["difficulty"], str) and ch["difficulty"]
        assert isinstance(ch["description"], str) and ch["description"]
        assert 2 <= int(ch["recommended_seats"]) <= 8
        assert int(ch["default_buyin_bb"]) >= 2
        assert isinstance(ch["table_overrides"], dict)
        assert isinstance(ch["opponents"], list) and len(ch["opponents"]) >= 1


# ---------------------------------------------------------------------------
# 2. Play Mode: Seat Roles, Trained Rules & Bad Custom Raise HTTP 400
# ---------------------------------------------------------------------------


def test_play_mode_roles_rules_and_bad_custom_raise_returns_400() -> None:
    from server.app import app

    client = TestClient(app)
    r_new = client.post(
        "/api/game/new",
        json={
            "mode": "play",
            "num_seats": 6,
            "lineup": "mixed",
            "small_blind": 5,
            "big_blind": 6,  # must normalize to max(2*5, 6) = 10
            "starting_buyin": 10,  # must normalize to max(2*10, 10) = 20
            "use_mcts": False,
            "seed": 101,
        },
    )
    assert r_new.status_code == 200
    state = r_new.json()

    assert state["mode"] == "play"
    assert state["big_blind"] == 10
    assert state["small_blind"] == 5

    seats = state["seats"]
    assert len(seats) == 6
    assert seats[0]["role"] == "user"
    assert seats[0]["role_label"]
    assert seats[0]["buyin"] == 20

    assert seats[1]["role"] == "model"
    assert seats[1]["role_label"]
    assert seats[1]["buyin"] == 20

    # Any alphapoker seat in mixed lineup must have role="model"; others "npc"
    model_seats = [s for s in seats if s["agent_type"] == "alphapoker"]
    assert len(model_seats) >= 2
    for s in seats[2:]:
        if s["agent_type"] == "alphapoker":
            assert s["role"] == "model"
        else:
            assert s["role"] == "npc"
        assert isinstance(s["role_label"], str) and s["role_label"]
        assert s["rebuys"] == 0

    _assert_legal_actions_detail_complete(state)

    # Calling human action in auto mode returns HTTP 400
    r_auto = client.post(
        "/api/game/new",
        json={"mode": "auto", "auto_category": "npcs", "num_seats": 2, "use_mcts": False, "seed": 11},
    )
    assert r_auto.status_code == 200
    assert client.post("/api/game/action", json={"action_id": 1}).status_code == 400

    # Verify bad custom_raise_to (ValueError in table.step) returns HTTP 400
    # In heads-up 2-BB stacks (buyin=4, SB=1, BB=2), when User calls $1 and Model shoves $4,
    # User faces $2 to_call with stack == 2 (s.stack <= to_call -> raise is illegal).
    found_illegal_raise_spot = False
    for seed in range(1, 45):
        r_hu = client.post(
            "/api/game/new",
            json={
                "mode": "play",
                "num_seats": 2,
                "num_sessions": 1,
                "games_per_session": 2,
                "small_blind": 1,
                "big_blind": 2,
                "starting_buyin": 4,
                "use_mcts": False,
                "seed": seed,
            },
        )
        assert r_hu.status_code == 200
        st = r_hu.json()
        steps = 0
        while not st["hand_over"] and steps < 12:
            steps += 1
            if st["waiting_for_human"]:
                if st.get("raise_bounds") is None:
                    r_bad = client.post(
                        "/api/game/action",
                        json={"action_id": int(ActionID.RAISE_100), "custom_raise_to": 10},
                    )
                    assert r_bad.status_code == 400
                    found_illegal_raise_spot = True
                    break
                st = client.post("/api/game/action", json={"action_id": int(ActionID.CHECK_CALL)}).json()
            else:
                st = client.post("/api/game/step").json()
        if found_illegal_raise_spot:
            break
    assert found_illegal_raise_spot, "Could not reach a human turn with raise_bounds=None to test HTTP 400"


# ---------------------------------------------------------------------------
# 3. Protected-Seat Exact Rebuy & No Phantom Rebuy After Final Hand
# ---------------------------------------------------------------------------


def test_play_mode_protected_rebuy_and_no_phantom_rebuy_at_session_end() -> None:
    from server.app import app

    client = TestClient(app)

    # First, find a seed in 2-BB heads-up play where User shoving All-In gets called on Hand 1
    bust_on_hand1_verified = False
    bust_on_final_hand_verified = False

    for seed in range(1, 50):
        r_new = client.post(
            "/api/game/new",
            json={
                "mode": "play",
                "num_seats": 2,
                "num_sessions": 1,
                "games_per_session": 2,
                "small_blind": 1,
                "big_blind": 2,
                "starting_buyin": 4,
                "use_mcts": False,
                "seed": seed,
            },
        )
        assert r_new.status_code == 200
        st = _play_until_hand_over(
            client,
            r_new.json(),
            human_action_fn=lambda s: (
                {"action_id": int(ActionID.ALL_IN)}
                if str(int(ActionID.ALL_IN)) in s["legal_actions"]
                else _pick_default_human_action(s)
            ),
        )
        busted_idx = [i for i in (0, 1) if st["seats"][i]["stack"] < st["big_blind"]]
        if len(busted_idx) == 1:
            busted = busted_idx[0]
            other = 1 - busted
            # Mid-session advance -> exact rebuy of starting_buyin (4)
            r_next = client.post("/api/game/next_hand")
            assert r_next.status_code == 200
            st2 = r_next.json()
            assert st2["seats"][busted]["rebuys"] == 1
            assert st2["seats"][busted]["buyin"] == 8
            assert st2["seats"][busted]["stack"] + st2["seats"][busted]["street_bet"] == 4
            assert st2["seats"][other]["rebuys"] == 0
            assert st2["seats"][other]["buyin"] == 4
            bust_on_hand1_verified = True

            # Play final hand (Hand 2) all-in too and verify no phantom rebuy if someone busts
            st2_end = _play_until_hand_over(
                client,
                st2,
                human_action_fn=lambda s: (
                    {"action_id": int(ActionID.ALL_IN)}
                    if str(int(ActionID.ALL_IN)) in s["legal_actions"]
                    else _pick_default_human_action(s)
                ),
            )
            assert st2_end["series_summary"]["session_over"] is True
            busted_final = [i for i in (0, 1) if st2_end["seats"][i]["stack"] == 0]
            if len(busted_final) == 1:
                bf = busted_final[0]
                expected_rebuys = 1 if bf == busted else 0
                assert st2_end["seats"][bf]["rebuys"] == expected_rebuys
                assert st2_end["seats"][bf]["stack"] == 0
                hist = st2_end["series_summary"]["session_history"][0]
                if bf == 0:
                    assert hist["user_end_stack"] == 0
                    assert hist["user_rebuys"] == expected_rebuys
                else:
                    assert hist["model_end_stack"] == 0
                    assert hist["model_rebuys"] == expected_rebuys
                bust_on_final_hand_verified = True
                break

    assert bust_on_hand1_verified, "Expected a protected-seat bust & exact rebuy on Hand 1"
    assert bust_on_final_hand_verified, "Expected a final-hand bust check with no phantom rebuy"


# ---------------------------------------------------------------------------
# 4. Play Mode: Multi-Session X x Y Flow, Navigation & Cumulative Accounting
# ---------------------------------------------------------------------------


def test_play_mode_multi_session_accounting_navigation_and_winner() -> None:
    from server.app import app

    client = TestClient(app)
    num_sessions = 2
    games_per_session = 3
    starting_buyin = 200
    big_blind = 2

    state = client.post(
        "/api/game/new",
        json={
            "mode": "play",
            "num_seats": 4,
            "lineup": "mixed",
            "num_sessions": num_sessions,
            "games_per_session": games_per_session,
            "small_blind": 1,
            "big_blind": big_blind,
            "starting_buyin": starting_buyin,
            "use_mcts": False,
            "seed": 303,
        },
    ).json()

    # Session 1: play 3 games
    for g in range(games_per_session):
        state = _play_until_hand_over(client, state)
        ss = state["series_summary"]
        assert ss["current_session"] == 1
        assert ss["completed_games_in_session"] == g + 1
        if g < games_per_session - 1:
            assert ss["session_over"] is False
            r_nh = client.post("/api/game/next_hand")
            assert r_nh.status_code == 200
            state = r_nh.json()

    ss1 = state["series_summary"]
    assert ss1["session_over"] is True
    assert ss1["series_over"] is False
    assert len(ss1["session_history"]) == 1

    # Default auto_advance=False must reject next_hand at session boundary
    assert client.post("/api/game/next_hand").status_code == 400

    # Explicit next_session starts Session 2 Game 1
    r_ns = client.post("/api/game/next_session")
    assert r_ns.status_code == 200
    state = r_ns.json()
    ss_mid = state["series_summary"]
    assert ss_mid["current_session"] == 2
    assert ss_mid["completed_games_in_session"] == 0
    assert ss_mid["session_over"] is False
    assert state["seats"][0]["buyin"] == starting_buyin
    assert state["seats"][0]["rebuys"] == 0
    assert state["seats"][1]["buyin"] == starting_buyin
    assert state["seats"][1]["rebuys"] == 0

    # Session 2: play 3 games
    for g in range(games_per_session):
        state = _play_until_hand_over(client, state)
        if g < games_per_session - 1:
            state = client.post("/api/game/next_hand").json()

    ss_end = state["series_summary"]
    assert ss_end["session_over"] is True
    assert ss_end["series_over"] is True
    assert len(ss_end["session_history"]) == num_sessions

    # Series complete -> both next_hand and next_session must return 400
    assert client.post("/api/game/next_hand").status_code == 400
    assert client.post("/api/game/next_hand?auto_advance=true").status_code == 400
    assert client.post("/api/game/next_session").status_code == 400

    # Verify exact cumulative budget & P&L formulas
    for key_prefix, summary_key in (("user", "user"), ("model", "model")):
        rec = ss_end[summary_key]
        hist_start = sum(h[f"{key_prefix}_start_budget"] for h in ss_end["session_history"])
        hist_end = sum(h[f"{key_prefix}_end_stack"] for h in ss_end["session_history"])
        hist_pnl = sum(h[f"{key_prefix}_pnl_usd"] for h in ss_end["session_history"])
        assert rec["starting_budget"] == hist_start
        assert rec["current_budget"] == hist_end
        assert rec["net_pnl_usd"] == rec["current_budget"] - rec["starting_budget"]
        assert rec["net_pnl_usd"] == hist_pnl
        assert rec["net_pnl_bb"] == pytest.approx(round(rec["net_pnl_usd"] / big_blind, 2))
        assert rec["roi_pct"] == pytest.approx(
            round(100.0 * rec["net_pnl_usd"] / max(1, rec["starting_budget"]), 2)
        )

    u_pnl = ss_end["user"]["net_pnl_usd"]
    m_pnl = ss_end["model"]["net_pnl_usd"]
    expected_winner = "user" if u_pnl > m_pnl else ("model" if m_pnl > u_pnl else "tie")
    assert ss_end["series_winner"] == expected_winner

    # Verify auto_advance=True on next_hand transitions seamlessly at session boundary
    st_auto = client.post(
        "/api/game/new",
        json={
            "mode": "play",
            "num_seats": 2,
            "num_sessions": 2,
            "games_per_session": 1,
            "use_mcts": False,
            "seed": 304,
        },
    ).json()
    st_auto = _play_until_hand_over(client, st_auto)
    assert st_auto["series_summary"]["session_over"] is True
    r_adv = client.post("/api/game/next_hand?auto_advance=true")
    assert r_adv.status_code == 200
    assert r_adv.json()["series_summary"]["current_session"] == 2
    assert r_adv.json()["series_summary"]["session_over"] is False

    # Calling next_session mid-session must return 400
    assert client.post("/api/game/next_session").status_code == 400


# ---------------------------------------------------------------------------
# 5. Auto Mode Categories, Challenge Presets & Fast-Forward
# ---------------------------------------------------------------------------


def test_auto_mode_categories_challenges_and_fast_forward() -> None:
    from server.app import app

    client = TestClient(app)

    # fast_forward must return 400 in play mode
    client.post(
        "/api/game/new",
        json={"mode": "play", "num_seats": 2, "use_mcts": False, "seed": 501},
    )
    assert client.post("/api/game/fast_forward", json={"scope": "session"}).status_code == 400

    # auto + self
    st_self = client.post(
        "/api/game/new",
        json={
            "mode": "auto",
            "auto_category": "self",
            "num_seats": 4,
            "num_sessions": 1,
            "games_per_session": 2,
            "use_mcts": False,
            "seed": 502,
        },
    ).json()
    assert st_self["seats"][0]["role"] == "model"
    for s in st_self["seats"][1:]:
        assert s["role"] == "model"
        assert s["role_label"] == "AI Clone"

    # auto + npcs
    st_npcs = client.post(
        "/api/game/new",
        json={
            "mode": "auto",
            "auto_category": "npcs",
            "num_seats": 4,
            "num_sessions": 1,
            "games_per_session": 2,
            "use_mcts": False,
            "seed": 503,
        },
    ).json()
    assert st_npcs["seats"][0]["role"] == "model"
    for s in st_npcs["seats"][1:]:
        assert s["role"] == "npc"

    # auto + gamified across all 5 challenges + preset override behavior
    for cid in sorted(EXPECTED_CHALLENGE_IDS):
        st_gam = client.post(
            "/api/game/new",
            json={
                "mode": "auto",
                "auto_category": "gamified",
                "challenge_id": cid,
                "use_challenge_preset": True,
                "num_seats": 4,
                "num_sessions": 1,
                "games_per_session": 2,
                "use_mcts": False,
                "seed": 504,
            },
        ).json()
        assert st_gam["seats"][0]["role"] == "model"
        for s in st_gam["seats"][1:]:
            assert s["role"] == "gamified"

    # Challenge preset overrides table_overrides when use_challenge_preset=True, skips when False
    st_chaos_preset = client.post(
        "/api/game/new",
        json={
            "mode": "auto",
            "auto_category": "gamified",
            "challenge_id": "chaos_carnival",
            "use_challenge_preset": True,
            "num_seats": 4,
            "small_blind": 5,
            "big_blind": 10,
            "starting_buyin": 1500,
            "use_mcts": False,
            "seed": 505,
        },
    ).json()
    assert st_chaos_preset["small_blind"] == 5
    assert st_chaos_preset["big_blind"] == 10
    assert st_chaos_preset["seats"][0]["buyin"] == 1500
    assert st_chaos_preset["config"]["stop_loss_pct"] == pytest.approx(0.85)

    st_chaos_custom = client.post(
        "/api/game/new",
        json={
            "mode": "auto",
            "auto_category": "gamified",
            "challenge_id": "chaos_carnival",
            "use_challenge_preset": False,
            "stop_loss_pct": 0.5,
            "num_seats": 4,
            "use_mcts": False,
            "seed": 506,
        },
    ).json()
    assert st_chaos_custom["config"]["stop_loss_pct"] == pytest.approx(0.5)

    # fast_forward scope="session" and scope="series" with <= 15 hands and use_mcts=True -> mcts_full
    client.post(
        "/api/game/new",
        json={
            "mode": "auto",
            "auto_category": "gamified",
            "challenge_id": "all_in_bandit",
            "num_seats": 3,
            "num_sessions": 2,
            "games_per_session": 3,
            "use_mcts": True,
            "mcts_determinizations": 2,
            "mcts_sims_per_det": 4,
            "seed": 507,
        },
    )
    r_ff_sess = client.post("/api/game/fast_forward", json={"scope": "session"})
    assert r_ff_sess.status_code == 200
    st_s1 = r_ff_sess.json()
    assert st_s1["fast_forward_mode"] == "mcts_full"
    assert st_s1["series_summary"]["session_over"] is True
    assert st_s1["series_summary"]["series_over"] is False
    assert st_s1["series_summary"]["completed_games_in_session"] == 3

    r_ff_ser = client.post("/api/game/fast_forward", json={"scope": "series"})
    assert r_ff_ser.status_code == 200
    st_s2 = r_ff_ser.json()
    assert st_s2["series_summary"]["series_over"] is True
    assert len(st_s2["series_summary"]["session_history"]) == 2
    assert st_s2["series_summary"]["series_winner"] in {"model", "opponent", "tie"}

    # fast_forward > 15 hands with use_mcts=True -> hybrid_neural_bulk, fast latency & MCTS telemetry
    client.post(
        "/api/game/new",
        json={
            "mode": "auto",
            "auto_category": "npcs",
            "num_seats": 4,
            "num_sessions": 2,
            "games_per_session": 12,  # 24 hands > 15
            "use_mcts": True,
            "mcts_determinizations": 2,
            "mcts_sims_per_det": 4,
            "seed": 508,
        },
    )
    t0 = time.perf_counter()
    r_ff_bulk = client.post("/api/game/fast_forward", json={"scope": "series"})
    elapsed = time.perf_counter() - t0
    assert r_ff_bulk.status_code == 200
    st_bulk = r_ff_bulk.json()
    assert elapsed < 15.0, f"Hybrid fast_forward took too long: {elapsed:.2f}s"
    assert st_bulk["fast_forward_mode"] == "hybrid_neural_bulk"
    assert st_bulk["series_summary"]["series_over"] is True
    assert len(st_bulk["series_summary"]["session_history"]) == 2
    _assert_thought_telemetry(st_bulk["last_model_thought"], expected_role="model")
    assert st_bulk["last_model_thought"]["determinizations"] >= 1
    assert st_bulk["last_model_thought"]["simulations"] >= 1

    # fast_forward with use_mcts=False -> neural
    client.post(
        "/api/game/new",
        json={
            "mode": "auto",
            "auto_category": "self",
            "num_seats": 2,
            "num_sessions": 1,
            "games_per_session": 4,
            "use_mcts": False,
            "seed": 509,
        },
    )
    st_neural = client.post("/api/game/fast_forward", json={"scope": "series"}).json()
    assert st_neural["fast_forward_mode"] == "neural"


# ---------------------------------------------------------------------------
# 6. Mid-Session & Cross-Session Opponent P&L Ledger & Winner
# ---------------------------------------------------------------------------


def test_auto_mode_opponent_pnl_accounting_across_exits_and_sessions() -> None:
    from server.app import app

    client = TestClient(app)
    client.post(
        "/api/game/new",
        json={
            "mode": "auto",
            "auto_category": "gamified",
            "challenge_id": "all_in_bandit",
            "use_challenge_preset": False,
            "num_seats": 4,
            "num_sessions": 2,
            "games_per_session": 10,
            "small_blind": 1,
            "big_blind": 2,
            "starting_buyin": 100,
            "min_buyin_bb": 25,
            "max_buyin_bb": 75,
            "stop_loss_pct": 0.25,
            "random_exit_prob": 0.25,
            "rejoin_prob": 0.85,
            "use_mcts": False,
            "seed": 909,
        },
    )
    st = client.post("/api/game/fast_forward", json={"scope": "series"}).json()
    ss = st["series_summary"]
    assert ss["series_over"] is True
    assert len(ss["session_history"]) == 2
    assert ss["series_winner"] in {"model", "opponent", "tie"}

    m_rec = ss["model"]
    assert m_rec["net_pnl_usd"] == m_rec["current_budget"] - m_rec["starting_budget"]
    assert m_rec["net_pnl_usd"] == sum(h["model_pnl_usd"] for h in ss["session_history"])

    top_opp = ss["top_opponent"]
    assert isinstance(top_opp["name"], str) and top_opp["name"]
    expected_winner = (
        "model"
        if m_rec["net_pnl_usd"] > top_opp["net_pnl_usd"]
        else ("opponent" if top_opp["net_pnl_usd"] > m_rec["net_pnl_usd"] else "tie")
    )
    assert ss["series_winner"] == expected_winner


# ---------------------------------------------------------------------------
# 7. Side Inspector Telemetry: last_model_thought Isolation & Coach
# ---------------------------------------------------------------------------


def test_side_inspector_last_model_thought_isolation_and_coach() -> None:
    from server.app import app

    client = TestClient(app)
    state = client.post(
        "/api/game/new",
        json={
            "mode": "play",
            "num_seats": 4,
            "lineup": "mixed",
            "use_mcts": True,
            "mcts_determinizations": 2,
            "mcts_sims_per_det": 4,
            "seed": 404,
        },
    ).json()

    _assert_legal_actions_detail_complete(state)

    saw_model_turn = False
    saw_npc_after_model = False
    saved_model_thought: dict[str, Any] | None = None

    for _ in range(4):
        if state["hand_over"]:
            state = client.post("/api/game/next_hand").json()
        steps = 0
        while not state["hand_over"] and steps < 50:
            steps += 1
            if state["waiting_for_human"]:
                _assert_legal_actions_detail_complete(state)
                r_coach = client.post("/api/game/coach")
                assert r_coach.status_code == 200
                coach_thought = r_coach.json()
                _assert_thought_telemetry(coach_thought)
                state = client.post("/api/game/action", json=_pick_default_human_action(state)).json()
                # Coach updates last_model_thought per spec
                assert state["last_model_thought"] == coach_thought
                saved_model_thought = state["last_model_thought"]
            else:
                acting_idx = state["current_seat"]
                acting_role = state["seats"][acting_idx]["role"]
                state = client.post("/api/game/step").json()
                if acting_role == "model":
                    saw_model_turn = True
                    saved_model_thought = state["last_model_thought"]
                    _assert_thought_telemetry(saved_model_thought, expected_role="model")
                    assert state["last_actor_thought"]["role"] == "model"
                    assert state["last_ai_thought"] == saved_model_thought
                elif acting_role == "npc" and saw_model_turn:
                    saw_npc_after_model = True
                    assert state["last_actor_thought"]["role"] == "npc"
                    _assert_thought_telemetry(state["last_actor_thought"], expected_role="npc")
                    # Model thought must NOT be overwritten by NPC turn
                    assert state["last_model_thought"] == saved_model_thought
                    assert state["last_ai_thought"] == saved_model_thought
        if saw_model_turn and saw_npc_after_model:
            break

    assert saw_model_turn and saw_npc_after_model, (
        "Expected both model and subsequent NPC turns to verify last_model_thought isolation"
    )


# ---------------------------------------------------------------------------
# 8. Backwards Compatibility & AST Pure Self-Play Isolation
# ---------------------------------------------------------------------------


def test_legacy_spectate_and_mcts_decision_backwards_compatibility() -> None:
    from server.app import app

    client = TestClient(app)
    r_spec = client.post(
        "/api/game/new",
        json={"mode": "spectate", "num_seats": 4, "use_mcts": False},
    )
    assert r_spec.status_code == 200
    st = r_spec.json()
    assert st["mode"] == "spectate"
    assert len(st["seats"]) == 4

    # MCTSDecision.to_dict() backwards compatibility + edge cases (visit_counts=None, determinizations=0)
    raw = np.full(NUM_ACTIONS, 1.0 / NUM_ACTIONS, dtype=np.float32)
    mcts_p = np.full(NUM_ACTIONS, 1.0 / NUM_ACTIONS, dtype=np.float32)
    q_vals = np.zeros(NUM_ACTIONS, dtype=np.float32)

    dec_none = MCTSDecision(
        action=int(ActionID.CHECK_CALL),
        mcts_policy=mcts_p,
        raw_policy=raw,
        q_values_bb=q_vals,
        win_prob=0.5,
        value_bb=0.0,
        simulations=0,
        determinizations=0,
        think_ms=1.2,
        opp_beliefs=[],
        visit_counts=None,
    )
    d1 = dec_none.to_dict(legal_amounts={0: 0, 1: 2}, model_stage="Test")
    expected_keys = {
        "action",
        "action_name",
        "win_prob",
        "value_bb",
        "simulations",
        "determinizations",
        "think_ms",
        "model_stage",
        "actions",
        "opp_beliefs",
        "reasoning_summary",
    }
    assert expected_keys.issubset(set(d1.keys()))
    assert isinstance(d1["reasoning_summary"], str) and d1["reasoning_summary"]
    assert all(a["visit_count"] == 0 for a in d1["actions"])

    visits = np.arange(NUM_ACTIONS, dtype=np.int32) * 3
    dec_visits = MCTSDecision(
        action=int(ActionID.RAISE_50),
        mcts_policy=mcts_p,
        raw_policy=raw,
        q_values_bb=q_vals,
        win_prob=0.62,
        value_bb=3.4,
        simulations=24,
        determinizations=4,
        think_ms=8.5,
        opp_beliefs=[],
        visit_counts=visits,
    )
    d2 = dec_visits.to_dict(legal_amounts={1: 2, 3: 6}, model_stage="Test")
    by_aid = {a["action_id"]: a for a in d2["actions"]}
    assert by_aid[1]["visit_count"] == 3
    assert by_aid[3]["visit_count"] == 9

    # Pure self-play AST audit: core training/model/mcts/engine modules must never import challenges
    core_files = [
        ROOT_DIR / "alphapoker" / "training" / "trainer.py",
        ROOT_DIR / "alphapoker" / "training" / "train.py",
        ROOT_DIR / "alphapoker" / "training" / "train_goal.py",
        *sorted((ROOT_DIR / "alphapoker" / "model").glob("*.py")),
        *sorted((ROOT_DIR / "alphapoker" / "mcts").glob("*.py")),
        *sorted((ROOT_DIR / "alphapoker" / "engine").glob("*.py")),
    ]
    for path in core_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[-1] != "challenges", f"challenges imported in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.endswith(".challenges") and mod != "challenges", (
                    f"challenges imported in {path}"
                )


# ---------------------------------------------------------------------------
# 9. Frontend Native <dialog> & Streamlined UI Contracts
# ---------------------------------------------------------------------------


def test_frontend_dialog_and_minimal_ui_contracts() -> None:
    from server.app import app

    client = TestClient(app)
    r_html = client.get("/")
    r_css = client.get("/static/styles.css")
    r_js = client.get("/static/app.js")
    assert r_html.status_code == 200
    assert r_css.status_code == 200
    assert r_js.status_code == 200

    html_src = r_html.text
    css_src = r_css.text
    js_src = r_js.text

    inspector = _FrontendHTMLInspector()
    inspector.feed(html_src)

    assert not inspector.forbidden_attrs, (
        f"Native <dialog> must not use role='dialog' or aria-modal: {inspector.forbidden_attrs}"
    )

    dialog_ids = {d.get("id") for d in inspector.dialogs}
    assert {"setup-dialog", "results-dialog", "rules-dialog"}.issubset(dialog_ids)
    for d in inspector.dialogs:
        if d.get("id") in {"setup-dialog", "results-dialog", "rules-dialog"}:
            assert d.get("closedby") == "any", f"Missing closedby='any' on dialog {d.get('id')}"

    assert "poker-felt" in inspector.ids
    assert "casino-layout" in inspector.classes
    assert "table-stage" in inspector.classes
    assert "inspector-sidebar" in inspector.classes

    # CSS modal/backdrop rules and no html/body scroll locking
    assert "dialog:modal" in css_src
    assert "dialog::backdrop" in css_src
    assert "dialog[open]" in css_src
    assert "overscroll-behavior: contain" in css_src

    # Ensure no unconditional `dialog { ... display:` outside dialog[open]
    unconditional_dialog = re.findall(r"(?:^|\})\s*dialog\s*\{([^}]*)\}", css_src, flags=re.MULTILINE)
    for block in unconditional_dialog:
        assert "display:" not in block, "Do not set unconditional display on dialog; scope to dialog[open]"

    html_body_blocks = re.findall(r"(?:^|\})\s*(?:html|body|html,\s*body)\s*\{([^}]*)\}", css_src)
    for block in html_body_blocks:
        assert "position: fixed" not in block
        assert "overflow: hidden" not in block

    # JS native <dialog> & endpoint integration checks
    assert ".showModal(" in js_src
    assert "returnValue" in js_src
    assert "closedBy" in js_src and "pointerdown" in js_src and "pointerup" in js_src
    assert 'role="dialog"' not in js_src and "aria-modal" not in js_src
    assert "/api/challenges" in js_src
    assert "/api/game/next_session" in js_src
    assert "/api/game/fast_forward" in js_src

    # Regression: gatherSetupPayload strips gamified fields in play mode, and requestBusy/error banner guard requests
    gather_match = re.search(
        r"function gatherSetupPayload\([^)]*\)\s*\{([\s\S]*?)\n  \}",
        js_src,
    )
    assert gather_match is not None
    gather_body = gather_match.group(1)
    assert "isAutoMode(targetMode)" in gather_body
    assert "autoCategory" in gather_body
    assert "challengeId" in gather_body
    assert "useChallengePreset" in gather_body

    assert "let requestBusy" in js_src
    assert "function showErrorBanner" in js_src
    assert js_src.count("showErrorBanner(") >= 4
    assert "catch (err)" in js_src


# ---------------------------------------------------------------------------
# 10. Gate 2 Regressions: Play-Mode Challenge Isolation & Fast-Forward Thought
# ---------------------------------------------------------------------------


def test_play_mode_ignores_gamified_challenge_fields() -> None:
    from server.app import app

    client = TestClient(app)
    r_new = client.post(
        "/api/game/new",
        json={
            "mode": "play",
            "auto_category": "gamified",
            "challenge_id": "shark_gauntlet",
            "use_challenge_preset": True,
            "lineup": "mixed",
            "num_seats": 4,
            "small_blind": 1,
            "big_blind": 2,
            "use_mcts": False,
            "seed": 77,
        },
    )
    assert r_new.status_code == 200
    st = r_new.json()

    assert st["mode"] == "play"
    assert st["auto_category"] == "npcs"
    assert st["challenge_id"] is None
    assert st["challenge_name"] is None
    assert st["lineup"] == "mixed"

    # Must NOT apply shark_gauntlet's 150 BB default buy-in or stop_loss_pct=0.0 override
    assert st["series_summary"]["starting_buyin"] == 200
    assert st["seats"][0]["buyin"] == 200
    assert st["seats"][1]["buyin"] == 200
    assert st["config"]["stop_loss_pct"] == pytest.approx(0.75)

    for s in st["seats"]:
        assert s["role"] != "gamified"


def test_fast_forward_uncontested_final_hand_preserves_mcts_model_thought() -> None:
    from server.app import app

    client = TestClient(app)
    r_new = client.post(
        "/api/game/new",
        json={
            "mode": "auto",
            "auto_category": "gamified",
            "challenge_id": "nit_fortress",
            "num_seats": 2,
            "num_sessions": 1,
            "games_per_session": 6,
            "use_mcts": True,
            "mcts_determinizations": 2,
            "mcts_sims_per_det": 4,
            "seed": 1,
        },
    )
    assert r_new.status_code == 200

    r_ff = client.post("/api/game/fast_forward", json={"scope": "series"})
    assert r_ff.status_code == 200
    st = r_ff.json()

    assert st["series_summary"]["series_over"] is True
    assert st["last_model_thought"] is not None
    _assert_thought_telemetry(st["last_model_thought"], expected_role="model")
    assert st["last_model_thought"]["determinizations"] >= 1
