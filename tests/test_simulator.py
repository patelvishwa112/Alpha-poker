"""Tests for the configurable multi-session & game-by-game profit simulator and API."""

from __future__ import annotations

import threading
import time

from fastapi.testclient import TestClient

from alphapoker.model.network import PokerAlphaNet
from alphapoker.training.simulator import SimulationConfig, run_profit_simulation


def test_profit_simulation_accounting_and_logs() -> None:
    """Verify exact chip/dollar accounting, session & game logs, and summary consistency."""
    model = PokerAlphaNet()
    model.eval()
    cfg = SimulationConfig(
        num_sessions=4,
        games_per_session=15,
        num_seats=6,
        small_blind=1,
        big_blind=2,
        hero_buyin=200,
        opp_min_buyin_bb=40,
        opp_max_buyin_bb=200,
        opponent_mix="realistic_casino",
        hero_auto_rebuy=True,
        use_mcts=False,
        seed=12345,
    )
    res = run_profit_simulation(model, cfg)
    summary = res["summary"]
    sessions = res["sessions"]
    games_map = res["session_games_map"]

    assert summary["completed_sessions"] == 4
    assert len(sessions) == 4
    assert summary["total_games"] > 0

    total_net = 0.0
    for s in sessions:
        assert abs((s["end_stack"] - s["capital_risked"]) - s["net_profit_usd"]) < 1e-6
        assert s["games_played"] == len(games_map[s["session"]])
        total_net += s["net_profit_usd"]

    assert abs(total_net - summary["total_profit_usd"]) < 0.05
    assert summary["max_drawdown_usd"] >= 0.0
    assert 0.0 <= summary["positive_sessions_pct"] <= 1.0
    assert summary["verdict"]["rating"] in {
        "CONSISTENTLY PROFITABLE",
        "PROFITABLE",
        "PROFITABLE (HIGH VARIANCE)",
        "BREAK-EVEN / SWINGY",
        "LOSING",
    }


def test_profit_simulation_high_roller_scale_and_stop() -> None:
    """Verify $3M high-roller stakes and early stop_event termination."""
    model = PokerAlphaNet()
    model.eval()
    stop_ev = threading.Event()

    def _stop_after_one(snap: dict) -> None:
        if snap["summary"]["completed_sessions"] >= 1:
            stop_ev.set()

    cfg = SimulationConfig(
        num_sessions=5,
        games_per_session=10,
        num_seats=4,
        small_blind=5000,
        big_blind=10000,
        hero_buyin=3_000_000,
        opp_min_buyin_bb=20,
        opp_max_buyin_bb=300,
        log_uniform_buyin=True,
        opponent_mix="tough_regulars",
        hero_auto_rebuy=False,
        use_mcts=False,
        seed=54321,
    )
    res = run_profit_simulation(model, cfg, stop_event=stop_ev, progress_cb=_stop_after_one)
    assert res["summary"]["completed_sessions"] == 1
    assert res["sessions"][0]["hero_buyin"] == 3_000_000


def test_simulator_fastapi_endpoints() -> None:
    """Smoke-test /api/sim/{start,status,session,stop} and static frontend assets."""
    from server.app import app

    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    resp = client.post(
        "/api/sim/start",
        json={
            "num_sessions": 3,
            "games_per_session": 10,
            "num_seats": 4,
            "small_blind": 1,
            "big_blind": 2,
            "hero_buyin": 200,
            "opponent_mix": "soft_home_game",
            "use_mcts": False,
            "seed": 777,
        },
    )
    assert resp.status_code == 200

    # Wait up to 10s for 30 raw games to finish
    status = None
    for _ in range(100):
        st_resp = client.get("/api/sim/status")
        assert st_resp.status_code == 200
        status = st_resp.json()
        if not status["running"]:
            break
        time.sleep(0.1)

    assert status is not None
    assert status["running"] is False
    assert status["error"] is None
    assert status["summary"]["completed_sessions"] == 3
    assert len(status["sessions"]) == 3
    assert len(status["bankroll_curve"]) > 0

    sess_resp = client.get("/api/sim/session/1")
    assert sess_resp.status_code == 200
    sess_data = sess_resp.json()
    assert sess_data["session"]["session"] == 1
    assert len(sess_data["games"]) == sess_data["session"]["games_played"]
