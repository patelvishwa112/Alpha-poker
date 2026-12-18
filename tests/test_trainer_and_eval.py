"""Tests for pure self-play integrity, pro evaluation agents, evaluator/auditor, trainer, and server API."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from alphapoker.engine.actions import ActionID
from alphapoker.engine.cards import canonical_hand_index, card_from_str
from alphapoker.engine.table import PokerTable, TableConfig
from alphapoker.model.features import OBS_DIM, OBS_DIM_V1, encode_observation
from alphapoker.model.network import LegacyPokerAlphaNetV1, PokerAlphaNet, load_checkpoint, save_checkpoint
from alphapoker.training.auditor import LEGACY_10_SCENARIO_KEYS, audit_model, build_stress_scenarios
from alphapoker.training.baselines import (
    BaseAgent,
    CallingStationAgent,
    ExploitativeProAgent,
    GTOBalancedAgent,
    NeuralPolicyAgent,
    _uniform_decision,
)
from alphapoker.training.evaluator import (
    run_benchmark_match,
    run_multi_session_casino_eval,
    run_pairwise_elo_tournament,
)
from alphapoker.training.trainer import SelfPlayTrainer, TrainConfig

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_pure_self_play_integrity_ast_audit() -> None:
    """Verify trainer, model, mcts, and engine never import baselines or external datasets."""
    forbidden_modules = {"baselines", "alphapoker.training.baselines", "pandas", "datasets", "requests", "urllib"}
    forbidden_names = {
        "TAGAgent",
        "LAGAgent",
        "CallingStationAgent",
        "RandomAgent",
        "GTOBalancedAgent",
        "ExploitativeProAgent",
    }

    target_files = [
        ROOT_DIR / "alphapoker" / "training" / "trainer.py",
        ROOT_DIR / "alphapoker" / "training" / "train.py",
        ROOT_DIR / "alphapoker" / "training" / "train_goal.py",
        *sorted((ROOT_DIR / "alphapoker" / "model").glob("*.py")),
        *sorted((ROOT_DIR / "alphapoker" / "mcts").glob("*.py")),
        *sorted((ROOT_DIR / "alphapoker" / "engine").glob("*.py")),
    ]

    for path in target_files:
        assert path.exists(), f"Missing expected module: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in forbidden_modules, f"Forbidden import {alias.name} in {path}"
                    assert alias.name.split(".")[-1] != "baselines", f"Baselines imported in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in forbidden_modules and not mod.endswith(".baselines"), (
                    f"Forbidden from-import {mod} in {path}"
                )
                for alias in node.names:
                    assert alias.name not in forbidden_names, f"Forbidden agent {alias.name} imported in {path}"
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden_names, f"Forbidden agent reference {node.id} in {path}"


def test_pro_evaluation_agents_zero_leakage() -> None:
    """Verify GTOBalancedAgent and ExploitativeProAgent never inspect opponent hole cards or deck."""
    for agent_cls in (GTOBalancedAgent, ExploitativeProAgent):
        agent = agent_cls()
        table = PokerTable(TableConfig(num_seats=6, small_blind=1, big_blind=2))
        rng = np.random.default_rng(77)
        table.start_session(rng)
        table.start_hand(rng)

        # Populate realistic HUD stats for ExploitativeProAgent adaptation
        for s in table.seats:
            s.stats.hands_played = 25
            s.stats.vpip_cnt = 10
            s.stats.pfr_cnt = 7
            s.stats.agg_actions = 18
            s.stats.passive_actions = 6
            s.stats.folds_to_bet = 4
            s.stats.faced_bet = 12

        # Step through preflop and flop checks/calls to test both streets
        for target_street in (0, 1):
            while table.street < target_street and not table.hand_over:
                table.step(ActionID.CHECK_CALL, record_log=False)
            assert not table.hand_over
            seat = table.current_seat
            hero_hole = table.seats[seat].hole
            assert hero_hole is not None

            mutated = table.clone_for_search()
            unseen = list(reversed([c for c in range(52) if c not in {*hero_hole, *mutated.board}]))
            u = 0
            for os in mutated.seats:
                if os.seat_idx != seat and os.in_hand and not os.folded:
                    os.hole = (unseen[u], unseen[u + 1])
                    u += 2
            mutated.deck = unseen[u:]

            d1 = agent.decide(table, seat, np.random.default_rng(909))
            d2 = agent.decide(mutated, seat, np.random.default_rng(909))
            assert d1.action == d2.action
            assert np.array_equal(d1.raw_policy, d2.raw_policy)
            assert table.legal_action_mask(seat)[d1.action]

    # NeuralPolicyAgent dispatches cleanly for both v1 (312) and v2 (560)
    t_small = PokerTable(TableConfig(num_seats=2))
    r_small = np.random.default_rng(12)
    t_small.start_session(r_small)
    t_small.start_hand(r_small)
    s0 = t_small.current_seat
    for net in (LegacyPokerAlphaNetV1(obs_dim=OBS_DIM_V1), PokerAlphaNet()):
        ag = NeuralPolicyAgent(model=net, use_mcts=False, temperature=0.0)
        dec = ag.decide(t_small, s0, np.random.default_rng(13))
        assert t_small.legal_action_mask(s0)[dec.action]


def test_evaluator_and_auditor_contracts(tmp_path) -> None:
    """Verify 12-scenario auditor, 5-tier multi-session casino eval, and anchored pairwise Elo."""
    scenarios = build_stress_scenarios()
    keys = [s.key for s in scenarios]
    assert len(scenarios) == 12
    for k in LEGACY_10_SCENARIO_KEYS:
        assert k in keys
    assert "gto_pro_sharks" in keys
    assert "exploitative_pro_sharks" in keys

    model = PokerAlphaNet()
    model.eval()

    au = audit_model(model, hands_per_scenario=10, use_mcts=False, seed=4242)
    assert au["total_scenarios"] == 12
    assert isinstance(au["all_passed"], bool)
    assert au["legacy_audit_elo"] >= 600.0
    assert "legacy_10_overall_bb_per_100" in au
    assert "legacy_10_min_bb_per_100" in au
    assert "legacy_10_passed" in au
    assert len(au["scenarios"]) == 12

    casino = run_multi_session_casino_eval(
        model, sessions_per_tier=1, hands_per_session=10, use_mcts=False, seed=123
    )
    assert casino["total_sessions"] == 5
    tier_keys = [t["key"] for t in casino["tiers"]]
    assert tier_keys == [
        "micro_10",
        "standard_1000",
        "vip_20000",
        "high_roller_3m",
        "mixed_heterogeneous",
    ]
    assert len(casino["sessions"]) == 5
    for sess in casino["sessions"]:
        assert np.isfinite(sess["net_profit_bb"])
        assert np.isfinite(sess["net_profit_usd"])
        assert sess["hands"] > 0

    # Pairwise Elo anchored to a Legacy_v1 checkpoint = 1370.8
    v1_ckpt = save_checkpoint(LegacyPokerAlphaNetV1(obs_dim=OBS_DIM_V1), tmp_path / "legacy_v1.pt")
    elo_res = run_pairwise_elo_tournament(
        model=model,
        hands_per_matchup=20,
        include_mcts=False,
        seed=7000,
        legacy_ckpt_path=v1_ckpt,
        use_cache=False,
    )
    assert elo_res["anchor_elos"]["Legacy_v1"] == 1370.8
    for anchor_name in ("Random", "CallingStation", "LAG", "TAG", "ExploitativePro", "GTOBalanced"):
        assert anchor_name in elo_res["anchor_elos"]
        assert anchor_name in elo_res["raw_vs_anchors"]
    assert np.isfinite(elo_res["raw_elo"])
    assert np.isfinite(elo_res["famous_pro_max_elo"])


def test_trainer_auxiliary_losses_and_mcts_non_collapse(tmp_path) -> None:
    """Smoke-test SelfPlayTrainer PPO (L_range, L_move) and replay-buffered MCTS (kl_anchor)."""
    torch.set_num_threads(2)
    cfg = TrainConfig(
        ppo_iters=1,
        hands_per_iter=24,
        num_parallel_envs=6,
        mcts_iters=1,
        mcts_hands_per_iter=6,
        mcts_determinizations=2,
        mcts_sims_per_det=4,
        eval_every=1,
        eval_hands=12,
        batch_size=32,
        ppo_epochs=1,
        mcts_epochs=1,
        checkpoint_dir=str(tmp_path),
        device="cpu",
        seed=2027,
    )
    trainer = SelfPlayTrainer(model=PokerAlphaNet(), config=cfg, checkpoint_dir=tmp_path)
    trainer.snapshot_to_league()
    assert len(trainer.hof_league) == 1
    assert len(trainer.recent_league) == 1

    trainer.run_ppo_steps(1)
    assert len(trainer.history) == 1
    ppo_row = trainer.history[-1]
    assert ppo_row["range_loss"] > 0.0
    assert ppo_row["move_loss"] >= 0.0
    assert ppo_row["entropy"] > 0.0
    assert np.isfinite(ppo_row["policy_loss"])
    assert np.isfinite(ppo_row["value_loss"])
    assert (tmp_path / "latest.pt").exists()

    loaded_latest, _ = load_checkpoint(tmp_path / "latest.pt")
    assert isinstance(loaded_latest, PokerAlphaNet)
    assert loaded_latest.obs_dim == 560

    # Run two separate 1-iter MCTS phases to confirm replay buffer is preserved (never cleared)
    trainer.run_mcts_steps(1)
    buf_len_1 = len(trainer.mcts_buffer)
    assert buf_len_1 > 0
    mcts_row = trainer.history[-1]
    assert "kl_anchor" in mcts_row and np.isfinite(mcts_row["kl_anchor"])
    assert np.isfinite(mcts_row["range_loss"]) and np.isfinite(mcts_row["move_loss"])

    trainer.run_mcts_steps(1)
    assert len(trainer.mcts_buffer) >= buf_len_1


def test_server_app_intact_and_endpoints() -> None:
    """Read-only verification that server/app.py, frontend/*, and run.sh remain intact and responsive."""
    assert (ROOT_DIR / "run.sh").exists()
    assert (ROOT_DIR / "frontend" / "index.html").exists()
    assert (ROOT_DIR / "frontend" / "app.js").exists()
    assert (ROOT_DIR / "frontend" / "styles.css").exists()

    from server.app import app

    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "AlphaPoker" in r_idx.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    st_json = r_status.json()
    for key in ("checkpoint", "parameters", "iteration", "total_hands", "elo", "stage", "training"):
        assert key in st_json

    r_new = client.post(
        "/api/game/new",
        json={"mode": "spectate", "num_seats": 4, "use_mcts": False},
    )
    assert r_new.status_code == 200
    g_json = r_new.json()
    assert len(g_json["seats"]) == 4
    assert g_json["hand_number"] >= 1

    r_state = client.get("/api/game/state")
    assert r_state.status_code == 200

    if not g_json["hand_over"]:
        r_coach = client.post("/api/game/coach")
        assert r_coach.status_code == 200
        c_json = r_coach.json()
        assert "action" in c_json
        assert "actions" in c_json
        assert "opp_beliefs" in c_json


def test_checkpoint_v1_and_v2_compatibility() -> None:
    """Verify legacy_best_v1.pt loads as v1 (312) and best.pt loads as v2 (560)."""
    v1_path = ROOT_DIR / "checkpoints" / "legacy_best_v1.pt"
    v2_path = ROOT_DIR / "checkpoints" / "best.pt"
    assert v1_path.exists(), f"Missing {v1_path}"
    assert v2_path.exists(), f"Missing {v2_path}"

    m_v1, _ = load_checkpoint(v1_path, device="cpu")
    assert isinstance(m_v1, LegacyPokerAlphaNetV1)
    assert m_v1.model_version == 1
    assert m_v1.obs_dim == OBS_DIM_V1 == 312

    m_v2, meta_v2 = load_checkpoint(v2_path, device="cpu")
    assert isinstance(m_v2, PokerAlphaNet)
    assert m_v2.model_version == 2
    assert m_v2.obs_dim == OBS_DIM == 560
    assert int(meta_v2.get("iteration", 0)) >= 1


def test_trained_checkpoint_range_shift_coherence() -> None:
    """Verify trained best.pt assigns higher premium mass and lower trash mass to a 3-betting UTG vs limper."""
    best_path = ROOT_DIR / "checkpoints" / "best.pt"
    model, _ = load_checkpoint(best_path, device="cpu")
    assert isinstance(model, PokerAlphaNet)
    assert model.model_version == 2
    assert model.obs_dim == OBS_DIM == 560
    model.eval()

    hero_seat = 0
    opp_seat = 3  # UTG when button_seat == 0
    opp_slot = ((opp_seat - hero_seat) % 6) - 1  # slot 2
    hero_hole = (card_from_str("Kd"), card_from_str("Qc"))

    def _build_preflop_table() -> PokerTable:
        cfg = TableConfig(num_seats=6, small_blind=1, big_blind=2)
        t = PokerTable(cfg)
        rng = np.random.default_rng(2026)
        specs = [{"name": f"P{i}", "buyin": 200} for i in range(6)]
        t.start_session(rng, seat_specs=specs)
        assert t.start_hand(rng)
        assert t.button_seat == 0
        assert t.current_seat == opp_seat
        # Ensure identical hero hole cards across State A and State B
        t.seats[hero_seat].hole = hero_hole
        return t

    # State A: UTG opens and 3-bets/4-bets (ActionID.RAISE_100)
    ta = _build_preflop_table()
    ta.step(ActionID.RAISE_100, record_log=False)  # UTG opens
    ta.step(ActionID.FOLD, record_log=False)       # HJ folds
    ta.step(ActionID.FOLD, record_log=False)       # CO folds
    assert ta.current_seat == hero_seat
    ta.step(ActionID.RAISE_75, record_log=False)   # Hero BTN raises
    ta.step(ActionID.FOLD, record_log=False)       # SB folds
    ta.step(ActionID.FOLD, record_log=False)       # BB folds
    assert ta.current_seat == opp_seat
    ta.step(ActionID.RAISE_100, record_log=False)  # UTG re-raises
    assert ta.current_seat == hero_seat and not ta.hand_over

    # State B: UTG limps (ActionID.CHECK_CALL) in the same relative slot
    tb = _build_preflop_table()
    tb.step(ActionID.CHECK_CALL, record_log=False)  # UTG limps
    tb.step(ActionID.FOLD, record_log=False)        # HJ folds
    tb.step(ActionID.FOLD, record_log=False)        # CO folds
    assert tb.current_seat == hero_seat and not tb.hand_over

    obs_a = encode_observation(ta, hero_seat)
    mask_a = ta.legal_action_mask(hero_seat)
    obs_b = encode_observation(tb, hero_seat)
    mask_b = tb.legal_action_mask(hero_seat)

    _, _, _, ranges_a, _ = model.predict_beliefs(obs_a, mask_a)
    _, _, _, ranges_b, _ = model.predict_beliefs(obs_b, mask_b)

    premium_pairs_and_broadway = [
        canonical_hand_index(card_from_str("As"), card_from_str("Ah")),  # AA
        canonical_hand_index(card_from_str("Ks"), card_from_str("Kh")),  # KK
        canonical_hand_index(card_from_str("Qs"), card_from_str("Qh")),  # QQ
        canonical_hand_index(card_from_str("Js"), card_from_str("Jh")),  # JJ
        canonical_hand_index(card_from_str("Ts"), card_from_str("Th")),  # TT
        canonical_hand_index(card_from_str("As"), card_from_str("Ks")),  # AKs
        canonical_hand_index(card_from_str("As"), card_from_str("Kh")),  # AKo
        canonical_hand_index(card_from_str("As"), card_from_str("Qs")),  # AQs
        canonical_hand_index(card_from_str("As"), card_from_str("Qh")),  # AQo
    ]
    trash_hands = [
        canonical_hand_index(card_from_str("7s"), card_from_str("2h")),  # 72o
        canonical_hand_index(card_from_str("8s"), card_from_str("3h")),  # 83o
        canonical_hand_index(card_from_str("7s"), card_from_str("3h")),  # 73o
        canonical_hand_index(card_from_str("6s"), card_from_str("2h")),  # 62o
        canonical_hand_index(card_from_str("8s"), card_from_str("2h")),  # 82o
        canonical_hand_index(card_from_str("9s"), card_from_str("2h")),  # 92o
        canonical_hand_index(card_from_str("9s"), card_from_str("3h")),  # 93o
    ]

    prem_a = float(np.sum(ranges_a[opp_slot, premium_pairs_and_broadway]))
    prem_b = float(np.sum(ranges_b[opp_slot, premium_pairs_and_broadway]))
    trash_a = float(np.sum(ranges_a[opp_slot, trash_hands]))
    trash_b = float(np.sum(ranges_b[opp_slot, trash_hands]))

    assert prem_a > prem_b, f"Expected higher premium mass on 3-bet/4-bet ({prem_a:.4f}) vs limp ({prem_b:.4f})"
    assert trash_a < trash_b, f"Expected lower trash mass on 3-bet/4-bet ({trash_a:.4f}) vs limp ({trash_b:.4f})"


def test_run_benchmark_match_accumulates_aggression_across_sessions() -> None:
    """Verify run_benchmark_match accumulates agg/passive counts across all 40-hand sessions."""

    class _EarlyAggroLatePassiveAgent(BaseAgent):
        name = "EarlyAggroLatePassive"

        def __init__(self) -> None:
            self.seen_hands: set[tuple[int, int]] = set()
            self.session_count = 0

        def decide(self, table: PokerTable, seat: int, rng: np.random.Generator):
            if table.hand_number == 1 and (id(table), 1) not in self.seen_hands:
                self.session_count += 1
            self.seen_hands.add((id(table), table.hand_number))
            mask = table.legal_action_mask(seat)
            # Aggressive in sessions 1 & 2 (first 80 hands), purely passive in session 3+ (last 10 hands)
            if self.session_count <= 2:
                for aid in (ActionID.RAISE_33, ActionID.RAISE_50, ActionID.ALL_IN):
                    if mask[aid]:
                        return _uniform_decision(mask, int(aid))
            return _uniform_decision(mask, int(ActionID.CHECK_CALL))

    hero = _EarlyAggroLatePassiveAgent()
    cfg = TableConfig(
        num_seats=2,
        small_blind=1,
        big_blind=2,
        min_buyin_bb=100,
        max_buyin_bb=100,
        stop_loss_pct=0.0,
        take_profit_pct=0.0,
        random_exit_prob=0.0,
        rejoin_prob=1.0,
    )
    res = run_benchmark_match(hero, [CallingStationAgent], num_hands=90, seed=101, config=cfg)
    assert res["hands"] == 90.0
    assert hero.session_count >= 3
    # If only the final 10-hand passive session counted, AF would be <= 1.0; accumulation yields >> 1.0
    assert res["aggression_factor"] > 3.0


def test_trainer_isolated_import_without_baselines() -> None:
    """Verify trainer.py and SelfPlayTrainer have zero import-time or training-time coupling to baselines."""
    code = (
        "import sys, tempfile\n"
        "sys.modules['alphapoker.training.baselines'] = None\n"
        "import alphapoker.training.trainer as tr\n"
        "from alphapoker.training import SelfPlayTrainer, TrainConfig\n"
        "with tempfile.TemporaryDirectory() as d:\n"
        "    cfg = TrainConfig(ppo_iters=1, hands_per_iter=8, num_parallel_envs=4, checkpoint_dir=d, device='cpu')\n"
        "    trainer = SelfPlayTrainer(config=cfg, checkpoint_dir=d)\n"
        "    batch = trainer._collect_ppo_selfplay_batched(8)\n"
        "    assert len(batch['act']) > 0\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated trainer import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
