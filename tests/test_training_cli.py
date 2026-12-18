"""Unit and smoke tests for train.py and train_goal.py CLI flags (--max-minutes, --target-elo)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import alphapoker.training.train_goal as train_goal

ROOT_DIR = Path(__file__).resolve().parent.parent


def _run_cli(script_rel: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT_DIR / script_rel), *args],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_help_includes_time_and_elo_flags() -> None:
    """Verify train.py and train_goal.py advertise --max-minutes and --target-elo."""
    for script in ("alphapoker/training/train.py", "alphapoker/training/train_goal.py"):
        proc = _run_cli(script, ["--help"])
        assert proc.returncode == 0, f"{script} --help failed:\n{proc.stderr}"
        assert "--max-minutes" in proc.stdout
        assert "--target-elo" in proc.stdout


def test_train_cli_max_minutes_early_exit(tmp_path: Path) -> None:
    """Verify train.py stops cleanly when --max-minutes budget is reached."""
    ckpt_dir = tmp_path / "timed_ppo"
    proc = _run_cli(
        "alphapoker/training/train.py",
        [
            "--ppo-iters",
            "50",
            "--hands-per-iter",
            "8",
            "--mcts-iters",
            "0",
            "--eval-every",
            "1",
            "--eval-hands",
            "10",
            "--max-minutes",
            "0.001",
            "--device",
            "cpu",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
    )
    assert proc.returncode == 0, f"train.py --max-minutes failed:\n{proc.stdout}\n{proc.stderr}"
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "metrics.json").exists()
    rows = json.loads((ckpt_dir / "metrics.json").read_text(encoding="utf-8"))
    assert isinstance(rows, list) and len(rows) >= 1
    assert len(rows) < 50


def test_train_cli_target_elo_early_stop(tmp_path: Path) -> None:
    """Verify train.py stops cleanly once an eval iteration reaches --target-elo."""
    ckpt_dir = tmp_path / "target_elo_ppo"
    proc = _run_cli(
        "alphapoker/training/train.py",
        [
            "--ppo-iters",
            "50",
            "--hands-per-iter",
            "8",
            "--mcts-iters",
            "0",
            "--eval-every",
            "1",
            "--eval-hands",
            "10",
            "--target-elo",
            "600",
            "--device",
            "cpu",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
    )
    assert proc.returncode == 0, f"train.py --target-elo failed:\n{proc.stdout}\n{proc.stderr}"
    assert "Target Elo reached" in proc.stdout
    assert (ckpt_dir / "latest.pt").exists()
    rows = json.loads((ckpt_dir / "metrics.json").read_text(encoding="utf-8"))
    assert isinstance(rows, list) and len(rows) >= 1
    assert len(rows) < 50
    assert float(rows[-1]["elo"]) >= 600.0


def test_train_goal_cli_max_minutes_fallback_without_best(tmp_path: Path) -> None:
    """Verify train_goal.py --max-minutes exits cleanly and falls back to latest.pt when best.pt is absent."""
    ckpt_dir = tmp_path / "timed_goal"
    proc = _run_cli(
        "alphapoker/training/train_goal.py",
        [
            "--cycles",
            "5",
            "--ppo-iters-per-cycle",
            "1",
            "--hands-per-iter",
            "8",
            "--mcts-iters-per-cycle",
            "0",
            "--eval-hands",
            "10",
            "--eval-seeds",
            "1",
            "--elo-every",
            "0",
            "--unseen-raw-hands",
            "10",
            "--unseen-mcts-hands",
            "4",
            "--elo-raw-hands",
            "10",
            "--elo-mcts-hands",
            "4",
            "--mcts-det",
            "2",
            "--mcts-sims",
            "2",
            "--max-minutes",
            "0.001",
            "--device",
            "cpu",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
    )
    assert proc.returncode == 0, f"train_goal.py --max-minutes failed:\n{proc.stdout}\n{proc.stderr}"
    assert not (ckpt_dir / "best.pt").exists()
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "audit_report.json").exists()
    report = json.loads((ckpt_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert len(report["cycles"]) == 1  # Cycle 0 baseline only
    for key in ("unseen_raw_audit", "unseen_mcts_audit", "pairwise_elo", "casino_eval"):
        assert key in report


def test_train_goal_target_elo_override_and_in_memory_fallback(tmp_path: Path, monkeypatch) -> None:
    """Verify train_goal.py --target-elo overrides target_pairwise_elo and falls back to trainer.model if uncheckpointed."""
    ckpt_dir = tmp_path / "goal_override"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Seed a pre-existing audit_report so Cycle 0 does not write latest.pt, exercising in-memory fallback too.
    (ckpt_dir / "audit_report.json").write_text(json.dumps({"cycles": [{"cycle": 0, "audit": {"scenarios": []}}]}))

    def _fake_audit(model: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "use_mcts": bool(kwargs.get("use_mcts", False)),
            "hands_per_scenario": int(kwargs.get("hands_per_scenario", 10)),
            "scenarios_passed": 12,
            "total_scenarios": 12,
            "all_passed": True,
            "overall_bb_per_100": 120.0,
            "min_bb_per_100": 15.0,
            "legacy_audit_elo": 1700.0,
            "scenarios": [
                {
                    "key": "tag_sharks",
                    "label": "TAG Sharks",
                    "description": "stub",
                    "target_bb100": 5.0,
                    "hands": 10,
                    "bb_per_100": 25.0,
                    "profit_bb": 2.5,
                    "win_rate": 0.5,
                    "vpip": 0.25,
                    "pfr": 0.18,
                    "aggression_factor": 2.8,
                    "fold_to_bet": 0.4,
                    "table_turnover_events": 0,
                    "passed": True,
                    "gap_to_target": -20.0,
                }
            ],
        }

    class _StubTrainer:
        def __init__(self, model: Any, config: Any, checkpoint_dir: Path) -> None:
            self.model = model
            self.config = config
            self.device = "cpu"
            self.curriculum_weights = {"tag_sharks": 1.0}
            self.best_score = (-1, -1e9, -1e9)
            self.hof_league: list[Any] = []
            self.history: list[dict[str, Any]] = []
            self.iteration = 0
            self.total_hands = 0
            self.elo = 1000.0

        def set_anchor_model(self, m: Any) -> None:
            pass

        def run_ppo_steps(self, *args: Any, **kwargs: Any) -> None:
            self.iteration += 1
            self.total_hands += 16

        def run_mcts_steps(self, *args: Any, **kwargs: Any) -> None:
            pass

        def run_audit_on_cpu(self, **kwargs: Any) -> dict[str, Any]:
            return _fake_audit(self.model, **kwargs)

        def _update_elo_and_save(self, *args: Any, **kwargs: Any) -> bool:
            return False

    monkeypatch.setattr(train_goal, "SelfPlayTrainer", _StubTrainer)
    monkeypatch.setattr(
        train_goal,
        "run_pairwise_elo_tournament",
        lambda *args, **kwargs: {
            "bb100_scale": 20.0,
            "hands_per_matchup": 10,
            "anchor_elos": {"Legacy_v1": 1370.8},
            "famous_pro_max_elo": 1800.0,
            "raw_elo": 2100.0,
            "beats_famous_pros_raw": True,
            "raw_vs_anchors": {},
            "mcts_elo": 2150.0,
            "mcts_vs_anchors": {},
        },
    )
    monkeypatch.setattr(
        train_goal,
        "run_multi_session_casino_eval",
        lambda *args, **kwargs: {
            "passed": True,
            "total_sessions": 5,
            "hands_per_session": 10,
            "overall_bb_per_100": 50.0,
            "positive_sessions_pct": 0.8,
            "tiers": [],
        },
    )
    # Target 2150 > raw_elo 2100: should NOT break on Cycle 3 even though 2100 > default 1700!
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_goal.py",
            "--resume",
            "--cycles",
            "3",
            "--ppo-iters-per-cycle",
            "1",
            "--mcts-every",
            "0",
            "--eval-seeds",
            "1",
            "--elo-every",
            "0",
            "--target-elo",
            "2150",
            "--device",
            "cpu",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
    )
    train_goal.main()
    report = json.loads((ckpt_dir / "audit_report.json").read_text(encoding="utf-8"))
    # Cycle 0 (pre-seeded) + 3 training cycles => did not early-stop at default 1700 because --target-elo=2150 was active.
    assert len(report["cycles"]) == 4
    assert "casino_eval" not in report["cycles"][-1]
