"""Automated closed-loop self-play RL + failure-feedback goal trainer."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from alphapoker.model.network import PokerAlphaNet, load_checkpoint
from alphapoker.training.auditor import compute_feedback_adjustments
from alphapoker.training.evaluator import run_multi_session_casino_eval, run_pairwise_elo_tournament
from alphapoker.training.trainer import SelfPlayTrainer, TrainConfig


def _run_multi_seed_audit(
    trainer: SelfPlayTrainer,
    hands_per_seed: int,
    base_seed: int,
    num_seeds: int = 2,
) -> dict[str, Any]:
    """Run independent-seed audits and combine per-scenario statistics accurately."""
    import numpy as np
    from alphapoker.training.auditor import LEGACY_10_SCENARIO_KEYS

    n_seeds = max(1, int(num_seeds))
    audits = [
        trainer.run_audit_on_cpu(
            hands_per_scenario=hands_per_seed,
            use_mcts=False,
            seed=base_seed + k * 10007,
        )
        for k in range(n_seeds)
    ]
    if len(audits) == 1:
        return audits[0]

    combined_scenarios: list[dict[str, Any]] = []
    num_sc = len(audits[0]["scenarios"])
    for idx in range(num_sc):
        items = [a["scenarios"][idx] for a in audits]
        ref = items[0]
        total_h = sum(int(it["hands"]) for it in items)
        denom = max(1, total_h)
        total_profit = sum(float(it["profit_bb"]) for it in items)
        bb100 = round(100.0 * total_profit / denom, 2)
        target = float(ref["target_bb100"])
        combined_scenarios.append(
            {
                "key": ref["key"],
                "label": ref["label"],
                "description": ref["description"],
                "target_bb100": target,
                "hands": total_h,
                "bb_per_100": bb100,
                "profit_bb": round(total_profit, 2),
                "win_rate": round(sum(float(it["win_rate"]) * int(it["hands"]) for it in items) / denom, 4),
                "vpip": round(sum(float(it["vpip"]) * int(it["hands"]) for it in items) / denom, 4),
                "pfr": round(sum(float(it["pfr"]) * int(it["hands"]) for it in items) / denom, 4),
                "aggression_factor": round(
                    sum(float(it["aggression_factor"]) * int(it["hands"]) for it in items) / denom, 2
                ),
                "fold_to_bet": round(sum(float(it["fold_to_bet"]) * int(it["hands"]) for it in items) / denom, 4),
                "table_turnover_events": sum(int(it["table_turnover_events"]) for it in items),
                "passed": bb100 >= target,
                "gap_to_target": round(target - bb100, 2),
            }
        )

    bb100_list = [r["bb_per_100"] for r in combined_scenarios]
    passed_cnt = sum(1 for r in combined_scenarios if r["passed"])
    legacy_results = [r for r in combined_scenarios if r["key"] in LEGACY_10_SCENARIO_KEYS]
    legacy_bb100_list = [r["bb_per_100"] for r in legacy_results]
    legacy_overall = round(float(np.mean(legacy_bb100_list)), 2) if legacy_bb100_list else 0.0
    legacy_min = round(float(np.min(legacy_bb100_list)), 2) if legacy_bb100_list else 0.0
    legacy_passed_cnt = sum(1 for r in legacy_results if r["passed"])
    legacy_audit_elo = round(max(600.0, 1000.0 + legacy_overall * 2.5), 1)
    return {
        "use_mcts": False,
        "hands_per_scenario": sum(int(a["hands_per_scenario"]) for a in audits),
        "scenarios_passed": passed_cnt,
        "total_scenarios": len(combined_scenarios),
        "all_passed": passed_cnt == len(combined_scenarios),
        "overall_bb_per_100": round(float(np.mean(bb100_list)), 2),
        "min_bb_per_100": round(float(np.min(bb100_list)), 2),
        "legacy_audit_elo": legacy_audit_elo,
        "legacy_10_overall_bb_per_100": legacy_overall,
        "legacy_10_min_bb_per_100": legacy_min,
        "legacy_10_passed": legacy_passed_cnt,
        "scenarios": combined_scenarios,
    }


def _print_audit(title: str, audit: dict[str, Any]) -> None:
    leg_elo = audit.get("legacy_audit_elo", 1000.0)
    print(
        f"\n=== {title} ({audit['scenarios_passed']}/{audit['total_scenarios']} PASSED | "
        f"Overall: {audit['overall_bb_per_100']:+.2f} BB/100 | Min: {audit['min_bb_per_100']:+.2f} BB/100 | "
        f"LegacyAuditElo={leg_elo:.1f} | MCTS={audit['use_mcts']}) ===",
        flush=True,
    )
    for sc in audit["scenarios"]:
        status = "PASS" if sc["passed"] else "FAIL"
        print(
            f"  [{status}] {sc['label']:<24s} | {sc['bb_per_100']:+7.2f} BB/100 "
            f"(target {sc['target_bb100']:+5.1f}) | win={sc['win_rate']*100:4.1f}% "
            f"profit={sc['profit_bb']:+7.1f} BB | VPIP={sc['vpip']*100:4.1f}% "
            f"PFR={sc['pfr']*100:4.1f}% AF={sc['aggression_factor']:4.2f} "
            f"Fold2Bet={sc['fold_to_bet']*100:4.1f}%",
            flush=True,
        )


def _print_pairwise_elo(title: str, elo_res: dict[str, Any]) -> None:
    print(f"\n=== {title} (scale={elo_res['bb100_scale']}, hands/matchup={elo_res['hands_per_matchup']}) ===", flush=True)
    print("  Anchor Elos:", elo_res["anchor_elos"], flush=True)
    if "raw_elo" in elo_res:
        print(
            f"  AlphaPoker_Raw MLE Elo  = {elo_res['raw_elo']:.1f} "
            f"(ProMax={elo_res['famous_pro_max_elo']:.1f}, vs={elo_res['raw_vs_anchors']})",
            flush=True,
        )
    if "mcts_elo" in elo_res:
        print(
            f"  AlphaPoker_MCTS MLE Elo = {elo_res['mcts_elo']:.1f} "
            f"(ProMax={elo_res['famous_pro_max_elo']:.1f}, vs={elo_res['mcts_vs_anchors']})",
            flush=True,
        )


def _print_casino_eval(title: str, casino_res: dict[str, Any]) -> None:
    print(
        f"\n=== {title} (PASSED={casino_res['passed']} | {casino_res['total_sessions']} sessions x "
        f"{casino_res['hands_per_session']} hands | Overall={casino_res['overall_bb_per_100']:+.2f} BB/100 | "
        f"PosSessions={casino_res['positive_sessions_pct']*100:.1f}%) ===",
        flush=True,
    )
    for t in casino_res["tiers"]:
        st = "PASS" if t["passed"] else "FAIL"
        print(
            f"  [{st}] {t['label']:<36s} | {t['bb_per_100']:+7.2f} BB/100 | "
            f"profit={t['profit_bb']:+8.1f} BB (${t['profit_usd']:+,.0f}) | "
            f"pos={t['positive_sessions']}/{t['sessions']} rebuys={t['rebuys']}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop self-play AlphaPoker goal trainer.")
    parser.add_argument(
        "--cycles",
        type=int,
        default=32,
        help="Max closed-loop audit/train cycles (upper cap; pass e.g. --cycles 200 for extended --max-minutes/--target-elo runs).",
    )
    parser.add_argument("--ppo-iters-per-cycle", type=int, default=40, help="Batched PPO iterations per cycle.")
    parser.add_argument("--hands-per-iter", type=int, default=512, help="Parallel self-play hands per PPO iter.")
    parser.add_argument("--mcts-iters-per-cycle", type=int, default=1, help="AlphaZero MCTS iterations per MCTS cycle.")
    parser.add_argument("--mcts-every", type=int, default=2, help="Run MCTS refinement every N cycles (0=disabled).")
    parser.add_argument("--mcts-hands-per-iter", type=int, default=96, help="MCTS self-play hands per MCTS iter.")
    parser.add_argument("--eval-hands", type=int, default=600, help="Hands per condition per seed in stress-test audit.")
    parser.add_argument("--eval-seeds", type=int, default=2, help="Number of independent seeds per candidate audit.")
    parser.add_argument("--elo-every", type=int, default=4, help="Run pairwise MLE Elo check every N cycles.")
    parser.add_argument("--elo-hands", type=int, default=1200, help="Hands per matchup in pairwise MLE Elo.")
    parser.add_argument("--device", type=str, default="auto", help="Training device (auto|cuda|cpu).")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Checkpoint directory.")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/latest.pt.")
    parser.add_argument("--reset-best", action="store_true", help="Reset best_score threshold when resuming.")
    parser.add_argument("--target-overall-bb100", type=float, default=60.0, help="Min overall BB/100 target.")
    parser.add_argument("--target-legacy-elo", type=float, default=1650.0, help="Min Legacy Audit Elo target.")
    parser.add_argument("--target-pairwise-elo", type=float, default=1700.0, help="Min Pairwise MLE Elo target.")
    parser.add_argument("--ppo-epochs", type=int, default=None, help="Override PPO epochs per iter.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override PPO minibatch size.")
    parser.add_argument("--target-kl", type=float, default=None, help="Override PPO target KL.")
    parser.add_argument("--anchor-kl-coef", type=float, default=0.0, help="KL coef to best.pt anchor during PPO.")
    parser.add_argument("--lr-ppo", type=float, default=None, help="Override starting PPO learning rate.")
    parser.add_argument("--entropy-start", type=float, default=None, help="Override starting PPO entropy coef.")
    parser.add_argument("--entropy-end", type=float, default=None, help="Override ending PPO entropy coef.")
    parser.add_argument("--behavior-explore-eps", type=float, default=None, help="Override rollout explore eps.")
    parser.add_argument("--unseen-raw-hands", type=int, default=None, help="Final unseen Raw hands/scenario.")
    parser.add_argument("--unseen-mcts-hands", type=int, default=160, help="Final unseen MCTS hands/scenario.")
    parser.add_argument("--elo-raw-hands", type=int, default=None, help="Final Raw hands/matchup in Pairwise Elo.")
    parser.add_argument("--elo-mcts-hands", type=int, default=300, help="Final MCTS hands/matchup in Pairwise Elo.")
    parser.add_argument("--mcts-det", type=int, default=6, help="MCTS determinizations for final eval.")
    parser.add_argument("--mcts-sims", type=int, default=12, help="MCTS sims/det for final eval.")
    parser.add_argument("--curriculum-floor", type=float, default=2.0, help="Min weight floor for core scenarios.")
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help=(
            "Optional wall-clock budget in minutes; breaks cleanly out of the cycle loop when elapsed >= budget "
            "(bounded by --cycles) and proceeds to final unseen-seed verification."
        ),
    )
    parser.add_argument(
        "--target-elo",
        type=float,
        default=None,
        help=(
            "Convenience override for --target-pairwise-elo (Pairwise MLE Elo target). "
            "Still enforces the full multi-gate promotion/verification pipeline (step_idx >= 3, 12/12 Raw+MCTS pass, "
            "--target-legacy-elo, and 40-session casino_eval), bounded by --cycles."
        ),
    )
    args = parser.parse_args()
    if args.target_elo is not None:
        args.target_pairwise_elo = float(args.target_elo)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model = PokerAlphaNet()
    if args.resume and (ckpt_dir / "latest.pt").exists():
        loaded, meta = load_checkpoint(ckpt_dir / "latest.pt")
        if getattr(loaded, "model_version", 1) >= 2:
            model = loaded
            print(f"Resumed v2 {ckpt_dir / 'latest.pt'} at iter={meta.get('iteration', 0)}", flush=True)
        else:
            print(f"Ignoring legacy v1 {ckpt_dir / 'latest.pt'}; starting fresh v2 model.", flush=True)

    cfg_kwargs: dict[str, Any] = {
        "ppo_iters": args.ppo_iters_per_cycle,
        "hands_per_iter": args.hands_per_iter,
        "num_parallel_envs": 64,
        "mcts_iters": args.mcts_iters_per_cycle,
        "mcts_hands_per_iter": args.mcts_hands_per_iter,
        "mcts_determinizations": 4,
        "mcts_sims_per_det": 10,
        "eval_every": max(10, args.ppo_iters_per_cycle),
        "eval_hands": 180,
        "anchor_kl_coef": float(args.anchor_kl_coef),
        "checkpoint_dir": str(ckpt_dir),
        "device": args.device,
    }
    if args.ppo_epochs is not None:
        cfg_kwargs["ppo_epochs"] = int(args.ppo_epochs)
    if args.batch_size is not None:
        cfg_kwargs["batch_size"] = int(args.batch_size)
    if args.target_kl is not None:
        cfg_kwargs["target_kl"] = float(args.target_kl)
    if args.behavior_explore_eps is not None:
        cfg_kwargs["behavior_explore_eps"] = float(args.behavior_explore_eps)
    cfg = TrainConfig(**cfg_kwargs)
    trainer = SelfPlayTrainer(model=model, config=cfg, checkpoint_dir=ckpt_dir)
    if args.reset_best:
        trainer.best_score = (-1, -1e9, -1e9)
    best_path = ckpt_dir / "best.pt"
    if cfg.anchor_kl_coef > 0.0 and best_path.exists():
        b_anc, _ = load_checkpoint(best_path, device=str(trainer.device))
        if getattr(b_anc, "model_version", 1) >= 2:
            trainer.set_anchor_model(b_anc)

    if args.resume:
        for hof_name in ("best_iter878.pt", "best_iter1063.pt", "best_iter1179.pt"):
            hof_p = ckpt_dir / hof_name
            if hof_p.exists():
                try:
                    hof_m, _ = load_checkpoint(hof_p, device=str(trainer.device))
                    if getattr(hof_m, "model_version", 1) >= 2:
                        hof_m.eval()
                        for p in hof_m.parameters():
                            p.requires_grad_(False)
                        trainer.hof_league.append(hof_m)
                except Exception:
                    pass

    def _apply_curriculum_floors(w: dict[str, float]) -> dict[str, float]:
        out_w = dict(w)
        fl = float(args.curriculum_floor)
        for fk in (
            "tag_sharks",
            "lag_maniacs",
            "gto_pro_sharks",
            "exploitative_pro_sharks",
            "short_stack_turbo",
            "any_budget_random_stakes",
            "high_roller_millions",
            "mixed_heterogeneous",
        ):
            if fk in out_w:
                out_w[fk] = max(fl, float(out_w[fk]))
        for fk in ("micro_5bb_pushfold", "high_roller_deep_300bb"):
            if fk in out_w:
                out_w[fk] = max(max(1.5, fl * 0.75), float(out_w[fk]))
        return out_w

    trainer.curriculum_weights = _apply_curriculum_floors(trainer.curriculum_weights)
    print(
        f"AlphaPoker Goal Trainer starting on device={trainer.device} | "
        f"params={trainer.model.count_parameters():,} | best_score={trainer.best_score}",
        flush=True,
    )

    audit_report_path = ckpt_dir / "audit_report.json"
    audit_cycles: list[dict[str, Any]] = []
    if args.resume and audit_report_path.exists():
        try:
            prev = json.loads(audit_report_path.read_text())
            audit_cycles = prev.get("cycles", [])
        except Exception:
            pass

    t_start = time.time()

    if args.resume and args.reset_best:
        init_multi = _run_multi_seed_audit(
            trainer,
            hands_per_seed=args.eval_hands,
            base_seed=5000,
            num_seeds=args.eval_seeds,
        )
        _print_audit("Resumed Polish Baseline (Multi-Seed Validation)", init_multi)
        trainer.best_score = (
            int(init_multi["scenarios_passed"]),
            float(init_multi["min_bb_per_100"]),
            float(init_multi["overall_bb_per_100"]),
        )
        print(f"Reset best_score baseline to multi-seed score: {trainer.best_score}", flush=True)

    # Cycle 0: Baseline untrained audit
    if not audit_cycles:
        baseline_audit = trainer.run_audit_on_cpu(hands_per_scenario=args.eval_hands, use_mcts=False, seed=5000)
        _print_audit("Cycle 0 Baseline (Untrained Model)", baseline_audit)
        weights, fb_notes = compute_feedback_adjustments(baseline_audit, trainer.curriculum_weights)
        trainer.curriculum_weights = weights
        audit_cycles.append(
            {
                "cycle": 0,
                "iteration": trainer.iteration,
                "total_hands": trainer.total_hands,
                "elapsed_s": 0.0,
                "audit": baseline_audit,
                "feedback": fb_notes,
                "curriculum_weights": dict(trainer.curriculum_weights),
            }
        )
        trainer.snapshot_to_league()
        trainer.best_score = (
            int(baseline_audit["scenarios_passed"]),
            float(baseline_audit["min_bb_per_100"]),
            float(baseline_audit["overall_bb_per_100"]),
        )
        trainer.elo = float(baseline_audit.get("legacy_audit_elo", 1000.0))
        from alphapoker.model.network import save_checkpoint

        save_checkpoint(
            trainer.model,
            ckpt_dir / "latest.pt",
            metadata={
                "iteration": trainer.iteration,
                "total_hands": trainer.total_hands,
                "elo": trainer.elo,
                "stage": "Initial (Random Weights)",
                "audit": baseline_audit,
            },
        )

    def on_step(row: dict[str, Any]) -> None:
        msg = (
            f"  [Iter {row['iteration']:3d} | {row['stage']}] "
            f"hands={row['total_hands']:6d} p_loss={row['policy_loss']:+.4f} "
            f"v_loss={row['value_loss']:.4f} r_loss={row.get('range_loss', 0.0):.3f} "
            f"m_loss={row.get('move_loss', 0.0):.3f} ent={row['entropy']:.3f} "
            f"vpip={row['vpip']:.2f} pfr={row['pfr']:.2f}"
        )
        if "call_rate" in row:
            msg += f" call={row['call_rate']:.2f} af={row['af']:.2f}"
        if "kl_anchor" in row:
            msg += f" kl={row['kl_anchor']:.4f}"
        msg += f" ({row['elapsed_s']}s)"
        print(msg, flush=True)

    anchor_cache: dict[str, float] | None = None
    if args.elo_every > 0:
        anchor_init = run_pairwise_elo_tournament(
            None,
            hands_per_matchup=args.elo_hands,
            seed=7000,
        )
        anchor_cache = anchor_init["anchor_elos"]
        print(
            f"Calibrated fixed anchor Elos (seed=7000): {anchor_cache} | "
            f"FamousProMax={anchor_init['famous_pro_max_elo']:.1f}",
            flush=True,
        )

    for step_idx in range(1, args.cycles + 1):
        if args.max_minutes is not None and (time.time() - t_start) >= float(args.max_minutes) * 60.0:
            print(
                f"\n>>> Max wall-clock budget ({args.max_minutes} min) reached before Cycle {len(audit_cycles)}. "
                "Proceeding to final unseen-seed verification.",
                flush=True,
            )
            break
        cycle = len(audit_cycles)
        print(
            f"\n>>> Starting Closed-Loop Cycle {cycle} (step {step_idx}/{args.cycles}) | "
            f"weights={trainer.curriculum_weights}",
            flush=True,
        )

        c_frac = (step_idx - 1) / float(max(1, args.cycles - 1))
        if args.lr_ppo is not None:
            lr_ppo = max(5.0e-6, float(args.lr_ppo) * (1.0 - 0.55 * c_frac))
        elif args.resume:
            lr_ppo = max(2.5e-5, 6.0e-5 * (1.0 - 0.55 * c_frac))
        else:
            lr_ppo = max(5e-5, 2.0e-4 * (1.0 - 0.60 * c_frac))

        if args.entropy_start is not None or args.entropy_end is not None:
            e_s = float(args.entropy_start if args.entropy_start is not None else 0.008)
            e_e = float(args.entropy_end if args.entropy_end is not None else 0.004)
            ent0 = e_s + (e_e - e_s) * (0.6 * c_frac)
            ent1 = e_s + (e_e - e_s) * min(1.0, 0.6 * c_frac + 0.4)
        elif args.resume:
            ent0 = max(0.010, 0.016 * (1.0 - 0.35 * c_frac))
            ent1 = max(0.006, 0.010 * (1.0 - 0.40 * c_frac))
        else:
            ent0 = max(0.010, 0.026 * (1.0 - 0.50 * c_frac))
            ent1 = max(0.007, 0.012 * (1.0 - 0.40 * c_frac))

        trainer.run_ppo_steps(
            args.ppo_iters_per_cycle,
            lr=lr_ppo,
            entropy_start=ent0,
            entropy_end=ent1,
            eval_every=args.ppo_iters_per_cycle,
            progress_cb=on_step,
        )
        def _try_promote(cand_audit: dict[str, Any], stage_label: str) -> tuple[bool, dict[str, Any] | None]:
            tag_c = next((sc for sc in cand_audit["scenarios"] if sc["key"] == "tag_sharks"), None)
            tag_af_c = float(tag_c["aggression_factor"]) if tag_c is not None else 0.0
            cand_score = (
                int(cand_audit["scenarios_passed"]),
                float(cand_audit["min_bb_per_100"]),
                float(cand_audit["overall_bb_per_100"]),
            )
            pw_local: dict[str, Any] | None = None
            if tag_af_c > 5.5:
                print(
                    f"  [Gate] Skipping best.pt promotion ({stage_label}): TAG AF={tag_af_c:.2f} > 5.5",
                    flush=True,
                )
                return False, None
            if cand_score <= trainer.best_score:
                return False, None
            if int(cand_audit["scenarios_passed"]) >= 10 and anchor_cache is not None:
                cpu_cand = copy_cpu_model(trainer.model)
                pw_local = run_pairwise_elo_tournament(
                    cpu_cand,
                    hands_per_matchup=args.elo_hands,
                    include_mcts=False,
                    seed=7000 + cycle * 13,
                    anchor_elos_cache=anchor_cache,
                )
                _print_pairwise_elo(f"Cycle {cycle} Promotion Elo Gate ({stage_label})", pw_local)
                if not bool(pw_local.get("beats_famous_pros_raw", False)):
                    print(
                        f"  [Gate] Skipping best.pt promotion ({stage_label}): "
                        f"Raw Elo {pw_local.get('raw_elo', 0.0):.1f} <= ProMax {pw_local.get('famous_pro_max_elo', 2128.2):.1f}",
                        flush=True,
                    )
                    return False, pw_local
            return trainer._update_elo_and_save(None, cand_audit, stage_label), pw_local

        ppo_audit = _run_multi_seed_audit(
            trainer,
            hands_per_seed=args.eval_hands,
            base_seed=5000 + cycle * 17,
            num_seeds=args.eval_seeds,
        )
        improved_ppo, pw_from_gate = _try_promote(ppo_audit, f"Cycle {cycle} PPO Self-Play")

        run_mcts_now = (
            args.mcts_iters_per_cycle > 0
            and args.mcts_every > 0
            and (cycle % args.mcts_every == 0)
        )
        if run_mcts_now:
            trainer.run_mcts_steps(
                args.mcts_iters_per_cycle,
                lr=cfg.lr_mcts,
                eval_every=args.mcts_iters_per_cycle,
                progress_cb=on_step,
            )
            audit = _run_multi_seed_audit(
                trainer,
                hands_per_seed=args.eval_hands,
                base_seed=5000 + cycle * 17,
                num_seeds=args.eval_seeds,
            )
            improved_mcts, pw_mcts = _try_promote(audit, f"Cycle {cycle} PPO+MCTS")
            improved = improved_mcts or improved_ppo
            if pw_mcts is not None:
                pw_from_gate = pw_mcts
        else:
            audit = ppo_audit
            improved = improved_ppo

        _print_audit(f"Cycle {cycle} Stress-Test Audit", audit)
        weights, fb_notes = compute_feedback_adjustments(audit, trainer.curriculum_weights)
        trainer.curriculum_weights = _apply_curriculum_floors(weights)
        for note in fb_notes:
            print(f"  [Feedback] {note}", flush=True)

        pairwise_check = pw_from_gate
        casino_check = None
        mcts_gate_audit = None
        tag_sc = next((sc for sc in audit["scenarios"] if sc["key"] == "tag_sharks"), None)
        tag_af_ok = tag_sc is not None and (1.8 <= float(tag_sc["aggression_factor"]) <= 5.5)
        all_pos = all(float(sc["bb_per_100"]) > 0.0 for sc in audit["scenarios"])
        ready_for_gate = (
            step_idx >= 3
            and audit["all_passed"]
            and all_pos
            and tag_af_ok
            and audit.get("legacy_audit_elo", 0.0) >= args.target_legacy_elo
            and audit["overall_bb_per_100"] >= args.target_overall_bb100
        )
        if ready_for_gate or (args.elo_every > 0 and cycle % args.elo_every == 0):
            cpu_m = copy_cpu_model(trainer.model)
            if pairwise_check is None:
                pairwise_check = run_pairwise_elo_tournament(
                    cpu_m,
                    hands_per_matchup=args.elo_hands,
                    include_mcts=False,
                    seed=7000 + cycle * 13,
                    anchor_elos_cache=anchor_cache,
                )
                _print_pairwise_elo(f"Cycle {cycle} Pairwise MLE Elo", pairwise_check)
            anchor_cache = pairwise_check["anchor_elos"]

            elo_ok = (
                pairwise_check.get("raw_elo", 0.0) >= args.target_pairwise_elo
                and bool(pairwise_check.get("beats_famous_pros_raw", False))
            )
            if ready_for_gate and elo_ok:
                casino_check = run_multi_session_casino_eval(cpu_m, seed=8000 + cycle * 19)
                _print_casino_eval(f"Cycle {cycle} 40-Session Casino Eval", casino_check)
                if casino_check["passed"]:
                    mcts_gate_audit = trainer.run_audit_on_cpu(
                        hands_per_scenario=200, use_mcts=True, seed=91000 + cycle * 13
                    )
                    _print_audit(f"Cycle {cycle} MCTS Gate Audit", mcts_gate_audit)

        if trainer.history:
            trainer.history[-1]["audit"] = audit
            (ckpt_dir / "metrics.json").write_text(json.dumps(trainer.history, indent=2))

        cycle_entry: dict[str, Any] = {
            "cycle": cycle,
            "iteration": trainer.iteration,
            "total_hands": trainer.total_hands,
            "elapsed_s": round(time.time() - t_start, 1),
            "improved_best": improved,
            "elo": trainer.elo,
            "legacy_audit_elo": audit.get("legacy_audit_elo"),
            "audit": audit,
            "feedback": fb_notes,
            "curriculum_weights": dict(trainer.curriculum_weights),
        }
        if pairwise_check is not None:
            cycle_entry["pairwise_elo"] = pairwise_check
        if casino_check is not None:
            cycle_entry["casino_eval"] = {k: v for k, v in casino_check.items() if k != "sessions"}
        if mcts_gate_audit is not None:
            cycle_entry["mcts_gate_audit"] = mcts_gate_audit

        audit_cycles.append(cycle_entry)
        audit_report_path.write_text(json.dumps({"cycles": audit_cycles}, indent=2))

        mcts_ok = (
            mcts_gate_audit is not None
            and mcts_gate_audit["all_passed"]
            and all(float(sc["bb_per_100"]) > 0.0 for sc in mcts_gate_audit["scenarios"])
            and mcts_gate_audit.get("legacy_audit_elo", 0.0) >= args.target_legacy_elo
        )
        if (
            ready_for_gate
            and pairwise_check is not None
            and pairwise_check.get("raw_elo", 0.0) >= args.target_pairwise_elo
            and bool(pairwise_check.get("beats_famous_pros_raw", False))
            and casino_check is not None
            and casino_check["passed"]
            and mcts_ok
        ):
            print(
                f"\n>>> GOAL ACHIEVED at Cycle {cycle}! Raw+MCTS 12/12 passed, "
                f"LegacyAuditElo(Raw={audit['legacy_audit_elo']:.1f}, MCTS={mcts_gate_audit['legacy_audit_elo']:.1f}), "
                f"PairwiseElo={pairwise_check['raw_elo']:.1f} > ProMax={pairwise_check['famous_pro_max_elo']:.1f}, "
                f"Casino40={casino_check['overall_bb_per_100']:+.2f} BB/100.",
                flush=True,
            )
            break

        if args.max_minutes is not None and (time.time() - t_start) >= float(args.max_minutes) * 60.0:
            print(
                f"\n>>> Max wall-clock budget ({args.max_minutes} min) reached after Cycle {cycle}. "
                "Proceeding to final unseen-seed verification.",
                flush=True,
            )
            break

    # Final unseen-seed verification on best.pt (falling back to latest.pt or in-memory model if unpromoted)
    best_path = ckpt_dir / "best.pt"
    latest_path = ckpt_dir / "latest.pt"
    if best_path.exists():
        best_model, best_meta = load_checkpoint(best_path, device="cpu")
    elif latest_path.exists():
        print(
            f"Note: {best_path} not found yet (no cycle promoted best.pt); falling back to {latest_path}.",
            flush=True,
        )
        best_model, best_meta = load_checkpoint(latest_path, device="cpu")
    else:
        print(
            "Note: Neither best.pt nor latest.pt found; falling back to in-memory trainer.model.",
            flush=True,
        )
        best_model = copy_cpu_model(trainer.model)
        best_meta = {
            "iteration": trainer.iteration,
            "total_hands": trainer.total_hands,
            "elo": trainer.elo,
        }
    best_model.eval()
    trainer.model = best_model.to(trainer.device)

    final_raw_h = int(args.unseen_raw_hands) if args.unseen_raw_hands is not None else max(800, args.eval_hands)
    unseen_raw = trainer.run_audit_on_cpu(hands_per_scenario=final_raw_h, use_mcts=False, seed=90000)
    _print_audit("FINAL UNSEEN-SEED AUDIT (Best Checkpoint, Raw Policy)", unseen_raw)

    unseen_mcts = trainer.run_audit_on_cpu(
        hands_per_scenario=args.unseen_mcts_hands,
        use_mcts=True,
        seed=91000,
        num_determinizations=args.mcts_det,
        sims_per_det=args.mcts_sims,
    )
    _print_audit("FINAL UNSEEN-SEED AUDIT (Best Checkpoint + Determinized ISMCTS)", unseen_mcts)

    final_elo_raw_h = int(args.elo_raw_hands) if args.elo_raw_hands is not None else args.elo_hands
    final_pairwise = run_pairwise_elo_tournament(
        best_model,
        hands_per_matchup=final_elo_raw_h,
        include_mcts=True,
        mcts_hands_per_matchup=min(args.elo_mcts_hands, final_elo_raw_h),
        num_determinizations=args.mcts_det,
        sims_per_det=args.mcts_sims,
        seed=92000,
        anchor_elos_cache=anchor_cache,
    )
    _print_pairwise_elo("FINAL PAIRWISE MLE ELO TOURNAMENT (Best Checkpoint)", final_pairwise)

    final_casino = run_multi_session_casino_eval(best_model, sessions_per_tier=8, hands_per_session=100, seed=93000)
    _print_casino_eval("FINAL 40-SESSION MULTI-BUDGET CASINO EVAL (Best Checkpoint)", final_casino)

    final_report = {
        "best_iteration": best_meta.get("iteration", trainer.iteration),
        "total_hands_trained": best_meta.get("total_hands", trainer.total_hands),
        "elo": best_meta.get("elo", trainer.elo),
        "legacy_audit_elo_raw": unseen_raw.get("legacy_audit_elo"),
        "legacy_audit_elo_mcts": unseen_mcts.get("legacy_audit_elo"),
        "pairwise_elo": final_pairwise,
        "casino_eval": final_casino,
        "baseline_audit": audit_cycles[0]["audit"] if audit_cycles else None,
        "unseen_raw_audit": unseen_raw,
        "unseen_mcts_audit": unseen_mcts,
        "cycles": audit_cycles,
    }
    audit_report_path.parent.mkdir(parents=True, exist_ok=True)
    audit_report_path.write_text(json.dumps(final_report, indent=2))
    print(f"\nSaved final audit report to {audit_report_path}", flush=True)


def copy_cpu_model(model: PokerAlphaNet) -> PokerAlphaNet:
    import copy

    cpu_m = copy.deepcopy(model).to("cpu")
    cpu_m.eval()
    return cpu_m


if __name__ == "__main__":
    main()
