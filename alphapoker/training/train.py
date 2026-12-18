"""CLI entry point for pure self-play AlphaPoker training."""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

from alphapoker.model.network import PokerAlphaNet, load_checkpoint
from alphapoker.training.trainer import SelfPlayTrainer, TrainConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AlphaPoker via pure self-play RL + ISMCTS.")
    parser.add_argument(
        "--ppo-iters",
        type=int,
        default=60,
        help="Max Stage 1 League Self-Play PPO iterations (upper cap; pass a large value for --max-minutes/--target-elo runs).",
    )
    parser.add_argument("--hands-per-iter", type=int, default=512, help="Self-play hands per Stage 1 iteration.")
    parser.add_argument(
        "--mcts-iters",
        type=int,
        default=12,
        help="Max Stage 2 AlphaZero ISMCTS iterations (upper cap).",
    )
    parser.add_argument("--mcts-hands-per-iter", type=int, default=96, help="Self-play hands per Stage 2 iteration.")
    parser.add_argument("--eval-every", type=int, default=10, help="Evaluate every N iterations.")
    parser.add_argument("--eval-hands", type=int, default=180, help="Hands per benchmark table.")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Output checkpoint directory.")
    parser.add_argument("--device", type=str, default="auto", help="Training device (auto|cuda|cpu).")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/latest.pt if present.")
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="Optional wall-clock training budget in minutes; stops cleanly after current iteration (bounded by --ppo-iters/--mcts-iters).",
    )
    parser.add_argument(
        "--target-elo",
        type=float,
        default=None,
        help=(
            "Optional early-stop target for composite eval Elo (trainer.elo >= target) checked on eval iterations; "
            "pass a large --ppo-iters cap for extended runs (note: train_goal.py --target-elo targets Pairwise MLE Elo)."
        ),
    )
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    model = PokerAlphaNet()
    latest = ckpt_dir / "latest.pt"
    if args.resume and latest.exists():
        loaded, meta = load_checkpoint(latest)
        if getattr(loaded, "model_version", 1) >= 2:
            model = loaded
            print(f"Resumed v2 checkpoint from {latest} (iter={meta.get('iteration', 0)})")
        else:
            print(f"Found legacy v1 checkpoint at {latest}; starting fresh v2 model.")

    cfg = TrainConfig(
        ppo_iters=args.ppo_iters,
        hands_per_iter=args.hands_per_iter,
        mcts_iters=args.mcts_iters,
        mcts_hands_per_iter=args.mcts_hands_per_iter,
        eval_every=args.eval_every,
        eval_hands=args.eval_hands,
        checkpoint_dir=str(ckpt_dir),
        device=args.device,
    )

    trainer = SelfPlayTrainer(model=model, config=cfg, checkpoint_dir=ckpt_dir)
    stop_event = threading.Event()
    t_start = time.time()
    timer: threading.Timer | None = None

    def _on_timeout() -> None:
        if not stop_event.is_set():
            print(
                f"Max wall-clock budget ({args.max_minutes} min) reached. Stopping cleanly after current iteration.",
                flush=True,
            )
            stop_event.set()

    if args.max_minutes is not None:
        if args.max_minutes <= 0.0:
            _on_timeout()
        else:
            timer = threading.Timer(float(args.max_minutes) * 60.0, _on_timeout)
            timer.daemon = True
            timer.start()

    def on_progress(row: dict) -> None:
        ev = row.get("eval")
        msg = (
            f"[Iter {row['iteration']:3d} | {row['stage']}] "
            f"hands={row['total_hands']:6d} "
            f"p_loss={row['policy_loss']:+.4f} v_loss={row['value_loss']:.4f} "
            f"r_loss={row.get('range_loss', 0.0):.3f} m_loss={row.get('move_loss', 0.0):.3f} "
            f"ent={row['entropy']:.3f} vpip={row['vpip']:.2f} pfr={row['pfr']:.2f}"
        )
        if "call_rate" in row:
            msg += f" call={row['call_rate']:.2f} af={row['af']:.2f}"
        if ev:
            msg += (
                f" | Eval BB/100: Rand={ev['vs_random']['bb_per_100']:+.1f} "
                f"Mixed={ev['vs_mixed']['bb_per_100']:+.1f} "
                f"TAG={ev['vs_tag']['bb_per_100']:+.1f} "
                f"(Elo={row['elo']:.0f}, MCTS={ev['use_mcts']})"
            )
        print(msg, flush=True)
        if args.target_elo is not None and ev is not None and float(row["elo"]) >= float(args.target_elo):
            if not stop_event.is_set():
                print(
                    f"Target Elo reached: trainer.elo={float(row['elo']):.1f} >= {float(args.target_elo):.1f}. Stopping cleanly.",
                    flush=True,
                )
                stop_event.set()
        if args.max_minutes is not None and (time.time() - t_start) >= float(args.max_minutes) * 60.0:
            _on_timeout()

    try:
        summary = trainer.train(stop_event=stop_event, progress_cb=on_progress)
    finally:
        if timer is not None:
            timer.cancel()
    print("Training complete:", summary, flush=True)


if __name__ == "__main__":
    main()
