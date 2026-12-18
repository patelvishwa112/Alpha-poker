# AlphaPoker

**Pure zero-data self-play reinforcement learning + belief-driven Determinized ISMCTS for multi-player No-Limit Hold'em — complete with a live Casino Table Web UI, Brain Inspector, Profit Simulator, and Self-Play Lab.**

> **Fun-Project Disclaimer:** AlphaPoker is a personal, open-source research showcase exploring AlphaGo-style zero-data self-play and imperfect-information search in multi-player No-Limit Hold'em. It is **not** a commercial GTO solver, real-money bot, or gambling/financial advice tool. All evaluations have finite-sample variance and documented strengths and limitations (see [BLOG.md](./BLOG.md)).

---

## What Makes AlphaPoker Different

1. **Pure Self-Play Isolation (Zero External Data or Rule-Based Teachers):** `SelfPlayTrainer` trains strictly from scratch against a Hall-of-Fame + recent self-play league (`alphapoker/training/trainer.py`). Rule-based baseline agents (`alphapoker/training/baselines.py`) are used **only** for post-hoc evaluation and the Web UI table—enforced automatically by `test_pure_self_play_integrity_ast_audit`.
2. **Scale-Invariant Zero-Leakage Observation (`OBS_DIM = 560`):** `encode_observation` uses log-ratio + `tanh` normalization across stacks, pots, and bet sizes so a $10 micro table, $1,000 standard table, and $3,000,000 high-roller table produce identical observations when scaled, while never reading opponent hole cards or the undealt deck.
3. **Belief-Driven Multi-Head Network (`PokerAlphaNet` v2, 1,468,829 parameters):**
   - Predicts 169-class canonical opponent hand ranges per seat (`opp_range_head`) with exact 1,326-combo card-removal masking.
   - Encodes those inferred ranges to anticipate opponent next-action probabilities (`opp_move_head`) and feeds that belief context into hero's policy, symlog BB value, and win-probability heads.
4. **Belief-Driven Determinized PUCT ISMCTS (`DeterminizedISMCTS`):** Samples hidden opponent hands weighted by `OpponentRangeTracker` beliefs without replacement, normalizes Q-values dynamically across blind/stack scales, and refines the neural prior with search advantage.
5. **Pre-Trained Checkpoint Included:** `checkpoints/best.pt` (5.90 MB, Cycle 34, iteration 1,063, 825,140 hands) and the Elo anchor `checkpoints/legacy_best_v1.pt` (2.27 MB) are included directly in Git so you can launch and play immediately after cloning.

---

## Repository Layout

```text
alphapoker/
├── alphapoker/
│   ├── engine/         # Cards, fast 5/6/7-card evaluator, 9-action space, PokerTable
│   ├── mcts/           # DeterminizedISMCTS with card-removal beliefs & PUCT
│   ├── model/          # 560-dim scale-invariant features, PokerAlphaNet v2 & v1, range tracker
│   └── training/       # SelfPlayTrainer, train.py, train_goal.py, auditor, evaluator, simulator
├── server/             # FastAPI backend (GameManager, TrainingManager, SimulationManager)
├── frontend/           # 3-tab Web UI (Casino Table, Profit Simulator, Self-Play Lab)
├── checkpoints/        # Included pre-trained best.pt, legacy_best_v1.pt, and JSON metrics/audits
├── tests/              # Pytest unit, leakage-invariance, AST isolation, and CLI smoke tests
├── pyproject.toml      # Package metadata, dependencies, and pytest configuration
└── run.sh              # Convenience Web UI launcher
```

---

## 1. Environment Setup

Requires **Python 3.11+**.

### Option A: Using `uv` (Recommended)

```bash
git clone <YOUR_REPO_URL>
cd alphapoker

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### Option B: Standard `python -m venv` + `pip`

```bash
git clone <YOUR_REPO_URL>
cd alphapoker

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

Verify the installation:

```bash
.venv/bin/python alphapoker/training/train.py --help
.venv/bin/python alphapoker/training/train_goal.py --help
```

---

## 2. Launch the Web UI Immediately

Because `checkpoints/best.pt` is committed in the repository, you can start the interactive Web UI right away with zero training:

```bash
./run.sh
```

Or run `uvicorn` directly on localhost:

```bash
HOST=127.0.0.1 PORT=8765 .venv/bin/uvicorn server.app:app --host 127.0.0.1 --port 8765
```

Open **http://127.0.0.1:8765** in your browser to explore:
- **Casino Table:** Play vs AI or Watch AI Battle (2–8 seats, $10 micro to $3M+ high-roller tables), toggle **X-Ray Cards**, click **Ask AlphaPoker Coach**, and inspect live neural priors, MCTS visit policies, Q-values, and opponent range beliefs in the **Brain Inspector**.
- **Profit Simulator:** Run configurable multi-session bankroll simulations across casino player pools with game-by-game drill-down.
- **Self-Play Lab & Audit:** View the 12-condition stress-test matrix, training curves, and automated closed-loop feedback history from `checkpoints/metrics.json` and `checkpoints/audit_report.json`.

---

## 3. Run the Test Suite

Run all unit, zero-leakage invariance, pure self-play AST isolation, server API, and CLI tests:

```bash
.venv/bin/pytest -q
```

---

## 4. Retraining AlphaPoker (CLI)

AlphaPoker ships with two training CLIs:
- `alphapoker/training/train.py`: Standard two-stage trainer (Stage 1 League Self-Play PPO + Stage 2 AlphaZero ISMCTS).
- `alphapoker/training/train_goal.py`: Closed-loop curriculum-feedback trainer with multi-seed audits, TAG aggression gating, anchored Bradley-Terry Pairwise MLE Elo, and 40-session casino verification.

> **Important Note on `--resume`:** `checkpoints/latest.pt` and `checkpoints/league_pool.pt` (206 MB) are excluded by `.gitignore`. On a fresh clone, `--resume` only resumes if `checkpoints/latest.pt` exists locally (either from a prior local run, or by copying the included pre-trained checkpoint first):
> ```bash
> cp checkpoints/best.pt checkpoints/latest.pt
> ```
> To keep the repo's pre-trained `checkpoints/` untouched while experimenting, pass a custom `--checkpoint-dir` (e.g., `--checkpoint-dir runs/exp1`).

### A. Standard PPO + ISMCTS Training (`train.py`)

```bash
.venv/bin/python alphapoker/training/train.py \
  --ppo-iters 60 \
  --hands-per-iter 512 \
  --mcts-iters 12 \
  --mcts-hands-per-iter 96 \
  --eval-every 10 \
  --checkpoint-dir runs/standard
```

### B. Wall-Clock Time-Based Retraining (`--max-minutes`)

Use `--max-minutes` when you want to train for a fixed time budget (e.g., 2 hours overnight or 10 hours on a workstation). Because `--ppo-iters` (in `train.py`) and `--cycles` (in `train_goal.py`) remain upper caps, pass a large cap alongside `--max-minutes`:

```bash
# Standard trainer for up to 120 minutes
.venv/bin/python alphapoker/training/train.py \
  --ppo-iters 100000 \
  --mcts-iters 100 \
  --max-minutes 120 \
  --checkpoint-dir runs/timed_ppo

# Closed-loop goal trainer for up to 180 minutes
.venv/bin/python alphapoker/training/train_goal.py \
  --cycles 200 \
  --max-minutes 180 \
  --checkpoint-dir runs/timed_goal
```

Both scripts stop cleanly at the end of the active iteration/cycle when the budget is reached, saving `latest.pt`, `metrics.json`, and (for `train_goal.py`) running final unseen-seed verification (`audit_report.json`)—falling back to `latest.pt` or the in-memory model if `best.pt` has not yet been promoted.

### C. Target-Elo Retraining (`--target-elo`)

Note the distinction between the two Elo metrics:
- **`train.py --target-elo <ELO>`**: Targets `trainer.elo`, a fast composite heuristic Elo (`1000 + 2.5 * weighted_bb100`) computed on `--eval-every` benchmark snapshots. Stops cleanly once an evaluation iteration reaches `trainer.elo >= target`.
- **`train_goal.py --target-elo <ELO>`**: Convenience alias for `--target-pairwise-elo` (Pairwise Bradley-Terry MLE Elo anchored to `checkpoints/legacy_best_v1.pt = 1370.8`). It still enforces the full multi-gate promotion and verification pipeline (`step_idx >= 3`, 12/12 Raw + MCTS pass, `--target-legacy-elo`, and 40-session `casino_eval`).

```bash
# Fast early-stop on composite eval Elo (train.py)
.venv/bin/python alphapoker/training/train.py \
  --ppo-iters 100000 \
  --eval-every 10 \
  --target-elo 1650 \
  --checkpoint-dir runs/elo_ppo

# Full multi-gate training targeting Pairwise MLE Elo 2150 (train_goal.py)
.venv/bin/python alphapoker/training/train_goal.py \
  --cycles 200 \
  --target-elo 2150 \
  --checkpoint-dir runs/elo_goal
```

---

## 5. Checkpoints & Optional Git LFS

- **Committed directly in Git:**
  - `checkpoints/best.pt` (5.90 MB) — pre-trained `PokerAlphaNet` v2 checkpoint for immediate UI play and evaluation.
  - `checkpoints/legacy_best_v1.pt` (2.27 MB) — `LegacyPokerAlphaNetV1` checkpoint used by compatibility tests and as the `1370.8` Pairwise MLE Elo anchor.
  - `checkpoints/metrics.json`, `checkpoints/audit_report.json`, and `checkpoints/legacy_*` JSON logs.
- **Excluded via `.gitignore`:**
  - `checkpoints/league_pool.pt` (~206 MB) — HOF + recent league state dicts (rebuilt automatically during training).
  - `checkpoints/latest.pt` and `checkpoints/legacy_latest_v1.pt`.

If you fork this repository and want to version-control large custom checkpoints or a 200+ MB `league_pool.pt` in your own Git repo, use [Git LFS](https://git-lfs.com/) (note that `checkpoints/league_pool.pt` is currently listed in `.gitignore`, so remove that line from `.gitignore` first if you want Git LFS to track it):

```bash
git lfs install
git lfs track "checkpoints/league_pool.pt"
git add .gitattributes
```

---

## Further Reading

- **Technical Deep-Dive & Candid Research Blog:** [BLOG.md](./BLOG.md)
- **X (Twitter) Launch Post & Algorithmic Notes:** [X_POST.md](./X_POST.md)
