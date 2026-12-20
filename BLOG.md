# Teaching an AI Poker From Scratch: Zero Human Hands, Card-Removal Beliefs, and the Unseen Sharks That Exposed Its Blind Spots

*Building a 1.47M-parameter self-play No-Limit Hold'em agent with Determinized PUCT ISMCTS and a playable browser casino—and sharing every place it wins and bleeds.*

> **Fun-Project Disclaimer:** AlphaPoker is a personal, open-source research showcase built purely for curiosity, reinforcement learning experimentation, and education. It is **not** a commercial GTO solver (like PioSOLVER or Pluribus), a real-money poker bot, or gambling/financial advice. All winrates reflect finite-sample simulated environments with real variance and documented failure modes.

---

## TL;DR

Can a compact **1.47-million-parameter** (`5.90 MB`) neural network learn multi-player No-Limit Texas Hold'em from **zero human hand histories**, adapt seamlessly across **$10 micro tables and $3,000,000+ high-roller tables**, and play live in your browser?

Over **1,249 training iterations (~1.355 million self-play hands)**, AlphaPoker's best checkpoint (`checkpoints/best.pt`, Cycle 34, 825,140 hands) cleared all **12/12** training-gate stress conditions at **+229.45 BB/100**, reached **2262.6 anchored Bradley-Terry Pairwise MLE Elo** with PUCT search (ahead of our strongest scripted pro benchmark at **2128.2**), and finished profitable across **5/5** casino budget tiers (**75%** positive sessions) in a 4,000-hand multi-stakes evaluation.

Then we stress-tested that exact same checkpoint on **unseen random seeds** and a **fresh 5-seed variance probe**—and the picture got much more interesting. On unseen seeds, AlphaPoker's pass rate dropped from **12/12 to 9/12**, exposing real struggles against tight regulars and a HUD-adaptive exploitative shark (`-23.69 BB/100` in head-to-head MCTS Elo, `-55.25 BB/100` on an unseen MCTS seed).

> **Quick Poker Glossary for ML Readers:** **BB/100** = big blinds won per 100 hands (standard poker winrate metric); **VPIP** = % of hands a player voluntarily puts chips in preflop; **PFR** = % of hands raised preflop; **AF** = postflop Aggression Factor `(bets + raises) / calls`; **SPR** = Stack-to-Pot Ratio (remaining effective stack divided by current pot).

This post walks through how AlphaPoker works—from beginner intuition to PyTorch and PUCT equations—why its card-removal belief network punches far above its weight, and what those unseen-seed losses taught us about poker AI.

![AlphaPoker Casino Table with AlphaGo Brain Inspector coaching Hero holding 8h 9h on a Kh 3h Th flop](./docs/assets/ui_table_coach.png)
*Caption: AlphaPoker's live Casino Table (`Play vs AI`) after clicking "Ask AlphaPoker Coach." Holding `8♥ 9♥` (a flopped flush!) on a `K♥ 3♥ T♥` monotone board in a `$12` pot, the AlphaGo Brain Inspector runs PUCT ISMCTS (`6 dets · 84 sims · 312.3 ms`), estimates `68%` win probability and `+11.75 BB` EV, and compares the neural prior `P(a)` (blue) against the search-refined policy `π(a)` (gold)—favoring a `33% Pot ($8)` value bet (`45%`, `Q = +17.6 BB`) over `100% Pot ($18)` (`32%`, `Q = +3.7 BB`).*

---

## 1. Why Poker Is Harder Than Chess or Go

If you have ever wondered why AlphaZero conquered chess and Go in days, yet poker remained a grand AI challenge for years, the simplest intuition is **Fog of War vs. an Open Chessboard**.

In chess or Go, both players stare at the exact same board. Nothing is hidden. If a search tree explores 10 moves ahead, every piece's position is public fact.

No-Limit Texas Hold'em breaks almost every assumption that makes classic board-game search clean:

- **Hidden information:** You see 2 private hole cards out of 52 (`1,326` possible starting combos, or `1,225` once you look at your own hand) and up to 5 community cards. Every opponent's decision changes what hands they might still hold.
- **Wildly shifting stakes and stacks:** In a casino cash game, one player might sit down with `$10`, another with `$200`, and a whale at a high-roller table with `$3,000,000`. Players also bust, rebuy, or walk away mid-session.
- **Why naive lookahead cheats—or breaks:** If you drop standard Monte Carlo Tree Search (MCTS) onto a poker table and let the search engine read opponent hole cards during simulated rollouts, you get **information leakage** (your AI secretly plays like it has X-ray vision). On the flip side, if your AI simply guesses one random hand for each opponent and runs minimax assuming everyone sees all cards, it plays over-confidently as if its opponents know what it holds.

AlphaPoker's UI actually makes this hidden-information gap visible. Below is **Watch AI Battle** with **X-Ray Cards** turned on—showing what *you* as a human spectator can peek at (`A♣ 7♦`, `4♣ 2♣`, `A♥ 6♦`, folded `2♥ 2♦`), while every AI seat is strictly blind to those cards under the hood.

![AlphaPoker Watch AI Battle mode with X-Ray Cards enabled revealing hidden hands](./docs/assets/ui_spectate_xray.png)
*Caption: `Watch AI Battle` with `X-Ray Cards` toggled on at a 6-max `$1/$2` table (`$6` pot on `6♥ 8♥ J♣`). Spectators can inspect every seat's hole cards and live HUD stats (`VPIP`, `PFR`, `AF`), while `VegasViper (Alpha)` is next to act. The Brain Inspector currently shows the last move by `MacauShark (TAG)`—a rule-based TAG benchmark agent whose diagnostic stub displays uniform `13%` prior bars (`0 dets · 1 sims · 0.0 ms`).*

---

## 2. Innovation #1: One Brain for $10 Micro Tables and $3M Nosebleed Games

### The Beginner Intuition

Imagine training a poker AI exclusively at `$1/$2` tables with `$200` stacks, and then dropping it into a `$5,000/$10,000` high-roller room with `$3,000,000` stacks. If the neural network saw raw dollar amounts (`$200` vs `$3,000,000`), its activations would blow up by 15,000× and its policy would fall apart.

Even normalizing linearly by big blinds (`stack / BB`) is tricky when one player buys in for `10 BB` (short-stack push/fold) and another sits with `350 BB` (deep-stack implied odds).

AlphaPoker solves this in `alphapoker/model/features.py` with a **strictly zero-leakage, scale-invariant 560-dimensional observation vector** (`OBS_DIM = 560`). Every chip quantity is divided by the big blind `BB` and compressed through a smooth logarithmic saturating curve:

- `log_bb(x) = tanh(ln(1 + max(0, x / BB)) / scale)`

Whether a table plays `$0.01/$0.02`, `$1/$2`, or `$5,000/$10,000`, multiplying every blind, stack, buy-in, and bet by a constant produces the **exact same 560 numbers**—all bounded cleanly in `[-1.0, 1.0]`.

### For ML & Poker Experts: Exact `560`-Dim Layout & Contracts

In `encode_observation(table, seat)`, the 560 floats break down into seven zero-leakage blocks:

- **`[0..51]` Hero hole cards:** One-hot 52-card vector (only `table.seats[seat].hole`).
- **`[52..103]` Public board cards:** One-hot 52-card vector for flop/turn/river.
- **`[104..125]` 22 card & draw features:** Normalized hand category, kicker strength, flush/straight draws, overcards (`extract_card_features`).
- **`[126..137]` 12 board-relative texture features:** Paired/monotone/connected board indicators, top-pair/overpair flags, nut-draw proximity (`extract_board_relative_features`).
- **`[138..167]` 30 global & effective-scale context features:** Log-compressed `pot_bb`, `to_call_bb`, `hero_stack_bb`, `eff_stack_bb`, `pot_odds`, `eff_spr`, `call_to_eff`, `hero_commit_frac`, relative seat from button, active/all-in counts, and stack-to-buyin PnL.
- **`[168..391]` 7 clockwise relative opponent slots (`7 × 32 = 224`):** Seat occupancy/folded/all-in flags, log-compressed stack/street-bet/total-contrib, effective stack vs hero, persistent HUD stats (`vpip`, `pfr`, `aggression_factor / 5`, `fold_to_bet`, `wsd_rate`), current-hand last action one-hot (`9`), preflop-raiser flag, and max bet-over-pot ratio.
- **`[392..559]` Extended hand action history (`24 × 7 = 168`):** Last 24 actions of the current hand encoded by relative actor seat, street, normalized action ID, log-compressed `amt_bb`, `amt_over_pot`, preflop-raise flag, and all-in flag.

Two unit tests lock these guarantees down permanently: `test_zero_leakage_invariance_model_tracker_and_ismcts` (replacing opponents' hidden cards and the undealt deck leaves model predictions, range beliefs, and search outputs bit-identical) and `test_budget_scale_invariance` (`$10`, `$1K`, and `$3M` scaled tables yield identical action distributions).

---

## 3. Innovation #2: Crossing Out Dead Hands & Anticipating Moves (`PokerAlphaNet` v2)

### The Poker Analogy: "Crossing Out Dead Hands"

Suppose you hold `A♠ K♠` and the flop lands `A♥ 7♣ 2♦`. How likely is it that the tight player who 3-bet you preflop (re-raised an open raise) has `AA`?

Before you looked at your hand and the flop, there were **6 combinations** of `AA` in a 52-card deck. Now `A♠` is in your hand and `A♥` is on the board. Only two Aces remain in the universe (`A♦` and `A♣`), leaving just **1 combination** of `AA` (`A♦ A♣`)—an 83% reduction!

Most end-to-end RL poker agents throw raw card one-hots into a black-box MLP and hope it rediscovers combinatorics. AlphaPoker bakes exact deck combinatorics directly into the forward pass.

### How the Belief Loop Works (`1,468,829` Parameters)

Inside `alphapoker/model/network.py`, `PokerAlphaNet` (v2, **1,468,829 parameters**—nearly 2.6× larger and far richer than `LegacyPokerAlphaNetV1`'s 312-dim / **563,707-parameter** trunk) connects four specialized stages:

1. **Pre-Norm Residual Trunk (`hidden_dim=320`, 4 `PreNormResBlock`s with `LayerNorm` + `SiLU`):** Extracts a shared public+private game representation `h`.
2. **Card-Removal Opponent Range Head (`opp_range_head`):** For each of the 7 clockwise opponent slots, concatenates `h` with that seat's 32-dim feature slot and predicts logits over the **169 canonical starting hand classes** (`AA..22`, `AKs..32s`, `AKo..32o`). Crucially, the network reads `obs[:, 0:104]` (hero + board cards), computes exact surviving combinations across all **1,326 two-card combos**, masks blocked classes (`legal_counts == 0`) to `-1e9`, and adds the exact combinatorial prior:
   - `range_logits_masked = where(legal, logits + ln(legal_counts), -1e9)`
   - Verified directly on `checkpoints/best.pt` (`test_trained_checkpoint_range_shift_coherence`): when an opponent 3-bets from under-the-gun instead of limping (just calling the big blind preflop), the model shifts probability mass strongly toward `AA/KK/QQ/JJ/TT/AK/AQ` and away from disconnected trash (`72o`, `83o`, `94o`).
3. **Range-Conditioned Move Anticipation (`range_encoder -> opp_move_head`):** Each opponent's 169-class belief vector is combined with 16 canonical hand properties (`CANONICAL_PROPS_169`), compressed into a 64-dim `range_emb`, and fed into `opp_move_head` to predict that seat's next-action distribution over the 9 discrete actions (`[B, 7, 9]`).
4. **Belief Feedback to Hero's Decision Heads:** Every active opponent's `(range_emb, opp_move_probs)` is projected to 64 dims, pooled via **`mean + max`** across active opponents into a **128-dim `belief_ctx`**, and concatenated with `h` before `policy_head`, `value_head` (predicting `symlog(EV_BB)`, inverted via `symexp`), and `win_head`.

In plain English: **First the AI asks "what hands can they still hold?" and "what are they about to do?"—and only *then* decides how to bet, call, or fold.**

---

## 4. Innovation #3: A Poker Coach Whispering Odds (Belief-Driven PUCT ISMCTS)

### The Beginner Intuition

A neural network's raw policy is like a grandmaster's instant gut reaction—it runs in under a millisecond (`0.0 ms` in Brain Inspector). Sometimes, especially in tricky multi-way pots, you want to pause and think: *"If I bet 33% pot here, what will the loose player on my right do? What if I check instead?"*

That is what `DeterminizedISMCTS` (`alphapoker/mcts/ismcts.py`) does, without ever cheating:

1. **Imagine plausible hidden worlds (Determinization):** Using `OpponentRangeTracker` (`alphapoker/model/ranges.py`), AlphaPoker samples `D` complete deals (`6` in the live UI and MCTS audit) **without replacement**, weighting each opponent's hidden two-card hand by `(belief[c] + 1e-5) / remaining_combos[c]`. If an opponent 3-bet preflop, their sampled hands are heavily skewed toward big pairs and broadways.
2. **Hero thinks with PUCT; opponents act with public beliefs:** At Hero's decision nodes, search picks actions using PUCT with a **stack-and-pot-aware Q scale** (`_compute_q_scale`, clamped to `[6.0, 150.0]` BB):
   - `PUCT(a) = tanh(Q_bb(a) / q_scale) + c_puct · P(a) · √N / (1 + N_a)`
   - Unvisited actions start from a cautious First Play Urgency (`FPU = value_est - clamp(0.04 · q_scale, 1.0, 3.0)`).
   - At **opponent** turns inside the tree, AlphaPoker does **not** run Hero's policy on the opponent's imagined hole cards (which would assume Hero knows their cards!). Instead, it samples opponent moves from the cached **public move-anticipation head `P_ant`**, with a light postflop showdown-consistency nudge inside that sampled deal.
3. **Leaf evaluation & advantage-refined policy:** Each newly expanded leaf blends `0.90 · leaf_val_bb + 0.10 · rollout_val_bb`, and at the root, search refines the neural prior smoothly using normalized Q-advantages:
   - `ln π(a) ∝ ln P_raw(a) + 0.60 · (N_a / (N_a + 32)) · tanh((Q_a - Q_mean) / scale)`

Look back at the `ui_table_coach.png` screenshot at the top of this post: with `8♥ 9♥` on `K♥ 3♥ T♥`, the raw network already liked `33% Pot` (`43%`) and `100% Pot` (`33%`), while `Check / Call` had `12%`. After `84` simulations across `6` determinizations (`312.3 ms` on CPU), PUCT sees `Q = +17.6 BB` for `33% Pot` versus only `Q = +3.7 BB` for `100% Pot` (over-betting folds out weaker hands on a monotone board!) and pushes `33% Pot` to **`45%`**. Eagle-eyed readers will notice `Check / Call` actually shows `Q = +17.8 BB`, and unvisited actions (`Fold`, `50%`, `75%`, `150%`, `250%`, `All-In`) all sit at the neural root value baseline (`Q = +5.5 BB`): `33% Pot` still wins the final policy (`45%` vs `12%`) because exponential advantage refinement anchors on `ln P_raw(a)` (`43%` vs `12%`) weighted by visit confidence `N_a / (N_a + 32)` rather than jumping greedily to a low-visit Q-estimate.

---

## 5. Learning From Zero Human Hands: Pure Self-Play League + Closed-Loop Curriculum

### Strict Isolation: Zero Rule-Based Teachers

One of the easiest traps in building a poker AI is accidentally leaking handcrafted poker bots (`TAGAgent`, `GTOBalancedAgent`, etc.) into training. AlphaPoker enforces a hard wall:

- `tests/test_trainer_and_eval.py::test_pure_self_play_integrity_ast_audit` parses the Python AST of the trainer, model, MCTS, and engine modules and **fails the test suite** if any of them even imports `baselines` or references a rule-based agent name.
- `SelfPlayTrainer` learns purely from scratch against a **Hall-of-Fame + recent self-play league** (`alphapoker/training/trainer.py`).

### Two-Stage Training + Automated Failure Feedback

1. **Stage 1 — League Self-Play PPO (64 parallel tables, 15 scenarios):**
   Tables randomize across 2-max Heads-Up to 6-max cash games, `5–350 BB` buy-ins, `$1/$2` to `$5,000/$10,000` stakes, heterogeneous `$10–$3M` stacks, and realistic stop-loss / take-profit / random exit-and-rejoin churn. League opponents gain stylistic diversity solely via pure logit-bias and temperature transforms (`passive_self`, `maniac_self`, `hyper_aggro_self`, `tight_self`, `noisy_self`). Training optimizes within-hand GAE (`γ = 1.0, λ = 0.92`), a macro + sizing entropy bonus with an anti-nit safeguard (boosting entropy to `0.032` if `VPIP < 14%`, `call_rate < 14%`, or `AF > 3.8`), and auxiliary supervised losses `L_range` and `L_move` (including observer-perspective samples from seats that went to showdown).
2. **Stage 2 — AlphaZero ISMCTS Expert Iteration:**
   Generates search-refined trajectories into rolling buffers (`maxlen = 4096`) and distills `mcts_policy` back into the policy head with a KL anchor (`mcts_kl_coef = 0.15`, early-stopping if `KL > 0.015`).
3. **Closed-Loop Curriculum Feedback (`train_goal.py`):**
   Every cycle runs the 12-condition stress suite. Any failing scenario automatically boosts matching self-play scenario weights (`compute_feedback_adjustments`, capped at `5.0`)—without ever touching the evaluation agents themselves.

![AlphaPoker Self-Play Training Trajectory across 1,249 iterations and 1.355M hands](./docs/assets/chart_training_trajectory.png)
*Caption: Verified training trajectory from `checkpoints/metrics.json` (1,249 iterations: 1,224 Stage 1 PPO + 25 Stage 2 ISMCTS, up to `1,355,485` cumulative hands) and `checkpoints/audit_report.json` (37 closed-loop cycles). Note how 180-hand `vs TAG` snapshots (dotted gray) swing wildly across the run from `-266` (`-266.11` at iter `1,193`) to `+311 BB/100` (`+310.83` at iter `953`, and `-266.11` to `+90.56 BB/100` in the post-Cycle-34 tail, iters `1,064–1,249`); how aggressive Cycle 16 curriculum reweighting temporarily dipped overall winrate to `-34.4 BB/100`; and how `best.pt` peaked at Cycle 34 (iter `1,063`, `825,140` hands, `+229.45 BB/100`, `12/12` pass, `LegacyElo 1658.0`). Iterations `1,064–1,249` never cleared Cycle 34's strict multi-seed gate.*

You can inspect all of these checkpoints and closed-loop cycles via `checkpoints/metrics.json` and `checkpoints/audit_report.json` (and the FastAPI `/api/metrics` & `/api/audit` endpoints), shown below in the lab & audit dashboard view:

![AlphaPoker Self-Play Lab and Audit dashboard showing 12-condition matrix and training curves](./docs/assets/ui_selfplay_lab.png)
*Caption: `Self-Play Lab & Audit` view loaded directly from `checkpoints/best.pt`, `metrics.json`, and `audit_report.json`: `825,140` self-play hands, `1658` Legacy Audit Elo, `1,468,829` parameters, unseen-seed `9/12` pass rates (`+191.7 BB/100` Raw, `+192.2 BB/100` MCTS), and Cycles 33–36 feedback logs.*

---

## 6. Where AlphaPoker Excels (Verified Evidence)

Let's look at what the `Cycle 34` checkpoint (`checkpoints/best.pt`) genuinely accomplishes across three independent benchmarks in `checkpoints/audit_report.json`:

### 1. Anchored Bradley-Terry Pairwise MLE Elo (`seed=92000`)

To measure relative strength without relying on arbitrary heuristics, `run_pairwise_elo_tournament` (`alphapoker/training/evaluator.py`) runs symmetric zero-sum matches (half 6-max `3v3`, half Heads-Up `1v1` to cancel seat/deal luck) against 7 fixed anchor bots, pins `Legacy_v1` (`checkpoints/legacy_best_v1.pt`, iter `615`, `563,707` params) at **`1370.8`**, and fits a Bradley-Terry Maximum Likelihood Elo (`scale = 20 BB/100`):

- **`Random`:** `-1879.1`
- **`CallingStation`:** `-235.8`
- **`Legacy_v1` (pinned anchor):** `1370.8`
- **`LAG` (Loose-Aggressive):** `1687.2`
- **`TAG` (Tight-Aggressive):** `2054.6`
- **`GTOBalanced`:** `2093.2`
- **`ExploitativePro` (`FamousProMax` ceiling):** `2128.2`
- **`AlphaPoker_Raw` (No Search, `2,400` hands/matchup):** **`2155.0`** — beats all 7 anchors (`+6.80 BB/100` vs GTOBalanced, `+11.69` vs TAG, `+12.44` vs LAG, `+29.96` vs ExploitativePro, `+130.97` vs Legacy_v1, `+322.73` vs Random, `+651.64` vs CallingStation).
- **`AlphaPoker_MCTS` (PUCT ISMCTS, `300` hands/matchup `train_goal.py` default):** **`2262.6`** — surges **`+176.25 BB/100`** vs GTOBalanced, **`+96.75 BB/100`** vs TAG, **`+46.94 BB/100`** vs LAG, **`+132.25 BB/100`** vs Legacy_v1, and **`+702.75 BB/100`** vs CallingStation—while showing a revealing **`-23.69 BB/100`** loss vs `ExploitativePro` (more on that in Section 7!). Note that MCTS runs `8×` fewer hands per matchup (`300` vs `2,400`) due to CPU search cost, making its per-matchup estimates noisier than Raw's.

![Anchored Pairwise MLE Elo ladder and head-to-head BB/100 matchups vs 7 anchors](./docs/assets/chart_pairwise_elo.png)
*Caption: Anchored Bradley-Terry Pairwise MLE Elo (`seed=92000`; `2,400` hands/matchup Raw vs `300` hands/matchup MCTS `train_goal.py` default). Both `AlphaPoker Raw (2155.0)` and `AlphaPoker + PUCT ISMCTS (2262.6)` clear the `FamousProMax (2128.2)` anchor bar, though MCTS trades an aggressive edge vs `GTOBalanced (+176.3)` and `TAG (+96.8)` for a `-23.7 BB/100` vulnerability against `ExploitativePro`.*

### 2. Multi-Budget 40-Session Casino Evaluation (`seed=93000`)

Across 40 independent 100-hand sessions (`4,000` hands total) spanning five distinct bankroll tiers, AlphaPoker passed **5/5 tiers** with **75.0% (30/40) profitable sessions**:

- **Micro `$10` (`5 BB` ultra-short stacks at `$1/$2`):** `+12.81 BB/100` (`6/8` positive, `+$205`, surviving `65` rebuys over 800 hands)
- **Standard `$1,000`:** `+186.45 BB/100` (`7/8` positive, `+$14,916`)
- **VIP `$20,000`:** `+303.19 BB/100` (`5/8` positive, `+$242,548`)
- **High-Roller `$3,000,000+`:** `+203.91 BB/100` (`6/8` positive, `+$16,312,595`)
- **Heterogeneous Mixed-Budget (`$10..$3M`):** `+4,723.81 BB/100` (`6/8` positive, `+$75,581`)

> **Important statistical caveat on `mixed_heterogeneous`:** Why does `mixed_heterogeneous` show `+4,723.81 BB/100` on `seed=93000`, yet lost **`-184,347.75 BB/100`** during Cycle 34's own `casino_eval` (dragging Cycle 34's 40-session overall average to `-36,707.44 BB/100`)? Because that stress tier mixes **`$3,000,000` stacks at `$1/$2` blinds** (`1,500,000 BB` deep!). When two `$3M` stacks clash at `$2` big blinds, a single pot swings hundreds of thousands of big blinds—so `BB/100` in that tier measures extreme stack-asymmetry survival rather than a normal `100 BB` cash-game winrate.

### 3. Interactive Profit Simulator (`$1/$2` Live Casino Preset)

Running the built-in Profit Simulator with the `Casino $1/$2 ($200 buy-in · 15×40)` preset against a `Realistic Casino (Mixed Fish, Gamblers & Regs)` pool (`seed=191195`, 600 games in `1.4s`, Raw Neural Policy) produces a concrete bankroll curve any poker player recognizes: **10/15 (67%) profitable sessions**, **`+$2,837` net profit** (`+$189/session`, `+$142/hr` live pace, `+236.42 BB/100`), a realistic **`-$431` max drawdown** (requiring 1 rebuy in Session #10), and **93% time spent in profit**.

![AlphaPoker Profit Simulator showing +$2,837 net profit across 15 casino $1/$2 sessions](./docs/assets/ui_profit_simulator.png)
*Caption: Live `Profit Simulator` run (`seed=191195`, Raw Neural Policy, `600` games across `15` sessions at `$1/$2` with `$200` buy-ins): `+$2,837` net (`+$189/session`), `10/15` winning sessions, `-$431` worst dip (`1` rebuy), and `VPIP 17% / PFR 10% / AF 3.03`.*

---

## 7. Where AlphaPoker Struggles (Candid Limitations & Variance)

If we stopped at Cycle 34's `12/12` gate and `2262.6` Elo, this would look like a victory lap. **It isn't.**

When `train_goal.py` tested `checkpoints/best.pt` on completely unseen evaluation seeds (`seed=90000` for Raw, `seed=91000` for MCTS), the pass rate fell from **12/12 to 9/12** in both modes—and the misses were concentrated at the toughest tables:

- **Unseen Raw Audit (`seed=90000`, 2,000 hands/scenario = 24,000 hands):** Overall `+191.72 BB/100`, `LegacyAuditElo = 1579.8`, **9/12 pass**. It crushed soft, loose, heads-up, and multi-budget tables (`Calling Stations +562.7`, `Deep-Stack +447.7`, `Random-Budget +346.6`, `Any-Budget +200.6`, `Heads-Up +182.8`, `High-Roller +132.3`), **but failed all three tight/pro 6-max rooms**:
  - `tag_sharks`: **`-58.38 BB/100`** (target `+5.0`, AF `3.91`)
  - `gto_pro_sharks`: **`-5.75 BB/100`** (target `+5.0`, AF `2.59`)
  - `exploitative_pro_sharks`: **`-12.90 BB/100`** (target `+5.0`, AF `1.66`)
- **Unseen MCTS Audit (`seed=91000`, 400 hands/scenario = 4,800 hands, `6×12` search):** Overall `+192.22 BB/100`, `LegacyAuditElo = 1594.0`, **9/12 pass**. Search flipped `tag_sharks` to **`+131.50 BB/100`** and boosted `lag_maniacs` to **`+233.00 BB/100`**, **but failed three scenarios**:
  - `high_roller_millions`: **`-1.92 BB/100`** (target `+20.0`)
  - `gto_pro_sharks`: **`-14.00 BB/100`** (target `+5.0`)
  - `exploitative_pro_sharks`: **`-55.25 BB/100`** (target `+5.0`)

![12-Condition Casino Stress-Test Matrix comparing Untrained Baseline, Cycle 34 Peak, Unseen Raw, and Unseen MCTS](./docs/assets/chart_12_conditions_strengths_vs_failures.png)
*Caption: Full 12-condition stress-test breakdown from `checkpoints/audit_report.json`. Above the dotted line, AlphaPoker transforms deeply negative untrained baselines (`-287` to `-1257 BB/100`) into consistent wins across Raw and MCTS. Below the dotted line, unseen seeds expose sharp drops against tight/GTO/exploitative 6-max sharks (such as Raw `TAG -58.4` and MCTS `ExploitativePro -55.3`).*

### Fresh 5-Seed Variance Probe: How Much Is Luck vs. Real Exploitability?

A 400-hand poker sample (or even 2,000 hands in a high-aggression game) has massive natural variance. Did `Cycle 34` get lucky on its 2-seed gate, or did `seed=91000` get unlucky?

To separate **finite-sample variance** from **structural weakness**, we ran a fresh read-only evaluation on `checkpoints/best.pt` across **5 independent seeds (`10101, 20202, 30303, 40404, 50505`) × 400 hands/scenario** (`temperature=0.55`, `6 dets × 12 sims` for MCTS):

![Fresh 5-seed variance probe on checkpoints/best.pt showing per-seed spread vs mean and std](./docs/assets/chart_multi_seed_variance.png)
*Caption: Fresh 5-seed evaluation (`400` hands/seed) on `checkpoints/best.pt`. Left: Raw policy dominates soft/mixed rooms (`Calling Stations +537.8 ± 331.0`, `5/5`; `Random-Budget +474.9 ± 130.2`, `5/5`; `LAG +117.7 ± 76.4`, `4/5`) while hovering near zero with wide variance against sharks. Right: PUCT ISMCTS `6×12` swings `GTO Pro Sharks` positive (`μ=+49.9 ± 92.0`, `4/5` pass), showing `seed=91000`'s `-14.0` was bad luck—while `TAG Sharks` (`μ=-33.2 ± 116.8`, `2/5` pass) and `Exploitative Pro` (`μ=-19.5 ± 111.5`, `3/5` pass, min `-211.1`) reveal genuine instability.*

Three honest takeaways jump off that chart:

1. **Single-seed poker audits can fool you in *both* directions.**
   - Against `GTO Pro Sharks`, Raw averaged `-10.55 ± 51.73 BB/100` (`3/5` seeds passed, pulled down by a `-101.50` cooler on `seed=10101`), while PUCT MCTS jumped to **`+49.85 ± 92.00 BB/100` (`4/5` seeds passed, max `+149.88`)**—proving `audit_report.json`'s single-seed MCTS score of `-14.00` (`seed=91000`) understated MCTS's average edge vs GTO!
   - Conversely, against `TAG Sharks`, `seed=91000` scored `+131.50` with MCTS, yet across 5 fresh seeds MCTS averaged **`-33.15 ± 116.78 BB/100` (`2/5` pass, swinging from `-176.38` to `+87.75`)**. And Cycle 34 itself benefited from **checkpoint selection across 37 cycles**: picking the highest-scoring cycle on a 2-seed × 500-hand gate inevitably captures some positive variance.
2. **HUD-Adaptive Sharks Trap Over-Aggressive Lines (`ExploitativeProAgent`).**
   Look inside `alphapoker/training/baselines.py`: `ExploitativeProAgent` explicitly computes a rolling confidence-weighted table HUD (`vpip`, `pfr`, `af`, `f2b`) and switches into **`is_maniac_table` trap mode** whenever an opponent's `max_af >= 2.4`—checking monsters 40% of the time on flop/turn to induce bluffs, calling down lighter (`pot_odds + 0.04`), and widening jam calls. Meanwhile, AlphaPoker's `AF` reached **`3.91` (Raw) and `4.60` (MCTS)** against `TAG Sharks`, and its Raw/MCTS scores vs `Exploitative Pro` averaged `-7.50 ± 50.50` (`1/5` pass) and `-19.47 ± 111.49` (`3/5` pass, crashing to `-211.12` on `seed=10101`), matching the `-23.69 BB/100` loss in Pairwise Elo. Because self-play league opponents don't adaptively slow-play based on AlphaPoker's live HUD profile, the model hasn't fully learned to gear down when a shark sets a trap.
3. **9-Action Discretization & Shallow CPU MCTS Budget (`6 × 12` = 72 sims).**
   AlphaPoker compresses No-Limit Hold'em's continuous bet slider into **9 discrete actions** (`Fold`, `Check/Call`, `33%`, `50%`, `75%`, `100%`, `150%`, `250%`, `All-In`) and runs only **72 simulations per decision** (`6 dets × 12 sims`) during evaluation (`84` in the Coach UI) to keep interactive play snappy at ~`300 ms` on CPU. Unlike Libratus or Pluribus—which solve continuous/fine-grained subgames via Counterfactual Regret Minimization (CFR+) across thousands of iterations—a shallow 72-sim PUCT pass cannot compute true Nash equilibrium indifference frequencies against tight, reactive sharks.

---

## 8. Streamlined Interactive UI, How to Play & Gamified Boss Challenges

To make it effortless to *feel* how AlphaPoker plays in practice—not just read Elo tables—the live Web UI (`frontend/` + `server/app.py`) was streamlined into a single-view casino table with native HTML `<dialog>` modals (**Setup**, **Rules**, **Results**) and a live **Side Inspector**:

- **Top Bar Navigation:** Switch between **`Player vs AI`** and **`Auto Model`**, track live `Session X/N · Game Y/M` progress, toggle **`X-Ray Cards`** to peek at hidden hands, or open **`Setup`**, **`Rules`**, and **`Results`** modals.
- **Clear Role Badges:** Every seat around the oval is labeled **`YOU`**, **`AI MODEL`** / **`AI CLONE`**, **`NPC`**, or **`BOSS`**.
- **Side Inspector (`Budget & Series P&L` + `Model Action Space`):** Tracks Starting Budget, Current Budget, Net P&L (`$` / `BB` / `%`), and the current **Series Leader**, right above AlphaPoker's real-time 9-action distribution (`Prior P(a)` vs `Search π(a)`, `Visits N`, `Q (BB)`, Win Prob, EV, and a plain-English reasoning summary).
- **How to Play (`Player vs AI`):** Open **`Setup`** to pick stakes and `X` sessions × `Y` games/session, act from the bottom dock (`Fold`, `Check/Call`, pot-fraction raises, slider, `All-In`), click **`Ask Coach`** anytime for live PUCT ISMCTS advice, and see who wins the full series in **`Results`**.
- **How to Run (`Auto Model`):** Choose **`Self`**, **`NPCs`**, or one of **5 Gamified Boss Challenges** (`All-In Bandit`, `Nit Fortress`, `Mirror Hydra`, `Shark Gauntlet`, `Chaos Carnival`), step move-by-move with **`Step 1 Move`**, or click **`Fast-Forward Session`** / **`Fast-Forward All`** to jump straight to the series verdict.

![AlphaPoker simplified Player vs AI UI with seat badges, Budget and Series P&L, and Model Action Space](./docs/assets/ui_player_vs_ai.png)
*Caption: Streamlined `Player vs AI` view showing distinct `YOU`, `AI MODEL`, `AI CLONE`, and `NPC` seat badges, real-time `Budget & Series P&L` tracking, and the `Model Action Space` inspector with PUCT ISMCTS telemetry and reasoning.*

![AlphaPoker Auto Model facing the All-In Bandit gamified boss challenge](./docs/assets/ui_auto_challenge.png)
*Caption: `Auto Model` mode facing the `All-In Bandit` gamified challenge (`BOSS` badges), displaying table lifecycle events (exits/rejoins), live `Budget & Series P&L`, and `PUCT ISMCTS` visit counts `N` and `Q (BB)` values.*

![AlphaPoker Session and Series Results modal showing overall winner after 3 sessions](./docs/assets/ui_series_results.png)
*Caption: Native `<dialog>` `Session & Series Results` modal after fast-forwarding a 3-session × 10-game `All-In Bandit` series—making real-world variance and per-session P&L immediately tangible.*

---

## 9. Try It Yourself & Reproducibility Guide

Despite those clear limits, AlphaPoker is genuinely fun to play against, inspect, and hack on. Because the pre-trained **`checkpoints/best.pt` (`5.90 MB`)** and Elo anchor **`checkpoints/legacy_best_v1.pt` (`2.27 MB`)** are committed right in the repository, you can launch the casino table in under two minutes with zero training.

### Quick Start (Play & Inspect Immediately)

```bash
git clone https://github.com/patelvishwa112/Alpha-poker.git
cd Alpha-poker

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
./run.sh
```

Open **`http://127.0.0.1:8765`**, deal yourself a hand, toggle **X-Ray Cards** when you want to see how opponents are playing, click **Ask Coach** on tough turns or rivers to compare the network's gut prior against PUCT search Q-values in real time, or switch to **Auto Model** and launch a **Gamified Bot Challenge**.

### Verify the Test Suite (Including AST Self-Play Isolation)

```bash
.venv/bin/pytest -q
```

### Retrain for Longer Timeframes or a Target Elo

Want to push past `Cycle 34`—for instance, tightening `AF`, expanding the action tree, or training overnight? Both CLIs support **`--max-minutes`** (wall-clock budget) and **`--target-elo`** (stopping early once your target Elo is hit). Use a custom `--checkpoint-dir` so you preserve the included `checkpoints/best.pt`:

```bash
# 1. Timed standard PPO + ISMCTS run (e.g., 2 hours wall-clock)
.venv/bin/python alphapoker/training/train.py \
  --ppo-iters 100000 --mcts-iters 100 --max-minutes 120 \
  --checkpoint-dir runs/timed_ppo

# 2. Closed-loop curriculum feedback targeting Pairwise MLE Elo 2200
.venv/bin/python alphapoker/training/train_goal.py \
  --cycles 200 --target-elo 2200 --max-minutes 360 \
  --checkpoint-dir runs/elo_2200
```

*(Full setup instructions, UI navigation guide, `train.py` vs `train_goal.py` Elo definitions, `--resume` tips, and optional Git LFS notes live in [README.md](./README.md). If you cross-post this Markdown to Medium or Substack, upload the 11 local PNGs from `docs/assets/` directly into the editor.)*

---

## Closing Thought

AlphaPoker started as a personal experiment: *how far can a single laptop-friendly `1.47M`-parameter neural network go in No-Limit Hold'em with zero human data, explicit card-removal range beliefs, and browser-speed ISMCTS?*

Far enough to sit at a `$1/$2` table or `$3M` whale room, beat scripted `TAG`, `LAG`, and `GTOBalanced` benchmarks over multi-thousand-hand matches, and explain every bet size in a live Brain Inspector—yet still honest enough to show you the exact unseen seeds where adaptive sharks punish its aggression.

If you love poker, reinforcement learning, or inspecting what happens inside a search tree when the cards are hidden: **clone the repo, fire up `./run.sh`, turn on Coach + X-Ray, and see if you can exploit it yourself.**
