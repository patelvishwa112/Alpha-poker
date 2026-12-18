# AlphaPoker — X (Twitter) Launch Playbook & Ready-to-Post Deliverable (Free / Non-Subscribed Account)

## 1. How X's Algorithm Ranks Non-Subscribed (Free) Accounts

Based on X's open-source recommendation architecture (`xai-org/x-algorithm`, evolving from the Heavy Ranker to the **Phoenix** transformer retrieval + scoring pipeline), posts in the *For You* feed are ranked by a weighted sum of predicted `(viewer, post)` action probabilities rather than raw follower counts:

### Action Weight Hierarchy (What Moves the Needle)
- **Shares / Copy-Link / DM Sends (`~20x–28x` Like weight):** The strongest positive distribution signal—signals *"send this to a teammate or group chat."*
- **Replies & Quote Posts (`~5x–10x` Like weight; up to `~28x` for mutuals):** Conversation sparks dominate passive taps.
- **Author Reply-Back Multiplier (`prob_reply_engaged_by_author`):** Replying substantively to comments under your own post creates compounding momentum inside the thread.
- **Profile Click + Follow (`~4x` Like weight):** Rewarded when a post signals high-craft technical work worth checking out.
- **Reposts (`~1.0x–1.5x` Like weight) & Likes (`~0.7x–1.0x`):** Likes alone rarely break out of your immediate follower graph.
- **Bookmarks:** Carry little to zero direct positive weight in the core *For You* ranker compared to shares, replies, and quotes.
- **Negative Signals (Severe Penalties):** `Not Interested` (`~-43x`), `Block` (`~-31x` to `-74x`), `Mute` (`~-59x`), and `Report` (`~-234x` to `-369x`). Clickbait, hashtag stuffing, and engagement-bait formatting trigger these quickly.

### Structural Constraints & Opportunities for Non-Subscribed Accounts
While X does not apply a flat "shadowban" to free accounts, unverified accounts face three real constraints:
1. **Strict 280-Character Limit:** Free accounts cannot publish long-form X Articles/essays to accumulate reading dwell time in text alone. **Solution:** Attach **2 crisp, high-contrast native PNG visuals** (`ui_table_coach.png` + `chart_multi_seed_variance.png`) so viewers pause, zoom, and generate strong dwell time right in the feed.
2. **Out-of-Network Discount (`~0.75x`) & Tighter URL/Spam Scrutiny:** Out-of-network candidates from unverified accounts get discounted and face stricter spam filtering when an external link appears in the root post. **Solution:** Put **zero external URLs and zero hashtags** in the Root Post; place the GitHub / `BLOG.md` link in **Reply #1** immediately after posting.
3. **First-Hour Cold-Start Exploration Window (`30–120 min`):** X tests fresh posts on a small initial slice of feeds. Early shares, replies, and active author responses in the first hour determine whether the post escapes into broader ML/poker *For You* clusters before decaying (~48-hour shelf life).

---

## 2. Ready-to-Post X Deliverable

### Root Post (271 / 280 characters — Zero Links, Zero Hashtags)

> I trained a 1.47M-param (5.9 MB) poker AI from zero human data across 1.35M self-play hands.
>
> It hit 2262.6 Elo & swept 12/12 training checks—then dropped to 9/12 on unseen seeds vs adaptive sharks.
>
> Inside: card-removal beliefs, $10–$3M scale invariance & why it bleeds:

**Native Media Attachments (attach both to the Root Post):**
1. `docs/assets/ui_table_coach.png` — Live Casino Table + AlphaGo Brain Inspector (`8♥ 9♥` on `K♥ 3♥ T♥`, `68%` win prob, `+11.75 BB` EV, `6 dets · 84 sims`).
2. `docs/assets/chart_multi_seed_variance.png` — Fresh 5-seed variance probe showing exactly where `best.pt` crushes soft/GTO pools and where unseen sharks exploit it.

---

### Reply #1 — Immediate Self-Reply (271 / 280 chars with placeholder; 267 / 280 chars with live URL)

Post this immediately as a reply to your Root Post. Because X's `t.co` wrapper counts any pasted URL as **23 characters** (versus 27 chars for `[GitHub Repo / BLOG.md URL]`), replacing the placeholder with any live GitHub/blog URL brings the reply to **267 / 280 characters**:

> Under the hood: 560-dim scale-invariant state + 169-hand card-removal range head feeding Determinized PUCT ISMCTS.
>
> Code & full post: [GitHub Repo / BLOG.md URL]
>
> On 400-hand seeds, MCTS beats GTO (+49.9 BB/100) yet loses to ExploitativePro (-19.5)—variance or HUD traps?

---

### Optional Reply #2 — Playable Demo Hook (192 / 280 characters)

Post 5–10 minutes later (or only if early readers ask how to run it) so you don't spam your own thread:

> You can also launch the local browser casino in ~2 minutes (./run.sh), toggle X-Ray Cards to peek at hidden hands, and click Ask AlphaPoker Coach to inspect live Neural Prior vs MCTS Q-values.

---

## 3. First-Hour Execution Playbook

1. **Publish Root Post + 2 PNGs** during an active ML/poker window (e.g., 9:00–11:30 AM ET Tuesday–Thursday).
2. **Post Reply #1 within 30–60 seconds** with your live GitHub / `BLOG.md` URL replacing `[GitHub Repo / BLOG.md URL]`.
3. **Stay online for the first 45–60 minutes:** Reply substantively (don't just write "thanks!") to every technical or poker question to trigger `prob_reply_engaged_by_author` (e.g., share how `ExploitativeProAgent` triggers `is_maniac_table` when `AF >= 2.4`, or how `test_pure_self_play_integrity_ast_audit` isolates training).
4. **Never edit-spam or add hashtags afterward:** Keep the copy clean to avoid negative feedback (`Not Interested` / spam flags).
