(() => {
  "use strict";

  const ALL_ACTIONS = [
    { action_id: 0, name: "Fold", short_name: "Fold" },
    { action_id: 1, name: "Check / Call", short_name: "Check/Call" },
    { action_id: 2, name: "Bet / Raise 33% Pot", short_name: "33% Pot" },
    { action_id: 3, name: "Bet / Raise 50% Pot", short_name: "50% Pot" },
    { action_id: 4, name: "Bet / Raise 75% Pot", short_name: "75% Pot" },
    { action_id: 5, name: "Bet / Raise 100% Pot", short_name: "100% Pot" },
    { action_id: 6, name: "Bet / Raise 150% Pot", short_name: "150% Pot" },
    { action_id: 7, name: "Bet / Raise 250% Pot", short_name: "250% Pot" },
    { action_id: 8, name: "All-In", short_name: "All-In" },
  ];

  const ACTION_SHORT = {
    2: "Bet 33%",
    3: "Bet 50%",
    4: "Bet 75%",
    5: "Bet 100%",
    6: "Bet 150%",
    7: "Bet 250%",
  };

  const STAKES_PRESETS = {
    micro: { bb: 2, buyin: 20, label: "$1/$2 · Micro $20" },
    casino: { bb: 2, buyin: 200, label: "$1/$2 · Casino $200" },
    standard: { bb: 10, buyin: 1000, label: "$5/$10 · Standard $1K" },
    vip: { bb: 100, buyin: 20000, label: "$50/$100 · VIP $20K" },
    highroller: { bb: 10000, buyin: 3000000, label: "$5K/$10K · High-Roller $3M" },
  };

  let gameState = null;
  let mode = "play";
  let xray = false;
  let autoRunning = true;
  let autoTimer = null;
  let aiBusy = false;
  let requestBusy = false;
  let challengesList = [];
  let lastShownResultKey = null;
  let coachTurnKey = null;
  let coachThought = null;

  const $ = (id) => document.getElementById(id);

  function showErrorBanner(err) {
    const msg = err instanceof Error ? err.message : String(err || "Request failed");
    const lcEl = $("lifecycle-banner");
    if (lcEl) {
      lcEl.textContent = `Notice: ${msg}`;
      lcEl.hidden = false;
    }
  }

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtMoney(val) {
    const num = Number(val) || 0;
    const abs = Math.abs(num);
    const sign = num < 0 ? "-" : "";
    if (abs >= 1_000_000) {
      const m = abs / 1_000_000;
      return `${sign}$${m % 1 === 0 ? m.toFixed(1) : m.toFixed(2)}M`;
    }
    if (abs >= 10_000) {
      const k = abs / 1_000;
      return `${sign}$${abs % 1000 === 0 ? k.toFixed(0) : k.toFixed(1)}K`;
    }
    return `${sign}$${Math.round(abs).toLocaleString()}`;
  }

  function fmtSignedMoney(val) {
    const n = Number(val) || 0;
    if (n > 0) return `+${fmtMoney(n)}`;
    if (n < 0) return `-${fmtMoney(Math.abs(n))}`;
    return "$0";
  }

  function fmtSignedBB(val) {
    const n = Number(val) || 0;
    const sign = n > 0 ? "+" : n < 0 ? "-" : "";
    return `${sign}${Math.abs(n).toFixed(1)} BB`;
  }

  function isAutoMode(m = mode) {
    return m === "auto" || m === "spectate";
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`${res.status}: ${txt}`);
    }
    return res.json();
  }

  function setupDialogDismissFallback(dlg) {
    if (!dlg || "closedBy" in HTMLDialogElement.prototype) return;
    const outside = (e) => {
      const r = dlg.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };
    let pressedOut = false;
    dlg.addEventListener("pointerdown", (e) => {
      pressedOut = outside(e);
    });
    dlg.addEventListener("pointerup", (e) => {
      if (pressedOut && outside(e) && dlg.open) {
        dlg.close("");
      }
      pressedOut = false;
    });
  }

  function renderCard(card, small = false) {
    const cls = `playing-card ${small ? "sm" : ""} ${esc(card.color)}`;
    return `<div class="${cls}" aria-label="${esc(card.label)}">
      <span class="card-rank">${esc(card.rank)}</span>
      <span class="card-suit">${esc(card.symbol)}</span>
    </div>`;
  }

  function renderBackCard(small = false) {
    return `<div class="playing-card back ${small ? "sm" : ""}" aria-hidden="true"></div>`;
  }

  function seatPosition(idx, total) {
    const angle = Math.PI / 2 + (idx * 2 * Math.PI) / total;
    const rx = 47;
    const ry = 46;
    return {
      left: `${50 + rx * Math.cos(angle)}%`,
      top: `${50 + ry * Math.sin(angle)}%`,
    };
  }

  function inferSeatRole(seat) {
    if (seat.role) return seat.role;
    if (seat.agent_type === "human") return "user";
    if (seat.agent_type === "alphapoker") return "model";
    return "npc";
  }

  function seatRoleBadgeText(seat, role) {
    if (role === "user") return "YOU";
    if (role === "model") {
      return seat.role_label && seat.role_label.toLowerCase().includes("clone")
        ? "AI CLONE"
        : "AI MODEL";
    }
    if (role === "gamified") return "BOSS";
    return "NPC";
  }

  function currentTurnKey(state) {
    return `${state.hand_number}:${state.street}:${state.pot}:${state.current_seat}`;
  }

  function renderSeriesStrip(state) {
    const sum = state.series_summary || {};
    const curSess = sum.current_session || 1;
    const numSess = sum.num_sessions || 1;
    const gPlayed = sum.completed_games_in_session ?? 0;
    const gPerSess = sum.games_per_session || 10;
    const shownGame = state.hand_over
      ? Math.min(gPerSess, Math.max(1, gPlayed))
      : Math.min(gPerSess, gPlayed + 1);
    const progText = `Session ${curSess}/${numSess} · Game ${shownGame}/${gPerSess}`;

    $("header-series").textContent = progText;
    $("strip-progress").textContent = progText;
    $("strip-mode").textContent = isAutoMode(state.mode) ? "Auto Model" : "Player vs AI";

    const sb = state.small_blind || 1;
    const bb = state.big_blind || 2;
    const startBuyin = sum.starting_buyin || bb * 100;
    $("strip-stakes").textContent = `${fmtMoney(sb)}/${fmtMoney(bb)} · ${fmtMoney(startBuyin)} Start`;

    let lineupLabel = state.lineup || "mixed";
    if (isAutoMode(state.mode)) {
      const cat = state.auto_category || "npcs";
      if (cat === "self") lineupLabel = "AI vs Self";
      else if (cat === "gamified") lineupLabel = state.challenge_name || state.challenge_id || "Gamified Boss";
      else lineupLabel = "NPC Table";
    } else {
      const map = {
        mixed: "Mixed Casino",
        alphapoker_only: "All AlphaPoker AI",
        tag_lag: "Sharks (TAG & LAG)",
        random_stations: "Loose Fish & Stations",
      };
      lineupLabel = map[lineupLabel] || lineupLabel;
    }
    $("strip-lineup").textContent = lineupLabel;
  }

  function renderBudgetInspector(state) {
    const sum = state.series_summary || {};
    const bb = sum.big_blind || state.big_blind || 2;
    const isPlay = state.mode === "play";

    let userCardData = sum.user || null;
    let modelCardData = sum.model || null;

    if (!modelCardData) {
      const seats = state.seats || [];
      const modelSeat = seats.find((s) => s.occupied && inferSeatRole(s) === "model");
      if (modelSeat) {
        const pnl = modelSeat.pnl ?? (modelSeat.stack - modelSeat.buyin);
        modelCardData = {
          name: modelSeat.name,
          starting_budget: modelSeat.buyin,
          current_budget: modelSeat.stack,
          net_pnl_usd: pnl,
          net_pnl_bb: +(pnl / Math.max(1, bb)).toFixed(2),
          roi_pct: +((100 * pnl) / Math.max(1, modelSeat.buyin)).toFixed(1),
          rebuys: modelSeat.rebuys || 0,
          hands_won: 0,
        };
      }
    }

    if (isPlay && !userCardData) {
      const userSeat = (state.seats || []).find((s) => s.occupied && inferSeatRole(s) === "user");
      if (userSeat) {
        const pnl = userSeat.pnl ?? (userSeat.stack - userSeat.buyin);
        userCardData = {
          name: userSeat.name,
          starting_budget: userSeat.buyin,
          current_budget: userSeat.stack,
          net_pnl_usd: pnl,
          net_pnl_bb: +(pnl / Math.max(1, bb)).toFixed(2),
          roi_pct: +((100 * pnl) / Math.max(1, userSeat.buyin)).toFixed(1),
          rebuys: userSeat.rebuys || 0,
          hands_won: 0,
        };
      }
    }

    const cards = [];
    const leader = sum.series_winner || sum.leader || "";

    const renderCardHtml = (label, roleCls, roleTag, data, isLeader) => {
      if (!data) return "";
      const startB = data.starting_budget ?? data.start_budget ?? 0;
      const curB = data.current_budget ?? data.end_stack ?? data.stack ?? 0;
      const pnlUsd = data.net_pnl_usd ?? (curB - startB);
      const pnlBb = data.net_pnl_bb ?? +(pnlUsd / Math.max(1, bb)).toFixed(1);
      const roi = data.roi_pct ?? +((100 * pnlUsd) / Math.max(1, startB)).toFixed(1);
      const pnlCls = pnlUsd > 0 ? "pnl-pos" : pnlUsd < 0 ? "pnl-neg" : "";
      const rebuys = data.rebuys ?? 0;
      const won = data.hands_won ?? 0;
      return `<div class="budget-card ${isLeader ? "is-leader" : ""}">
        <div class="budget-top">
          <strong>${esc(label)}</strong>
          <span class="seat-role-badge ${roleCls}">${esc(roleTag)}</span>
        </div>
        <div class="budget-metrics">
          <div class="budget-metric">
            <span>Start Budget</span>
            <strong>${fmtMoney(startB)}</strong>
          </div>
          <div class="budget-metric">
            <span>Current</span>
            <strong>${fmtMoney(curB)}</strong>
          </div>
          <div class="budget-metric">
            <span>Net P&amp;L</span>
            <strong class="${pnlCls}">${fmtSignedMoney(pnlUsd)}</strong>
          </div>
        </div>
        <div class="budget-sub">
          <span class="${pnlCls}">${fmtSignedBB(pnlBb)} (${roi >= 0 ? "+" : ""}${Number(roi).toFixed(1)}%)</span>
          · Won ${won} · Rebuys ${rebuys}
        </div>
      </div>`;
    };

    if (isPlay && userCardData) {
      cards.push(renderCardHtml("You (User)", "role-user", "YOU", userCardData, leader === "user"));
    }
    if (modelCardData) {
      cards.push(renderCardHtml("AlphaPoker AI", "role-model", "AI MODEL", modelCardData, leader === "model"));
    }
    if (!isPlay && sum.top_opponent_name) {
      const oppPnl = Number(sum.top_opponent_pnl_usd) || 0;
      const oppCls = oppPnl > 0 ? "pnl-pos" : oppPnl < 0 ? "pnl-neg" : "";
      cards.push(`<div class="budget-card ${leader === "opponent" ? "is-leader" : ""}">
        <div class="budget-top">
          <strong>Top Opponent: ${esc(sum.top_opponent_name)}</strong>
          <span class="seat-role-badge ${state.auto_category === "gamified" ? "role-gamified" : "role-npc"}">${state.auto_category === "gamified" ? "BOSS" : "NPC"}</span>
        </div>
        <div class="budget-sub">Net P&amp;L: <strong class="${oppCls}">${fmtSignedMoney(oppPnl)}</strong></div>
      </div>`);
    }

    $("budget-list").innerHTML = cards.join("") || '<div class="empty-hint">No active budget data.</div>';

    // Leader badge
    let leaderText = "Even";
    if (isPlay && userCardData && modelCardData) {
      const diff = (userCardData.net_pnl_usd || 0) - (modelCardData.net_pnl_usd || 0);
      if (diff > 0) leaderText = "You Lead";
      else if (diff < 0) leaderText = "AI Leads";
      else leaderText = "Tied";
    } else if (!isPlay && modelCardData) {
      const diff = (modelCardData.net_pnl_usd || 0) - (Number(sum.top_opponent_pnl_usd) || 0);
      if (diff > 0) leaderText = "Model Leads";
      else if (diff < 0) leaderText = "Opponent Leads";
      else leaderText = "Tied";
    }
    $("series-leader-badge").textContent = leaderText;
  }

  function renderBeliefs(oppBeliefs) {
    const el = $("opp-beliefs-list");
    if (!oppBeliefs || !oppBeliefs.length) {
      el.innerHTML = '<div class="empty-hint">No opponent belief telemetry yet.</div>';
      return;
    }
    el.innerHTML = oppBeliefs
      .map((ob) => {
        const hands = (ob.top_hands || [])
          .slice(0, 5)
          .map((h) => `<span class="belief-chip">${esc(h.hand)} ${(h.prob * 100).toFixed(1)}%</span>`)
          .join("");
        const mp = ob.move_probs || {};
        const moveText =
          mp.fold !== undefined
            ? `Fold ${Math.round(mp.fold * 100)}% · Call ${Math.round(mp.call * 100)}% · Raise ${Math.round(mp.raise * 100)}% · All-In ${Math.round(mp.all_in * 100)}%`
            : "";
        const strPct = ob.mean_strength !== undefined ? `Strength ${(ob.mean_strength * 100).toFixed(0)}%` : "";
        return `<div class="belief-seat">
          <div class="belief-head">
            <span>${esc(ob.name || `Seat ${ob.seat_idx + 1}`)}</span>
            <span style="color:var(--gold)">${strPct}</span>
          </div>
          <div class="belief-hands">${hands || '<span class="empty-hint">Uniform range</span>'}</div>
          ${moveText ? `<div class="belief-moves">${moveText}</div>` : ""}
        </div>`;
      })
      .join("");
  }

  function renderActionSpace(state) {
    const turnKey = currentTurnKey(state);
    const hasCoachForTurn = Boolean(coachThought && coachTurnKey === turnKey);
    const modelThought = state.last_model_thought || state.last_ai_thought || null;

    if (state.waiting_for_human && !hasCoachForTurn) {
      $("brain-stage-tag").textContent = "Your Turn";
      $("brain-actor").textContent = "Your Turn — Legal Action Space";
      if (modelThought) {
        const wp = Math.round((modelThought.win_prob || 0) * 100);
        const ev = modelThought.value_bb || 0;
        $("brain-win-prob").textContent = `${wp}%`;
        $("brain-win-bar").style.width = `${wp}%`;
        $("brain-ev-bb").textContent = `${ev >= 0 ? "+" : ""}${ev.toFixed(2)} BB`;
        $("brain-telemetry").textContent = `${modelThought.determinizations || 0} dets · ${modelThought.simulations || 0} sims · ${(modelThought.think_ms || 0).toFixed(1)} ms`;
        $("brain-reasoning").textContent =
          `Your turn to act — choose a move or click Ask Coach for live ISMCTS advice. Last AI move (${modelThought.player_name}): ${modelThought.reasoning_summary || modelThought.action_name}`;
        renderBeliefs(modelThought.opp_beliefs);
      } else {
        $("brain-win-prob").textContent = "--%";
        $("brain-win-bar").style.width = "0%";
        $("brain-ev-bb").textContent = "-- BB";
        $("brain-telemetry").textContent = "Click Ask Coach for ISMCTS analysis";
        $("brain-reasoning").textContent =
          "Your turn to act. Below is your 9-action discrete space; click Ask Coach to evaluate priors, search visits, and Q-values.";
      }

      const details = state.legal_actions_detail || ALL_ACTIONS.map((a) => ({
        ...a,
        legal: String(a.action_id) in (state.legal_actions || {}),
        amount: (state.legal_actions || {})[String(a.action_id)] ?? null,
      }));

      $("brain-actions-list").innerHTML = details
        .map((a) => {
          const amtText = a.legal && a.amount !== null && a.amount !== undefined && a.action_id >= 1
            ? fmtMoney(a.amount)
            : a.legal ? "Legal" : "—";
          return `<div class="brain-act-row ${a.legal ? "" : "illegal"}">
            <div class="act-label-col">
              <span class="act-label-name">${esc(a.short_name || a.name)}</span>
              <span class="act-label-amt">${esc(amtText)}</span>
            </div>
            <div class="bars-stack">
              <div class="bar-line"><div class="bar-track"><div class="bar-prior" style="width:0%"></div></div><span class="bar-pct">--</span></div>
              <div class="bar-line"><div class="bar-track"><div class="bar-mcts" style="width:0%"></div></div><span class="bar-pct">--</span></div>
            </div>
            <span class="n-val">--</span>
            <span class="q-val">--</span>
          </div>`;
        })
        .join("");
      return;
    }

    const thought = hasCoachForTurn ? coachThought : modelThought;
    if (!thought) {
      $("brain-stage-tag").textContent = "Ready";
      $("brain-actor").textContent = "Waiting for model turn or Coach query...";
      $("brain-win-prob").textContent = "--%";
      $("brain-win-bar").style.width = "0%";
      $("brain-ev-bb").textContent = "-- BB";
      $("brain-telemetry").textContent = "0 dets · 0 sims · 0 ms";
      $("brain-reasoning").textContent =
        "Step AI turns or click Ask Coach to inspect AlphaPoker's prior policy, ISMCTS visit distribution, and Q-values.";
      $("brain-actions-list").innerHTML = '<div class="empty-hint">9-action space appears here.</div>';
      renderBeliefs([]);
      return;
    }

    renderBrainThought(thought);
  }

  function renderBrainThought(thought) {
    const dets = thought.determinizations || 0;
    const sims = thought.simulations || 0;
    const ms = Number(thought.think_ms || 0);
    let tag = "Neural Policy";
    if (dets > 0) tag = "PUCT ISMCTS";
    else if (thought.role && thought.role !== "model") tag = "Bot";

    $("brain-stage-tag").textContent = tag;
    $("brain-actor").textContent = `${thought.player_name || "AlphaPoker"} → ${thought.action_name}`;

    const wpPct = Math.round((thought.win_prob || 0) * 100);
    $("brain-win-prob").textContent = `${wpPct}%`;
    $("brain-win-bar").style.width = `${wpPct}%`;
    const ev = Number(thought.value_bb || 0);
    $("brain-ev-bb").textContent = `${ev >= 0 ? "+" : ""}${ev.toFixed(2)} BB`;
    $("brain-telemetry").textContent = `${dets} dets · ${sims} sims · ${ms.toFixed(1)} ms`;
    $("brain-reasoning").textContent =
      thought.reasoning_summary ||
      `Selected ${thought.action_name} with estimated ${wpPct}% win equity (${ev >= 0 ? "+" : ""}${ev.toFixed(2)} BB).`;

    const byId = new Map();
    for (const item of thought.actions || []) {
      byId.set(item.action_id, item);
    }

    const rows = ALL_ACTIONS.map((base) => {
      const a = byId.get(base.action_id) || {
        action_id: base.action_id,
        name: base.name,
        legal: false,
        amount: null,
        prior_prob: 0,
        mcts_prob: 0,
        visit_count: 0,
        q_value_bb: 0,
        selected: false,
      };
      const pPrior = Math.round((a.prior_prob || 0) * 100);
      const pMcts = Math.round((a.mcts_prob || 0) * 100);
      const qVal = Number(a.q_value_bb || 0);
      const qCls = qVal > 0.05 ? "pnl-pos" : qVal < -0.05 ? "pnl-neg" : "";
      const amtText =
        a.amount !== null && a.amount !== undefined && a.action_id >= 1
          ? fmtMoney(a.amount)
          : a.legal ? "Legal" : "—";
      const visits = a.visit_count ?? 0;

      return `<div class="brain-act-row ${a.selected ? "selected" : ""} ${a.legal ? "" : "illegal"}">
        <div class="act-label-col">
          <span class="act-label-name">${esc(base.short_name)}</span>
          <span class="act-label-amt">${esc(amtText)}</span>
        </div>
        <div class="bars-stack">
          <div class="bar-line" title="Neural Prior P(a)">
            <div class="bar-track"><div class="bar-prior" style="width:${pPrior}%"></div></div>
            <span class="bar-pct">${pPrior}%</span>
          </div>
          <div class="bar-line" title="Search Policy π(a)">
            <div class="bar-track"><div class="bar-mcts" style="width:${pMcts}%"></div></div>
            <span class="bar-pct">${pMcts}%</span>
          </div>
        </div>
        <span class="n-val">${visits}</span>
        <span class="q-val ${qCls}">${a.legal ? `${qVal >= 0 ? "+" : ""}${qVal.toFixed(1)}` : "—"}</span>
      </div>`;
    });

    $("brain-actions-list").innerHTML = rows.join("");
    renderBeliefs(thought.opp_beliefs || []);
  }

  function renderResultsDialogContent(state) {
    const sum = state.series_summary || {};
    const banner = $("results-winner-banner");
    const isPlay = state.mode === "play";
    const seriesOver = Boolean(sum.series_over);
    const sessionOver = Boolean(sum.session_over);
    const winner = sum.series_winner || sum.session_winner || "";

    banner.className = "results-winner-banner";
    if (winner === "user") banner.classList.add("winner-user");
    else if (winner === "model") banner.classList.add("winner-model");

    if (seriesOver) {
      $("results-kicker").textContent = "SERIES COMPLETE — OVERALL WINNER";
      $("results-headline").textContent = sum.winner_label || sum.headline || (
        winner === "user" ? "You Win Overall!" :
        winner === "model" ? "AlphaPoker AI Wins Overall!" :
        winner === "opponent" ? `${sum.top_opponent_name || "Opponent"} Wins Overall!` :
        "Overall Tie"
      );
      $("results-subtitle").textContent =
        `Completed ${sum.num_sessions || 1} sessions × ${sum.games_per_session || 10} games/session at ${fmtMoney(sum.small_blind || 1)}/${fmtMoney(sum.big_blind || 2)}.`;
    } else if (sessionOver) {
      $("results-kicker").textContent = `SESSION ${sum.current_session || 1} OF ${sum.num_sessions || 1} COMPLETE`;
      $("results-headline").textContent = sum.session_winner === "user"
        ? "You Won This Session"
        : sum.session_winner === "model"
          ? "AlphaPoker AI Won This Session"
          : sum.session_winner === "opponent"
            ? `${sum.top_opponent_name || "Opponent"} Won This Session`
            : "Session Tied";
      $("results-subtitle").textContent =
        `Ready for Session ${(sum.current_session || 1) + 1} of ${sum.num_sessions || 1}.`;
    } else {
      $("results-kicker").textContent = "LIVE SERIES STANDINGS";
      $("results-headline").textContent = `Session ${sum.current_session || 1}/${sum.num_sessions || 1} In Progress`;
      $("results-subtitle").textContent =
        `${sum.completed_games_in_session || 0} of ${sum.games_per_session || 10} games completed in current session.`;
    }

    const kpis = [];
    if (isPlay && sum.user) {
      const u = sum.user;
      const uCls = u.net_pnl_usd >= 0 ? "pnl-pos" : "pnl-neg";
      kpis.push(`<div class="result-kpi-card">
        <h3>You (User)</h3>
        <strong class="${uCls}">${fmtSignedMoney(u.net_pnl_usd)} (${fmtSignedBB(u.net_pnl_bb)})</strong>
        <span>Start ${fmtMoney(u.starting_budget)} → End ${fmtMoney(u.current_budget)} · ROI ${u.roi_pct >= 0 ? "+" : ""}${u.roi_pct}%</span>
      </div>`);
    }
    if (sum.model) {
      const m = sum.model;
      const mCls = m.net_pnl_usd >= 0 ? "pnl-pos" : "pnl-neg";
      kpis.push(`<div class="result-kpi-card">
        <h3>AlphaPoker AI</h3>
        <strong class="${mCls}">${fmtSignedMoney(m.net_pnl_usd)} (${fmtSignedBB(m.net_pnl_bb)})</strong>
        <span>Start ${fmtMoney(m.starting_budget)} → End ${fmtMoney(m.current_budget)} · ROI ${m.roi_pct >= 0 ? "+" : ""}${m.roi_pct}%</span>
      </div>`);
    }
    if (!isPlay && sum.top_opponent_name) {
      const oPnl = Number(sum.top_opponent_pnl_usd) || 0;
      const oCls = oPnl >= 0 ? "pnl-pos" : "pnl-neg";
      kpis.push(`<div class="result-kpi-card">
        <h3>Top Opponent (${esc(sum.top_opponent_name)})</h3>
        <strong class="${oCls}">${fmtSignedMoney(oPnl)}</strong>
        <span>Best non-primary challenger across series</span>
      </div>`);
    }
    $("results-kpis").innerHTML = kpis.join("");

    $("results-col-opponent").textContent = isPlay ? "Your P&L" : "Top Opponent P&L";

    const history = sum.session_history || [];
    const tbody = $("results-sessions-tbody");
    if (!history.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="empty-hint">Complete a session to see per-session breakdown.</td></tr>';
    } else {
      tbody.innerHTML = history
        .map((h) => {
          const mCls = h.model_pnl_usd >= 0 ? "pnl-pos" : "pnl-neg";
          const oppVal = isPlay ? h.user_pnl_usd : h.top_opponent_pnl_usd;
          const oppCls = oppVal >= 0 ? "pnl-pos" : "pnl-neg";
          const oppLabel = isPlay
            ? `${fmtSignedMoney(h.user_pnl_usd)} (${fmtSignedBB(h.user_pnl_bb)})`
            : `${esc(h.top_opponent_name || "Opp")}: ${fmtSignedMoney(h.top_opponent_pnl_usd)}`;
          const winLabel = h.session_winner === "user"
            ? "You"
            : h.session_winner === "model"
              ? "AlphaPoker AI"
              : h.session_winner === "opponent"
                ? (h.top_opponent_name || "Opponent")
                : "Tie";
          return `<tr>
            <td>Session #${h.session}</td>
            <td>${h.games_played}</td>
            <td class="${mCls}"><strong>${fmtSignedMoney(h.model_pnl_usd)}</strong> (${fmtSignedBB(h.model_pnl_bb)})</td>
            <td class="${oppCls}">${oppLabel}</td>
            <td><strong>${esc(winLabel)}</strong></td>
          </tr>`;
        })
        .join("");
    }

    const nextSessBtn = $("btn-results-next-session");
    nextSessBtn.hidden = !(sessionOver && !seriesOver);
  }

  function maybeAutoOpenResults(state) {
    const sum = state.series_summary;
    if (!sum) return;

    let key = null;
    if (sum.series_over) {
      key = `series:${sum.current_session}:${sum.completed_games_in_session}`;
    } else if (sum.session_over) {
      key = `session:${sum.current_session}:${sum.completed_games_in_session}`;
    } else {
      lastShownResultKey = null;
      return;
    }

    const dlg = $("results-dialog");
    if (key && key !== lastShownResultKey) {
      lastShownResultKey = key;
      renderResultsDialogContent(state);
      if (!dlg.open) {
        dlg.showModal();
      }
    } else if (dlg.open) {
      renderResultsDialogContent(state);
    }
  }

  function renderTable(state) {
    gameState = state;
    mode = state.mode || mode;

    renderSeriesStrip(state);
    $("hand-number-badge").textContent = `Hand #${state.hand_number}`;
    $("street-badge").textContent = state.street_name;
    $("pot-amount").textContent = fmtMoney(state.pot);

    // Side pots
    const spEl = $("side-pots");
    if (state.hand_over && state.showdown_pots && state.showdown_pots.length > 1) {
      spEl.innerHTML = state.showdown_pots
        .map((p, i) => `<span class="side-pot-pill">${i === 0 ? "Main" : `Side #${i}`}: ${fmtMoney(p.amount)}</span>`)
        .join("");
    } else {
      spEl.innerHTML = "";
    }

    // Lifecycle banner
    const lcEl = $("lifecycle-banner");
    if (state.lifecycle_events && state.lifecycle_events.length > 0) {
      lcEl.textContent = "Table Activity: " + state.lifecycle_events.join(" · ");
      lcEl.hidden = false;
    } else {
      lcEl.hidden = true;
    }

    // Community board
    const boardHtml = [];
    for (let i = 0; i < 5; i++) {
      if (state.board && state.board[i]) {
        boardHtml.push(renderCard(state.board[i], false));
      } else {
        boardHtml.push('<div class="card-slot"></div>');
      }
    }
    $("board-cards").innerHTML = boardHtml.join("");

    // Showdown banner
    const sdEl = $("showdown-banner");
    if (state.hand_over && state.winning_hand_text) {
      const winnerNames = (state.winners || [])
        .map((idx) => state.seats[idx]?.name || `Seat ${idx + 1}`)
        .join(", ");
      sdEl.textContent = `${winnerNames} wins — ${state.winning_hand_text}`;
      sdEl.hidden = false;
    } else {
      sdEl.hidden = true;
    }

    // Seats
    const seats = state.seats || [];
    const nSeats = seats.length || 6;
    $("seats-layer").innerHTML = seats
      .map((s) => {
        const pos = seatPosition(s.seat_idx, nSeats);
        if (!s.occupied) {
          return `<div class="seat-pod empty" style="left:${pos.left};top:${pos.top}">Open Seat</div>`;
        }
        const role = inferSeatRole(s);
        const roleBadge = seatRoleBadgeText(s, role);
        const classes = ["seat-pod", `is-${role}`];
        if (s.folded) classes.push("folded");
        if (s.is_turn) classes.push("turn");
        if (s.is_winner) classes.push("winner");

        const badges = [];
        if (s.is_button) badges.push('<span class="badge-d">D</span>');
        if (s.is_sb) badges.push('<span class="badge-sb">SB</span>');
        if (s.is_bb) badges.push('<span class="badge-bb">BB</span>');

        const pnl = Number(s.pnl || 0);
        const pnlSign = pnl > 0 ? "+" : "";
        const pnlClass = pnl >= 0 ? "pnl-pos" : "pnl-neg";

        let cardsHtml = "";
        if (s.hole && s.hole.length === 2) {
          cardsHtml = renderCard(s.hole[0], true) + renderCard(s.hole[1], true);
        } else if (s.has_cards) {
          cardsHtml = renderBackCard(true) + renderBackCard(true);
        }

        const betChip = s.street_bet > 0 ? `<span class="seat-bet-chip">${fmtMoney(s.street_bet)}</span>` : "";
        const actionPill = s.last_action_text
          ? `<span class="seat-action-pill">${esc(s.last_action_text)}</span>`
          : "";

        return `<div class="${classes.join(" ")}" style="left:${pos.left};top:${pos.top}">
          ${betChip}
          <div class="seat-role-row">
            <span class="seat-role-badge role-${esc(role)}">${esc(roleBadge)}</span>
            <span class="seat-badges">${badges.join("")}</span>
          </div>
          <div class="seat-top">
            <span class="seat-name" title="${esc(s.name)}">${esc(s.name)}</span>
          </div>
          <div class="seat-stack-row">
            <span class="seat-stack">${fmtMoney(s.stack)}</span>
            <span class="seat-pnl ${pnlClass}">${pnlSign}${fmtMoney(pnl)}</span>
          </div>
          <div class="seat-cards">${cardsHtml}</div>
          ${actionPill}
        </div>`;
      })
      .join("");

    // Event log
    const logEl = $("event-log");
    logEl.innerHTML = (state.event_log || [])
      .map((line) => `<div class="event-line">${esc(line)}</div>`)
      .join("");
    logEl.scrollTop = logEl.scrollHeight;

    updateControls(state);
    renderBudgetInspector(state);
    renderActionSpace(state);
    maybeAutoOpenResults(state);
  }

  function updateControls(state) {
    const autoMode = isAutoMode(state.mode);
    const sum = state.series_summary || {};
    const sessionOver = Boolean(sum.session_over);
    const seriesOver = Boolean(sum.series_over);

    $("play-controls").hidden = autoMode;
    $("auto-controls").hidden = !autoMode;
    $("btn-mode-play").classList.toggle("active", !autoMode);
    $("btn-mode-auto").classList.toggle("active", autoMode);

    const nextLabel = seriesOver
      ? "View Winner"
      : sessionOver
        ? "Start Next Session"
        : "Deal Next Hand";

    if (!autoMode) {
      const heroTurn = Boolean(state.waiting_for_human);
      const legal = state.legal_actions || {};
      const nextBtn = $("act-next-hand");
      nextBtn.hidden = !state.hand_over;
      nextBtn.textContent = nextLabel;

      $("act-fold").disabled = !heroTurn || !("0" in legal);
      const canCall = heroTurn && ("1" in legal);
      $("act-call").disabled = !canCall;
      $("act-call").textContent = canCall
        ? (legal["1"] === 0 ? "Check" : `Call ${fmtMoney(legal["1"])}`)
        : "Check / Call";

      const canAllIn = heroTurn && ("8" in legal);
      $("act-allin").disabled = !canAllIn;
      $("act-allin").textContent = canAllIn ? `All-In (${fmtMoney(legal["8"])})` : "All-In";
      $("act-coach").disabled = !heroTurn;

      const presetsEl = $("pot-presets");
      presetsEl.innerHTML = "";
      for (let aid = 2; aid <= 7; aid++) {
        if (String(aid) in legal) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "btn btn-raise";
          btn.textContent = `${ACTION_SHORT[aid]} (${fmtMoney(legal[String(aid)])})`;
          btn.disabled = !heroTurn;
          btn.addEventListener("click", () => sendHumanAction(aid));
          presetsEl.appendChild(btn);
        }
      }

      const rb = state.raise_bounds;
      const rc = $("raise-controls");
      if (heroTurn && rb) {
        rc.style.display = "flex";
        const slider = $("raise-slider");
        const numInput = $("raise-input");
        slider.min = rb.min_raise_to;
        slider.max = rb.max_raise_to;
        numInput.min = rb.min_raise_to;
        numInput.max = rb.max_raise_to;
        const defVal = Math.min(rb.max_raise_to, Math.max(rb.min_raise_to, Number(slider.value) || rb.min_raise_to));
        slider.value = defVal;
        numInput.value = defVal;
        $("act-custom-raise").disabled = false;
      } else {
        $("act-custom-raise").disabled = true;
      }
    } else {
      const nextBtn = $("auto-next-hand");
      nextBtn.hidden = !state.hand_over;
      nextBtn.textContent = nextLabel;
      $("auto-step").disabled = state.hand_over;
      $("auto-ff-session").disabled = sessionOver || seriesOver;
      $("auto-ff-series").disabled = seriesOver;
      $("auto-toggle-play").disabled = sessionOver || seriesOver;
      $("auto-toggle-play").textContent = autoRunning ? "Pause Auto-Play" : "Resume Auto-Play";
    }
  }

  async function advanceNextHandOrSession() {
    if (requestBusy || !gameState) return;
    const sum = gameState.series_summary || {};
    if (sum.series_over) {
      renderResultsDialogContent(gameState);
      if (!$("results-dialog").open) $("results-dialog").showModal();
      return;
    }
    requestBusy = true;
    clearTimeout(autoTimer);
    $("act-next-hand").disabled = true;
    $("auto-next-hand").disabled = true;
    let ok = false;
    try {
      coachTurnKey = null;
      coachThought = null;
      const url = sum.session_over
        ? `/api/game/next_session?xray=${xray}`
        : `/api/game/next_hand?xray=${xray}`;
      const st = await api(url, { method: "POST" });
      renderTable(st);
      ok = true;
    } catch (err) {
      showErrorBanner(err);
    } finally {
      requestBusy = false;
      $("act-next-hand").disabled = false;
      $("auto-next-hand").disabled = false;
      if (gameState) updateControls(gameState);
    }
    if (ok) pumpAI();
  }

  async function pumpAI() {
    if (aiBusy || requestBusy || !gameState) return;
    const sum = gameState.series_summary || {};
    const autoMode = isAutoMode(mode);

    if (gameState.hand_over) {
      if (autoMode && autoRunning && $("auto-autodeal").checked && !sum.session_over && !sum.series_over) {
        aiBusy = true;
        try {
          const st = await api(`/api/game/next_hand?xray=${xray}`, { method: "POST" });
          renderTable(st);
        } catch (err) {
          autoRunning = false;
          showErrorBanner(err);
          if (gameState) updateControls(gameState);
          return;
        } finally {
          aiBusy = false;
        }
      } else {
        return;
      }
    }

    if (!autoMode && gameState.waiting_for_human) return;
    if (autoMode && !autoRunning) return;
    if (gameState.hand_over) return;

    aiBusy = true;
    try {
      const st = await api(`/api/game/step?xray=${xray}`, { method: "POST" });
      renderTable(st);
    } catch (err) {
      autoRunning = false;
      showErrorBanner(err);
      if (gameState) updateControls(gameState);
      return;
    } finally {
      aiBusy = false;
    }

    const nextSum = gameState.series_summary || {};
    if (!gameState.hand_over && ((!autoMode && !gameState.waiting_for_human) || (autoMode && autoRunning))) {
      const delay = !autoMode ? 240 : Number($("auto-speed").value || 500);
      clearTimeout(autoTimer);
      autoTimer = setTimeout(pumpAI, delay);
    } else if (
      gameState.hand_over &&
      autoMode &&
      autoRunning &&
      $("auto-autodeal").checked &&
      !nextSum.session_over &&
      !nextSum.series_over
    ) {
      clearTimeout(autoTimer);
      autoTimer = setTimeout(pumpAI, 900);
    }
  }

  async function sendHumanAction(actionId, customRaiseTo = null) {
    if (requestBusy) return;
    requestBusy = true;
    clearTimeout(autoTimer);
    $("act-fold").disabled = true;
    $("act-call").disabled = true;
    $("act-allin").disabled = true;
    $("act-coach").disabled = true;
    $("act-custom-raise").disabled = true;
    $("pot-presets").querySelectorAll("button").forEach((b) => {
      b.disabled = true;
    });
    let ok = false;
    try {
      coachTurnKey = null;
      coachThought = null;
      const st = await api(`/api/game/action?xray=${xray}`, {
        method: "POST",
        body: JSON.stringify({ action_id: actionId, custom_raise_to: customRaiseTo }),
      });
      renderTable(st);
      ok = true;
    } catch (err) {
      showErrorBanner(err);
    } finally {
      requestBusy = false;
      if (gameState) updateControls(gameState);
    }
    if (ok) pumpAI();
  }

  function gatherSetupPayload(overrideMode = null) {
    const targetMode = overrideMode || $("cfg-mode").value || mode;
    const autoMode = isAutoMode(targetMode);
    const autoCategory = autoMode ? ($("cfg-auto-category").value || "npcs") : "npcs";
    const challengeId = autoMode && autoCategory === "gamified" ? ($("cfg-challenge-id").value || null) : null;
    const useChallengePreset = autoMode && autoCategory === "gamified" ? $("cfg-use-challenge-preset").checked : false;
    const bb = Math.max(2, Number($("cfg-bb").value || 2));
    const sb = Math.max(1, Math.floor(bb / 2));
    const startBuyin = Math.max(bb * 2, Number($("cfg-starting-buyin").value || bb * 100));

    return {
      mode: targetMode,
      auto_category: autoCategory,
      challenge_id: challengeId,
      use_challenge_preset: useChallengePreset,
      num_sessions: Math.min(50, Math.max(1, Number($("cfg-sessions").value || 3))),
      games_per_session: Math.min(200, Math.max(1, Number($("cfg-games").value || 10))),
      num_seats: Math.min(8, Math.max(2, Number($("cfg-seats").value || 6))),
      small_blind: sb,
      big_blind: bb,
      starting_buyin: startBuyin,
      lineup: $("cfg-lineup").value || "mixed",
      use_mcts: $("cfg-use-mcts").checked,
      mcts_determinizations: Math.min(24, Math.max(1, Number($("cfg-dets").value || 6))),
      mcts_sims_per_det: Math.min(40, Math.max(2, Number($("cfg-sims").value || 12))),
    };
  }

  async function startNewSeries(overrideMode = null) {
    if (requestBusy) return;
    requestBusy = true;
    clearTimeout(autoTimer);
    let ok = false;
    try {
      lastShownResultKey = null;
      coachTurnKey = null;
      coachThought = null;
      const payload = gatherSetupPayload(overrideMode);
      if (isAutoMode(payload.mode)) {
        autoRunning = true;
      }
      const st = await api("/api/game/new", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderTable(st);
      ok = true;
    } catch (err) {
      showErrorBanner(err);
    } finally {
      requestBusy = false;
      if (gameState) updateControls(gameState);
    }
    if (ok) pumpAI();
  }

  function updateSetupVisibility() {
    const selectedMode = $("cfg-mode").value;
    const isAuto = isAutoMode(selectedMode);
    const autoCat = $("cfg-auto-category").value;
    const showChallenge = isAuto && autoCat === "gamified";

    $("cfg-lineup-wrap").hidden = isAuto;
    $("cfg-auto-cat-wrap").hidden = !isAuto;
    $("cfg-challenge-wrap").hidden = !showChallenge;
    $("cfg-challenge-preset-row").hidden = !showChallenge;

    if (showChallenge) {
      updateChallengeDetails();
    }
  }

  function updateChallengeDetails() {
    const cid = $("cfg-challenge-id").value;
    const ch = challengesList.find((c) => c.id === cid);
    if (!ch) {
      $("cfg-challenge-desc").textContent = "";
      return;
    }
    $("cfg-challenge-desc").textContent =
      `[${ch.difficulty}] ${ch.subtitle} — ${ch.description}`;
    if ($("cfg-use-challenge-preset").checked) {
      if (ch.recommended_seats) $("cfg-seats").value = ch.recommended_seats;
      if (ch.default_buyin_bb) {
        const bb = Math.max(2, Number($("cfg-bb").value || 2));
        $("cfg-starting-buyin").value = ch.default_buyin_bb * bb;
      }
    }
  }

  async function loadChallenges() {
    try {
      const res = await api("/api/challenges");
      challengesList = res.challenges || [];
      const sel = $("cfg-challenge-id");
      sel.innerHTML = challengesList
        .map((c) => `<option value="${esc(c.id)}">${esc(c.name)} (${esc(c.difficulty)})</option>`)
        .join("");
      updateChallengeDetails();
    } catch {
      challengesList = [];
    }
  }

  async function refreshStatus() {
    try {
      const status = await api("/api/status");
      $("header-elo").textContent = `Elo ${Math.round(status.elo || 1000)}`;
    } catch {
      // non-fatal
    }
  }

  function wireEvents() {
    // Topbar Mode Switch
    $("btn-mode-play").addEventListener("click", () => {
      $("cfg-mode").value = "play";
      updateSetupVisibility();
      startNewSeries("play");
    });
    $("btn-mode-auto").addEventListener("click", () => {
      $("cfg-mode").value = "auto";
      updateSetupVisibility();
      startNewSeries("auto");
    });

    // X-Ray Toggle (never reopens dismissed results modal)
    $("chk-xray").addEventListener("change", async (e) => {
      if (requestBusy) {
        e.target.checked = xray;
        return;
      }
      requestBusy = true;
      const nextXray = e.target.checked;
      try {
        const st = await api(`/api/game/state?xray=${nextXray}`);
        xray = nextXray;
        renderTable(st);
      } catch (err) {
        e.target.checked = xray;
        showErrorBanner(err);
      } finally {
        requestBusy = false;
      }
    });

    // Play Mode Action Dock
    $("act-fold").addEventListener("click", () => sendHumanAction(0));
    $("act-call").addEventListener("click", () => sendHumanAction(1));
    $("act-allin").addEventListener("click", () => sendHumanAction(8));
    $("act-custom-raise").addEventListener("click", () => {
      const val = Number($("raise-input").value);
      sendHumanAction(5, val);
    });
    $("raise-slider").addEventListener("input", (e) => {
      $("raise-input").value = e.target.value;
    });
    $("raise-input").addEventListener("input", (e) => {
      $("raise-slider").value = e.target.value;
    });
    $("act-next-hand").addEventListener("click", advanceNextHandOrSession);

    $("act-coach").addEventListener("click", async () => {
      if (requestBusy || !gameState) return;
      requestBusy = true;
      $("act-coach").disabled = true;
      try {
        const thought = await api("/api/game/coach", { method: "POST" });
        coachTurnKey = currentTurnKey(gameState);
        coachThought = thought;
        renderActionSpace(gameState);
      } catch (err) {
        showErrorBanner(err);
      } finally {
        requestBusy = false;
        if (gameState) updateControls(gameState);
      }
    });

    // Auto Model Action Dock
    $("auto-toggle-play").addEventListener("click", () => {
      autoRunning = !autoRunning;
      if (gameState) updateControls(gameState);
      if (autoRunning) pumpAI();
    });
    $("auto-step").addEventListener("click", async () => {
      if (requestBusy) return;
      requestBusy = true;
      clearTimeout(autoTimer);
      $("auto-step").disabled = true;
      try {
        const st = await api(`/api/game/step?xray=${xray}`, { method: "POST" });
        renderTable(st);
      } catch (err) {
        showErrorBanner(err);
      } finally {
        requestBusy = false;
        if (gameState) updateControls(gameState);
      }
    });
    $("auto-next-hand").addEventListener("click", advanceNextHandOrSession);
    $("auto-speed").addEventListener("input", (e) => {
      $("auto-speed-label").textContent = `${(Number(e.target.value) / 1000).toFixed(2)}s`;
    });

    const runFastForward = async (scope) => {
      if (requestBusy) return;
      requestBusy = true;
      clearTimeout(autoTimer);
      autoRunning = false;
      $("auto-ff-session").disabled = true;
      $("auto-ff-series").disabled = true;
      try {
        const st = await api(`/api/game/fast_forward?xray=${xray}`, {
          method: "POST",
          body: JSON.stringify({ scope }),
        });
        renderTable(st);
      } catch (err) {
        showErrorBanner(err);
      } finally {
        requestBusy = false;
        if (gameState) updateControls(gameState);
      }
    };
    $("auto-ff-session").addEventListener("click", () => runFastForward("session"));
    $("auto-ff-series").addEventListener("click", () => runFastForward("series"));

    // Setup <dialog>
    const setupDlg = $("setup-dialog");
    setupDialogDismissFallback(setupDlg);

    $("cfg-mode").addEventListener("change", updateSetupVisibility);
    $("cfg-auto-category").addEventListener("change", updateSetupVisibility);
    $("cfg-challenge-id").addEventListener("change", updateChallengeDetails);
    $("cfg-use-challenge-preset").addEventListener("change", updateChallengeDetails);

    $("cfg-preset").addEventListener("change", (e) => {
      const p = STAKES_PRESETS[e.target.value];
      if (p) {
        $("cfg-bb").value = p.bb;
        $("cfg-starting-buyin").value = p.buyin;
      }
    });
    const markCustomPreset = () => {
      $("cfg-preset").value = "custom";
    };
    $("cfg-bb").addEventListener("input", markCustomPreset);
    $("cfg-starting-buyin").addEventListener("input", markCustomPreset);

    $("btn-open-setup").addEventListener("click", () => {
      $("cfg-mode").value = isAutoMode(mode) ? "auto" : "play";
      updateSetupVisibility();
      setupDlg.showModal();
    });
    $("btn-close-setup").addEventListener("click", () => setupDlg.close("cancel"));
    setupDlg.addEventListener("close", () => {
      const rv = setupDlg.returnValue;
      setupDlg.returnValue = "";
      if (rv === "apply") {
        startNewSeries();
      }
    });

    // Results <dialog>
    const resultsDlg = $("results-dialog");
    setupDialogDismissFallback(resultsDlg);

    $("btn-open-results").addEventListener("click", () => {
      if (gameState) renderResultsDialogContent(gameState);
      resultsDlg.showModal();
    });
    $("btn-close-results").addEventListener("click", () => resultsDlg.close("close"));
    $("btn-results-next-session").addEventListener("click", () => {
      resultsDlg.close("next-session");
      advanceNextHandOrSession();
    });
    resultsDlg.addEventListener("close", () => {
      const rv = resultsDlg.returnValue;
      resultsDlg.returnValue = "";
      if (rv === "new-series") {
        $("cfg-mode").value = isAutoMode(mode) ? "auto" : "play";
        updateSetupVisibility();
        setupDlg.showModal();
      }
    });

    // Rules <dialog>
    const rulesDlg = $("rules-dialog");
    setupDialogDismissFallback(rulesDlg);

    $("btn-open-rules").addEventListener("click", () => rulesDlg.showModal());
    $("btn-close-rules").addEventListener("click", () => rulesDlg.close("close"));
    rulesDlg.addEventListener("close", () => {
      rulesDlg.returnValue = "";
    });
  }

  async function init() {
    wireEvents();
    try {
      await Promise.all([loadChallenges(), refreshStatus()]);
      const st = await api(`/api/game/state?xray=${xray}`);
      $("cfg-mode").value = isAutoMode(st.mode) ? "auto" : "play";
      updateSetupVisibility();
      renderTable(st);
      pumpAI();
    } catch (err) {
      showErrorBanner(err);
    }
  }

  init();
})();
