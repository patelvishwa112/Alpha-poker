(() => {
  "use strict";

  const ACTION_SHORT = {
    2: "Bet 33%",
    3: "Bet 50%",
    4: "Bet 75%",
    5: "Bet 100%",
    6: "Bet 150%",
    7: "Bet 250%",
  };

  let gameState = null;
  let mode = "play";
  let xray = false;
  let spectateRunning = true;
  let spectateTimer = null;
  let aiBusy = false;
  let trainTimer = null;
  let simTimer = null;
  let selectedSimSession = null;

  const $ = (id) => document.getElementById(id);

  function fmtMoney(val) {
    const abs = Math.abs(Number(val) || 0);
    const sign = val < 0 ? "-" : "";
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

  function renderCard(card, small = false) {
    const cls = `playing-card ${small ? "sm" : ""} ${card.color}`;
    return `<div class="${cls}" aria-label="${card.label}">
      <span class="card-rank">${card.rank}</span>
      <span class="card-suit">${card.symbol}</span>
    </div>`;
  }

  function renderBackCard(small = false) {
    return `<div class="playing-card back ${small ? "sm" : ""}" aria-hidden="true"></div>`;
  }

  function seatPosition(idx, total) {
    // Seat 0 at bottom center (90 deg), going clockwise
    const angle = Math.PI / 2 + (idx * 2 * Math.PI) / total;
    const rx = 47;
    const ry = 46;
    return {
      left: `${50 + rx * Math.cos(angle)}%`,
      top: `${50 + ry * Math.sin(angle)}%`,
    };
  }

  function renderTable(state) {
    gameState = state;
    mode = state.mode || mode;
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
    const nSeats = seats.length;
    $("seats-layer").innerHTML = seats
      .map((s) => {
        const pos = seatPosition(s.seat_idx, nSeats);
        if (!s.occupied) {
          return `<div class="seat-pod empty" style="left:${pos.left};top:${pos.top}">Open Seat</div>`;
        }
        const classes = ["seat-pod"];
        if (s.folded) classes.push("folded");
        if (s.is_turn) classes.push("turn");
        if (s.is_winner) classes.push("winner");

        const badges = [];
        if (s.is_button) badges.push('<span class="badge-d">D</span>');
        if (s.is_sb) badges.push('<span class="badge-sb">SB</span>');
        if (s.is_bb) badges.push('<span class="badge-bb">BB</span>');

        const pnlSign = s.pnl >= 0 ? "+" : "";
        const pnlClass = s.pnl >= 0 ? "pnl-pos" : "pnl-neg";
        const pnlPct = Math.round((s.pnl_pct || 0) * 100);

        let cardsHtml = "";
        if (s.hole && s.hole.length === 2) {
          cardsHtml = renderCard(s.hole[0], true) + renderCard(s.hole[1], true);
        } else if (s.has_cards) {
          cardsHtml = renderBackCard(true) + renderBackCard(true);
        }

        const betChip = s.street_bet > 0 ? `<span class="seat-bet-chip">${fmtMoney(s.street_bet)}</span>` : "";
        const actionPill = s.last_action_text
          ? `<span class="seat-action-pill">${s.last_action_text}</span>`
          : "";

        return `<div class="${classes.join(" ")}" style="left:${pos.left};top:${pos.top}">
          ${betChip}
          <div class="seat-top">
            <span class="seat-name" title="${s.name}">${s.name}</span>
            <span class="seat-badges">${badges.join("")}</span>
          </div>
          <div class="seat-stack-row">
            <span class="seat-stack">${fmtMoney(s.stack)}</span>
            <span class="seat-pnl ${pnlClass}">${pnlSign}${fmtMoney(s.pnl)} (${pnlSign}${pnlPct}%)</span>
          </div>
          <div class="seat-cards">${cardsHtml}</div>
          <div class="seat-hud">
            <span>VPIP ${Math.round(s.stats.vpip * 100)}%</span>
            <span>PFR ${Math.round(s.stats.pfr * 100)}%</span>
            <span>AF ${s.stats.af}</span>
          </div>
          ${actionPill}
        </div>`;
      })
      .join("");

    // Action log
    const logEl = $("event-log");
    logEl.innerHTML = (state.event_log || [])
      .map((line) => `<div class="event-line">${line}</div>`)
      .join("");
    logEl.scrollTop = logEl.scrollHeight;

    // Controls visibility & state
    updateControls(state);
    if (state.last_ai_thought) {
      renderBrain(state.last_ai_thought);
    }
  }

  function updateControls(state) {
    const isPlay = state.mode === "play";
    $("play-controls").hidden = !isPlay;
    $("spectate-controls").hidden = isPlay;
    $("btn-mode-play").classList.toggle("active", isPlay);
    $("btn-mode-spectate").classList.toggle("active", !isPlay);

    if (isPlay) {
      const heroTurn = Boolean(state.waiting_for_human);
      const legal = state.legal_actions || {};
      const nextBtn = $("act-next-hand");
      nextBtn.hidden = !state.hand_over;

      $("act-fold").disabled = !heroTurn || !("0" in legal);
      const canCall = heroTurn && ("1" in legal);
      $("act-call").disabled = !canCall;
      if (canCall) {
        $("act-call").textContent = legal["1"] === 0 ? "Check" : `Call ${fmtMoney(legal["1"])}`;
      } else {
        $("act-call").textContent = "Check / Call";
      }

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
      $("spec-next-hand").hidden = !state.hand_over;
      $("spec-step").disabled = state.hand_over;
      $("spec-toggle-play").textContent = spectateRunning ? "Pause Auto-Play" : "Resume Auto-Play";
    }
  }

  function renderBrain(thought) {
    $("brain-stage-tag").textContent =
      thought.determinizations > 0 ? "PUCT ISMCTS" : "Neural Policy";
    $("brain-actor").textContent = `${thought.player_name} → chose ${thought.action_name}`;
    const wpPct = Math.round((thought.win_prob || 0) * 100);
    $("brain-win-prob").textContent = `${wpPct}%`;
    $("brain-win-bar").style.width = `${wpPct}%`;
    const ev = thought.value_bb || 0;
    $("brain-ev-bb").textContent = `${ev >= 0 ? "+" : ""}${ev.toFixed(2)} BB`;
    $("brain-telemetry").textContent = `${thought.determinizations} dets · ${thought.simulations} sims · ${thought.think_ms.toFixed(1)} ms`;

    const listEl = $("brain-actions-list");
    listEl.innerHTML = (thought.actions || [])
      .map((a) => {
        const pPrior = Math.round(a.prior_prob * 100);
        const pMcts = Math.round(a.mcts_prob * 100);
        const qVal = a.q_value_bb || 0;
        const qCls = qVal >= 0 ? "pnl-pos" : "pnl-neg";
        const amtLabel = a.amount !== null && a.amount !== undefined && a.action_id >= 2 ? ` (${fmtMoney(a.amount)})` : "";
        return `<div class="brain-act-row ${a.selected ? "selected" : ""}">
          <span>${a.name.replace("Bet / Raise ", "")}${amtLabel}</span>
          <div class="bars-stack">
            <div class="bar-line" title="Neural Prior P(a)">
              <div class="bar-track"><div class="bar-prior" style="width:${pPrior}%"></div></div>
              <span class="bar-pct">${pPrior}%</span>
            </div>
            <div class="bar-line" title="MCTS Visit Policy π(a)">
              <div class="bar-track"><div class="bar-mcts" style="width:${pMcts}%"></div></div>
              <span class="bar-pct">${pMcts}%</span>
            </div>
          </div>
          <span class="q-val ${qCls}">${qVal >= 0 ? "+" : ""}${qVal.toFixed(1)}</span>
        </div>`;
      })
      .join("");
  }

  async function pumpAI() {
    if (aiBusy || !gameState) return;
    if (gameState.hand_over) {
      if (mode === "spectate" && spectateRunning && $("spec-autodeal").checked) {
        aiBusy = true;
        try {
          const st = await api(`/api/game/next_hand?xray=${xray}`, { method: "POST" });
          renderTable(st);
        } finally {
          aiBusy = false;
        }
      }
      return;
    }
    if (mode === "play" && gameState.waiting_for_human) return;
    if (mode === "spectate" && !spectateRunning) return;

    aiBusy = true;
    try {
      const st = await api(`/api/game/step?xray=${xray}`, { method: "POST" });
      renderTable(st);
    } finally {
      aiBusy = false;
    }

    if (!gameState.hand_over && ((mode === "play" && !gameState.waiting_for_human) || (mode === "spectate" && spectateRunning))) {
      const delay = mode === "play" ? 280 : Number($("spec-speed").value || 600);
      clearTimeout(spectateTimer);
      spectateTimer = setTimeout(pumpAI, delay);
    } else if (gameState.hand_over && mode === "spectate" && spectateRunning && $("spec-autodeal").checked) {
      clearTimeout(spectateTimer);
      spectateTimer = setTimeout(pumpAI, 1100);
    }
  }

  async function sendHumanAction(actionId, customRaiseTo = null) {
    clearTimeout(spectateTimer);
    const st = await api(`/api/game/action?xray=${xray}`, {
      method: "POST",
      body: JSON.stringify({ action_id: actionId, custom_raise_to: customRaiseTo }),
    });
    renderTable(st);
    pumpAI();
  }

  function gatherSettingsPayload(targetMode = mode) {
    return {
      mode: targetMode,
      num_seats: Number($("cfg-seats").value || 6),
      small_blind: Math.max(1, Math.floor(Number($("cfg-bb").value || 2) / 2)),
      big_blind: Number($("cfg-bb").value || 2),
      min_buyin_bb: Number($("cfg-min-buyin").value || 40),
      max_buyin_bb: Number($("cfg-max-buyin").value || 200),
      log_uniform_buyin: $("cfg-log-uniform").checked,
      stop_loss_pct: Number($("cfg-stoploss").value || 75) / 100.0,
      random_exit_prob: Number($("cfg-randexit").value || 4) / 100.0,
      rejoin_prob: Number($("cfg-rejoin").value || 40) / 100.0,
      lineup: $("cfg-lineup").value || "mixed",
      use_mcts: $("cfg-use-mcts").checked,
      mcts_determinizations: Number($("cfg-dets").value || 6),
      mcts_sims_per_det: Number($("cfg-sims").value || 12),
    };
  }

  async function startNewSession(targetMode = mode) {
    clearTimeout(spectateTimer);
    const payload = gatherSettingsPayload(targetMode);
    const st = await api("/api/game/new", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    renderTable(st);
    pumpAI();
  }

  // Self-Play Lab & Audit Rendering
  async function refreshStatusAndLab() {
    const [status, metrics, audit] = await Promise.all([
      api("/api/status"),
      api("/api/metrics"),
      api("/api/audit"),
    ]);

    $("header-elo").textContent = `Elo ${Math.round(status.elo || 1000)}`;
    $("header-hands").textContent = `${(status.total_hands || 0).toLocaleString()} hands`;
    const activeAudit = audit.unseen_mcts_audit || audit.unseen_raw_audit || status.audit;
    if (activeAudit) {
      $("header-audit-badge").textContent = `Audit: ${activeAudit.scenarios_passed}/${activeAudit.total_scenarios}`;
    }

    $("lab-total-hands").textContent = (status.total_hands || 0).toLocaleString();
    $("lab-stage").textContent = status.stage || "Untrained";
    $("lab-elo").textContent = Math.round(status.elo || 1000);
    $("lab-params").textContent = `Model params: ${(status.parameters || 0).toLocaleString()}`;

    if (audit.unseen_raw_audit) {
      $("lab-raw-bb100").textContent = `${audit.unseen_raw_audit.overall_bb_per_100 >= 0 ? "+" : ""}${audit.unseen_raw_audit.overall_bb_per_100.toFixed(1)}`;
      $("lab-raw-pass").textContent = `Pass: ${audit.unseen_raw_audit.scenarios_passed} / ${audit.unseen_raw_audit.total_scenarios}`;
    }
    if (audit.unseen_mcts_audit) {
      $("lab-mcts-bb100").textContent = `${audit.unseen_mcts_audit.overall_bb_per_100 >= 0 ? "+" : ""}${audit.unseen_mcts_audit.overall_bb_per_100.toFixed(1)}`;
      $("lab-mcts-pass").textContent = `Pass: ${audit.unseen_mcts_audit.scenarios_passed} / ${audit.unseen_mcts_audit.total_scenarios}`;
    }

    renderAuditTable(audit);
    renderCharts(metrics);
    renderFeedbackHistory(audit.cycles || []);
  }

  function renderAuditTable(audit) {
    const tbody = $("audit-tbody");
    const raw = audit.unseen_raw_audit || (audit.cycles?.length ? audit.cycles[audit.cycles.length - 1].audit : null);
    const mcts = audit.unseen_mcts_audit;
    const base = audit.baseline_audit || (audit.cycles?.length ? audit.cycles[0].audit : null);

    if (!raw || !raw.scenarios) {
      tbody.innerHTML = '<tr><td colspan="8" class="empty-hint">No audit results yet. Click Run Live Audit.</td></tr>';
      return;
    }

    tbody.innerHTML = raw.scenarios
      .map((sc, idx) => {
        const bSc = base?.scenarios?.[idx];
        const mSc = mcts?.scenarios?.[idx];
        const bestSc = mSc || sc;
        const pass = bestSc.passed;
        const fmt = (v) => (v === undefined ? "--" : `${v >= 0 ? "+" : ""}${v.toFixed(1)}`);
        return `<tr>
          <td><strong>${sc.label}</strong><br><small style="color:var(--text-muted)">${sc.description}</small></td>
          <td>${fmt(sc.target_bb100)}</td>
          <td>${bSc ? fmt(bSc.bb_per_100) : "--"}</td>
          <td class="${sc.bb_per_100 >= 0 ? "pnl-pos" : "pnl-neg"}"><strong>${fmt(sc.bb_per_100)}</strong></td>
          <td class="${mSc && mSc.bb_per_100 >= 0 ? "pnl-pos" : ""}"><strong>${mSc ? fmt(mSc.bb_per_100) : "--"}</strong></td>
          <td>${(bestSc.win_rate * 100).toFixed(1)}%</td>
          <td>${Math.round(bestSc.vpip * 100)}% / ${Math.round(bestSc.pfr * 100)}% / ${bestSc.aggression_factor}</td>
          <td><span class="${pass ? "pill-pass" : "pill-fail"}">${pass ? "PASS" : "FAIL"}</span></td>
        </tr>`;
      })
      .join("");
  }

  function buildLineChart(seriesList, titleNote = "") {
    const W = 560;
    const H = 220;
    const padL = 46;
    const padR = 16;
    const padT = 18;
    const padB = 28;
    const allVals = seriesList.flatMap((s) => s.points.map((p) => p.y));
    if (allVals.length < 2) {
      return `<div class="empty-hint">Not enough training checkpoints yet to plot ${titleNote}.</div>`;
    }
    const maxX = Math.max(...seriesList.flatMap((s) => s.points.map((p) => p.x)), 1);
    const minY = Math.min(...allVals, 0);
    const maxY = Math.max(...allVals, 1);
    const spanY = Math.max(1e-3, maxY - minY);

    const mapX = (x) => padL + ((x / maxX) * (W - padL - padR));
    const mapY = (y) => H - padB - (((y - minY) / spanY) * (H - padT - padB));

    const zeroLine =
      minY < 0 && maxY > 0
        ? `<line x1="${padL}" y1="${mapY(0)}" x2="${W - padR}" y2="${mapY(0)}" stroke="rgba(255,255,255,0.22)" stroke-dasharray="4 4"/>`
        : "";

    const paths = seriesList
      .map((s) => {
        if (s.points.length < 2) return "";
        const d = s.points.map((p, i) => `${i === 0 ? "M" : "L"}${mapX(p.x).toFixed(1)},${mapY(p.y).toFixed(1)}`).join(" ");
        return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2"/>`;
      })
      .join("");

    const legend = seriesList
      .map((s, i) => `<g transform="translate(${padL + i * 135}, 12)"><rect width="10" height="3" y="-4" fill="${s.color}"/><text x="14" fill="#cbd5e1" font-size="10">${s.name}</text></g>`)
      .join("");

    return `<svg viewBox="0 0 ${W} ${H}">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="rgba(255,255,255,0.16)"/>
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="rgba(255,255,255,0.16)"/>
      ${zeroLine}
      ${paths}
      <text x="6" y="${padT + 8}" fill="#93a4b7" font-size="10">${maxY.toFixed(1)}</text>
      <text x="6" y="${H - padB}" fill="#93a4b7" font-size="10">${minY.toFixed(1)}</text>
      <text x="${W - 70}" y="${H - 8}" fill="#93a4b7" font-size="10">Iter ${maxX}</text>
      ${legend}
    </svg>`;
  }

  function renderCharts(metrics) {
    if (!metrics || !metrics.length) {
      $("chart-bb100").innerHTML = '<div class="empty-hint">No training metrics found.</div>';
      $("chart-losses").innerHTML = '<div class="empty-hint">No training metrics found.</div>';
      return;
    }

    const randPts = [];
    const mixPts = [];
    const tagPts = [];
    const auditPts = [];
    for (const row of metrics) {
      const it = row.iteration || 0;
      if (row.eval) {
        randPts.push({ x: it, y: row.eval.vs_random.bb_per_100 });
        mixPts.push({ x: it, y: row.eval.vs_mixed.bb_per_100 });
        tagPts.push({ x: it, y: row.eval.vs_tag.bb_per_100 });
      }
      if (row.audit) {
        auditPts.push({ x: it, y: row.audit.overall_bb_per_100 });
      }
    }

    const bbSeries = auditPts.length >= 2
      ? [
          { name: "Audit Overall BB/100", color: "#e5b84b", points: auditPts },
          { name: "Mixed Casino", color: "#39d98a", points: mixPts },
          { name: "vs TAG", color: "#3b82f6", points: tagPts },
        ]
      : [
          { name: "vs Random", color: "#39d98a", points: randPts },
          { name: "vs Mixed Casino", color: "#e5b84b", points: mixPts },
          { name: "vs TAG", color: "#3b82f6", points: tagPts },
        ];
    $("chart-bb100").innerHTML = buildLineChart(bbSeries, "BB/100");

    const vLossPts = metrics.filter((m) => m.iteration > 0).map((m) => ({ x: m.iteration, y: m.value_loss || 0 }));
    const entPts = metrics.filter((m) => m.iteration > 0).map((m) => ({ x: m.iteration, y: m.entropy || 0 }));
    const vpipPts = metrics.filter((m) => m.iteration > 0).map((m) => ({ x: m.iteration, y: (m.vpip || 0) * 100 / 25 }));
    $("chart-losses").innerHTML = buildLineChart(
      [
        { name: "Value Loss", color: "#f87171", points: vLossPts },
        { name: "Entropy", color: "#a855f7", points: entPts },
        { name: "VPIP/25", color: "#39d98a", points: vpipPts },
      ],
      "losses"
    );
  }

  function renderFeedbackHistory(cycles) {
    const el = $("feedback-log");
    if (!cycles.length) {
      el.innerHTML = '<div class="empty-hint">No closed-loop feedback cycles logged yet.</div>';
      return;
    }
    el.innerHTML = cycles
      .slice()
      .reverse()
      .map((c) => {
        const notes = (c.feedback || []).map((n) => `<div>• ${n}</div>`).join("");
        return `<div class="event-line">
          <strong>Cycle ${c.cycle}</strong> (${c.audit.scenarios_passed}/${c.audit.total_scenarios} passed, overall ${c.audit.overall_bb_per_100 >= 0 ? "+" : ""}${c.audit.overall_bb_per_100} BB/100)
          ${notes}
        </div>`;
      })
      .join("");
  }

  async function pollTraining() {
    const st = await api("/api/train/status");
    const prog = $("train-progress");
    $("train-status-badge").textContent = st.running ? `Running (${st.stage})` : "Idle";
    $("btn-train-start").disabled = st.running;
    $("btn-train-stop").disabled = !st.running;
    if (st.running) {
      prog.hidden = false;
      prog.max = Math.max(1, st.target_iters);
      prog.value = st.completed_iters;
      const lr = st.last_row;
      $("train-msg").textContent = lr
        ? `Iter ${lr.iteration} · ${lr.total_hands} hands · v_loss=${lr.value_loss} · ent=${lr.entropy}`
        : `Running ${st.completed_iters}/${st.target_iters}...`;
      clearTimeout(trainTimer);
      trainTimer = setTimeout(pollTraining, 1200);
    } else {
      prog.hidden = true;
      if (st.error) {
        $("train-msg").textContent = `Error: ${st.error}`;
      } else if (st.completed_iters > 0) {
        $("train-msg").textContent = `Finished ${st.completed_iters} self-play iterations.`;
        refreshStatusAndLab();
      }
    }
  }

  // Real-Life Profit & Consistency Simulator
  function fmtSignedMoney(val) {
    const n = Number(val) || 0;
    if (n > 0) return `+${fmtMoney(n)}`;
    if (n < 0) return `-${fmtMoney(Math.abs(n))}`;
    return "$0";
  }

  function applySimPreset(preset) {
    if (preset === "casino") {
      $("sim-bb").value = 2;
      $("sim-hero-buyin").value = 200;
      $("sim-opp-min").value = 40;
      $("sim-opp-max").value = 200;
      $("sim-sessions").value = 15;
      $("sim-games").value = 40;
      $("sim-log-uniform").checked = false;
    } else if (preset === "micro") {
      $("sim-bb").value = 2;
      $("sim-hero-buyin").value = 20;
      $("sim-opp-min").value = 5;
      $("sim-opp-max").value = 25;
      $("sim-sessions").value = 15;
      $("sim-games").value = 40;
      $("sim-log-uniform").checked = false;
    } else if (preset === "standard") {
      $("sim-bb").value = 10;
      $("sim-hero-buyin").value = 1000;
      $("sim-opp-min").value = 40;
      $("sim-opp-max").value = 250;
      $("sim-sessions").value = 15;
      $("sim-games").value = 40;
      $("sim-log-uniform").checked = false;
    } else if (preset === "vip") {
      $("sim-bb").value = 100;
      $("sim-hero-buyin").value = 20000;
      $("sim-opp-min").value = 50;
      $("sim-opp-max").value = 500;
      $("sim-sessions").value = 12;
      $("sim-games").value = 40;
      $("sim-log-uniform").checked = true;
    } else if (preset === "highroller") {
      $("sim-bb").value = 10000;
      $("sim-hero-buyin").value = 3000000;
      $("sim-opp-min").value = 10;
      $("sim-opp-max").value = 350;
      $("sim-sessions").value = 12;
      $("sim-games").value = 40;
      $("sim-log-uniform").checked = true;
    } else if (preset === "wild") {
      $("sim-bb").value = 2;
      $("sim-hero-buyin").value = 1000;
      $("sim-opp-min").value = 5;
      $("sim-opp-max").value = 1500000;
      $("sim-sessions").value = 12;
      $("sim-games").value = 40;
      $("sim-log-uniform").checked = true;
    }
  }

  function gatherSimPayload() {
    const bb = Math.max(2, Number($("sim-bb").value || 2));
    return {
      num_sessions: Number($("sim-sessions").value || 15),
      games_per_session: Number($("sim-games").value || 40),
      num_seats: Number($("sim-seats").value || 6),
      small_blind: Math.max(1, Math.floor(bb / 2)),
      big_blind: bb,
      hero_buyin: Number($("sim-hero-buyin").value || 200),
      opp_min_buyin_bb: Number($("sim-opp-min").value || 40),
      opp_max_buyin_bb: Number($("sim-opp-max").value || 200),
      log_uniform_buyin: $("sim-log-uniform").checked,
      opponent_mix: $("sim-opponents").value || "realistic_casino",
      stop_loss_pct: Number($("sim-stoploss").value || 75) / 100.0,
      take_profit_pct: Number($("sim-takeprofit").value || 250) / 100.0,
      random_exit_prob: Number($("sim-randexit").value || 4) / 100.0,
      rejoin_prob: Number($("sim-rejoin").value || 45) / 100.0,
      hero_auto_rebuy: $("sim-auto-rebuy").checked,
      use_mcts: $("sim-use-mcts").checked,
      mcts_determinizations: Number($("sim-dets").value || 4),
      mcts_sims_per_det: Number($("sim-sims").value || 10),
    };
  }

  function renderBankrollChart(curve) {
    const el = $("chart-sim-bankroll");
    if (!curve || curve.length < 2) {
      el.innerHTML = '<div class="empty-hint">Waiting for games to plot cumulative bankroll curve...</div>';
      return;
    }
    const W = 560;
    const H = 225;
    const padL = 62;
    const padR = 16;
    const padT = 20;
    const padB = 28;

    const ys = curve.map((p) => Number(p.cum_usd) || 0);
    const maxGame = Math.max(...curve.map((p) => p.game), 1);
    const minY = Math.min(0, ...ys);
    const maxY = Math.max(0, ...ys);
    const spanY = Math.max(1, maxY - minY);

    const mapX = (g) => padL + (g / maxGame) * (W - padL - padR);
    const mapY = (y) => H - padB - ((y - minY) / spanY) * (H - padT - padB);
    const zeroY = mapY(0);

    // Subtle vertical session markers
    const sessMarks = [];
    let prevSess = curve[0].session;
    for (const pt of curve) {
      if (pt.session !== prevSess) {
        sessMarks.push(mapX(pt.game));
        prevSess = pt.session;
      }
    }
    const sessLines = sessMarks
      .map((x) => `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="rgba(255,255,255,0.07)" stroke-dasharray="2 3"/>`)
      .join("");

    const pts = curve.map((p) => `${mapX(p.game).toFixed(1)},${mapY(p.cum_usd).toFixed(1)}`);
    const lineD = `M${padL.toFixed(1)},${zeroY.toFixed(1)} ` + pts.map((p) => `L${p}`).join(" ");
    const lastPt = curve[curve.length - 1];
    const lineColor = lastPt.cum_usd >= 0 ? "#39d98a" : "#f87171";

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Cumulative bankroll profit and loss curve">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="rgba(255,255,255,0.16)"/>
      <line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${W - padR}" y2="${zeroY.toFixed(1)}" stroke="rgba(255,255,255,0.32)" stroke-dasharray="4 4"/>
      ${sessLines}
      <path d="${lineD}" fill="none" stroke="${lineColor}" stroke-width="2.2"/>
      <circle cx="${mapX(lastPt.game).toFixed(1)}" cy="${mapY(lastPt.cum_usd).toFixed(1)}" r="3.8" fill="${lineColor}"/>
      <text x="4" y="${padT + 8}" fill="#93a4b7" font-size="10">${fmtSignedMoney(maxY)}</text>
      <text x="4" y="${zeroY.toFixed(1)}" fill="#cbd5e1" font-size="10">$0</text>
      <text x="4" y="${H - padB}" fill="#93a4b7" font-size="10">${fmtSignedMoney(minY)}</text>
      <text x="${W - 95}" y="${H - 8}" fill="#93a4b7" font-size="10">${maxGame} games</text>
      <text x="${padL + 6}" y="13" fill="${lineColor}" font-size="10" font-weight="700">Now: ${fmtSignedMoney(lastPt.cum_usd)}</text>
    </svg>`;
  }

  function renderSessionBarsChart(sessions) {
    const el = $("chart-sim-sessions");
    if (!sessions || !sessions.length) {
      el.innerHTML = '<div class="empty-hint">Waiting for sessions to plot profit/loss bars...</div>';
      return;
    }
    const W = 560;
    const H = 225;
    const padL = 62;
    const padR = 16;
    const padT = 20;
    const padB = 28;

    const vals = sessions.map((s) => Number(s.net_profit_usd) || 0);
    const minY = Math.min(0, ...vals);
    const maxY = Math.max(0, ...vals);
    const spanY = Math.max(1, maxY - minY);
    const mapY = (y) => H - padB - ((y - minY) / spanY) * (H - padT - padB);
    const zeroY = mapY(0);

    const plotW = W - padL - padR;
    const step = plotW / Math.max(1, sessions.length);
    const barW = Math.max(4, Math.min(34, step * 0.72));

    const bars = sessions
      .map((s, idx) => {
        const val = Number(s.net_profit_usd) || 0;
        const x = padL + idx * step + (step - barW) / 2;
        const yVal = mapY(val);
        const y = Math.min(zeroY, yVal);
        const h = Math.max(1.5, Math.abs(zeroY - yVal));
        const fill = val >= 0 ? "#39d98a" : "#f87171";
        return `<g>
          <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${fill}" opacity="0.88">
            <title>Session #${s.session}: ${fmtSignedMoney(val)} (${s.bb_per_100 >= 0 ? "+" : ""}${s.bb_per_100} BB/100)</title>
          </rect>
        </g>`;
      })
      .join("");

    const posCount = sessions.filter((s) => s.net_profit_usd > 0).length;
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Session-by-session profit and loss bar chart">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="rgba(255,255,255,0.16)"/>
      <line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${W - padR}" y2="${zeroY.toFixed(1)}" stroke="rgba(255,255,255,0.35)"/>
      ${bars}
      <text x="4" y="${padT + 8}" fill="#93a4b7" font-size="10">${fmtSignedMoney(maxY)}</text>
      <text x="4" y="${H - padB}" fill="#93a4b7" font-size="10">${fmtSignedMoney(minY)}</text>
      <text x="${padL + 6}" y="13" fill="#cbd5e1" font-size="10">Green = Profit (${posCount}) · Red = Loss (${sessions.length - posCount})</text>
      <text x="${W - 95}" y="${H - 8}" fill="#93a4b7" font-size="10">${sessions.length} sessions</text>
    </svg>`;
  }

  function renderSimulation(st) {
    const sum = st.summary;
    const sessions = st.sessions || [];
    const running = Boolean(st.running);

    $("sim-status-badge").textContent = running
      ? `Running (${sum ? sum.completed_sessions : 0}/${st.config?.num_sessions || 0})`
      : sum
        ? "Complete"
        : "Ready";
    $("btn-sim-start").disabled = running;
    $("btn-sim-stop").disabled = !running;

    const prog = $("sim-progress");
    if (running && st.config) {
      prog.hidden = false;
      prog.max = Math.max(1, st.config.num_sessions);
      prog.value = sum ? sum.completed_sessions : 0;
      $("sim-msg").textContent = sum
        ? `Simulating session ${sum.completed_sessions}/${sum.target_sessions} (${sum.total_games} games played · ${sum.elapsed_sec}s elapsed)...`
        : "Starting simulation under official No-Limit Texas Hold'em rules...";
    } else {
      prog.hidden = true;
      if (st.error) {
        $("sim-msg").textContent = `Simulation error: ${st.error}`;
      } else if (sum) {
        const modeLabel = st.config?.use_mcts ? "ISMCTS Search" : "Raw Neural Policy";
        $("sim-msg").textContent = `Finished ${sum.completed_sessions} sessions (${sum.total_games.toLocaleString()} games) in ${sum.elapsed_sec}s using ${modeLabel} (seed ${st.seed ?? "random"}).`;
      }
    }

    if (!sum || sum.completed_sessions === 0) return;

    // Verdict banner
    const vCard = $("sim-verdict-card");
    vCard.hidden = false;
    vCard.className = `panel-card sim-verdict-card tone-${sum.verdict.tone}`;
    $("sim-verdict-badge").textContent = sum.verdict.rating;
    $("sim-verdict-headline").textContent = sum.verdict.headline;

    const sb = st.config?.small_blind || 1;
    const bb = st.config?.big_blind || 2;
    const buyin = st.config?.hero_buyin || 200;
    const posPct = Math.round(sum.positive_sessions_pct * 100);
    $("sim-verdict-text").innerHTML =
      `Over <strong>${sum.completed_sessions} sessions</strong> (<strong>${sum.total_games.toLocaleString()} games</strong>) at <strong>${fmtMoney(sb)}/${fmtMoney(bb)}</strong> with a <strong>${fmtMoney(buyin)}</strong> buy-in, ` +
      `AlphaPoker finished profitable in <strong>${sum.positive_sessions} of ${sum.completed_sessions} sessions (${posPct}%)</strong>, ` +
      `netting <strong class="${sum.total_profit_usd >= 0 ? "pnl-pos" : "pnl-neg"}">${fmtSignedMoney(sum.total_profit_usd)}</strong> ` +
      `(<strong>${fmtSignedMoney(sum.avg_profit_per_session_usd)}/session</strong>, <strong>${fmtSignedMoney(sum.expected_hourly_usd)}/hr</strong> at ~30 live games/hr, ` +
      `<strong>${sum.overall_bb_per_100 >= 0 ? "+" : ""}${sum.overall_bb_per_100} BB/100</strong>). ` +
      `Longest winning session streak: <strong>${sum.longest_win_streak}</strong> · Max drawdown: <strong>-${fmtMoney(sum.max_drawdown_usd)}</strong>.`;

    // KPIs
    $("sim-kpis").hidden = false;
    const profEl = $("sim-kpi-profit");
    profEl.textContent = fmtSignedMoney(sum.total_profit_usd);
    profEl.className = `stat-val ${sum.total_profit_usd >= 0 ? "emerald-text" : "pnl-neg"}`;
    $("sim-kpi-profit-sub").textContent = `${sum.total_profit_bb >= 0 ? "+" : ""}${sum.total_profit_bb} BB · ROI ${sum.roi_pct >= 0 ? "+" : ""}${sum.roi_pct}%`;

    $("sim-kpi-consistency").textContent = `${sum.positive_sessions} / ${sum.completed_sessions} (${posPct}%)`;
    $("sim-kpi-streak").textContent = `Longest win streak: ${sum.longest_win_streak} · Loss streak: ${sum.longest_loss_streak}`;

    const avgEl = $("sim-kpi-avg-sess");
    avgEl.textContent = fmtSignedMoney(sum.avg_profit_per_session_usd);
    avgEl.className = `stat-val ${sum.avg_profit_per_session_usd >= 0 ? "emerald-text" : "pnl-neg"}`;
    $("sim-kpi-best-worst").textContent = `Best: ${fmtSignedMoney(sum.best_session_usd)} · Worst: ${fmtSignedMoney(sum.worst_session_usd)}`;

    const hrEl = $("sim-kpi-hourly");
    hrEl.textContent = `${fmtSignedMoney(sum.expected_hourly_usd)} / hr`;
    hrEl.className = `stat-val ${sum.expected_hourly_usd >= 0 ? "gold-text" : "pnl-neg"}`;
    $("sim-kpi-bb100").textContent = `${sum.overall_bb_per_100 >= 0 ? "+" : ""}${sum.overall_bb_per_100} BB/100 · ${fmtSignedMoney(sum.avg_profit_per_game_usd)} / game`;

    $("sim-kpi-dd").textContent = `-${fmtMoney(sum.max_drawdown_usd)}`;
    $("sim-kpi-dd").className = "stat-val pnl-neg";
    $("sim-kpi-rebuys").textContent = `-${sum.max_drawdown_bb} BB dip · ${sum.total_rebuys} rebuy${sum.total_rebuys === 1 ? "" : "s"}`;

    $("sim-kpi-inprofit").textContent = `${Math.round(sum.games_in_profit_pct * 100)}%`;
    $("sim-kpi-style").textContent = `Won ${(sum.game_win_rate * 100).toFixed(1)}% · VPIP ${Math.round(sum.vpip * 100)}% / PFR ${Math.round(sum.pfr * 100)}% / AF ${sum.aggression_factor}`;

    // Charts
    $("sim-charts-row").hidden = false;
    renderBankrollChart(st.bankroll_curve || []);
    renderSessionBarsChart(sessions);

    // Session Table
    $("sim-table-card").hidden = false;
    const tbody = $("sim-sessions-tbody");
    tbody.innerHTML = sessions
      .map((s) => {
        const cls = s.net_profit_usd >= 0 ? "pnl-pos" : "pnl-neg";
        const sel = selectedSimSession === s.session ? "selected-row" : "";
        const rebuyTxt = s.rebuys > 0 ? ` (+${s.rebuys} rebuy${s.rebuys > 1 ? "s" : ""})` : "";
        const bustTxt = s.busted_early ? " · Busted" : "";
        return `<tr class="${sel}" data-session="${s.session}">
          <th scope="row">Session #${s.session} <small style="color:var(--text-muted)">(Seat ${s.hero_seat})</small></th>
          <td>${s.games_played}${bustTxt}</td>
          <td>${fmtMoney(s.capital_risked)}${rebuyTxt}</td>
          <td>${fmtMoney(s.end_stack)}</td>
          <td class="${cls}"><strong>${fmtSignedMoney(s.net_profit_usd)}</strong></td>
          <td class="${cls}">${s.net_profit_bb >= 0 ? "+" : ""}${s.net_profit_bb} BB</td>
          <td class="${cls}">${s.bb_per_100 >= 0 ? "+" : ""}${s.bb_per_100}</td>
          <td>${s.games_won}/${s.games_played} (${Math.round(s.win_rate * 100)}%)</td>
          <td><span class="pnl-pos">${fmtSignedMoney(s.best_game_usd)}</span> / <span class="pnl-neg">${fmtSignedMoney(s.worst_game_usd)}</span></td>
          <td><span class="${s.positive ? "pill-pass" : "pill-fail"}">${s.positive ? "PROFIT" : "LOSS"}</span></td>
        </tr>`;
      })
      .join("");

    tbody.querySelectorAll("tr[data-session]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const sNum = Number(tr.getAttribute("data-session"));
        loadSessionGames(sNum);
      });
    });
  }

  async function loadSessionGames(sessionNum) {
    selectedSimSession = sessionNum;
    document.querySelectorAll("#sim-sessions-tbody tr").forEach((tr) => {
      tr.classList.toggle("selected-row", Number(tr.getAttribute("data-session")) === sessionNum);
    });
    const data = await api(`/api/sim/session/${sessionNum}`);
    const card = $("sim-games-card");
    card.hidden = false;
    const meta = data.session;
    $("sim-games-title").textContent = `Session #${sessionNum} — Game-by-Game Log (${data.games.length} games)`;
    $("sim-games-subtitle").textContent = meta
      ? `Opponents: ${meta.opponents} · Net: ${fmtSignedMoney(meta.net_profit_usd)} (${meta.net_profit_bb >= 0 ? "+" : ""}${meta.net_profit_bb} BB)`
      : "";

    $("sim-games-tbody").innerHTML = (data.games || [])
      .map((g) => {
        const cls = g.delta_usd > 0 ? "pnl-pos" : g.delta_usd < 0 ? "pnl-neg" : "";
        return `<tr>
          <th scope="row">Game #${g.game_in_session}</th>
          <td><strong>${g.hole}</strong></td>
          <td>${g.board}</td>
          <td>${fmtMoney(g.pot_usd)}</td>
          <td class="${cls}"><strong>${fmtSignedMoney(g.delta_usd)}</strong></td>
          <td class="${cls}">${g.delta_bb >= 0 ? "+" : ""}${g.delta_bb} BB</td>
          <td>${fmtMoney(g.stack_after)}</td>
          <td>${g.outcome}</td>
        </tr>`;
      })
      .join("");
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function pollSimulation() {
    const st = await api("/api/sim/status");
    renderSimulation(st);
    if (st.running) {
      clearTimeout(simTimer);
      simTimer = setTimeout(pollSimulation, 350);
    }
  }

  function switchTab(target) {
    const tabs = [
      { key: "table", btn: $("tab-table"), view: $("view-table") },
      { key: "sim", btn: $("tab-sim"), view: $("view-sim") },
      { key: "lab", btn: $("tab-lab"), view: $("view-lab") },
    ];
    for (const t of tabs) {
      const active = t.key === target;
      t.btn.classList.toggle("active", active);
      if (active) {
        t.btn.setAttribute("aria-current", "page");
      } else {
        t.btn.removeAttribute("aria-current");
      }
      t.view.hidden = !active;
    }
    if (target === "lab") {
      refreshStatusAndLab();
    } else if (target === "sim") {
      pollSimulation();
    }
  }

  // Event Wiring
  function wireEvents() {
    $("tab-table").addEventListener("click", () => switchTab("table"));
    $("tab-sim").addEventListener("click", () => switchTab("sim"));
    $("tab-lab").addEventListener("click", () => switchTab("lab"));

    $("sim-preset").addEventListener("change", (e) => applySimPreset(e.target.value));
    $("sim-use-mcts").addEventListener("change", (e) => {
      $("sim-mcts-params").hidden = !e.target.checked;
    });
    $("sim-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      selectedSimSession = null;
      $("sim-games-card").hidden = true;
      await api("/api/sim/start", {
        method: "POST",
        body: JSON.stringify(gatherSimPayload()),
      });
      pollSimulation();
    });
    $("btn-sim-stop").addEventListener("click", async () => {
      await api("/api/sim/stop", { method: "POST" });
      pollSimulation();
    });
    $("btn-close-games").addEventListener("click", () => {
      selectedSimSession = null;
      $("sim-games-card").hidden = true;
      document.querySelectorAll("#sim-sessions-tbody tr").forEach((tr) => tr.classList.remove("selected-row"));
    });

    $("btn-mode-play").addEventListener("click", () => startNewSession("play"));
    $("btn-mode-spectate").addEventListener("click", () => {
      spectateRunning = true;
      startNewSession("spectate");
    });

    $("chk-xray").addEventListener("change", async (e) => {
      xray = e.target.checked;
      const st = await api(`/api/game/state?xray=${xray}`);
      renderTable(st);
    });

    $("btn-new-session").addEventListener("click", () => startNewSession(mode));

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

    $("act-next-hand").addEventListener("click", async () => {
      const st = await api(`/api/game/next_hand?xray=${xray}`, { method: "POST" });
      renderTable(st);
      pumpAI();
    });

    $("act-coach").addEventListener("click", async () => {
      $("act-coach").disabled = true;
      try {
        const thought = await api("/api/game/coach", { method: "POST" });
        renderBrain(thought);
      } finally {
        if (gameState && gameState.waiting_for_human) {
          $("act-coach").disabled = false;
        }
      }
    });

    $("spec-toggle-play").addEventListener("click", () => {
      spectateRunning = !spectateRunning;
      if (gameState) updateControls(gameState);
      if (spectateRunning) pumpAI();
    });
    $("spec-step").addEventListener("click", async () => {
      const st = await api(`/api/game/step?xray=${xray}`, { method: "POST" });
      renderTable(st);
    });
    $("spec-next-hand").addEventListener("click", async () => {
      const st = await api(`/api/game/next_hand?xray=${xray}`, { method: "POST" });
      renderTable(st);
    });
    $("spec-speed").addEventListener("input", (e) => {
      $("spec-speed-label").textContent = `${(Number(e.target.value) / 1000).toFixed(2)}s`;
    });

    // Native <dialog> Settings Modal with Modern Web Guidance light-dismiss fallback
    const dlg = $("settings-dialog");
    $("cfg-preset").addEventListener("change", (e) => {
      const p = e.target.value;
      if (p === "micro") {
        $("cfg-bb").value = 2;
        $("cfg-min-buyin").value = 5;
        $("cfg-max-buyin").value = 25;
        $("cfg-log-uniform").checked = false;
      } else if (p === "casino") {
        $("cfg-bb").value = 2;
        $("cfg-min-buyin").value = 40;
        $("cfg-max-buyin").value = 200;
        $("cfg-log-uniform").checked = false;
      } else if (p === "vip") {
        $("cfg-bb").value = 100;
        $("cfg-min-buyin").value = 10;
        $("cfg-max-buyin").value = 200;
        $("cfg-log-uniform").checked = true;
      } else if (p === "highroller") {
        $("cfg-bb").value = 10000;
        $("cfg-min-buyin").value = 10;
        $("cfg-max-buyin").value = 300;
        $("cfg-log-uniform").checked = true;
      } else if (p === "wild") {
        $("cfg-bb").value = 2;
        $("cfg-min-buyin").value = 5;
        $("cfg-max-buyin").value = 1500000;
        $("cfg-log-uniform").checked = true;
      }
    });
    $("btn-open-settings").addEventListener("click", () => dlg.showModal());
    $("btn-close-settings").addEventListener("click", () => dlg.close("cancel"));
    dlg.addEventListener("close", () => {
      const rv = dlg.returnValue;
      dlg.returnValue = "";
      if (rv === "apply") {
        startNewSession(mode);
      }
    });
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (e) => {
        const r = dlg.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      let pressedOut = false;
      dlg.addEventListener("pointerdown", (e) => {
        pressedOut = outside(e);
      });
      dlg.addEventListener("pointerup", (e) => {
        if (pressedOut && outside(e)) dlg.close("cancel");
      });
    }

    // Lab buttons
    $("btn-run-audit").addEventListener("click", async () => {
      $("btn-run-audit").disabled = true;
      $("btn-run-audit").textContent = "Auditing Conditions...";
      try {
        const res = await api("/api/audit/run", {
          method: "POST",
          body: JSON.stringify({
            hands_per_scenario: 60,
            use_mcts: $("chk-audit-mcts").checked,
          }),
        });
        renderAuditTable({ unseen_raw_audit: res.use_mcts ? null : res, unseen_mcts_audit: res.use_mcts ? res : null });
      } finally {
        $("btn-run-audit").disabled = false;
        $("btn-run-audit").textContent = "Run Live Audit";
      }
    });

    $("train-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      await api("/api/train/start", {
        method: "POST",
        body: JSON.stringify({
          stage: $("train-stage").value,
          iterations: Number($("train-iters").value || 10),
          hands_per_iter: Number($("train-hands").value || 160),
        }),
      });
      pollTraining();
    });

    $("btn-train-stop").addEventListener("click", async () => {
      await api("/api/train/stop", { method: "POST" });
      pollTraining();
    });
  }

  async function init() {
    wireEvents();
    const st = await api(`/api/game/state?xray=${xray}`);
    renderTable(st);
    await refreshStatusAndLab();
    pumpAI();
  }

  init();
})();
