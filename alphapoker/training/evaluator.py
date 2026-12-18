"""Multi-hand casino table evaluation suite, pairwise MLE Elo, and multi-session protocol."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from alphapoker.engine.table import PokerTable, TableConfig
from alphapoker.model.network import LegacyPokerAlphaNetV1, PokerAlphaNet, load_checkpoint

from .baselines import (
    BaseAgent,
    CallingStationAgent,
    ExploitativeProAgent,
    GTOBalancedAgent,
    LAGAgent,
    NeuralPolicyAgent,
    RandomAgent,
    TAGAgent,
)

_ANCHOR_TOURNAMENT_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def compute_bb_per_100(total_delta_bb: float, hands_played: int) -> float:
    """Compute winrate in big blinds per 100 hands."""
    return round(100.0 * float(total_delta_bb) / max(1, int(hands_played)), 2)


def run_benchmark_match(
    hero_agent: BaseAgent,
    opponent_factories: list[Callable[[], BaseAgent]],
    num_hands: int = 240,
    seed: int = 42,
    config: TableConfig | None = None,
) -> dict[str, float]:
    """Evaluate `hero_agent` across rotating seats in multi-hand casino sessions.

    Rotating hero seat across sessions eliminates seat/button bias.
    """
    cfg = config or TableConfig(
        num_seats=6,
        small_blind=1,
        big_blind=2,
        min_buyin_bb=50,
        max_buyin_bb=150,
        stop_loss_pct=0.75,
        take_profit_pct=2.5,
        random_exit_prob=0.04,
        rejoin_prob=0.45,
    )
    rng = np.random.default_rng(seed)
    bb = float(cfg.big_blind)

    total_delta_bb = 0.0
    hands_played = 0
    hands_won = 0
    hero_vpip_hands = 0
    hero_pfr_hands = 0
    hero_agg_total = 0
    hero_pas_total = 0

    hands_per_session = 40
    session_idx = 0

    while hands_played < num_hands:
        hero_seat = session_idx % cfg.num_seats
        session_idx += 1

        table = PokerTable(cfg)
        seat_specs: list[dict[str, Any]] = []
        agents: dict[int, BaseAgent] = {}
        opp_cursor = 0
        for s_idx in range(cfg.num_seats):
            if s_idx == hero_seat:
                seat_specs.append({"name": "AlphaPoker", "agent_type": "alphapoker"})
                agents[s_idx] = hero_agent
            else:
                opp = opponent_factories[opp_cursor % len(opponent_factories)]()
                opp_cursor += 1
                seat_specs.append({"name": f"{opp.name}_{s_idx}", "agent_type": opp.name.lower()})
                agents[s_idx] = opp

        table.start_session(rng, seat_specs=seat_specs)

        for _ in range(hands_per_session):
            if hands_played >= num_hands:
                break
            started = table.start_hand(rng)
            if not started:
                hs_pre = table.seats[hero_seat]
                agg_pre, pas_pre = hs_pre.stats.agg_actions, hs_pre.stats.passive_actions
                table.apply_between_hand_lifecycle(rng, protect_seats=(hero_seat,))
                if hs_pre.stats.agg_actions < agg_pre:
                    hero_agg_total += agg_pre
                if hs_pre.stats.passive_actions < pas_pre:
                    hero_pas_total += pas_pre
                continue

            while not table.hand_over:
                actor = table.current_seat
                action = agents[actor].act(table, actor, rng)
                table.step(action, record_log=False)

            hs = table.seats[hero_seat]
            if hs.in_hand:
                hands_played += 1
                delta_bb = hs.hand_delta / bb
                total_delta_bb += delta_bb
                if delta_bb > 0:
                    hands_won += 1
                if hs.did_vpip:
                    hero_vpip_hands += 1
                if hs.did_pfr:
                    hero_pfr_hands += 1

            agg_pre, pas_pre = hs.stats.agg_actions, hs.stats.passive_actions
            table.apply_between_hand_lifecycle(rng, protect_seats=(hero_seat,))
            if hs.stats.agg_actions < agg_pre:
                hero_agg_total += agg_pre
            if hs.stats.passive_actions < pas_pre:
                hero_pas_total += pas_pre
            for s_idx in range(cfg.num_seats):
                if s_idx != hero_seat and table.seats[s_idx].occupied and table.seats[s_idx].stats.hands_played == 0:
                    opp = opponent_factories[(s_idx + hands_played) % len(opponent_factories)]()
                    agents[s_idx] = opp

        hs_end = table.seats[hero_seat]
        hero_agg_total += hs_end.stats.agg_actions
        hero_pas_total += hs_end.stats.passive_actions

    n = max(1, hands_played)
    return {
        "hands": float(hands_played),
        "bb_per_100": round(100.0 * total_delta_bb / n, 2),
        "win_rate": round(hands_won / n, 4),
        "vpip": round(hero_vpip_hands / n, 4),
        "pfr": round(hero_pfr_hands / n, 4),
        "aggression_factor": round((hero_agg_total + 1.0) / (hero_pas_total + 1.0), 2),
        "profit_bb": round(total_delta_bb, 2),
    }


def evaluate_model(
    model: PokerAlphaNet | LegacyPokerAlphaNetV1,
    hands_per_suite: int = 180,
    use_mcts: bool = False,
    num_determinizations: int = 6,
    sims_per_det: int = 12,
    seed: int = 1000,
) -> dict[str, Any]:
    """Run standardized casino table benchmarks against Random, Mixed Casino, and TAG tables."""
    hero = NeuralPolicyAgent(
        model=model,
        name="AlphaPoker",
        use_mcts=use_mcts,
        num_determinizations=num_determinizations,
        sims_per_det=sims_per_det,
        temperature=0.55,
    )

    vs_random = run_benchmark_match(
        hero,
        [RandomAgent],
        num_hands=hands_per_suite,
        seed=seed + 1,
    )
    vs_mixed = run_benchmark_match(
        hero,
        [RandomAgent, CallingStationAgent, TAGAgent, LAGAgent, CallingStationAgent],
        num_hands=hands_per_suite,
        seed=seed + 2,
    )
    vs_tag = run_benchmark_match(
        hero,
        [TAGAgent],
        num_hands=hands_per_suite,
        seed=seed + 3,
    )

    return {
        "use_mcts": use_mcts,
        "vs_random": vs_random,
        "vs_mixed": vs_mixed,
        "vs_tag": vs_tag,
    }


def _play_symmetric_match(
    factory_a: Callable[[], BaseAgent],
    factory_b: Callable[[], BaseAgent],
    num_hands: int,
    seed: int,
) -> tuple[float, int]:
    """Play zero-sum 6-max (3v3) + Heads-Up (1v1) match and return (bb100_A, seat_hands_A)."""
    rng = np.random.default_rng(seed)
    n_6max = max(1, num_hands // 2)
    n_hu = max(1, num_hands - n_6max)

    total_delta_bb_a = 0.0
    seat_hands_a = 0

    for n_seats, target_hands in ((6, n_6max), (2, n_hu)):
        cfg = TableConfig(
            num_seats=n_seats,
            small_blind=1,
            big_blind=2,
            min_buyin_bb=60,
            max_buyin_bb=200,
            stop_loss_pct=0.75,
            take_profit_pct=2.5,
            random_exit_prob=0.0,
            rejoin_prob=1.0,
        )
        bb = float(cfg.big_blind)
        hands_done = 0
        sess_idx = 0

        while hands_done < target_hands:
            flip = sess_idx % 2
            sess_idx += 1
            table = PokerTable(cfg)
            agents: dict[int, BaseAgent] = {}
            team_a_seats: set[int] = set()
            seat_specs: list[dict[str, Any]] = []

            for s_idx in range(n_seats):
                is_a = ((s_idx + flip) % 2) == 0
                if is_a:
                    team_a_seats.add(s_idx)
                    ag = factory_a()
                    seat_specs.append({"name": f"A_{ag.name}_{s_idx}", "agent_type": "team_a"})
                else:
                    ag = factory_b()
                    seat_specs.append({"name": f"B_{ag.name}_{s_idx}", "agent_type": "team_b"})
                agents[s_idx] = ag

            table.start_session(rng, seat_specs=seat_specs)

            for _ in range(50):
                if hands_done >= target_hands:
                    break
                if not table.start_hand(rng):
                    table.apply_between_hand_lifecycle(rng)
                    continue

                while not table.hand_over:
                    actor = table.current_seat
                    action = agents[actor].act(table, actor, rng)
                    table.step(action, record_log=False)

                hands_done += 1
                for s_idx in team_a_seats:
                    st = table.seats[s_idx]
                    if st.in_hand:
                        seat_hands_a += 1
                        total_delta_bb_a += st.hand_delta / bb

                table.apply_between_hand_lifecycle(rng)
                for s_idx in range(n_seats):
                    if table.seats[s_idx].occupied and table.seats[s_idx].stats.hands_played == 0:
                        agents[s_idx] = factory_a() if s_idx in team_a_seats else factory_b()

    bb100_a = 100.0 * total_delta_bb_a / max(1, seat_hands_a)
    return float(bb100_a), int(seat_hands_a)


def _solve_pairwise_mle_elos(
    names: list[str],
    scores_mat: np.ndarray,
    weights_mat: np.ndarray,
    anchor_name: str,
    anchor_elo: float,
) -> dict[str, float]:
    """Solve mutually consistent pairwise Bradley-Terry / logistic Elo ratings."""
    k = len(names)
    ratings = np.full(k, anchor_elo, dtype=np.float64)
    anchor_idx = names.index(anchor_name) if anchor_name in names else 0
    scale = math.log(10.0) / 400.0
    ridge = 1e-4

    # Newton-Raphson / gradient ascent with pinned anchor
    for _ in range(80):
        grad = np.zeros(k, dtype=np.float64)
        hess = np.zeros(k, dtype=np.float64)
        for i in range(k):
            if i == anchor_idx:
                continue
            for j in range(k):
                if i == j or weights_mat[i, j] <= 0.0:
                    continue
                w = weights_mat[i, j]
                diff = np.clip((ratings[i] - ratings[j]) * scale, -25.0, 25.0)
                p = 1.0 / (1.0 + math.exp(-diff))
                s = scores_mat[i, j]
                grad[i] += w * scale * (s - p)
                hess[i] += w * (scale * scale) * p * (1.0 - p)
            grad[i] -= ridge * (ratings[i] - anchor_elo) * (scale * scale)
            hess[i] += ridge * (scale * scale)

        max_step = 0.0
        for i in range(k):
            if i == anchor_idx or hess[i] <= 1e-12:
                continue
            step = grad[i] / hess[i]
            step = float(np.clip(step, -150.0, 150.0))
            ratings[i] += step
            max_step = max(max_step, abs(step))
        ratings[anchor_idx] = anchor_elo
        if max_step < 1e-5:
            break

    return {names[i]: round(float(ratings[i]), 1) for i in range(k)}


def _solve_candidate_mle_elo(
    anchor_elos: dict[str, float],
    vs_scores: dict[str, float],
    vs_weights: dict[str, float],
    prior_elo: float = 1370.8,
) -> float:
    """Solve 1D strictly concave Bradley-Terry MLE Elo against fixed anchor ratings."""
    scale = math.log(10.0) / 400.0
    ridge = 1e-4
    r = float(prior_elo)
    for _ in range(80):
        grad = -ridge * (r - prior_elo) * (scale * scale)
        hess = ridge * (scale * scale)
        for name, r_j in anchor_elos.items():
            w = float(vs_weights.get(name, 0.0))
            if w <= 0.0:
                continue
            s = float(vs_scores[name])
            diff = float(np.clip((r - r_j) * scale, -25.0, 25.0))
            p = 1.0 / (1.0 + math.exp(-diff))
            grad += w * scale * (s - p)
            hess += w * (scale * scale) * p * (1.0 - p)
        if hess <= 1e-12:
            break
        step = float(np.clip(grad / hess, -150.0, 150.0))
        r += step
        if abs(step) < 1e-5:
            break
    return round(float(r), 1)


def _run_mcts_matchup_worker(payload: tuple[Any, ...]) -> tuple[int, str, float, int]:
    """Top-level spawn worker for one MCTS Pairwise Elo matchup (1 torch thread)."""
    (
        idx_a,
        a_name,
        cand_sd,
        cand_mv,
        num_determinizations,
        sims_per_det,
        legacy_path_str,
        m_hands,
        match_seed,
    ) = payload
    torch.set_num_threads(1)
    cand_model: PokerAlphaNet | LegacyPokerAlphaNetV1 = (
        LegacyPokerAlphaNetV1() if cand_mv == 1 else PokerAlphaNet()
    )
    cand_model.load_state_dict(cand_sd, strict=True)
    cand_model.eval()

    if a_name == "Random":
        a_fac: Callable[[], BaseAgent] = RandomAgent
    elif a_name == "CallingStation":
        a_fac = CallingStationAgent
    elif a_name == "LAG":
        a_fac = LAGAgent
    elif a_name == "TAG":
        a_fac = TAGAgent
    elif a_name == "ExploitativePro":
        a_fac = ExploitativeProAgent
    elif a_name == "GTOBalanced":
        a_fac = GTOBalancedAgent
    elif a_name == "Legacy_v1":
        leg_m, _ = load_checkpoint(legacy_path_str, device="cpu")
        leg_m.eval()
        a_fac = lambda lm=leg_m: NeuralPolicyAgent(model=lm, name="Legacy_v1", use_mcts=False, temperature=0.55)
    else:
        raise ValueError(f"Unknown anchor name: {a_name}")

    cand_fac: Callable[[], BaseAgent] = lambda m=cand_model: NeuralPolicyAgent(
        model=m,
        name="AlphaPoker_MCTS",
        use_mcts=True,
        num_determinizations=num_determinizations,
        sims_per_det=sims_per_det,
        temperature=0.55,
    )
    bb100_c, seat_hands = _play_symmetric_match(cand_fac, a_fac, num_hands=m_hands, seed=match_seed)
    return idx_a, a_name, bb100_c, seat_hands


def run_pairwise_elo_tournament(
    model: PokerAlphaNet | LegacyPokerAlphaNetV1 | None = None,
    hands_per_matchup: int = 1200,
    include_mcts: bool = False,
    mcts_hands_per_matchup: int | None = None,
    num_determinizations: int = 6,
    sims_per_det: int = 12,
    seed: int = 7000,
    bb100_scale: float = 20.0,
    legacy_ckpt_path: str | Path = "checkpoints/legacy_best_v1.pt",
    anchor_elos_cache: dict[str, float] | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Calibrate fixed anchor Elos (Legacy_v1=1370.8) and score candidate Raw/MCTS via Pairwise MLE."""
    legacy_path = Path(legacy_ckpt_path)
    legacy_model: PokerAlphaNet | LegacyPokerAlphaNetV1 | None = None
    if legacy_path.exists():
        legacy_model, _ = load_checkpoint(legacy_path, device="cpu")
        legacy_model.eval()

    anchors: list[tuple[str, Callable[[], BaseAgent]]] = [
        ("Random", RandomAgent),
        ("CallingStation", CallingStationAgent),
        ("LAG", LAGAgent),
        ("TAG", TAGAgent),
    ]
    if legacy_model is not None:
        anchors.append(
            (
                "Legacy_v1",
                lambda lm=legacy_model: NeuralPolicyAgent(
                    model=lm, name="Legacy_v1", use_mcts=False, temperature=0.55
                ),
            )
        )
    anchors.extend(
        [
            ("ExploitativePro", ExploitativeProAgent),
            ("GTOBalanced", GTOBalancedAgent),
        ]
    )

    anchor_names = [n for n, _ in anchors]
    pin_name = "Legacy_v1" if "Legacy_v1" in anchor_names else "TAG"
    pin_elo = 1370.8

    legacy_mtime = legacy_path.stat().st_mtime if legacy_path.exists() else 0.0
    cache_key = (int(hands_per_matchup), float(bb100_scale), int(seed), str(legacy_path), legacy_mtime)

    if anchor_elos_cache is not None:
        anchor_elos = dict(anchor_elos_cache)
        anchor_matrix: dict[str, dict[str, float]] = {}
    elif use_cache and cache_key in _ANCHOR_TOURNAMENT_CACHE:
        cached = _ANCHOR_TOURNAMENT_CACHE[cache_key]
        anchor_elos = dict(cached["anchor_elos"])
        anchor_matrix = dict(cached["anchor_matrix"])
    else:
        k = len(anchors)
        scores_mat = np.full((k, k), 0.5, dtype=np.float64)
        weights_mat = np.zeros((k, k), dtype=np.float64)
        anchor_matrix = {n: {} for n in anchor_names}

        pair_idx = 0
        for i in range(k):
            for j in range(i + 1, k):
                pair_idx += 1
                bb100_ij, seat_hands = _play_symmetric_match(
                    anchors[i][1],
                    anchors[j][1],
                    num_hands=hands_per_matchup,
                    seed=seed + pair_idx * 37,
                )
                s_ij = 1.0 / (1.0 + math.exp(-float(np.clip(bb100_ij / bb100_scale, -30.0, 30.0))))
                w_ij = max(1.0, seat_hands / 100.0)
                scores_mat[i, j] = s_ij
                scores_mat[j, i] = 1.0 - s_ij
                weights_mat[i, j] = w_ij
                weights_mat[j, i] = w_ij
                anchor_matrix[anchor_names[i]][anchor_names[j]] = round(bb100_ij, 2)
                anchor_matrix[anchor_names[j]][anchor_names[i]] = round(-bb100_ij, 2)

        anchor_elos = _solve_pairwise_mle_elos(anchor_names, scores_mat, weights_mat, pin_name, pin_elo)
        if use_cache:
            _ANCHOR_TOURNAMENT_CACHE[cache_key] = {
                "anchor_elos": dict(anchor_elos),
                "anchor_matrix": dict(anchor_matrix),
            }

    result: dict[str, Any] = {
        "bb100_scale": bb100_scale,
        "hands_per_matchup": hands_per_matchup,
        "anchor_elos": anchor_elos,
        "anchor_bb100_matrix": anchor_matrix,
        "famous_pro_max_elo": round(
            max(anchor_elos.get("GTOBalanced", 1370.8), anchor_elos.get("ExploitativePro", 1370.8)), 1
        ),
    }

    def _eval_candidate(cand_factory: Callable[[], BaseAgent], n_hands: int, c_seed: int) -> tuple[float, dict[str, float]]:
        vs_bb100: dict[str, float] = {}
        vs_scores: dict[str, float] = {}
        vs_weights: dict[str, float] = {}
        for idx_a, (a_name, a_fac) in enumerate(anchors):
            bb100_c, seat_hands = _play_symmetric_match(
                cand_factory,
                a_fac,
                num_hands=n_hands,
                seed=c_seed + (idx_a + 1) * 53,
            )
            vs_bb100[a_name] = round(bb100_c, 2)
            vs_scores[a_name] = 1.0 / (1.0 + math.exp(-float(np.clip(bb100_c / bb100_scale, -30.0, 30.0))))
            vs_weights[a_name] = max(1.0, seat_hands / 100.0)
        elo_c = _solve_candidate_mle_elo(anchor_elos, vs_scores, vs_weights, prior_elo=pin_elo)
        return elo_c, vs_bb100

    if model is not None:
        model.eval()
        raw_elo, raw_vs = _eval_candidate(
            lambda m=model: NeuralPolicyAgent(model=m, name="AlphaPoker_Raw", use_mcts=False, temperature=0.55),
            hands_per_matchup,
            seed + 5000,
        )
        result["raw_elo"] = raw_elo
        result["raw_vs_anchors"] = raw_vs
        result["beats_famous_pros_raw"] = raw_elo > result["famous_pro_max_elo"]
        result["beats_target_1700_raw"] = raw_elo >= 1700.0

        if include_mcts:
            m_hands = mcts_hands_per_matchup if mcts_hands_per_matchup is not None else hands_per_matchup
            mcts_vs: dict[str, float] | None = None
            mcts_elo: float | None = None
            use_parallel = m_hands >= 100 and "PYTEST_CURRENT_TEST" not in os.environ
            if use_parallel:
                try:
                    workers = min(6, os.cpu_count() or 1)
                    if workers > 1:
                        cand_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                        cand_mv = int(getattr(model, "model_version", 2))
                        c_seed = seed + 9000
                        payloads = [
                            (
                                idx_a,
                                a_name,
                                cand_sd,
                                cand_mv,
                                num_determinizations,
                                sims_per_det,
                                str(legacy_path),
                                m_hands,
                                c_seed + (idx_a + 1) * 53,
                            )
                            for idx_a, (a_name, _) in enumerate(anchors)
                        ]
                        ctx = mp.get_context("spawn")
                        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                            rows = sorted(ex.map(_run_mcts_matchup_worker, payloads), key=lambda r: r[0])
                        vs_bb100_p: dict[str, float] = {}
                        vs_scores_p: dict[str, float] = {}
                        vs_weights_p: dict[str, float] = {}
                        for _, a_name, bb100_c, seat_hands in rows:
                            vs_bb100_p[a_name] = round(bb100_c, 2)
                            vs_scores_p[a_name] = 1.0 / (1.0 + math.exp(-float(np.clip(bb100_c / bb100_scale, -30.0, 30.0))))
                            vs_weights_p[a_name] = max(1.0, seat_hands / 100.0)
                        mcts_elo = _solve_candidate_mle_elo(anchor_elos, vs_scores_p, vs_weights_p, prior_elo=pin_elo)
                        mcts_vs = vs_bb100_p
                except Exception:
                    mcts_elo = None
                    mcts_vs = None

            if mcts_elo is None or mcts_vs is None:
                mcts_elo, mcts_vs = _eval_candidate(
                    lambda m=model: NeuralPolicyAgent(
                        model=m,
                        name="AlphaPoker_MCTS",
                        use_mcts=True,
                        num_determinizations=num_determinizations,
                        sims_per_det=sims_per_det,
                        temperature=0.55,
                    ),
                    m_hands,
                    seed + 9000,
                )
            result["mcts_elo"] = mcts_elo
            result["mcts_vs_anchors"] = mcts_vs
            result["beats_famous_pros_mcts"] = mcts_elo > result["famous_pro_max_elo"]
            result["beats_target_1700_mcts"] = mcts_elo >= 1700.0

    return result


def run_multi_session_casino_eval(
    model: PokerAlphaNet | LegacyPokerAlphaNetV1,
    sessions_per_tier: int = 8,
    hands_per_session: int = 100,
    use_mcts: bool = False,
    num_determinizations: int = 6,
    sims_per_det: int = 12,
    seed: int = 8000,
) -> dict[str, Any]:
    """Run X=40 independent multi-budget casino sessions (exact tier rebuy & net profit accounting)."""
    model.eval()
    hero = NeuralPolicyAgent(
        model=model,
        name="AlphaPoker",
        use_mcts=use_mcts,
        num_determinizations=num_determinizations,
        sims_per_det=sims_per_det,
        temperature=0.55,
    )
    rng = np.random.default_rng(seed)
    opp_pool: tuple[Callable[[], BaseAgent], ...] = (
        TAGAgent,
        LAGAgent,
        CallingStationAgent,
        RandomAgent,
        ExploitativeProAgent,
        GTOBalancedAgent,
    )

    tier_defs = [
        {
            "key": "micro_10",
            "label": "Micro $10",
            "sb": 1,
            "bb": 2,
            "hero_buyins": (10,),
            "min_buyin_bb": 5,
            "max_buyin_bb": 20,
            "log_uniform": False,
            "mixed_stacks": None,
        },
        {
            "key": "standard_1000",
            "label": "Standard $1,000",
            "sb": 5,
            "bb": 10,
            "hero_buyins": (1000,),
            "min_buyin_bb": 40,
            "max_buyin_bb": 250,
            "log_uniform": False,
            "mixed_stacks": None,
        },
        {
            "key": "vip_20000",
            "label": "VIP $20,000",
            "sb": 50,
            "bb": 100,
            "hero_buyins": (20000,),
            "min_buyin_bb": 50,
            "max_buyin_bb": 500,
            "log_uniform": False,
            "mixed_stacks": None,
        },
        {
            "key": "high_roller_3m",
            "label": "High-Roller $3,000,000+",
            "sb": 5000,
            "bb": 10000,
            "hero_buyins": (3000000,),
            "min_buyin_bb": 10,
            "max_buyin_bb": 350,
            "log_uniform": True,
            "mixed_stacks": None,
        },
        {
            "key": "mixed_heterogeneous",
            "label": "Heterogeneous Mixed-Budget ($10..$3M)",
            "sb": 1,
            "bb": 2,
            "hero_buyins": (10, 1000, 20000, 3000000),
            "min_buyin_bb": 5,
            "max_buyin_bb": 500,
            "log_uniform": True,
            "mixed_stacks": (10, 1000, 20000, 3000000, 1000),
        },
    ]

    tier_reports: list[dict[str, Any]] = []
    all_sessions: list[dict[str, Any]] = []
    total_profit_bb = 0.0
    total_hands = 0
    total_positive_sessions = 0

    for t_idx, tier in enumerate(tier_defs):
        sb = int(tier["sb"])
        bb_int = int(tier["bb"])
        bb = float(bb_int)
        cfg = TableConfig(
            num_seats=6,
            small_blind=sb,
            big_blind=bb_int,
            min_buyin_bb=int(tier["min_buyin_bb"]),
            max_buyin_bb=int(tier["max_buyin_bb"]),
            log_uniform_buyin=bool(tier["log_uniform"]),
            stop_loss_pct=0.75,
            take_profit_pct=2.5,
            random_exit_prob=0.04,
            rejoin_prob=0.45,
        )

        tier_profit_bb = 0.0
        tier_profit_chips = 0.0
        tier_hands = 0
        tier_pos_sessions = 0
        tier_rebuys = 0

        for s_num in range(sessions_per_tier):
            hero_seat = (t_idx * sessions_per_tier + s_num) % cfg.num_seats
            hero_buyins = tier["hero_buyins"]
            hero_initial_buyin = int(hero_buyins[s_num % len(hero_buyins)])
            mixed_stacks = tier["mixed_stacks"]

            table = PokerTable(cfg)
            seat_specs: list[dict[str, Any]] = []
            agents: dict[int, BaseAgent] = {}
            opp_cursor = t_idx * 17 + s_num * 5
            for seat_i in range(cfg.num_seats):
                if seat_i == hero_seat:
                    seat_specs.append(
                        {"name": "AlphaPoker", "agent_type": "alphapoker", "buyin": hero_initial_buyin}
                    )
                    agents[seat_i] = hero
                else:
                    opp = opp_pool[opp_cursor % len(opp_pool)]()
                    opp_cursor += 1
                    spec: dict[str, Any] = {"name": f"{opp.name}_{seat_i}", "agent_type": opp.name.lower()}
                    if mixed_stacks is not None:
                        spec["buyin"] = int(mixed_stacks[(seat_i + s_num) % len(mixed_stacks)])
                    seat_specs.append(spec)
                    agents[seat_i] = opp

            table.start_session(rng, seat_specs=seat_specs)
            session_rebuys_chips = 0
            session_rebuys_count = 0
            session_hands_played = 0

            for h_i in range(hands_per_session):
                hs = table.seats[hero_seat]
                if hs.stack < bb_int:
                    hs.stack += hero_initial_buyin
                    hs.buyin += hero_initial_buyin
                    session_rebuys_chips += hero_initial_buyin
                    session_rebuys_count += 1

                if not table.start_hand(rng):
                    table.apply_between_hand_lifecycle(rng, protect_seats=(hero_seat,))
                    continue

                while not table.hand_over:
                    actor = table.current_seat
                    action = agents[actor].act(table, actor, rng)
                    table.step(action, record_log=False)

                if table.seats[hero_seat].in_hand:
                    session_hands_played += 1

                # Rebuy hero strictly at tier buyin before table lifecycle (never _random_buyin!)
                hs = table.seats[hero_seat]
                if hs.stack < bb_int:
                    hs.stack += hero_initial_buyin
                    hs.buyin += hero_initial_buyin
                    session_rebuys_chips += hero_initial_buyin
                    session_rebuys_count += 1

                table.apply_between_hand_lifecycle(rng, protect_seats=(hero_seat,))
                for seat_i in range(cfg.num_seats):
                    if seat_i != hero_seat and table.seats[seat_i].occupied and table.seats[seat_i].stats.hands_played == 0:
                        opp = opp_pool[(seat_i + h_i + s_num) % len(opp_pool)]()
                        agents[seat_i] = opp
                        if mixed_stacks is not None:
                            b_amt = int(mixed_stacks[(seat_i + h_i) % len(mixed_stacks)])
                            table.seats[seat_i].buyin = b_amt
                            table.seats[seat_i].stack = b_amt

            final_stack = table.seats[hero_seat].stack
            net_profit_chips = final_stack - hero_initial_buyin - session_rebuys_chips
            net_profit_bb = net_profit_chips / bb
            sess_bb100 = 100.0 * net_profit_bb / max(1, session_hands_played)
            is_pos = net_profit_bb > 0.0

            tier_profit_bb += net_profit_bb
            tier_profit_chips += net_profit_chips
            tier_hands += session_hands_played
            tier_rebuys += session_rebuys_count
            if is_pos:
                tier_pos_sessions += 1
                total_positive_sessions += 1

            all_sessions.append(
                {
                    "tier": tier["key"],
                    "session": s_num + 1,
                    "hero_buyin": hero_initial_buyin,
                    "rebuys": session_rebuys_count,
                    "hands": session_hands_played,
                    "net_profit_bb": round(net_profit_bb, 2),
                    "net_profit_usd": round(float(net_profit_chips), 2),
                    "bb_per_100": round(sess_bb100, 2),
                    "positive": is_pos,
                }
            )

        tier_bb100 = round(100.0 * tier_profit_bb / max(1, tier_hands), 2)
        tier_pos_pct = round(tier_pos_sessions / max(1, sessions_per_tier), 4)
        tier_passed = (tier_bb100 > 10.0) and (tier_profit_bb > 0.0)
        tier_reports.append(
            {
                "key": tier["key"],
                "label": tier["label"],
                "sessions": sessions_per_tier,
                "hands": tier_hands,
                "rebuys": tier_rebuys,
                "bb_per_100": tier_bb100,
                "profit_bb": round(tier_profit_bb, 2),
                "profit_usd": round(float(tier_profit_chips), 2),
                "positive_sessions": tier_pos_sessions,
                "positive_sessions_pct": tier_pos_pct,
                "passed": tier_passed,
            }
        )
        total_profit_bb += tier_profit_bb
        total_hands += tier_hands

    total_sessions = len(all_sessions)
    overall_bb100 = round(100.0 * total_profit_bb / max(1, total_hands), 2)
    positive_sessions_pct = round(total_positive_sessions / max(1, total_sessions), 4)
    all_tiers_passed = all(t["passed"] for t in tier_reports)
    passed = (overall_bb100 >= 25.0) and all_tiers_passed and (positive_sessions_pct >= 0.65)

    return {
        "use_mcts": use_mcts,
        "total_sessions": total_sessions,
        "hands_per_session": hands_per_session,
        "total_hands": total_hands,
        "overall_bb_per_100": overall_bb100,
        "total_profit_bb": round(total_profit_bb, 2),
        "positive_sessions": total_positive_sessions,
        "positive_sessions_pct": positive_sessions_pct,
        "all_tiers_passed": all_tiers_passed,
        "passed": passed,
        "tiers": tier_reports,
        "sessions": all_sessions,
    }


__all__ = [
    "compute_bb_per_100",
    "evaluate_model",
    "run_benchmark_match",
    "run_multi_session_casino_eval",
    "run_pairwise_elo_tournament",
]
