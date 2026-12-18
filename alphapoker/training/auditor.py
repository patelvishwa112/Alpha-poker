"""12-Condition Casino Stress-Test Auditor and automated failure-feedback engine."""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from alphapoker.engine.table import PokerTable, TableConfig
from alphapoker.model.network import LegacyPokerAlphaNetV1, PokerAlphaNet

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

LEGACY_10_SCENARIO_KEYS: tuple[str, ...] = (
    "random_budget_casino",
    "random_gamblers",
    "calling_stations",
    "lag_maniacs",
    "tag_sharks",
    "heads_up_duel",
    "short_stack_turbo",
    "deep_stack_sticky",
    "high_roller_millions",
    "any_budget_random_stakes",
)


@dataclass(frozen=True)
class StressScenario:
    """Definition of one casino stress-test environment and target performance."""

    key: str
    label: str
    description: str
    config: TableConfig
    opponent_factories: tuple[Callable[[], BaseAgent], ...]
    target_bb100: float
    session_hands: int = 36


def build_stress_scenarios() -> list[StressScenario]:
    """Return the 12-condition multi-budget, multi-rule casino stress-test suite."""
    return [
        StressScenario(
            key="random_budget_casino",
            label="Random-Budget Casino",
            description="6-max heterogeneous buy-ins (25-250 BB), 70% stop-loss, random exits & rejoins vs mixed field",
            config=TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=25,
                max_buyin_bb=250,
                stop_loss_pct=0.70,
                take_profit_pct=2.5,
                random_exit_prob=0.05,
                rejoin_prob=0.45,
            ),
            opponent_factories=(RandomAgent, CallingStationAgent, TAGAgent, LAGAgent, CallingStationAgent),
            target_bb100=20.0,
        ),
        StressScenario(
            key="random_gamblers",
            label="Random Gamblers",
            description="6-max vs 5 unpredictable Random agents with varied stacks",
            config=TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=30,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.04,
                rejoin_prob=0.40,
            ),
            opponent_factories=(RandomAgent,),
            target_bb100=40.0,
        ),
        StressScenario(
            key="calling_stations",
            label="Calling Stations",
            description="6-max vs 5 passive CallingStation opponents who rarely fold",
            config=TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=40,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.04,
                rejoin_prob=0.40,
            ),
            opponent_factories=(CallingStationAgent,),
            target_bb100=25.0,
        ),
        StressScenario(
            key="lag_maniacs",
            label="LAG Maniacs",
            description="6-max vs 5 Loose-Aggressive raisers/bluffers",
            config=TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=40,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.04,
                rejoin_prob=0.40,
            ),
            opponent_factories=(LAGAgent,),
            target_bb100=15.0,
        ),
        StressScenario(
            key="tag_sharks",
            label="TAG Sharks",
            description="6-max vs 5 Tight-Aggressive regulars",
            config=TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=50,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.03,
                rejoin_prob=0.40,
            ),
            opponent_factories=(TAGAgent,),
            target_bb100=5.0,
        ),
        StressScenario(
            key="heads_up_duel",
            label="Heads-Up Duel",
            description="2-player heads-up cash duel rotating vs TAG/LAG/CallingStation/Random",
            config=TableConfig(
                num_seats=2,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=40,
                max_buyin_bb=150,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.03,
                rejoin_prob=0.50,
            ),
            opponent_factories=(TAGAgent, LAGAgent, CallingStationAgent, RandomAgent),
            target_bb100=15.0,
        ),
        StressScenario(
            key="short_stack_turbo",
            label="Short-Stack Turbo",
            description="6-max shallow stacks (20-45 BB), strict 50% stop-loss & 10% random exits",
            config=TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=20,
                max_buyin_bb=45,
                stop_loss_pct=0.50,
                take_profit_pct=2.0,
                random_exit_prob=0.10,
                rejoin_prob=0.50,
            ),
            opponent_factories=(RandomAgent, CallingStationAgent, TAGAgent, LAGAgent),
            target_bb100=10.0,
        ),
        StressScenario(
            key="deep_stack_sticky",
            label="Deep-Stack Sticky",
            description="6-max deep stacks (150-350 BB), zero random exits, 40-hand sticky sessions",
            config=TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=150,
                max_buyin_bb=350,
                stop_loss_pct=0.85,
                take_profit_pct=0.0,
                random_exit_prob=0.0,
                rejoin_prob=0.0,
            ),
            opponent_factories=(RandomAgent, CallingStationAgent, TAGAgent, LAGAgent),
            target_bb100=15.0,
            session_hands=40,
        ),
        StressScenario(
            key="high_roller_millions",
            label="High-Roller $3M",
            description="6-max VIP stakes ($5K/$10K blinds, $100K-$3M stacks) vs mixed sharks & gamblers",
            config=TableConfig(
                num_seats=6,
                small_blind=5000,
                big_blind=10000,
                min_buyin_bb=10,
                max_buyin_bb=300,
                log_uniform_buyin=True,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.04,
                rejoin_prob=0.40,
            ),
            opponent_factories=(RandomAgent, CallingStationAgent, TAGAgent, LAGAgent),
            target_bb100=20.0,
        ),
        StressScenario(
            key="any_budget_random_stakes",
            label="Any-Budget ($10-$3M)",
            description="6-max multi-scale tables spanning $10 micro, $1K casino, $20K VIP, and $3M whale budgets",
            config=TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=5,
                max_buyin_bb=50,
                log_uniform_buyin=True,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.05,
                rejoin_prob=0.45,
            ),
            opponent_factories=(RandomAgent, CallingStationAgent, TAGAgent, LAGAgent),
            target_bb100=20.0,
        ),
        StressScenario(
            key="gto_pro_sharks",
            label="GTO Pro Sharks",
            description="6-max vs 5 GTO-balanced famous-pro archetypes (position ranges, SPR & MDF)",
            config=TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=50,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.03,
                rejoin_prob=0.40,
            ),
            opponent_factories=(GTOBalancedAgent,),
            target_bb100=5.0,
        ),
        StressScenario(
            key="exploitative_pro_sharks",
            label="Exploitative Pro Sharks",
            description="6-max vs 5 Exploitative famous-pro archetypes adapting to live HUD stats",
            config=TableConfig(
                num_seats=6,
                small_blind=1,
                big_blind=2,
                min_buyin_bb=50,
                max_buyin_bb=200,
                stop_loss_pct=0.75,
                take_profit_pct=2.5,
                random_exit_prob=0.03,
                rejoin_prob=0.40,
            ),
            opponent_factories=(ExploitativeProAgent,),
            target_bb100=5.0,
        ),
    ]


def _run_scenario(
    hero_agent: BaseAgent,
    scenario: StressScenario,
    num_hands: int,
    seed: int,
) -> dict[str, Any]:
    cfg = scenario.config
    rng = np.random.default_rng(seed)
    bb = float(cfg.big_blind)

    total_delta_bb = 0.0
    hands_played = 0
    hands_won = 0
    vpip_cnt = 0
    pfr_cnt = 0
    agg_total = 0
    pas_total = 0
    folds_total = 0
    faced_total = 0
    session_idx = 0
    exits_observed = 0

    while hands_played < num_hands:
        hero_seat = session_idx % cfg.num_seats
        session_idx += 1

        session_cfg = cfg
        if scenario.key == "any_budget_random_stakes":
            scales = [
                (1, 2, 5, 50),
                (5, 10, 10, 200),
                (50, 100, 10, 200),
                (5000, 10000, 10, 300),
            ]
            sb, bigb, lo_bb, hi_bb = scales[(session_idx - 1) % len(scales)]
            session_cfg = TableConfig(
                num_seats=cfg.num_seats,
                small_blind=sb,
                big_blind=bigb,
                min_buyin_bb=lo_bb,
                max_buyin_bb=hi_bb,
                log_uniform_buyin=True,
                stop_loss_pct=cfg.stop_loss_pct,
                take_profit_pct=cfg.take_profit_pct,
                random_exit_prob=cfg.random_exit_prob,
                rejoin_prob=cfg.rejoin_prob,
            )
            bb = float(session_cfg.big_blind)

        table = PokerTable(session_cfg)
        seat_specs: list[dict[str, Any]] = []
        agents: dict[int, BaseAgent] = {}
        opp_cursor = session_idx
        for s_idx in range(cfg.num_seats):
            if s_idx == hero_seat:
                seat_specs.append({"name": "AlphaPoker", "agent_type": "alphapoker"})
                agents[s_idx] = hero_agent
            else:
                opp = scenario.opponent_factories[opp_cursor % len(scenario.opponent_factories)]()
                opp_cursor += 1
                seat_specs.append({"name": f"{opp.name}_{s_idx}", "agent_type": opp.name.lower()})
                agents[s_idx] = opp

        table.start_session(rng, seat_specs=seat_specs)

        for _ in range(scenario.session_hands):
            if hands_played >= num_hands:
                break
            if not table.start_hand(rng):
                table.apply_between_hand_lifecycle(rng, protect_seats=(hero_seat,))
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
                    vpip_cnt += 1
                if hs.did_pfr:
                    pfr_cnt += 1

            events = table.apply_between_hand_lifecycle(rng, protect_seats=(hero_seat,))
            exits_observed += len(events)
            for s_idx in range(cfg.num_seats):
                if s_idx != hero_seat and table.seats[s_idx].occupied and table.seats[s_idx].stats.hands_played == 0:
                    opp = scenario.opponent_factories[(s_idx + hands_played) % len(scenario.opponent_factories)]()
                    agents[s_idx] = opp

        hs_end = table.seats[hero_seat]
        agg_total += hs_end.stats.agg_actions
        pas_total += hs_end.stats.passive_actions
        folds_total += hs_end.stats.folds_to_bet
        faced_total += hs_end.stats.faced_bet

    n = max(1, hands_played)
    bb_per_100 = round(100.0 * total_delta_bb / n, 2)
    passed = bb_per_100 >= scenario.target_bb100
    return {
        "key": scenario.key,
        "label": scenario.label,
        "description": scenario.description,
        "target_bb100": scenario.target_bb100,
        "hands": hands_played,
        "bb_per_100": bb_per_100,
        "profit_bb": round(total_delta_bb, 2),
        "win_rate": round(hands_won / n, 4),
        "vpip": round(vpip_cnt / n, 4),
        "pfr": round(pfr_cnt / n, 4),
        "aggression_factor": round((agg_total + 1.0) / (pas_total + 1.0), 2),
        "fold_to_bet": round(folds_total / max(1, faced_total), 4),
        "table_turnover_events": exits_observed,
        "passed": passed,
        "gap_to_target": round(scenario.target_bb100 - bb_per_100, 2),
    }


def _run_mcts_scenario_worker(payload: tuple[Any, ...]) -> tuple[int, dict[str, Any]]:
    """Top-level spawn worker to audit one MCTS scenario cleanly with 1 torch thread."""
    (
        sc_idx,
        state_dict,
        model_version,
        hands_per_scenario,
        num_determinizations,
        sims_per_det,
        temperature,
        sc_seed,
    ) = payload
    torch.set_num_threads(1)
    net: PokerAlphaNet | LegacyPokerAlphaNetV1 = (
        LegacyPokerAlphaNetV1() if model_version == 1 else PokerAlphaNet()
    )
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    hero = NeuralPolicyAgent(
        model=net,
        name="AlphaPoker",
        use_mcts=True,
        num_determinizations=num_determinizations,
        sims_per_det=sims_per_det,
        temperature=temperature,
    )
    sc = build_stress_scenarios()[sc_idx]
    return sc_idx, _run_scenario(hero, sc, num_hands=hands_per_scenario, seed=sc_seed)


def audit_model(
    model: PokerAlphaNet | LegacyPokerAlphaNetV1,
    hands_per_scenario: int = 240,
    use_mcts: bool = False,
    num_determinizations: int = 8,
    sims_per_det: int = 20,
    seed: int = 5000,
) -> dict[str, Any]:
    """Run the full 12-condition casino stress-test audit and summarize pass/fail metrics."""
    temp = 0.55
    scenarios = build_stress_scenarios()
    results: list[dict[str, Any]] = []

    use_parallel = (
        use_mcts
        and hands_per_scenario >= 40
        and "PYTEST_CURRENT_TEST" not in os.environ
    )
    if use_parallel:
        try:
            workers = min(6, os.cpu_count() or 1)
            if workers > 1:
                sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                mv = int(getattr(model, "model_version", 2))
                payloads = [
                    (
                        idx,
                        sd,
                        mv,
                        hands_per_scenario,
                        num_determinizations,
                        sims_per_det,
                        temp,
                        seed + idx * 101,
                    )
                    for idx in range(len(scenarios))
                ]
                ctx = mp.get_context("spawn")
                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                    ordered = sorted(ex.map(_run_mcts_scenario_worker, payloads), key=lambda x: x[0])
                results = [r for _, r in ordered]
        except Exception:
            results = []

    if not results:
        hero = NeuralPolicyAgent(
            model=model,
            name="AlphaPoker",
            use_mcts=use_mcts,
            num_determinizations=num_determinizations,
            sims_per_det=sims_per_det,
            temperature=temp,
        )
        for idx, sc in enumerate(scenarios):
            res = _run_scenario(hero, sc, num_hands=hands_per_scenario, seed=seed + idx * 101)
            results.append(res)

    bb100_list = [r["bb_per_100"] for r in results]
    passed_cnt = sum(1 for r in results if r["passed"])

    legacy_results = [r for r in results if r["key"] in LEGACY_10_SCENARIO_KEYS]
    legacy_bb100_list = [r["bb_per_100"] for r in legacy_results]
    legacy_overall = round(float(np.mean(legacy_bb100_list)), 2) if legacy_bb100_list else 0.0
    legacy_min = round(float(np.min(legacy_bb100_list)), 2) if legacy_bb100_list else 0.0
    legacy_passed_cnt = sum(1 for r in legacy_results if r["passed"])
    legacy_audit_elo = round(max(600.0, 1000.0 + legacy_overall * 2.5), 1)

    return {
        "use_mcts": use_mcts,
        "hands_per_scenario": hands_per_scenario,
        "scenarios_passed": passed_cnt,
        "total_scenarios": len(results),
        "all_passed": passed_cnt == len(results),
        "overall_bb_per_100": round(float(np.mean(bb100_list)), 2),
        "min_bb_per_100": round(float(np.min(bb100_list)), 2),
        "legacy_audit_elo": legacy_audit_elo,
        "legacy_10_overall_bb_per_100": legacy_overall,
        "legacy_10_min_bb_per_100": legacy_min,
        "legacy_10_passed": legacy_passed_cnt,
        "scenarios": results,
    }


def compute_feedback_adjustments(
    audit_result: dict[str, Any],
    current_weights: dict[str, float],
) -> tuple[dict[str, float], list[str]]:
    """Convert failed/weak audit conditions into adaptive self-play curriculum weights."""
    new_weights = dict(current_weights)
    notes: list[str] = []

    for sc in audit_result["scenarios"]:
        key = sc["key"]
        base_w = float(new_weights.get(key, 1.0))
        gap = float(sc["gap_to_target"])
        if not sc["passed"]:
            boost = 1.0 + min(2.0, max(0.35, gap / 20.0))
            updated = min(5.0, round(base_w * boost, 2))
            new_weights[key] = updated
            notes.append(
                f"BOOST {sc['label']}: {sc['bb_per_100']:+.1f} < target {sc['target_bb100']:+.1f} BB/100 "
                f"(VPIP={sc['vpip']:.0%}, PFR={sc['pfr']:.0%}, FoldToBet={sc['fold_to_bet']:.0%}) -> weight {base_w:.2f} -> {updated:.2f}"
            )
        elif gap < -15.0:
            updated = max(1.0, round(base_w * 0.85, 2))
            new_weights[key] = updated

    if not notes:
        notes.append(
            f"ALL {audit_result['total_scenarios']} STRESS CONDITIONS PASSED — maintaining balanced self-play curriculum."
        )

    return new_weights, notes


__all__ = [
    "LEGACY_10_SCENARIO_KEYS",
    "StressScenario",
    "audit_model",
    "build_stress_scenarios",
    "compute_feedback_adjustments",
]
