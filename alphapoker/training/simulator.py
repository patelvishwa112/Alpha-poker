"""Configurable real-life casino session & game-by-game profit simulator.

Runs AlphaPoker under official No-Limit Texas Hold'em rules across configurable
sessions (multiple rounds with the same table of players) and games (individual
hands) so users can directly observe profit vs. loss, streaks, drawdowns, and
session-to-session consistency.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from alphapoker.engine.cards import card_to_str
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


@dataclass
class SimulationConfig:
    """User-configurable parameters for multi-session profit simulation."""

    num_sessions: int = 12
    games_per_session: int = 40
    num_seats: int = 6
    small_blind: int = 1
    big_blind: int = 2
    hero_buyin: int = 200
    opp_min_buyin_bb: int = 40
    opp_max_buyin_bb: int = 200
    log_uniform_buyin: bool = False
    opponent_mix: str = "realistic_casino"
    stop_loss_pct: float = 0.75
    take_profit_pct: float = 2.5
    random_exit_prob: float = 0.04
    rejoin_prob: float = 0.45
    hero_auto_rebuy: bool = True
    use_mcts: bool = False
    mcts_determinizations: int = 4
    mcts_sims_per_det: int = 10
    seed: int | None = None


def _opponent_factories_for_mix(
    mix: str,
    model: PokerAlphaNet | LegacyPokerAlphaNetV1,
) -> list[Callable[[], BaseAgent]]:
    """Return opponent factory list for the selected casino room lineup."""
    if mix == "soft_home_game":
        return [RandomAgent, CallingStationAgent, CallingStationAgent, LAGAgent, RandomAgent]
    if mix == "tough_regulars":
        return [TAGAgent, LAGAgent, GTOBalancedAgent, TAGAgent, ExploitativeProAgent]
    if mix == "pro_high_stakes":
        return [GTOBalancedAgent, ExploitativeProAgent, TAGAgent, GTOBalancedAgent, ExploitativeProAgent]
    if mix == "all_alphapoker":
        return [
            lambda: NeuralPolicyAgent(
                model=model,
                name="AlphaPoker-Opp",
                use_mcts=False,
                temperature=0.55,
            )
        ]
    # Default: realistic_casino (mix of recreational fish, gamblers, and regulars)
    return [CallingStationAgent, RandomAgent, TAGAgent, LAGAgent, CallingStationAgent, GTOBalancedAgent]


def _compute_verdict(
    completed_sessions: int,
    total_games: int,
    total_profit_usd: float,
    overall_bb100: float,
    positive_sessions_pct: float,
    roi_pct: float,
) -> dict[str, str]:
    """Generate a plain-English real-life expectation verdict."""
    if completed_sessions == 0 or total_games == 0:
        return {
            "rating": "PENDING",
            "tone": "neutral",
            "headline": "Simulation starting...",
        }
    if total_profit_usd > 0 and positive_sessions_pct >= 0.65 and overall_bb100 >= 15.0:
        return {
            "rating": "CONSISTENTLY PROFITABLE",
            "tone": "positive",
            "headline": "Strong edge — wins reliably across sessions",
        }
    if total_profit_usd > 0 and positive_sessions_pct >= 0.50:
        return {
            "rating": "PROFITABLE",
            "tone": "positive",
            "headline": "Positive expectation with normal poker variance",
        }
    if total_profit_usd > 0:
        return {
            "rating": "PROFITABLE (HIGH VARIANCE)",
            "tone": "warn",
            "headline": "Net profitable overall, though many sessions swing negative",
        }
    if overall_bb100 >= -10.0:
        return {
            "rating": "BREAK-EVEN / SWINGY",
            "tone": "warn",
            "headline": "Near break-even — bankroll oscillates around starting capital",
        }
    return {
        "rating": "LOSING",
        "tone": "negative",
        "headline": "Negative expectation under these table rules & opponents",
    }


def _build_summary(
    cfg: SimulationConfig,
    sessions: list[dict[str, Any]],
    curve: list[dict[str, Any]],
    elapsed_sec: float,
) -> dict[str, Any]:
    """Aggregate real-life profit/loss & consistency metrics across completed sessions."""
    n_sess = len(sessions)
    total_games = sum(int(s["games_played"]) for s in sessions)
    total_profit_usd = sum(float(s["net_profit_usd"]) for s in sessions)
    total_profit_bb = sum(float(s["net_profit_bb"]) for s in sessions)
    total_capital_risked = sum(float(s["capital_risked"]) for s in sessions)
    total_rebuys = sum(int(s["rebuys"]) for s in sessions)
    games_won = sum(int(s["games_won"]) for s in sessions)
    vpip_games = sum(int(s["vpip_games"]) for s in sessions)
    pfr_games = sum(int(s["pfr_games"]) for s in sessions)
    agg_actions = sum(int(s["agg_actions"]) for s in sessions)
    pas_actions = sum(int(s["pas_actions"]) for s in sessions)

    pos_sessions = sum(1 for s in sessions if s["net_profit_usd"] > 0)
    pos_sess_pct = pos_sessions / max(1, n_sess)

    # Profitable session streaks
    longest_win_streak = 0
    longest_loss_streak = 0
    cur_win = 0
    cur_loss = 0
    for s in sessions:
        if s["net_profit_usd"] > 0:
            cur_win += 1
            cur_loss = 0
            if cur_win > longest_win_streak:
                longest_win_streak = cur_win
        elif s["net_profit_usd"] < 0:
            cur_loss += 1
            cur_win = 0
            if cur_loss > longest_loss_streak:
                longest_loss_streak = cur_loss
        else:
            cur_win = 0
            cur_loss = 0

    # Cumulative drawdown and time spent in profit across all games
    peak_usd = 0.0
    max_drawdown_usd = 0.0
    games_in_profit = 0
    longest_games_above_zero = 0
    cur_above_zero = 0
    for pt in curve:
        cum = float(pt["cum_usd"])
        if cum > peak_usd:
            peak_usd = cum
        dd = peak_usd - cum
        if dd > max_drawdown_usd:
            max_drawdown_usd = dd
        if cum > 0:
            games_in_profit += 1
            cur_above_zero += 1
            if cur_above_zero > longest_games_above_zero:
                longest_games_above_zero = cur_above_zero
        else:
            cur_above_zero = 0

    bb = float(max(1, cfg.big_blind))
    overall_bb100 = 100.0 * total_profit_bb / max(1, total_games)
    avg_profit_per_session = total_profit_usd / max(1, n_sess)
    avg_profit_per_game = total_profit_usd / max(1, total_games)
    # Realistic live casino pace: ~30 hands (games) per hour
    expected_hourly_usd = avg_profit_per_game * 30.0
    roi_pct = (100.0 * total_profit_usd / max(1.0, total_capital_risked)) if total_capital_risked > 0 else 0.0

    best_session_usd = max((float(s["net_profit_usd"]) for s in sessions), default=0.0)
    worst_session_usd = min((float(s["net_profit_usd"]) for s in sessions), default=0.0)

    verdict = _compute_verdict(
        completed_sessions=n_sess,
        total_games=total_games,
        total_profit_usd=total_profit_usd,
        overall_bb100=overall_bb100,
        positive_sessions_pct=pos_sess_pct,
        roi_pct=roi_pct,
    )

    return {
        "verdict": verdict,
        "completed_sessions": n_sess,
        "target_sessions": cfg.num_sessions,
        "total_games": total_games,
        "target_games": cfg.num_sessions * cfg.games_per_session,
        "total_profit_usd": round(total_profit_usd, 2),
        "total_profit_bb": round(total_profit_bb, 2),
        "overall_bb_per_100": round(overall_bb100, 2),
        "avg_profit_per_session_usd": round(avg_profit_per_session, 2),
        "avg_profit_per_game_usd": round(avg_profit_per_game, 2),
        "expected_hourly_usd": round(expected_hourly_usd, 2),
        "roi_pct": round(roi_pct, 2),
        "total_capital_risked_usd": round(total_capital_risked, 2),
        "total_rebuys": total_rebuys,
        "positive_sessions": pos_sessions,
        "positive_sessions_pct": round(pos_sess_pct, 4),
        "longest_win_streak": longest_win_streak,
        "longest_loss_streak": longest_loss_streak,
        "games_in_profit": games_in_profit,
        "games_in_profit_pct": round(games_in_profit / max(1, len(curve)), 4),
        "longest_games_above_zero": longest_games_above_zero,
        "peak_profit_usd": round(peak_usd, 2),
        "max_drawdown_usd": round(max_drawdown_usd, 2),
        "max_drawdown_bb": round(max_drawdown_usd / bb, 2),
        "best_session_usd": round(best_session_usd, 2),
        "worst_session_usd": round(worst_session_usd, 2),
        "game_win_rate": round(games_won / max(1, total_games), 4),
        "vpip": round(vpip_games / max(1, total_games), 4),
        "pfr": round(pfr_games / max(1, total_games), 4),
        "aggression_factor": round((agg_actions + 1.0) / (pas_actions + 1.0), 2),
        "elapsed_sec": round(elapsed_sec, 2),
    }


def run_profit_simulation(
    model: PokerAlphaNet | LegacyPokerAlphaNetV1,
    cfg: SimulationConfig,
    stop_event: threading.Event | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run a configurable multi-session casino simulation using official NLHE rules.

    Each session seats AlphaPoker with a table of opponents for `games_per_session`
    hands under official casino rules (blinds, side pots, stop-loss/take-profit,
    player exits & rejoins). Hero seat rotates across sessions to eliminate seat bias.
    """
    t0 = time.perf_counter()
    model.eval()
    seed = cfg.seed if cfg.seed is not None else int(time.time() * 1000) % 1_000_000
    rng = np.random.default_rng(seed)

    hero_agent = NeuralPolicyAgent(
        model=model,
        name="AlphaPoker",
        use_mcts=cfg.use_mcts,
        num_determinizations=cfg.mcts_determinizations,
        sims_per_det=cfg.mcts_sims_per_det,
        temperature=0.55,
    )
    opp_factories = _opponent_factories_for_mix(cfg.opponent_mix, model)

    sb = max(1, int(cfg.small_blind))
    bb_int = max(sb * 2, int(cfg.big_blind))
    bb = float(bb_int)
    hero_buyin = max(bb_int * 2, int(cfg.hero_buyin))

    table_cfg = TableConfig(
        num_seats=int(cfg.num_seats),
        small_blind=sb,
        big_blind=bb_int,
        min_buyin_bb=int(cfg.opp_min_buyin_bb),
        max_buyin_bb=max(int(cfg.opp_min_buyin_bb), int(cfg.opp_max_buyin_bb)),
        log_uniform_buyin=bool(cfg.log_uniform_buyin),
        stop_loss_pct=float(cfg.stop_loss_pct),
        take_profit_pct=float(cfg.take_profit_pct),
        random_exit_prob=float(cfg.random_exit_prob),
        rejoin_prob=float(cfg.rejoin_prob),
    )

    sessions: list[dict[str, Any]] = []
    session_games_map: dict[int, list[dict[str, Any]]] = {}
    curve: list[dict[str, Any]] = []
    cum_usd = 0.0
    cum_bb = 0.0
    global_game_idx = 0

    for s_idx in range(cfg.num_sessions):
        if stop_event is not None and stop_event.is_set():
            break

        hero_seat = s_idx % table_cfg.num_seats
        table = PokerTable(table_cfg)
        seat_specs: list[dict[str, Any]] = []
        agents: dict[int, BaseAgent] = {}
        opp_cursor = s_idx * 3
        opp_names_initial: list[str] = []

        for seat_i in range(table_cfg.num_seats):
            if seat_i == hero_seat:
                seat_specs.append({"name": "AlphaPoker", "agent_type": "alphapoker", "buyin": hero_buyin})
                agents[seat_i] = hero_agent
            else:
                opp = opp_factories[opp_cursor % len(opp_factories)]()
                opp_cursor += 1
                seat_specs.append({"name": f"{opp.name}_{seat_i + 1}", "agent_type": opp.name.lower()})
                agents[seat_i] = opp
                opp_names_initial.append(opp.name)

        table.start_session(rng, seat_specs=seat_specs)

        session_rebuys_usd = 0
        session_rebuys_count = 0
        session_games_played = 0
        session_games_won = 0
        session_vpip = 0
        session_pfr = 0
        session_agg = 0
        session_pas = 0
        best_game_usd = 0.0
        worst_game_usd = 0.0
        session_busted_early = False
        games_log: list[dict[str, Any]] = []

        for g_idx in range(cfg.games_per_session):
            if stop_event is not None and stop_event.is_set():
                break

            hs = table.seats[hero_seat]
            if hs.stack < bb_int:
                if cfg.hero_auto_rebuy:
                    hs.stack += hero_buyin
                    hs.buyin += hero_buyin
                    session_rebuys_usd += hero_buyin
                    session_rebuys_count += 1
                else:
                    session_busted_early = True
                    break

            if not table.start_hand(rng):
                agg_pre, pas_pre = hs.stats.agg_actions, hs.stats.passive_actions
                table.apply_between_hand_lifecycle(rng, protect_seats=(hero_seat,))
                if hs.stats.agg_actions < agg_pre:
                    session_agg += agg_pre
                if hs.stats.passive_actions < pas_pre:
                    session_pas += pas_pre
                continue

            while not table.hand_over:
                actor = table.current_seat
                action = agents[actor].act(table, actor, rng)
                table.step(action, record_log=False)

            hs = table.seats[hero_seat]
            if hs.in_hand:
                session_games_played += 1
                global_game_idx += 1
                delta_usd = float(hs.hand_delta)
                delta_bb = delta_usd / bb
                cum_usd += delta_usd
                cum_bb += delta_bb
                if delta_usd > 0:
                    session_games_won += 1
                if hs.did_vpip:
                    session_vpip += 1
                if hs.did_pfr:
                    session_pfr += 1
                if session_games_played == 1 or delta_usd > best_game_usd:
                    best_game_usd = delta_usd
                if session_games_played == 1 or delta_usd < worst_game_usd:
                    worst_game_usd = delta_usd

                curve.append(
                    {
                        "game": global_game_idx,
                        "session": s_idx + 1,
                        "delta_usd": round(delta_usd, 2),
                        "cum_usd": round(cum_usd, 2),
                        "cum_bb": round(cum_bb, 2),
                    }
                )

                hole_str = " ".join(card_to_str(c) for c in hs.hole) if hs.hole else "--"
                board_str = " ".join(card_to_str(c) for c in table.board) if table.board else "Preflop"
                result_label = "Won" if delta_usd > 0 else ("Lost" if delta_usd < 0 else "Even")
                if hs.folded:
                    outcome = "Folded"
                elif table.winning_hand_text and hero_seat in (table.winners or []):
                    outcome = table.winning_hand_text
                elif table.winning_hand_text:
                    outcome = f"Lost ({table.winning_hand_text})"
                else:
                    outcome = result_label

                games_log.append(
                    {
                        "game_in_session": session_games_played,
                        "global_game": global_game_idx,
                        "hole": hole_str,
                        "board": board_str,
                        "pot_usd": int(table.pot),
                        "delta_usd": round(delta_usd, 2),
                        "delta_bb": round(delta_bb, 2),
                        "stack_after": int(hs.stack),
                        "outcome": outcome,
                    }
                )

            # Check hero rebuy / bust before table lifecycle
            if hs.stack < bb_int:
                if cfg.hero_auto_rebuy:
                    hs.stack += hero_buyin
                    hs.buyin += hero_buyin
                    session_rebuys_usd += hero_buyin
                    session_rebuys_count += 1
                else:
                    session_busted_early = True

            agg_pre, pas_pre = hs.stats.agg_actions, hs.stats.passive_actions
            table.apply_between_hand_lifecycle(rng, protect_seats=(hero_seat,))
            if hs.stats.agg_actions < agg_pre:
                session_agg += agg_pre
            if hs.stats.passive_actions < pas_pre:
                session_pas += pas_pre

            for seat_i in range(table_cfg.num_seats):
                if seat_i != hero_seat and table.seats[seat_i].occupied and table.seats[seat_i].stats.hands_played == 0:
                    opp = opp_factories[(seat_i + g_idx + s_idx) % len(opp_factories)]()
                    agents[seat_i] = opp
                    table.seats[seat_i].name = f"{opp.name}_{seat_i + 1}"
                    table.seats[seat_i].agent_type = opp.name.lower()

            if session_busted_early:
                break

        hs_end = table.seats[hero_seat]
        session_agg += hs_end.stats.agg_actions
        session_pas += hs_end.stats.passive_actions

        final_stack = float(hs_end.stack)
        capital_risked = float(hero_buyin + session_rebuys_usd)
        net_profit_usd = final_stack - capital_risked
        net_profit_bb = net_profit_usd / bb
        sess_bb100 = 100.0 * net_profit_bb / max(1, session_games_played)

        sess_row = {
            "session": s_idx + 1,
            "hero_seat": hero_seat + 1,
            "opponents": ", ".join(sorted(set(opp_names_initial))),
            "games_played": session_games_played,
            "games_won": session_games_won,
            "win_rate": round(session_games_won / max(1, session_games_played), 4),
            "hero_buyin": hero_buyin,
            "rebuys": session_rebuys_count,
            "capital_risked": round(capital_risked, 2),
            "end_stack": round(final_stack, 2),
            "net_profit_usd": round(net_profit_usd, 2),
            "net_profit_bb": round(net_profit_bb, 2),
            "bb_per_100": round(sess_bb100, 2),
            "best_game_usd": round(best_game_usd, 2),
            "worst_game_usd": round(worst_game_usd, 2),
            "busted_early": session_busted_early,
            "positive": net_profit_usd > 0,
            "vpip_games": session_vpip,
            "pfr_games": session_pfr,
            "agg_actions": session_agg,
            "pas_actions": session_pas,
        }
        sessions.append(sess_row)
        session_games_map[s_idx + 1] = games_log

        if progress_cb is not None:
            summary = _build_summary(cfg, sessions, curve, time.perf_counter() - t0)
            progress_cb(
                {
                    "summary": summary,
                    "sessions": list(sessions),
                    "bankroll_curve": _downsample_curve(curve),
                    "session_games_map": session_games_map,
                }
            )

    summary = _build_summary(cfg, sessions, curve, time.perf_counter() - t0)
    return {
        "seed": seed,
        "config": {
            "num_sessions": cfg.num_sessions,
            "games_per_session": cfg.games_per_session,
            "num_seats": table_cfg.num_seats,
            "small_blind": sb,
            "big_blind": bb_int,
            "hero_buyin": hero_buyin,
            "opp_min_buyin_bb": table_cfg.min_buyin_bb,
            "opp_max_buyin_bb": table_cfg.max_buyin_bb,
            "log_uniform_buyin": table_cfg.log_uniform_buyin,
            "opponent_mix": cfg.opponent_mix,
            "stop_loss_pct": table_cfg.stop_loss_pct,
            "take_profit_pct": table_cfg.take_profit_pct,
            "random_exit_prob": table_cfg.random_exit_prob,
            "rejoin_prob": table_cfg.rejoin_prob,
            "hero_auto_rebuy": cfg.hero_auto_rebuy,
            "use_mcts": cfg.use_mcts,
            "mcts_determinizations": cfg.mcts_determinizations,
            "mcts_sims_per_det": cfg.mcts_sims_per_det,
        },
        "summary": summary,
        "sessions": sessions,
        "bankroll_curve": _downsample_curve(curve),
        "session_games_map": session_games_map,
    }


def _downsample_curve(curve: list[dict[str, Any]], max_points: int = 400) -> list[dict[str, Any]]:
    """Keep SVG bankroll curve crisp and fast while preserving session boundaries."""
    if len(curve) <= max_points:
        return list(curve)
    step = max(1, len(curve) // max_points)
    out: list[dict[str, Any]] = []
    last_sess = -1
    for i, pt in enumerate(curve):
        is_boundary = pt["session"] != last_sess
        if i == 0 or i == len(curve) - 1 or i % step == 0 or is_boundary:
            out.append(pt)
            last_sess = pt["session"]
    return out
