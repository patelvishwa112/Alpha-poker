"""AlphaGo-style Belief-Driven Determinized PUCT ISMCTS for imperfect-information poker."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alphapoker.engine.actions import ACTION_NAMES, ActionID, NUM_ACTIONS
from alphapoker.engine.cards import evaluate_cards
from alphapoker.engine.table import PokerTable
from alphapoker.model.features import OBS_DIM, OBS_DIM_V1, encode_observation, encode_observation_v1
from alphapoker.model.network import LegacyPokerAlphaNetV1, PokerAlphaNet
from alphapoker.model.ranges import OpponentRangeTracker


@dataclass
class MCTSDecision:
    """Full decision and search introspection output from DeterminizedISMCTS."""

    action: int
    mcts_policy: np.ndarray
    raw_policy: np.ndarray
    q_values_bb: np.ndarray
    win_prob: float
    value_bb: float
    simulations: int
    determinizations: int
    think_ms: float
    opp_beliefs: list[dict[str, Any]] | None = field(default=None)
    visit_counts: np.ndarray | None = field(default=None)

    def to_dict(
        self,
        legal_amounts: dict[int, int] | None = None,
        model_stage: str = "",
    ) -> dict[str, Any]:
        """Serialize for the AlphaGo Brain Inspector UI."""
        actions_breakdown: list[dict[str, Any]] = []
        for aid in range(NUM_ACTIONS):
            prior = float(self.raw_policy[aid])
            mcts_p = float(self.mcts_policy[aid])
            visits = int(self.visit_counts[aid]) if self.visit_counts is not None else 0
            is_legal = legal_amounts is not None and aid in legal_amounts
            if is_legal or prior > 0.005 or mcts_p > 0.005 or visits > 0:
                actions_breakdown.append(
                    {
                        "action_id": aid,
                        "name": ACTION_NAMES[aid],
                        "legal": is_legal,
                        "amount": int(legal_amounts[aid]) if is_legal and legal_amounts else None,
                        "prior_prob": round(prior, 4),
                        "mcts_prob": round(mcts_p, 4),
                        "q_value_bb": round(float(self.q_values_bb[aid]), 3),
                        "visit_count": visits,
                        "selected": aid == self.action,
                    }
                )
        chosen_id = int(self.action)
        chosen_name = ACTION_NAMES.get(chosen_id, str(chosen_id))
        prior_sel = float(self.raw_policy[chosen_id]) if 0 <= chosen_id < NUM_ACTIONS else 0.0
        mcts_sel = float(self.mcts_policy[chosen_id]) if 0 <= chosen_id < NUM_ACTIONS else 0.0
        q_sel = float(self.q_values_bb[chosen_id]) if 0 <= chosen_id < NUM_ACTIONS else 0.0
        if int(self.determinizations) > 0:
            sims_per_det = max(1, int(self.simulations) // max(1, int(self.determinizations)))
            reasoning_summary = (
                f"ISMCTS ({int(self.determinizations)} worlds × {sims_per_det} sims): "
                f"chose {chosen_name} (prior {prior_sel:.0%} → search {mcts_sel:.0%}, "
                f"Q={q_sel:+.2f} BB) with {float(self.win_prob):.1%} win prob and "
                f"{float(self.value_bb):+.2f} BB expected value."
            )
        else:
            reasoning_summary = (
                f"Direct policy: chose {chosen_name} (prior {prior_sel:.0%}, "
                f"win prob {float(self.win_prob):.1%}, EV {float(self.value_bb):+.2f} BB)."
            )
        return {
            "action": chosen_id,
            "action_name": chosen_name,
            "win_prob": round(float(self.win_prob), 4),
            "value_bb": round(float(self.value_bb), 3),
            "simulations": int(self.simulations),
            "determinizations": int(self.determinizations),
            "think_ms": round(float(self.think_ms), 2),
            "model_stage": model_stage,
            "reasoning_summary": reasoning_summary,
            "actions": actions_breakdown,
            "opp_beliefs": list(self.opp_beliefs) if self.opp_beliefs is not None else [],
        }


class _PUCTNode:
    """Single hero decision node inside one determinized search tree."""

    __slots__ = ("actor_seat", "legal_indices", "priors", "value_est", "q_scale", "N", "W", "children")

    def __init__(
        self,
        actor_seat: int,
        legal_mask: np.ndarray,
        priors: np.ndarray,
        value_est: float = 0.0,
        q_scale: float = 35.0,
    ) -> None:
        self.actor_seat = actor_seat
        self.legal_indices = [i for i in range(NUM_ACTIONS) if legal_mask[i]]
        self.priors = priors
        self.value_est = float(value_est)
        self.q_scale = float(q_scale)
        self.N = np.zeros(NUM_ACTIONS, dtype=np.int32)
        self.W = np.zeros(NUM_ACTIONS, dtype=np.float64)
        self.children: dict[tuple[Any, ...], _PUCTNode] = {}


def _compute_q_scale(table: PokerTable, hero_seat: int) -> float:
    """Scale-invariant dynamic Q normalization factor in BB."""
    bb = float(max(1, table.config.big_blind))
    hero = table.seats[hero_seat]
    opp_max = max(
        (
            s.stack + s.street_bet
            for s in table.seats
            if s.seat_idx != hero_seat and s.in_hand and not s.folded
        ),
        default=0,
    )
    eff_stack_bb = float(min(hero.stack + hero.street_bet, opp_max)) / bb
    pot_bb = float(table.pot) / bb
    return max(6.0, min(150.0, 0.35 * eff_stack_bb + 0.5 * pot_bb))


def _encode_for_model(
    model: PokerAlphaNet | LegacyPokerAlphaNetV1,
    table: PokerTable,
    seat: int,
) -> np.ndarray:
    """Dispatch v1 (312-dim) or v2 (560-dim) observation encoder based on model.obs_dim."""
    if getattr(model, "obs_dim", OBS_DIM) == OBS_DIM_V1:
        return encode_observation_v1(table, seat)
    return encode_observation(table, seat)


def _is_v2_model(model: PokerAlphaNet | LegacyPokerAlphaNetV1) -> bool:
    return hasattr(model, "predict_beliefs") and int(getattr(model, "model_version", 1)) >= 2


class DeterminizedISMCTS:
    """Belief-driven Determinized ISMCTS using PUCT for hero + P_ant traversal for opponents."""

    def __init__(
        self,
        model: PokerAlphaNet | LegacyPokerAlphaNetV1,
        num_determinizations: int = 8,
        sims_per_det: int = 16,
        c_puct: float = 0.70,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.0,
    ) -> None:
        self.model = model
        self.num_determinizations = max(1, int(num_determinizations))
        self.sims_per_det = max(1, int(sims_per_det))
        self.c_puct = float(c_puct)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_eps = float(dirichlet_eps)
        self.range_tracker = OpponentRangeTracker()

    def _sample_opponent_action(
        self,
        sim_table: PokerTable,
        opp_seat: int,
        root_seat: int,
        rng: np.random.Generator,
        opp_move_cache: dict[tuple[Any, ...], np.ndarray],
        is_v2: bool,
    ) -> int:
        """Sample opponent move from public P_ant (never calling hero policy or minimaxing)."""
        opp_legal = sim_table.legal_action_mask(opp_seat)
        legal_idx = [i for i in range(NUM_ACTIONS) if opp_legal[i]]
        if not legal_idx:
            return int(ActionID.CHECK_CALL)
        if len(legal_idx) == 1:
            return legal_idx[0]

        num_seats = sim_table.config.num_seats
        if is_v2:
            pub_key = (sim_table.street, tuple(sim_table.board), tuple(sim_table.action_history))
            cached_moves = opp_move_cache.get(pub_key)
            if cached_moves is None:
                pub_obs = encode_observation(sim_table, root_seat)
                dummy_mask = np.ones(NUM_ACTIONS, dtype=bool)
                _, _, _, _, cached_moves = self.model.predict_beliefs(pub_obs, dummy_mask)  # type: ignore[union-attr]
                opp_move_cache[pub_key] = cached_moves
            slot = ((opp_seat - root_seat) % num_seats) - 1
            if 0 <= slot < cached_moves.shape[0]:
                p_ant = cached_moves[slot].astype(np.float64).copy()
            else:
                p_ant = np.ones(NUM_ACTIONS, dtype=np.float64)
        else:
            # Legacy v1 fallback: public-stat prior without calling self.model on opponent hole cards
            opp = sim_table.seats[opp_seat]
            to_call = float(sim_table.to_call(opp_seat))
            p_ant = np.ones(NUM_ACTIONS, dtype=np.float64)
            if to_call > 0.0:
                f2b = float(opp.stats.fold_to_bet)
                p_ant[ActionID.FOLD] = max(0.05, f2b)
                p_ant[ActionID.CHECK_CALL] = max(0.15, 1.0 - f2b)
                agg_scale = min(1.5, 0.25 * float(opp.stats.aggression_factor))
                p_ant[2:8] = agg_scale / 6.0
                p_ant[ActionID.ALL_IN] = 0.05 * agg_scale
            else:
                pfr = float(opp.stats.pfr)
                p_ant[ActionID.CHECK_CALL] = max(0.3, 1.0 - pfr)
                p_ant[2:8] = max(0.05, pfr) / 6.0
                p_ant[ActionID.ALL_IN] = 0.03

        # Light postflop showdown-consistency modulation inside determinized world (no hero policy)
        opp_hole = sim_table.seats[opp_seat].hole
        if sim_table.street >= 1 and opp_hole is not None and len(sim_table.board) >= 3:
            cat = evaluate_cards((opp_hole[0], opp_hole[1], *sim_table.board)) >> 20
            if cat >= 2:
                p_ant[ActionID.FOLD] *= 0.75
                p_ant[1:] *= 1.20
            elif cat == 0:
                p_ant[ActionID.FOLD] *= 1.15
                p_ant[4:] *= 0.85

        p_ant[~opp_legal] = 0.0
        p_ant = np.nan_to_num(p_ant, nan=0.0, posinf=0.0, neginf=0.0)
        p_ant = np.maximum(0.0, p_ant)
        total = float(p_ant.sum())
        if total <= 0.0 or not np.isfinite(total):
            return int(rng.choice(legal_idx))
        p_ant /= total
        return int(rng.choice(NUM_ACTIONS, p=p_ant))

    @staticmethod
    def _sample_hero_rollout_action(
        probs: np.ndarray,
        legal_idx: list[int],
        rng: np.random.Generator,
    ) -> int:
        p = np.asarray([max(0.0, float(probs[a])) for a in legal_idx], dtype=np.float64)
        s = float(p.sum())
        if s > 0.0 and np.isfinite(s):
            p /= s
            return int(rng.choice(legal_idx, p=p))
        return int(legal_idx[0])

    def _rollout_leaf(
        self,
        sim_table: PokerTable,
        seat: int,
        bb: float,
        leaf_val_bb: float,
        rng: np.random.Generator,
        opp_move_cache: dict[tuple[Any, ...], np.ndarray],
        hero_leaf_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]],
        is_v2: bool,
    ) -> float:
        """Fast zero-leakage determinized rollout from a newly expanded hero leaf."""
        roll_table = sim_table.clone_for_search()
        roll_steps = 0
        while not roll_table.hand_over and roll_steps < 24:
            actor = roll_table.current_seat
            if actor != seat:
                act = self._sample_opponent_action(
                    sim_table=roll_table,
                    opp_seat=actor,
                    root_seat=seat,
                    rng=rng,
                    opp_move_cache=opp_move_cache,
                    is_v2=is_v2,
                )
            else:
                roll_mask = roll_table.legal_action_mask(seat)
                roll_legal = [i for i in range(NUM_ACTIONS) if roll_mask[i]]
                if not roll_legal:
                    break
                if len(roll_legal) == 1:
                    act = roll_legal[0]
                else:
                    r_pub_key = (
                        roll_table.street,
                        tuple(roll_table.board),
                        tuple(roll_table.action_history),
                    )
                    cached_r = hero_leaf_cache.get(r_pub_key)
                    if cached_r is not None:
                        act = self._sample_hero_rollout_action(cached_r[0], roll_legal, rng)
                    elif roll_steps < 6:
                        r_obs = _encode_for_model(self.model, roll_table, seat)
                        if is_v2:
                            r_probs, r_val_bb, _, _, r_opp_moves = (
                                self.model.predict_beliefs(r_obs, roll_mask)  # type: ignore[union-attr]
                            )
                            opp_move_cache[r_pub_key] = r_opp_moves
                        else:
                            r_probs, r_val_bb, _ = self.model.predict(r_obs, roll_mask)
                        hero_leaf_cache[r_pub_key] = (r_probs, r_val_bb)
                        act = self._sample_hero_rollout_action(r_probs, roll_legal, rng)
                    else:
                        act = (
                            int(ActionID.CHECK_CALL)
                            if roll_mask[ActionID.CHECK_CALL]
                            else roll_legal[0]
                        )
            roll_table.step(act, record_log=False)
            roll_steps += 1

        if roll_table.hand_over:
            return roll_table.seats[seat].hand_delta / bb
        return leaf_val_bb

    def search(
        self,
        table: PokerTable,
        seat: int,
        rng: np.random.Generator,
        temperature: float = 0.0,
    ) -> MCTSDecision:
        """Run belief-driven determinized PUCT search for `seat` (strictly zero-leakage)."""
        t0 = time.perf_counter()
        self.model.eval()

        root_mask = table.legal_action_mask(seat)
        legal_indices = [i for i in range(NUM_ACTIONS) if root_mask[i]]
        if not legal_indices:
            raise RuntimeError(f"No legal actions available for seat {seat}")

        is_v2 = _is_v2_model(self.model)
        root_obs = _encode_for_model(self.model, table, seat)

        opp_ranges: dict[int, np.ndarray] | None = None
        opp_beliefs: list[dict[str, Any]] = []
        opp_move_cache: dict[tuple[Any, ...], np.ndarray] = {}
        hero_leaf_cache: dict[tuple[Any, ...], tuple[np.ndarray, float]] = {}

        if is_v2:
            raw_probs, root_val_bb, root_win_prob, root_opp_ranges, root_opp_moves = (
                self.model.predict_beliefs(root_obs, root_mask)  # type: ignore[union-attr]
            )
            opp_ranges = self.range_tracker.track(
                table,
                observer_seat=seat,
                opp_range_probs=root_opp_ranges,
                opp_move_probs=root_opp_moves,
            )
            opp_beliefs = self.range_tracker.summarize_table(
                table,
                observer_seat=seat,
                opp_ranges=opp_ranges,
                opp_move_probs=root_opp_moves,
            )
            root_pub_key = (table.street, tuple(table.board), tuple(table.action_history))
            opp_move_cache[root_pub_key] = root_opp_moves
            hero_leaf_cache[root_pub_key] = (raw_probs, root_val_bb)
        else:
            raw_probs, root_val_bb, root_win_prob = self.model.predict(root_obs, root_mask)

        # Short-circuit trivial 1-action states
        if len(legal_indices) == 1:
            only_a = legal_indices[0]
            pol = np.zeros(NUM_ACTIONS, dtype=np.float32)
            pol[only_a] = 1.0
            q_vals = np.zeros(NUM_ACTIONS, dtype=np.float32)
            q_vals[only_a] = root_val_bb
            visits_one = np.zeros(NUM_ACTIONS, dtype=np.int32)
            visits_one[only_a] = 1
            return MCTSDecision(
                action=only_a,
                mcts_policy=pol,
                raw_policy=raw_probs.astype(np.float32),
                q_values_bb=q_vals,
                win_prob=root_win_prob,
                value_bb=root_val_bb,
                simulations=1,
                determinizations=1,
                think_ms=(time.perf_counter() - t0) * 1000.0,
                opp_beliefs=opp_beliefs,
                visit_counts=visits_one,
            )

        bb = float(max(1, table.config.big_blind))
        root_q_scale = _compute_q_scale(table, seat)
        total_visits = np.zeros(NUM_ACTIONS, dtype=np.float64)
        total_w = np.zeros(NUM_ACTIONS, dtype=np.float64)

        for _ in range(self.num_determinizations):
            det_table = table.determinize(seat, rng, opp_ranges=opp_ranges)

            priors = raw_probs.astype(np.float64).copy()
            if self.dirichlet_eps > 0.0:
                noise = rng.dirichlet(
                    np.full(len(legal_indices), self.dirichlet_alpha, dtype=np.float64)
                )
                mixed = np.zeros(NUM_ACTIONS, dtype=np.float64)
                for idx_n, aid in enumerate(legal_indices):
                    mixed[aid] = (1.0 - self.dirichlet_eps) * priors[aid] + self.dirichlet_eps * noise[idx_n]
                s_sum = mixed.sum()
                if s_sum > 0:
                    priors = mixed / s_sum

            root = _PUCTNode(seat, root_mask, priors, value_est=root_val_bb, q_scale=root_q_scale)

            for _sim in range(self.sims_per_det):
                sim_table = det_table.clone_for_search()
                node = root
                path: list[tuple[_PUCTNode, int]] = []
                hero_val = root_val_bb

                # Selection & Expansion (only hero decision nodes enter PUCT; opponents sample P_ant)
                while True:
                    total_n = int(node.N.sum())
                    sqrt_n = math.sqrt(max(1, total_n))
                    best_score = -1e18
                    best_a = node.legal_indices[0]
                    fpu_offset = min(3.0, max(1.0, 0.04 * node.q_scale))
                    fpu_bb = node.value_est - fpu_offset

                    for a in node.legal_indices:
                        n_a = int(node.N[a])
                        q_bb = (node.W[a] / n_a) if n_a > 0 else fpu_bb
                        q_norm = math.tanh(q_bb / node.q_scale)
                        u = self.c_puct * float(node.priors[a]) * sqrt_n / (1.0 + n_a)
                        score = q_norm + u
                        if score > best_score:
                            best_score = score
                            best_a = a

                    path.append((node, best_a))
                    hist_len_before = len(sim_table.action_history)
                    sim_table.step(best_a, record_log=False)

                    # Traverse opponent turns directly via masked public anticipation P_ant
                    opp_steps = 0
                    while (
                        not sim_table.hand_over
                        and sim_table.current_seat != seat
                        and opp_steps < 64
                    ):
                        opp_seat = sim_table.current_seat
                        opp_action = self._sample_opponent_action(
                            sim_table=sim_table,
                            opp_seat=opp_seat,
                            root_seat=seat,
                            rng=rng,
                            opp_move_cache=opp_move_cache,
                            is_v2=is_v2,
                        )
                        sim_table.step(opp_action, record_log=False)
                        opp_steps += 1

                    if sim_table.hand_over:
                        hero_val = sim_table.seats[seat].hand_delta / bb
                        break

                    if sim_table.current_seat != seat:
                        # Defensive fallback if safety cap reached
                        pub_obs = _encode_for_model(self.model, sim_table, seat)
                        _, hero_val, _ = self.model.predict(pub_obs, sim_table.legal_action_mask(seat))
                        break

                    edge_key = (
                        best_a,
                        tuple(sim_table.action_history[hist_len_before:]),
                        tuple(sim_table.board),
                    )
                    if edge_key in node.children:
                        node = node.children[edge_key]
                        continue

                    # Expand hero leaf node from root_seat's zero-leakage perspective
                    leaf_pub_key = (
                        sim_table.street,
                        tuple(sim_table.board),
                        tuple(sim_table.action_history),
                    )
                    leaf_mask = sim_table.legal_action_mask(seat)
                    cached_leaf = hero_leaf_cache.get(leaf_pub_key)
                    if cached_leaf is not None:
                        leaf_probs, leaf_val_bb = cached_leaf
                    else:
                        leaf_obs = _encode_for_model(self.model, sim_table, seat)
                        if is_v2:
                            leaf_probs, leaf_val_bb, _, _, leaf_opp_moves = (
                                self.model.predict_beliefs(leaf_obs, leaf_mask)  # type: ignore[union-attr]
                            )
                            opp_move_cache[leaf_pub_key] = leaf_opp_moves
                        else:
                            leaf_probs, leaf_val_bb, _ = self.model.predict(leaf_obs, leaf_mask)
                        hero_leaf_cache[leaf_pub_key] = (leaf_probs, leaf_val_bb)

                    node.children[edge_key] = _PUCTNode(
                        seat,
                        leaf_mask,
                        leaf_probs,
                        value_est=leaf_val_bb,
                        q_scale=_compute_q_scale(sim_table, seat),
                    )
                    rollout_val_bb = self._rollout_leaf(
                        sim_table=sim_table,
                        seat=seat,
                        bb=bb,
                        leaf_val_bb=leaf_val_bb,
                        rng=rng,
                        opp_move_cache=opp_move_cache,
                        hero_leaf_cache=hero_leaf_cache,
                        is_v2=is_v2,
                    )
                    hero_val = 0.90 * leaf_val_bb + 0.10 * rollout_val_bb
                    break

                # Backpropagate root_seat's value directly along hero's decision path
                for p_node, p_action in reversed(path):
                    p_node.N[p_action] += 1
                    p_node.W[p_action] += hero_val

            total_visits += root.N.astype(np.float64)
            total_w += root.W

        q_values_bb = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for a in legal_indices:
            if total_visits[a] > 0:
                q_values_bb[a] = float(total_w[a] / total_visits[a])
            else:
                q_values_bb[a] = root_val_bb

        visit_sum = float(total_visits.sum())
        if visit_sum > 0:
            q_mean = float(np.sum(raw_probs.astype(np.float64) * q_values_bb.astype(np.float64)))
            scale = max(6.0, root_q_scale)
            log_refined = np.full(NUM_ACTIONS, -1e9, dtype=np.float64)
            for a in legal_indices:
                conf_a = float(total_visits[a]) / (float(total_visits[a]) + 32.0)
                adv_norm_a = math.tanh((float(q_values_bb[a]) - q_mean) / scale)
                log_refined[a] = (
                    math.log(max(1e-8, float(raw_probs[a]))) + 0.60 * conf_a * adv_norm_a
                )
            max_lr = max(float(log_refined[a]) for a in legal_indices)
            exp_lr = np.zeros(NUM_ACTIONS, dtype=np.float64)
            for a in legal_indices:
                exp_lr[a] = math.exp(max(-80.0, float(log_refined[a]) - max_lr))
            s_lr = float(exp_lr.sum())
            if s_lr > 0.0 and np.isfinite(s_lr):
                mcts_policy = (exp_lr / s_lr).astype(np.float32)
            else:
                mcts_policy = raw_probs.astype(np.float32)
        else:
            mcts_policy = raw_probs.astype(np.float32)

        if temperature <= 0.0:
            max_p = max(float(mcts_policy[a]) for a in legal_indices)
            best_cands = [a for a in legal_indices if float(mcts_policy[a]) == max_p]
            chosen = int(rng.choice(best_cands)) if len(best_cands) > 1 else best_cands[0]
        else:
            scaled = np.zeros(NUM_ACTIONS, dtype=np.float64)
            inv_t = 1.0 / max(0.1, float(temperature))
            for a in legal_indices:
                scaled[a] = max(0.0, float(mcts_policy[a])) ** inv_t
            s_tot = float(scaled.sum())
            if s_tot > 0.0 and np.isfinite(s_tot):
                probs_t = scaled / s_tot
                chosen = int(rng.choice(NUM_ACTIONS, p=probs_t))
            else:
                chosen = int(rng.choice(legal_indices))

        search_ev_bb = float(np.sum(mcts_policy * q_values_bb)) if visit_sum > 0 else root_val_bb
        think_ms = (time.perf_counter() - t0) * 1000.0

        return MCTSDecision(
            action=chosen,
            mcts_policy=mcts_policy,
            raw_policy=raw_probs.astype(np.float32),
            q_values_bb=q_values_bb,
            win_prob=root_win_prob,
            value_bb=search_ev_bb,
            simulations=self.num_determinizations * self.sims_per_det,
            determinizations=self.num_determinizations,
            think_ms=think_ms,
            opp_beliefs=opp_beliefs,
            visit_counts=total_visits.astype(np.int32),
        )
