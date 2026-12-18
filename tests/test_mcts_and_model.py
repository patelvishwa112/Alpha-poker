"""Unit tests for observation encoder, PokerAlphaNet, and DeterminizedISMCTS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from alphapoker.engine.actions import ActionID
from alphapoker.engine.cards import CANONICAL_HAND_COUNT, canonical_hand_index, card_from_str
from alphapoker.engine.table import PokerTable, TableConfig
from alphapoker.mcts.ismcts import DeterminizedISMCTS, _compute_q_scale
from alphapoker.model.features import OBS_DIM, OBS_DIM_V1, encode_observation, symexp, symlog
from alphapoker.model.network import (
    LegacyPokerAlphaNetV1,
    PokerAlphaNet,
    load_checkpoint,
    save_checkpoint,
)
from alphapoker.model.ranges import (
    OpponentRangeTracker,
    apply_card_removal_and_normalize,
    compute_blocker_prior,
    summarize_range_beliefs,
)


def test_symlog_symexp_roundtrip() -> None:
    vals = np.array([-150.0, -12.5, 0.0, 3.25, 220.0], dtype=np.float32)
    rec = symexp(symlog(vals))
    assert np.allclose(vals, rec, atol=1e-4)


def test_observation_encoding_2_6_8_seats() -> None:
    rng = np.random.default_rng(77)
    for n_seats in (2, 6, 8):
        table = PokerTable(TableConfig(num_seats=n_seats))
        table.start_session(rng)
        table.start_hand(rng)
        seat = table.current_seat
        obs = encode_observation(table, seat)
        assert obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))


def test_network_masking_and_checkpoint_roundtrip(tmp_path) -> None:
    model = PokerAlphaNet()
    rng = np.random.default_rng(88)
    table = PokerTable(TableConfig(num_seats=6))
    table.start_session(rng)
    table.start_hand(rng)

    seat = table.current_seat
    obs = encode_observation(table, seat)
    mask = table.legal_action_mask(seat)
    probs, val_bb, win_prob = model.predict(obs, mask)

    assert probs.shape == (9,)
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)
    assert np.all(probs[~mask] < 1e-6)
    assert np.isfinite(val_bb)
    assert 0.0 <= win_prob <= 1.0

    ckpt = save_checkpoint(model, tmp_path / "test.pt", metadata={"iteration": 5, "elo": 1234.0})
    loaded, meta = load_checkpoint(ckpt)
    assert meta["iteration"] == 5
    probs2, val2, win2 = loaded.predict(obs, mask)
    assert np.allclose(probs, probs2, atol=1e-6)
    assert np.isclose(val_bb, val2, atol=1e-5)
    assert np.isclose(win_prob, win2, atol=1e-5)


def test_ismcts_search_produces_valid_decision() -> None:
    torch.set_num_threads(2)
    model = PokerAlphaNet()
    mcts = DeterminizedISMCTS(model=model, num_determinizations=3, sims_per_det=6)
    rng = np.random.default_rng(42)

    table = PokerTable(TableConfig(num_seats=6))
    table.start_session(rng)
    table.start_hand(rng)

    seat = table.current_seat
    mask = table.legal_action_mask(seat)
    decision = mcts.search(table, seat, rng, temperature=0.0)

    assert mask[decision.action]
    assert decision.mcts_policy.shape == (9,)
    assert np.isclose(decision.mcts_policy.sum(), 1.0, atol=1e-5)
    assert np.all(decision.mcts_policy[~mask] == 0.0)
    assert decision.simulations == 18
    assert decision.determinizations == 3
    assert decision.think_ms > 0.0


def test_budget_scale_invariance() -> None:
    model = PokerAlphaNet()

    def build_scaled_obs(scale: int) -> tuple[np.ndarray, np.ndarray, float]:
        cfg = TableConfig(num_seats=6, small_blind=1 * scale, big_blind=2 * scale)
        table = PokerTable(cfg)
        rng = np.random.default_rng(333)
        specs = [
            {"name": f"P{i}", "buyin": (100 + i * 25) * scale}
            for i in range(6)
        ]
        table.start_session(rng, seat_specs=specs)
        table.start_hand(rng)
        seat = table.current_seat
        obs = encode_observation(table, seat)
        mask = table.legal_action_mask(seat)
        probs, val_bb, _ = model.predict(obs, mask)
        return obs, probs, val_bb

    obs_200, probs_200, val_200 = build_scaled_obs(1)
    obs_2k, probs_2k, val_2k = build_scaled_obs(10)
    obs_200k, probs_200k, val_200k = build_scaled_obs(1000)
    obs_3m, probs_3m, val_3m = build_scaled_obs(15000)

    assert np.allclose(obs_200, obs_200k, atol=1e-6)
    assert np.allclose(obs_200, obs_3m, atol=1e-6)
    assert np.allclose(probs_2k, probs_200k, atol=1e-6)
    assert np.allclose(probs_2k, probs_3m, atol=1e-6)
    assert np.isclose(val_200, val_3m, atol=1e-5)
    assert np.isclose(val_2k, val_200k, atol=1e-5)

    # Extreme asymmetric $10 vs $3,000,000 at the same $1/$2 table
    cfg_asym = TableConfig(num_seats=4, small_blind=1, big_blind=2)
    t_asym = PokerTable(cfg_asym)
    rng_a = np.random.default_rng(444)
    t_asym.start_session(
        rng_a,
        seat_specs=[
            {"name": "Micro10", "buyin": 10},
            {"name": "Mid1K", "buyin": 1000},
            {"name": "Shark20K", "buyin": 20000},
            {"name": "Whale3M", "buyin": 3000000},
        ],
    )
    t_asym.start_hand(rng_a)
    obs_a = encode_observation(t_asym, t_asym.current_seat)
    assert np.all(np.isfinite(obs_a))
    assert np.all(obs_a >= -1.0) and np.all(obs_a <= 1.0)


def test_zero_leakage_invariance_model_tracker_and_ismcts() -> None:
    torch.set_num_threads(2)
    model = PokerAlphaNet()
    model.eval()

    cfg = TableConfig(num_seats=4, small_blind=1, big_blind=2)
    table = PokerTable(cfg)
    rng = np.random.default_rng(101)
    table.start_session(rng)
    table.start_hand(rng)

    # Fold seat 1, raise with seat 2, call to reach flop
    while table.street == 0 and not table.hand_over:
        s = table.current_seat
        if s == 1:
            table.step(ActionID.FOLD, record_log=False)
        elif s == 2 and table.raises_this_street == 0:
            table.step(ActionID.RAISE_50, record_log=False)
        else:
            table.step(ActionID.CHECK_CALL, record_log=False)

    assert not table.hand_over and table.street == 1
    hero_seat = table.current_seat
    hero_hole = table.seats[hero_seat].hole
    assert hero_hole is not None

    # Create mutated clone with all active opponents' hole cards and deck replaced by arbitrary valid unseen cards
    mutated = table.clone_for_search()
    unseen = list(reversed([c for c in range(52) if c not in {*hero_hole, *mutated.board}]))
    u = 0
    for s in mutated.seats:
        if s.seat_idx != hero_seat and s.in_hand and not s.folded:
            s.hole = (unseen[u], unseen[u + 1])
            u += 2
    mutated.deck = unseen[u:]

    obs_orig = encode_observation(table, hero_seat)
    obs_mut = encode_observation(mutated, hero_seat)
    assert np.array_equal(obs_orig, obs_mut)

    mask = table.legal_action_mask(hero_seat)
    p1, v1, w1 = model.predict(obs_orig, mask)
    p2, v2, w2 = model.predict(obs_mut, mask)
    assert np.array_equal(p1, p2)
    assert v1 == v2 and w1 == w2

    pb1, vb1, wb1, rb1, mb1 = model.predict_beliefs(obs_orig, mask)
    pb2, vb2, wb2, rb2, mb2 = model.predict_beliefs(obs_mut, mask)
    assert np.array_equal(pb1, pb2)
    assert vb1 == vb2 and wb1 == wb2
    assert np.array_equal(rb1, rb2)
    assert np.array_equal(mb1, mb2)

    t_orig = OpponentRangeTracker().track(table, hero_seat, opp_range_probs=rb1, opp_move_probs=mb1)
    t_mut = OpponentRangeTracker().track(mutated, hero_seat, opp_range_probs=rb2, opp_move_probs=mb2)
    assert set(t_orig.keys()) == set(t_mut.keys())
    for k in t_orig:
        assert np.array_equal(t_orig[k], t_mut[k])

    # DeterminizedISMCTS search must produce bit-for-bit identical outputs for a fixed RNG seed
    dec1 = DeterminizedISMCTS(model, num_determinizations=4, sims_per_det=8).search(
        table, hero_seat, np.random.default_rng(777), temperature=0.0
    )
    dec2 = DeterminizedISMCTS(model, num_determinizations=4, sims_per_det=8).search(
        mutated, hero_seat, np.random.default_rng(777), temperature=0.0
    )
    assert dec1.action == dec2.action
    assert np.array_equal(dec1.mcts_policy, dec2.mcts_policy)
    assert np.array_equal(dec1.raw_policy, dec2.raw_policy)
    assert np.array_equal(dec1.q_values_bb, dec2.q_values_bb)
    assert dec1.win_prob == dec2.win_prob
    assert dec1.value_bb == dec2.value_bb
    assert dec1.opp_beliefs == dec2.opp_beliefs


def test_card_removal_blocker_awareness() -> None:
    model = PokerAlphaNet()
    model.eval()

    hero_hole = (card_from_str("As"), card_from_str("Ah"))
    board = [card_from_str("Ad"), card_from_str("7c"), card_from_str("2s")]
    aa_idx = canonical_hand_index(card_from_str("As"), card_from_str("Ah"))
    aks_idx = canonical_hand_index(card_from_str("As"), card_from_str("Ks"))

    # 1. Range utility functions enforce exact card removal
    prior = compute_blocker_prior(hero_hole, board)
    assert prior.shape == (CANONICAL_HAND_COUNT,)
    assert prior[aa_idx] == 0.0
    assert prior[aks_idx] > 0.0
    assert np.isclose(prior.sum(), 1.0, atol=1e-6)

    extreme_logits = np.zeros(CANONICAL_HAND_COUNT, dtype=np.float32)
    extreme_logits[aa_idx] = 100.0
    normed = apply_card_removal_and_normalize(extreme_logits, hero_hole, board)
    assert normed[aa_idx] == 0.0
    assert np.isclose(normed.sum(), 1.0, atol=1e-6)

    summary_pre = summarize_range_beliefs(normed, [])
    summary_post = summarize_range_beliefs(normed, board)
    assert summary_pre.shape == (10,) and summary_pre.dtype == np.float32
    assert np.all(summary_pre >= 0.0) and np.all(summary_pre <= 1.0)
    assert np.all(summary_pre[7:] == 0.0)
    assert np.all(summary_post >= 0.0) and np.all(summary_post <= 1.0)
    assert summary_post[7] > 0.0

    # 2. Automatic blocker extraction inside PokerAlphaNet (even on 2-arg forward/predict)
    table = PokerTable(TableConfig(num_seats=4, small_blind=1, big_blind=2))
    rng = np.random.default_rng(55)
    table.start_session(rng)
    table.start_hand(rng)
    hero_seat = table.current_seat
    table.seats[hero_seat].hole = hero_hole
    table.board = list(board)
    table.street = 1

    obs = encode_observation(table, hero_seat)
    mask = table.legal_action_mask(hero_seat)

    probs_b, val_b, win_b, opp_ranges, _opp_moves = model.predict_beliefs(obs, mask)
    assert opp_ranges.shape == (7, CANONICAL_HAND_COUNT)
    assert np.all(opp_ranges[:, aa_idx] == 0.0)
    assert np.allclose(opp_ranges.sum(axis=-1), 1.0, atol=1e-5)

    obs_t = torch.from_numpy(obs).unsqueeze(0)
    mask_t = torch.from_numpy(mask).unsqueeze(0)
    with torch.inference_mode():
        logits_2, val_sym_2, win_logit_2 = model.forward(obs_t, mask_t)
        out_full = model.forward_full(obs_t, mask_t)
    assert torch.all(out_full["opp_range_probs"][:, :, aa_idx] == 0.0)
    assert torch.allclose(logits_2, out_full["logits"], atol=1e-6)
    assert torch.allclose(val_sym_2, out_full["value_symlog"], atol=1e-6)
    assert torch.allclose(win_logit_2, out_full["win_logit"], atol=1e-6)

    probs_2, val_2, win_2 = model.predict(obs, mask)
    assert np.allclose(probs_2, probs_b, atol=1e-6)
    assert np.isclose(val_2, val_b, atol=1e-5)
    assert np.isclose(win_2, win_b, atol=1e-6)
    assert np.allclose(F.softmax(logits_2, dim=-1).squeeze(0).numpy(), probs_2, atol=1e-6)


def test_move_anticipation_sensitivity_to_inferred_ranges() -> None:
    model = PokerAlphaNet()
    model.eval()

    table = PokerTable(TableConfig(num_seats=3, small_blind=1, big_blind=2))
    rng = np.random.default_rng(66)
    table.start_session(rng)
    table.start_hand(rng)
    # Seat 0 raises so opponent faces a bet
    table.step(ActionID.RAISE_100, record_log=False)

    hero_seat = 0
    obs = encode_observation(table, hero_seat)
    mask = np.ones(9, dtype=bool)

    aa = canonical_hand_index(card_from_str("As"), card_from_str("Ah"))
    kk = canonical_hand_index(card_from_str("Ks"), card_from_str("Kh"))
    aks = canonical_hand_index(card_from_str("As"), card_from_str("Ks"))
    trash_72o = canonical_hand_index(card_from_str("7s"), card_from_str("2h"))
    trash_83o = canonical_hand_index(card_from_str("8s"), card_from_str("3h"))

    tight_np = np.zeros((7, CANONICAL_HAND_COUNT), dtype=np.float32)
    tight_np[:, aa] = 0.45
    tight_np[:, kk] = 0.35
    tight_np[:, aks] = 0.20

    trash_np = np.zeros((7, CANONICAL_HAND_COUNT), dtype=np.float32)
    trash_np[:, trash_72o] = 0.55
    trash_np[:, trash_83o] = 0.45

    obs_t = torch.from_numpy(obs).unsqueeze(0)
    mask_t = torch.from_numpy(mask).unsqueeze(0)
    with torch.inference_mode():
        out_tight = model.forward_full(
            obs_t, mask_t, override_range_probs=torch.from_numpy(tight_np).unsqueeze(0)
        )
        out_trash = model.forward_full(
            obs_t, mask_t, override_range_probs=torch.from_numpy(trash_np).unsqueeze(0)
        )

    assert torch.allclose(out_tight["opp_range_probs"].squeeze(0), torch.from_numpy(tight_np), atol=1e-6)
    assert torch.allclose(out_trash["opp_range_probs"].squeeze(0), torch.from_numpy(trash_np), atol=1e-6)
    move_diff = (out_tight["opp_move_probs"] - out_trash["opp_move_probs"]).abs().max().item()
    assert move_diff > 1e-4

    # Also verify predict_beliefs(..., override_range_probs=...) surfaces identical sensitivity
    _, _, _, _, moves_tight_np = model.predict_beliefs(obs, mask, override_range_probs=tight_np)
    _, _, _, _, moves_trash_np = model.predict_beliefs(obs, mask, override_range_probs=trash_np)
    assert np.max(np.abs(moves_tight_np - moves_trash_np)) > 1e-4


def test_ismcts_belief_telemetry_v1_compat_and_dynamic_q_scale(tmp_path) -> None:
    torch.set_num_threads(2)

    # 1. v2 model: MCTSDecision.to_dict() preserves all keys + adds opp_beliefs
    model_v2 = PokerAlphaNet()
    cfg_mid = TableConfig(num_seats=4, small_blind=5, big_blind=10)
    table_mid = PokerTable(cfg_mid)
    rng = np.random.default_rng(202)
    table_mid.start_session(
        rng,
        seat_specs=[
            {"name": "Hero", "buyin": 1000},
            {"name": "Opp1", "buyin": 1000},
            {"name": "Opp2", "buyin": 1000},
            {"name": "Opp3", "buyin": 1000},
        ],
    )
    table_mid.start_hand(rng)
    seat = table_mid.current_seat
    legal_amts = table_mid.legal_action_amounts(seat)
    dec_v2 = DeterminizedISMCTS(model_v2, num_determinizations=2, sims_per_det=4).search(
        table_mid, seat, rng, temperature=0.0
    )
    d_v2 = dec_v2.to_dict(legal_amounts=legal_amts, model_stage="TestV2")
    required_keys = {
        "action",
        "action_name",
        "win_prob",
        "value_bb",
        "simulations",
        "determinizations",
        "think_ms",
        "model_stage",
        "actions",
        "opp_beliefs",
    }
    assert required_keys.issubset(d_v2.keys())
    assert len(d_v2["opp_beliefs"]) == 3
    first_b = d_v2["opp_beliefs"][0]
    assert {"seat_idx", "slot", "name", "top_hands", "move_probs"}.issubset(first_b.keys())
    assert {"fold", "call", "raise", "all_in"}.issubset(first_b["move_probs"].keys())

    # 2. v1 legacy checkpoint loading + ISMCTS compatibility
    v1_model = LegacyPokerAlphaNetV1(obs_dim=OBS_DIM_V1, hidden_dim=256, num_blocks=3)
    v1_ckpt = save_checkpoint(v1_model, tmp_path / "legacy_v1.pt", metadata={"stage": "LegacyV1"})
    loaded_v1, meta_v1 = load_checkpoint(v1_ckpt)
    assert isinstance(loaded_v1, LegacyPokerAlphaNetV1)
    assert loaded_v1.obs_dim == OBS_DIM_V1
    assert meta_v1["stage"] == "LegacyV1"

    dec_v1 = DeterminizedISMCTS(loaded_v1, num_determinizations=2, sims_per_det=4).search(
        table_mid, seat, np.random.default_rng(203), temperature=0.0
    )
    assert seat in range(4) and table_mid.legal_action_mask(seat)[dec_v1.action]
    d_v1 = dec_v1.to_dict(legal_amounts=legal_amts, model_stage="LegacyV1")
    assert required_keys.issubset(d_v1.keys())
    assert d_v1["opp_beliefs"] == []

    best_ckpt = Path("checkpoints/best.pt")
    if best_ckpt.exists():
        loaded_best, _ = load_checkpoint(best_ckpt)
        dec_best = DeterminizedISMCTS(loaded_best, num_determinizations=2, sims_per_det=4).search(
            table_mid, seat, np.random.default_rng(204), temperature=0.0
        )
        assert table_mid.legal_action_mask(seat)[dec_best.action]

    # 3. Dynamic Q-scale and valid ISMCTS search across $10 micro, $1K mid, and $3M VIP tables
    q_scales: list[float] = []
    for sb, bb, buyin in ((1, 2, 10), (5, 10, 1000), (5000, 10000, 3000000)):
        t_tier = PokerTable(TableConfig(num_seats=3, small_blind=sb, big_blind=bb))
        r_tier = np.random.default_rng(305)
        t_tier.start_session(
            r_tier,
            seat_specs=[
                {"name": "Hero", "buyin": buyin},
                {"name": "V1", "buyin": buyin},
                {"name": "V2", "buyin": buyin},
            ],
        )
        t_tier.start_hand(r_tier)
        s_tier = t_tier.current_seat
        qs = _compute_q_scale(t_tier, s_tier)
        assert 6.0 <= qs <= 150.0
        q_scales.append(qs)

        dec_tier = DeterminizedISMCTS(model_v2, num_determinizations=2, sims_per_det=4).search(
            t_tier, s_tier, r_tier, temperature=0.0
        )
        mask_tier = t_tier.legal_action_mask(s_tier)
        assert mask_tier[dec_tier.action]
        assert np.isfinite(dec_tier.value_bb)
        assert np.all(np.isfinite(dec_tier.q_values_bb))
        assert np.isclose(dec_tier.mcts_policy.sum(), 1.0, atol=1e-5)

    assert q_scales[0] < q_scales[1] < q_scales[2]
