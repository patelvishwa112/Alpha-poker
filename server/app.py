"""FastAPI backend for AlphaPoker Casino Table, Live Brain Inspector, and Training Lab."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from alphapoker.engine.actions import ACTION_NAMES, ACTION_SHORT_NAMES, NUM_ACTIONS
from alphapoker.engine.table import PokerTable, TableConfig
from alphapoker.mcts.ismcts import DeterminizedISMCTS
from alphapoker.model.network import PokerAlphaNet, load_checkpoint
from alphapoker.training.auditor import audit_model
from alphapoker.training.baselines import BaseAgent, NeuralPolicyAgent
from alphapoker.training.challenges import (
    GamifiedChallenge,
    build_reasoning_summary,
    get_challenge,
    list_challenges,
    make_challenge_agent,
)
from alphapoker.training.simulator import SimulationConfig, run_profit_simulation
from alphapoker.training.trainer import SelfPlayTrainer, TrainConfig

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "checkpoints"
FRONTEND_DIR = ROOT_DIR / "frontend"

FAST_FORWARD_MCTS_HAND_LIMIT = 15

AI_NAMES = [
    "AlphaZero-1",
    "VegasViper",
    "MacauShark",
    "BellagioPro",
    "AriaAce",
    "WynnWolf",
    "MonteCarlo",
    "TajTitan",
]

PERSONA_LABELS: dict[str, str] = {
    "tag": "TAG",
    "lag": "LAG",
    "station": "Station",
    "random": "Random",
    "gto": "GTO Pro",
    "exploitative": "Shark",
}

torch.set_num_threads(4)


class NewGameRequest(BaseModel):
    mode: str = Field(default="play", pattern="^(play|auto|spectate)$")
    auto_category: str = Field(default="npcs", pattern="^(self|npcs|gamified)$")
    challenge_id: str | None = Field(default=None)
    use_challenge_preset: bool = True
    num_sessions: int = Field(default=3, ge=1, le=50)
    games_per_session: int = Field(default=10, ge=1, le=200)
    num_seats: int = Field(default=6, ge=2, le=8)
    small_blind: int = Field(default=1, ge=1, le=500000)
    big_blind: int = Field(default=2, ge=2, le=1000000)
    starting_buyin: int | None = Field(default=None, ge=4, le=10000000)
    min_buyin_bb: int = Field(default=40, ge=5, le=1000000)
    max_buyin_bb: int = Field(default=200, ge=5, le=2000000)
    log_uniform_buyin: bool = False
    stop_loss_pct: float = Field(default=0.75, ge=0.0, le=1.0)
    random_exit_prob: float = Field(default=0.04, ge=0.0, le=0.5)
    rejoin_prob: float = Field(default=0.40, ge=0.0, le=1.0)
    lineup: str = Field(default="mixed")
    use_mcts: bool = True
    mcts_determinizations: int = Field(default=6, ge=1, le=24)
    mcts_sims_per_det: int = Field(default=12, ge=2, le=40)
    seed: int | None = None


class ActionRequest(BaseModel):
    action_id: int = Field(ge=0, le=8)
    custom_raise_to: int | None = None


class FastForwardRequest(BaseModel):
    scope: str = Field(default="session", pattern="^(session|series)$")


class TrainStartRequest(BaseModel):
    stage: str = Field(default="ppo", pattern="^(ppo|mcts)$")
    iterations: int = Field(default=10, ge=1, le=100)
    hands_per_iter: int = Field(default=160, ge=16, le=512)


class AuditRunRequest(BaseModel):
    hands_per_scenario: int = Field(default=60, ge=20, le=300)
    use_mcts: bool = False


class SimStartRequest(BaseModel):
    num_sessions: int = Field(default=12, ge=1, le=60)
    games_per_session: int = Field(default=40, ge=5, le=200)
    num_seats: int = Field(default=6, ge=2, le=8)
    small_blind: int = Field(default=1, ge=1, le=500000)
    big_blind: int = Field(default=2, ge=2, le=1000000)
    hero_buyin: int = Field(default=200, ge=10, le=10000000)
    opp_min_buyin_bb: int = Field(default=40, ge=5, le=1000000)
    opp_max_buyin_bb: int = Field(default=200, ge=5, le=2000000)
    log_uniform_buyin: bool = False
    opponent_mix: str = Field(
        default="realistic_casino",
        pattern="^(realistic_casino|soft_home_game|tough_regulars|pro_high_stakes|all_alphapoker)$",
    )
    stop_loss_pct: float = Field(default=0.75, ge=0.1, le=1.0)
    take_profit_pct: float = Field(default=2.5, ge=0.5, le=20.0)
    random_exit_prob: float = Field(default=0.04, ge=0.0, le=0.5)
    rejoin_prob: float = Field(default=0.45, ge=0.0, le=1.0)
    hero_auto_rebuy: bool = True
    use_mcts: bool = False
    mcts_determinizations: int = Field(default=4, ge=1, le=16)
    mcts_sims_per_det: int = Field(default=10, ge=2, le=32)
    seed: int | None = None


class GameManager:
    """Manages live poker table state, multi-session series, AI agents, coach search, and model reloading."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.rng = np.random.default_rng(int(time.time()) % 100000)
        self.model: PokerAlphaNet = PokerAlphaNet()
        self.model_meta: dict[str, Any] = {"iteration": 0, "total_hands": 0, "elo": 1000.0, "stage": "Untrained"}
        self.checkpoint_name = "untrained"
        self.reload_model()

        self.mode = "play"
        self.auto_category = "npcs"
        self.challenge_id: str | None = None
        self.challenge: GamifiedChallenge | None = None
        self.use_challenge_preset = True
        self.num_sessions = 3
        self.games_per_session = 10
        self.current_session = 1
        self.completed_games_in_session = 0
        self.session_over = False
        self.series_over = False
        self.session_finalized = False
        self._counted_hand_number = 0
        self.starting_buyin = 200
        self.lineup = "mixed"
        self.use_mcts = True
        self.mcts_determinizations = 6
        self.mcts_sims_per_det = 12
        self.table_config = TableConfig()
        self.table = PokerTable(self.table_config)
        self.agents: dict[int, BaseAgent] = {}
        self.seat_roles: dict[int, str] = {}
        self.seat_role_labels: dict[int, str] = {}
        self.seat_rebuys: dict[int, int] = {}
        self.seat_hands_won: dict[int, int] = {}
        self.seat_player_ids: dict[int, int] = {}
        self.session_opponent_pnl: dict[tuple[int, str, str], int] = {}
        self.series_opponent_pnl: dict[tuple[int, str, str], int] = {}
        self.session_history: list[dict[str, Any]] = []
        self.last_model_thought: dict[str, Any] | None = None
        self.last_actor_thought: dict[str, Any] | None = None
        self.last_ai_thought: dict[str, Any] | None = None
        self.fast_forward_mode: str | None = None
        self.new_game(NewGameRequest())

    def reload_model(self) -> None:
        best_p = CKPT_DIR / "best.pt"
        latest_p = CKPT_DIR / "latest.pt"
        target = best_p if best_p.exists() else (latest_p if latest_p.exists() else None)
        if target is not None:
            model, meta = load_checkpoint(target, device="cpu")
            self.model = model
            self.model_meta = meta
            self.checkpoint_name = target.name
        else:
            self.model = PokerAlphaNet()
            self.model.eval()
            self.checkpoint_name = "fresh_init"

    def _is_play(self) -> bool:
        return self.mode == "play"

    def _model_seat_idx(self) -> int:
        return 1 if self._is_play() else 0

    def _protected_seats(self) -> tuple[int, ...]:
        return (0, 1) if self._is_play() else (0,)

    def _make_agent(self, kind: str, seat_idx: int, name: str | None = None) -> BaseAgent:
        if kind == "alphapoker":
            return NeuralPolicyAgent(
                model=self.model,
                name=name or "AlphaPoker AI",
                use_mcts=self.use_mcts,
                num_determinizations=self.mcts_determinizations,
                sims_per_det=self.mcts_sims_per_det,
                temperature=0.55,
            )
        return make_challenge_agent(kind, model=self.model, name=name)

    def _lineup_npc_kind(self, seat_idx: int, offset_start: int) -> str:
        if self.lineup == "alphapoker_only":
            return "alphapoker"
        if self.lineup == "tag_lag":
            return "tag" if (seat_idx - offset_start) % 2 == 0 else "lag"
        if self.lineup == "random_stations":
            return "random" if (seat_idx - offset_start) % 2 == 0 else "station"
        if self.lineup == "pro_sharks":
            sharks = ("gto", "exploitative", "tag")
            return sharks[(seat_idx - offset_start) % len(sharks)]
        if self._is_play():
            cycle = ("tag", "station", "lag", "alphapoker", "random", "gto")
        else:
            cycle = ("tag", "station", "lag", "gto", "exploitative", "random", "tag")
        return cycle[(seat_idx - offset_start) % len(cycle)]

    def _seat_blueprint(self, seat_idx: int) -> tuple[str, str, str, str, int | None]:
        """Return (kind, name, role, role_label, buyin) for seat_idx."""
        if self._is_play():
            if seat_idx == 0:
                return ("human", "You (User)", "user", "You", self.starting_buyin)
            if seat_idx == 1:
                return ("alphapoker", "AlphaPoker AI", "model", "AlphaPoker AI", self.starting_buyin)
            kind = self._lineup_npc_kind(seat_idx, offset_start=2)
            if kind == "alphapoker":
                name = f"{AI_NAMES[seat_idx % len(AI_NAMES)]} (AI)"
                return (kind, name, "model", "AI Clone", None)
            persona = PERSONA_LABELS.get(kind, kind.upper())
            name = f"{AI_NAMES[seat_idx % len(AI_NAMES)]} ({persona})"
            return (kind, name, "npc", f"NPC · {persona}", None)

        # Auto / Spectate mode
        if seat_idx == 0:
            return ("alphapoker", "AlphaPoker AI", "model", "AlphaPoker AI", self.starting_buyin)
        if self.auto_category == "self":
            name = f"{AI_NAMES[seat_idx % len(AI_NAMES)]} (AI)"
            return ("alphapoker", name, "model", "AI Clone", self.starting_buyin)
        if self.auto_category == "gamified" and self.challenge is not None:
            opps = self.challenge.opponents
            opp = opps[(seat_idx - 1) % len(opps)]
            kind = opp["kind"]
            name = opp["name"]
            if kind == "alphapoker":
                return (kind, name, "model", "AI Clone", None)
            return (kind, name, "gamified", f"Boss · {self.challenge.name}", None)

        kind = self._lineup_npc_kind(seat_idx, offset_start=1)
        if kind == "alphapoker":
            name = f"{AI_NAMES[seat_idx % len(AI_NAMES)]} (AI)"
            return (kind, name, "model", "AI Clone", None)
        persona = PERSONA_LABELS.get(kind, kind.upper())
        name = f"{AI_NAMES[seat_idx % len(AI_NAMES)]} ({persona})"
        return (kind, name, "npc", f"NPC · {persona}", None)

    def _start_session_table_locked(self, button_offset: int = 0) -> None:
        self.table = PokerTable(self.table_config)
        self.agents = {}
        self.seat_roles = {}
        self.seat_role_labels = {}
        self.seat_rebuys = {}
        self.seat_player_ids = {}
        self.session_opponent_pnl = {}
        self.completed_games_in_session = 0
        self.session_over = False
        self.session_finalized = False
        self._counted_hand_number = 0
        self.last_model_thought = None
        self.last_actor_thought = None
        self.last_ai_thought = None

        seat_specs: list[dict[str, Any]] = []
        for i in range(self.table_config.num_seats):
            kind, name, role, role_label, buyin = self._seat_blueprint(i)
            spec: dict[str, Any] = {"name": name, "agent_type": kind}
            if buyin is not None:
                spec["buyin"] = buyin
            seat_specs.append(spec)
            self.seat_roles[i] = role
            self.seat_role_labels[i] = role_label
            self.seat_rebuys[i] = 0
            if kind != "human":
                self.agents[i] = self._make_agent(kind, i, name=name)

        self.table.start_session(self.rng, seat_specs=seat_specs)
        for s in self.table.seats:
            if s.occupied:
                self.seat_player_ids[s.seat_idx] = s.player_id

        if button_offset > 0:
            elig = self.table.eligible_seats()
            if elig:
                self.table.button_seat = (elig[0] + button_offset - 1) % self.table_config.num_seats

        self.table.start_hand(self.rng)
        self._on_hand_maybe_finished()

    def new_game(self, req: NewGameRequest) -> dict[str, Any]:
        with self.lock:
            if req.seed is not None:
                self.rng = np.random.default_rng(req.seed)

            self.mode = req.mode
            self.num_sessions = req.num_sessions
            self.games_per_session = req.games_per_session
            self.lineup = req.lineup
            self.use_mcts = req.use_mcts
            self.mcts_determinizations = req.mcts_determinizations
            self.mcts_sims_per_det = req.mcts_sims_per_det
            self.fast_forward_mode = None

            challenge: GamifiedChallenge | None = None
            if self.mode == "play":
                self.auto_category = "npcs"
                self.use_challenge_preset = False
                self.challenge_id = None
                self.challenge = None
            else:
                self.auto_category = req.auto_category
                self.use_challenge_preset = req.use_challenge_preset
                if req.auto_category == "gamified":
                    try:
                        challenge = get_challenge(req.challenge_id or "all_in_bandit")
                    except KeyError as exc:
                        raise HTTPException(status_code=400, detail=str(exc)) from exc
                    self.challenge_id = challenge.id
                else:
                    self.challenge_id = None
                self.challenge = challenge

            big_blind = max(req.small_blind * 2, req.big_blind)
            if req.starting_buyin is not None:
                self.starting_buyin = max(big_blind * 2, int(req.starting_buyin))
            elif challenge is not None and req.use_challenge_preset:
                self.starting_buyin = max(big_blind * 2, int(challenge.default_buyin_bb) * big_blind)
            else:
                self.starting_buyin = max(big_blind * 2, 100 * big_blind)

            stop_loss_pct = float(req.stop_loss_pct)
            random_exit_prob = float(req.random_exit_prob)
            log_uniform_buyin = bool(req.log_uniform_buyin)
            min_buyin_bb = int(req.min_buyin_bb)
            max_buyin_bb = max(min_buyin_bb, int(req.max_buyin_bb))
            take_profit_pct = 2.5
            rejoin_prob = float(req.rejoin_prob)

            if challenge is not None and req.use_challenge_preset:
                ov = challenge.table_overrides
                stop_loss_pct = float(ov.get("stop_loss_pct", stop_loss_pct))
                random_exit_prob = float(ov.get("random_exit_prob", random_exit_prob))
                log_uniform_buyin = bool(ov.get("log_uniform_buyin", log_uniform_buyin))
                min_buyin_bb = int(ov.get("min_buyin_bb", min_buyin_bb))
                max_buyin_bb = max(min_buyin_bb, int(ov.get("max_buyin_bb", max_buyin_bb)))
                take_profit_pct = float(ov.get("take_profit_pct", take_profit_pct))
                rejoin_prob = float(ov.get("rejoin_prob", rejoin_prob))

            self.table_config = TableConfig(
                num_seats=req.num_seats,
                small_blind=req.small_blind,
                big_blind=big_blind,
                min_buyin_bb=min_buyin_bb,
                max_buyin_bb=max_buyin_bb,
                log_uniform_buyin=log_uniform_buyin,
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                random_exit_prob=random_exit_prob,
                rejoin_prob=rejoin_prob,
            )

            self.current_session = 1
            self.series_over = False
            self.session_history = []
            self.series_opponent_pnl = {}
            self.seat_hands_won = {i: 0 for i in range(req.num_seats)}
            self._start_session_table_locked(button_offset=0)
            return self._serialize(xray=self.mode in ("auto", "spectate"))

    def _on_hand_maybe_finished(self) -> None:
        if not self.table.hand_over:
            return
        if self.table.hand_number <= self._counted_hand_number:
            return
        self._counted_hand_number = self.table.hand_number
        self.completed_games_in_session += 1
        for s in self.table.seats:
            if s.occupied and s.hand_delta > 0:
                self.seat_hands_won[s.seat_idx] = self.seat_hands_won.get(s.seat_idx, 0) + 1
        if self.completed_games_in_session >= self.games_per_session:
            self._finalize_session()

    def _finalize_session(self) -> None:
        if self.session_finalized:
            return
        self.session_finalized = True
        self.session_over = True

        protect = set(self._protected_seats())
        for s in self.table.seats:
            if s.occupied and s.seat_idx not in protect:
                opp_key = (s.seat_idx, s.name, self.seat_roles.get(s.seat_idx, "npc"))
                realized = int(s.stack - s.buyin)
                self.session_opponent_pnl[opp_key] = self.session_opponent_pnl.get(opp_key, 0) + realized
                self.series_opponent_pnl[opp_key] = self.series_opponent_pnl.get(opp_key, 0) + realized

        if self.session_opponent_pnl:
            top_key, top_opp_pnl = max(self.session_opponent_pnl.items(), key=lambda kv: kv[1])
            top_opp_name = top_key[1]
        else:
            top_opp_name, top_opp_pnl = "Opponents", 0

        bb = float(max(1, self.table.config.big_blind))
        model_idx = self._model_seat_idx()
        model_seat = self.table.seats[model_idx]
        model_start = int(model_seat.buyin)
        model_end = int(model_seat.stack)
        model_rebuys = int(self.seat_rebuys.get(model_idx, 0))
        model_pnl = model_end - model_start
        model_pnl_bb = round(model_pnl / bb, 2)

        if self._is_play():
            user_seat = self.table.seats[0]
            user_start = int(user_seat.buyin)
            user_end = int(user_seat.stack)
            user_rebuys = int(self.seat_rebuys.get(0, 0))
            user_pnl = user_end - user_start
            user_pnl_bb = round(user_pnl / bb, 2)
            if user_pnl > model_pnl:
                sess_winner = "user"
                sess_winner_label = "You Win Session!"
            elif model_pnl > user_pnl:
                sess_winner = "model"
                sess_winner_label = "AlphaPoker AI Wins Session!"
            else:
                sess_winner = "tie"
                sess_winner_label = "Session Tie"
        else:
            user_start = 0
            user_end = 0
            user_rebuys = 0
            user_pnl = 0
            user_pnl_bb = 0.0
            if model_pnl > top_opp_pnl:
                sess_winner = "model"
                sess_winner_label = "AlphaPoker AI Wins Session!"
            elif top_opp_pnl > model_pnl:
                sess_winner = "opponent"
                sess_winner_label = f"{top_opp_name} Wins Session!"
            else:
                sess_winner = "tie"
                sess_winner_label = "Session Tie"

        self.session_history.append(
            {
                "session": self.current_session,
                "games_played": self.completed_games_in_session,
                "user_start_budget": user_start,
                "user_end_stack": user_end,
                "user_rebuys": user_rebuys,
                "user_pnl_usd": user_pnl,
                "user_pnl_bb": user_pnl_bb,
                "model_start_budget": model_start,
                "model_end_stack": model_end,
                "model_rebuys": model_rebuys,
                "model_pnl_usd": model_pnl,
                "model_pnl_bb": model_pnl_bb,
                "top_opponent_name": top_opp_name,
                "top_opponent_pnl_usd": int(top_opp_pnl),
                "session_winner": sess_winner,
                "session_winner_label": sess_winner_label,
            }
        )

        if self.current_session >= self.num_sessions:
            self.series_over = True

    def _advance_single_hand_locked(self, clear_thoughts: bool = True) -> None:
        protect = self._protected_seats()
        protect_set = set(protect)

        pre_snapshot = {
            s.seat_idx: (
                s.player_id,
                s.name,
                self.seat_roles.get(s.seat_idx, "npc"),
                s.buyin,
                s.stack,
            )
            for s in self.table.seats
            if s.occupied and s.seat_idx not in protect_set
        }

        # Exact protected-seat rebuy before lifecycle so table._random_buyin is never invoked
        for idx in protect:
            s = self.table.seats[idx]
            if s.occupied and s.stack < self.table.config.big_blind:
                s.stack += self.starting_buyin
                s.buyin += self.starting_buyin
                self.seat_rebuys[idx] = self.seat_rebuys.get(idx, 0) + 1
                self.table.event_log.append(f"{s.name} rebought ${self.starting_buyin}")

        self.table.apply_between_hand_lifecycle(self.rng, protect_seats=protect)

        for idx, (old_pid, old_name, old_role, old_buyin, old_stack) in pre_snapshot.items():
            cur = self.table.seats[idx]
            if (not cur.occupied) or (cur.player_id != old_pid):
                opp_key = (idx, old_name, old_role)
                realized = int(old_stack - old_buyin)
                self.session_opponent_pnl[opp_key] = self.session_opponent_pnl.get(opp_key, 0) + realized
                self.series_opponent_pnl[opp_key] = self.series_opponent_pnl.get(opp_key, 0) + realized

        for s in self.table.seats:
            if not s.occupied:
                self.agents.pop(s.seat_idx, None)
                self.seat_roles.pop(s.seat_idx, None)
                self.seat_role_labels.pop(s.seat_idx, None)
                self.seat_player_ids.pop(s.seat_idx, None)
                continue
            if s.seat_idx not in protect_set and (
                s.stats.hands_played == 0 or s.player_id != self.seat_player_ids.get(s.seat_idx)
            ):
                kind, name, role, role_label, _ = self._seat_blueprint(s.seat_idx)
                s.agent_type = kind
                s.name = name
                self.agents[s.seat_idx] = self._make_agent(kind, s.seat_idx, name=name)
                self.seat_roles[s.seat_idx] = role
                self.seat_role_labels[s.seat_idx] = role_label
                self.seat_rebuys[s.seat_idx] = 0
                self.seat_player_ids[s.seat_idx] = s.player_id

        self.table.start_hand(self.rng)
        if clear_thoughts:
            self.last_model_thought = None
            self.last_actor_thought = None
            self.last_ai_thought = None
        self._on_hand_maybe_finished()

    def _build_series_summary(self) -> dict[str, Any]:
        bb = float(max(1, self.table.config.big_blind))
        model_idx = self._model_seat_idx()
        model_seat = self.table.seats[model_idx]

        if self.session_finalized:
            model_start = sum(int(h["model_start_budget"]) for h in self.session_history)
            model_current = sum(int(h["model_end_stack"]) for h in self.session_history)
        else:
            model_start = sum(int(h["model_start_budget"]) for h in self.session_history) + int(model_seat.buyin)
            model_current = sum(int(h["model_end_stack"]) for h in self.session_history) + int(model_seat.stack)

        model_net = model_current - model_start
        model_summary = {
            "starting_budget": model_start,
            "current_budget": model_current,
            "net_pnl_usd": model_net,
            "net_pnl_bb": round(model_net / bb, 2),
            "roi_pct": round(100.0 * model_net / float(max(1, model_start)), 2),
            "rebuys": sum(int(h["model_rebuys"]) for h in self.session_history)
            + (0 if self.session_finalized else int(self.seat_rebuys.get(model_idx, 0))),
            "hands_won": int(self.seat_hands_won.get(model_idx, 0)),
        }

        user_summary: dict[str, Any] | None = None
        user_net = 0
        if self._is_play():
            user_seat = self.table.seats[0]
            if self.session_finalized:
                user_start = sum(int(h["user_start_budget"]) for h in self.session_history)
                user_current = sum(int(h["user_end_stack"]) for h in self.session_history)
            else:
                user_start = sum(int(h["user_start_budget"]) for h in self.session_history) + int(user_seat.buyin)
                user_current = sum(int(h["user_end_stack"]) for h in self.session_history) + int(user_seat.stack)
            user_net = user_current - user_start
            user_summary = {
                "starting_budget": user_start,
                "current_budget": user_current,
                "net_pnl_usd": user_net,
                "net_pnl_bb": round(user_net / bb, 2),
                "roi_pct": round(100.0 * user_net / float(max(1, user_start)), 2),
                "rebuys": sum(int(h["user_rebuys"]) for h in self.session_history)
                + (0 if self.session_finalized else int(self.seat_rebuys.get(0, 0))),
                "hands_won": int(self.seat_hands_won.get(0, 0)),
            }

        live_series_opp = dict(self.series_opponent_pnl)
        if not self.session_finalized:
            protect = set(self._protected_seats())
            for s in self.table.seats:
                if s.occupied and s.seat_idx not in protect:
                    opp_key = (s.seat_idx, s.name, self.seat_roles.get(s.seat_idx, "npc"))
                    live_series_opp[opp_key] = live_series_opp.get(opp_key, 0) + int(s.stack - s.buyin)

        if live_series_opp:
            top_key, top_opp_pnl = max(live_series_opp.items(), key=lambda kv: kv[1])
            top_opp_name = top_key[1]
        else:
            top_opp_name, top_opp_pnl = "Opponents", 0

        if self._is_play():
            if user_net > model_net:
                leader = "user"
                leader_label = "You Lead"
                overall_label = "You Win Overall!"
            elif model_net > user_net:
                leader = "model"
                leader_label = "AlphaPoker AI Leads"
                overall_label = "AlphaPoker AI Wins Overall!"
            else:
                leader = "tie"
                leader_label = "Tied"
                overall_label = "Overall Tie"
        else:
            if model_net > top_opp_pnl:
                leader = "model"
                leader_label = "AlphaPoker AI Leads"
                overall_label = "AlphaPoker AI Wins Overall!"
            elif top_opp_pnl > model_net:
                leader = "opponent"
                leader_label = f"{top_opp_name} Leads"
                overall_label = f"{top_opp_name} Wins Overall!"
            else:
                leader = "tie"
                leader_label = "Tied"
                overall_label = "Overall Tie"

        total_games_completed = sum(int(h["games_played"]) for h in self.session_history) + (
            0 if self.session_finalized else self.completed_games_in_session
        )

        return {
            "mode": self.mode,
            "auto_category": self.auto_category,
            "challenge_id": self.challenge_id,
            "challenge_name": self.challenge.name if self.challenge else None,
            "num_sessions": self.num_sessions,
            "games_per_session": self.games_per_session,
            "current_session": self.current_session,
            "completed_games_in_session": self.completed_games_in_session,
            "total_games_completed": total_games_completed,
            "total_games_target": self.num_sessions * self.games_per_session,
            "session_over": self.session_over,
            "series_over": self.series_over,
            "starting_buyin": self.starting_buyin,
            "big_blind": self.table.config.big_blind,
            "small_blind": self.table.config.small_blind,
            "user": user_summary,
            "model": model_summary,
            "top_opponent_name": top_opp_name,
            "top_opponent_pnl_usd": int(top_opp_pnl),
            "top_opponent": {
                "name": top_opp_name,
                "net_pnl_usd": int(top_opp_pnl),
                "net_pnl_bb": round(top_opp_pnl / bb, 2),
            },
            "leader": leader,
            "leader_label": leader_label,
            "session_winner": (
                self.session_history[-1]["session_winner"]
                if self.session_over and self.session_history
                else None
            ),
            "series_winner": leader if self.series_over else None,
            "series_winner_label": overall_label if self.series_over else None,
            "winner_label": overall_label if self.series_over else None,
            "session_history": list(self.session_history),
            "sessions": list(self.session_history),
        }

    def _serialize(self, xray: bool = False) -> dict[str, Any]:
        viewer = 0
        effective_xray = xray or (self.mode == "spectate")
        state = self.table.to_dict(viewer_seat=viewer, xray=effective_xray)

        for seat_dict in state["seats"]:
            idx = int(seat_dict["seat_idx"])
            if seat_dict["occupied"]:
                seat_dict["role"] = self.seat_roles.get(idx, "npc")
                seat_dict["role_label"] = self.seat_role_labels.get(idx, "NPC")
                seat_dict["rebuys"] = int(self.seat_rebuys.get(idx, 0))
            else:
                seat_dict["role"] = None
                seat_dict["role_label"] = ""
                seat_dict["rebuys"] = 0

        legal_amounts = (
            self.table.legal_action_amounts(self.table.current_seat)
            if not self.table.hand_over and self.table.current_seat >= 0
            else {}
        )
        legal_actions_detail = [
            {
                "action_id": aid,
                "name": ACTION_NAMES[aid],
                "short_name": ACTION_SHORT_NAMES[aid],
                "legal": aid in legal_amounts,
                "amount": int(legal_amounts[aid]) if aid in legal_amounts else None,
            }
            for aid in range(NUM_ACTIONS)
        ]

        state["mode"] = self.mode
        state["auto_category"] = self.auto_category
        state["challenge_id"] = self.challenge_id
        state["challenge_name"] = self.challenge.name if self.challenge else None
        state["lineup"] = self.lineup
        state["use_mcts"] = self.use_mcts
        state["waiting_for_human"] = (
            self._is_play()
            and (not self.table.hand_over)
            and (not self.session_over)
            and (self.table.current_seat == 0)
        )
        state["legal_actions_detail"] = legal_actions_detail
        state["last_model_thought"] = self.last_model_thought
        state["last_actor_thought"] = self.last_actor_thought
        state["last_ai_thought"] = self.last_model_thought or self.last_actor_thought
        state["model_stage"] = str(self.model_meta.get("stage", "AlphaPoker"))
        state["fast_forward_mode"] = self.fast_forward_mode
        state["series_summary"] = self._build_series_summary()
        return state

    def get_state(self, xray: bool = False) -> dict[str, Any]:
        with self.lock:
            return self._serialize(xray=xray)

    def human_action(self, req: ActionRequest, xray: bool = False) -> dict[str, Any]:
        with self.lock:
            if not self._is_play():
                raise HTTPException(status_code=400, detail="Human action only allowed in play mode")
            if self.session_over or self.series_over:
                raise HTTPException(status_code=400, detail="Session is already complete")
            if self.table.hand_over or self.table.current_seat != 0:
                raise HTTPException(status_code=400, detail="Not human player's turn")
            try:
                self.table.step(req.action_id, custom_raise_to=req.custom_raise_to, record_log=True)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            self._on_hand_maybe_finished()
            return self._serialize(xray=xray)

    def _run_one_ai_move_locked(self, record_thought: bool = True) -> None:
        seat = self.table.current_seat
        agent = self.agents.get(seat)
        if agent is None:
            agent = self._make_agent("alphapoker", seat)
            self.agents[seat] = agent

        legal_amounts = self.table.legal_action_amounts(seat)
        decision = agent.decide(self.table, seat, self.rng)

        if record_thought:
            stage_label = str(self.model_meta.get("stage", "AlphaPoker"))
            seat_obj = self.table.seats[seat]
            role = self.seat_roles.get(seat, "npc")
            role_label = self.seat_role_labels.get(seat, "NPC")
            thought = decision.to_dict(legal_amounts=legal_amounts, model_stage=stage_label)
            thought["seat_idx"] = seat
            thought["player_name"] = seat_obj.name
            thought["role"] = role
            thought["role_label"] = role_label
            thought["agent_type"] = seat_obj.agent_type
            thought["reasoning_summary"] = build_reasoning_summary(
                thought,
                actor_name=seat_obj.name,
                role=role,
                agent_type=seat_obj.agent_type,
            )
            self.last_actor_thought = thought
            if role == "model":
                self.last_model_thought = thought
            self.last_ai_thought = self.last_model_thought or self.last_actor_thought

        self.table.step(decision.action, record_log=True)
        self._on_hand_maybe_finished()

    def step_ai(self, xray: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.table.hand_over or self.session_over or self.series_over:
                return self._serialize(xray=xray)
            seat = self.table.current_seat
            if self._is_play() and seat == 0:
                return self._serialize(xray=xray)
            self._run_one_ai_move_locked(record_thought=True)
            return self._serialize(xray=xray)

    def next_hand(self, xray: bool = False, auto_advance: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.series_over:
                raise HTTPException(status_code=400, detail="Series already complete")
            if self.session_over:
                if auto_advance:
                    self.current_session += 1
                    self._start_session_table_locked(button_offset=self.current_session - 1)
                    return self._serialize(xray=xray)
                raise HTTPException(status_code=400, detail="Session complete; call /api/game/next_session")

            self._advance_single_hand_locked(clear_thoughts=True)
            return self._serialize(xray=xray)

    def next_session(self, xray: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.series_over or self.current_session >= self.num_sessions:
                raise HTTPException(status_code=400, detail="Series already complete")
            if not self.session_over:
                raise HTTPException(status_code=400, detail="Current session is not yet complete")

            self.current_session += 1
            self._start_session_table_locked(button_offset=self.current_session - 1)
            return self._serialize(xray=xray)

    def fast_forward(self, req: FastForwardRequest, xray: bool = False) -> dict[str, Any]:
        with self.lock:
            if self._is_play():
                raise HTTPException(status_code=400, detail="Fast-forward is only allowed in auto or spectate mode")
            if self.series_over:
                raise HTTPException(status_code=400, detail="Series already complete")
            if self.session_over and req.scope == "session":
                raise HTTPException(status_code=400, detail="Session complete; call /api/game/next_session")

            if self.session_over and req.scope == "series" and self.current_session < self.num_sessions:
                self.current_session += 1
                self._start_session_table_locked(button_offset=self.current_session - 1)

            if req.scope == "session":
                remaining_hands = max(0, self.games_per_session - self.completed_games_in_session)
            else:
                remaining_hands = (
                    (self.num_sessions - self.current_session) * self.games_per_session
                    + max(0, self.games_per_session - self.completed_games_in_session)
                )

            if not self.use_mcts:
                ff_mode = "neural"
            elif remaining_hands <= FAST_FORWARD_MCTS_HAND_LIMIT:
                ff_mode = "mcts_full"
            else:
                ff_mode = "hybrid_neural_bulk"
            self.fast_forward_mode = ff_mode

            def _total_remaining_hands() -> int:
                if req.scope == "session":
                    return max(0, self.games_per_session - self.completed_games_in_session)
                return (
                    (self.num_sessions - self.current_session) * self.games_per_session
                    + max(0, self.games_per_session - self.completed_games_in_session)
                )

            def _swap_to_fast_agents() -> None:
                for s_idx, ag in list(self.agents.items()):
                    if isinstance(ag, NeuralPolicyAgent) and ag.use_mcts:
                        self.agents[s_idx] = NeuralPolicyAgent(
                            model=self.model,
                            name=ag.name,
                            use_mcts=False,
                            temperature=0.55,
                        )

            def _restore_mcts_agents() -> None:
                for s_idx, s in enumerate(self.table.seats):
                    if s.occupied and s.agent_type in ("alphapoker", "hydra_mcts"):
                        self.agents[s_idx] = self._make_agent(s.agent_type, s_idx, name=s.name)

            saved_model_thought: dict[str, Any] | None = self.last_model_thought

            while True:
                if req.scope == "session" and self.session_over:
                    break
                if req.scope == "series" and self.series_over:
                    break

                if self.session_over and req.scope == "series" and self.current_session < self.num_sessions:
                    if self.last_model_thought is not None:
                        saved_model_thought = self.last_model_thought
                    self.current_session += 1
                    self._start_session_table_locked(button_offset=self.current_session - 1)
                    continue

                rem_now = _total_remaining_hands()
                is_final_hand = rem_now <= 1
                missing_mcts_thought = (
                    self.last_model_thought is None
                    or (self.use_mcts and int(self.last_model_thought.get("determinizations", 0) or 0) == 0)
                )
                need_mcts_here = is_final_hand or (rem_now <= 5 and missing_mcts_thought)
                if ff_mode == "hybrid_neural_bulk":
                    if need_mcts_here:
                        _restore_mcts_agents()
                    else:
                        _swap_to_fast_agents()

                safety_steps = 0
                while not self.table.hand_over and safety_steps < 256:
                    record_here = is_final_hand or (
                        rem_now <= 5
                        and self.seat_roles.get(self.table.current_seat) == "model"
                        and (
                            self.last_model_thought is None
                            or (self.use_mcts and int(self.last_model_thought.get("determinizations", 0) or 0) == 0)
                        )
                    )
                    self._run_one_ai_move_locked(record_thought=record_here)
                    if self.last_model_thought is not None:
                        saved_model_thought = self.last_model_thought
                    safety_steps += 1
                self._on_hand_maybe_finished()

                if req.scope == "session" and self.session_over:
                    break
                if req.scope == "series" and self.series_over:
                    break

                if not self.session_over:
                    self._advance_single_hand_locked(clear_thoughts=False)

            if self.last_model_thought is None and saved_model_thought is not None:
                self.last_model_thought = saved_model_thought
                self.last_ai_thought = self.last_model_thought

            return self._serialize(xray=xray)

    def coach(self) -> dict[str, Any]:
        with self.lock:
            if self.table.hand_over or self.table.current_seat < 0:
                raise HTTPException(status_code=400, detail="Hand is already over")
            seat = self.table.current_seat
            legal_amounts = self.table.legal_action_amounts(seat)
            mcts = DeterminizedISMCTS(
                model=self.model,
                num_determinizations=max(6, self.mcts_determinizations),
                sims_per_det=max(14, self.mcts_sims_per_det),
                dirichlet_eps=0.0,
            )
            decision = mcts.search(self.table, seat, self.rng, temperature=0.0)
            seat_obj = self.table.seats[seat]
            role = self.seat_roles.get(seat, "user")
            thought = decision.to_dict(
                legal_amounts=legal_amounts,
                model_stage=str(self.model_meta.get("stage", "AlphaPoker Coach")),
            )
            thought["seat_idx"] = seat
            thought["player_name"] = f"Coach ({seat_obj.name})"
            thought["role"] = role
            thought["role_label"] = self.seat_role_labels.get(seat, "Coach")
            thought["agent_type"] = seat_obj.agent_type
            thought["is_coach"] = True
            thought["reasoning_summary"] = build_reasoning_summary(
                thought,
                actor_name=f"AlphaPoker Coach ({seat_obj.name})",
                role="model",
                agent_type="alphapoker",
            )
            self.last_model_thought = thought
            self.last_ai_thought = thought
            return thought


class TrainingManager:
    """Manages incremental live self-play training in a background thread."""

    def __init__(self, game_manager: GameManager) -> None:
        self.gm = game_manager
        self.lock = threading.Lock()
        self.running = False
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.stage = "idle"
        self.completed_iters = 0
        self.target_iters = 0
        self.last_row: dict[str, Any] | None = None
        self.error: str | None = None

    def start(self, req: TrainStartRequest) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise HTTPException(status_code=409, detail="Training already running")
            self.running = True
            self.stop_event.clear()
            self.stage = req.stage
            self.completed_iters = 0
            self.target_iters = req.iterations
            self.error = None

            def _worker() -> None:
                try:
                    best_p = CKPT_DIR / "best.pt"
                    latest_p = CKPT_DIR / "latest.pt"
                    if latest_p.exists():
                        m, _ = load_checkpoint(latest_p, device="cpu")
                    elif best_p.exists():
                        m, _ = load_checkpoint(best_p, device="cpu")
                    else:
                        m = PokerAlphaNet()

                    cfg = TrainConfig(
                        ppo_iters=req.iterations if req.stage == "ppo" else 0,
                        hands_per_iter=req.hands_per_iter,
                        num_parallel_envs=32,
                        mcts_iters=req.iterations if req.stage == "mcts" else 0,
                        mcts_hands_per_iter=min(24, req.hands_per_iter),
                        eval_every=max(2, req.iterations),
                        eval_hands=120,
                        checkpoint_dir=str(CKPT_DIR),
                        device="cpu",
                    )
                    trainer = SelfPlayTrainer(model=m, config=cfg, checkpoint_dir=CKPT_DIR)

                    def _cb(row: dict[str, Any]) -> None:
                        self.completed_iters += 1
                        self.last_row = row

                    if req.stage == "ppo":
                        trainer.run_ppo_steps(req.iterations, stop_event=self.stop_event, progress_cb=_cb)
                    else:
                        trainer.run_mcts_steps(req.iterations, stop_event=self.stop_event, progress_cb=_cb)

                    with self.gm.lock:
                        self.gm.reload_model()
                except Exception as exc:
                    self.error = str(exc)
                finally:
                    self.running = False
                    self.stage = "idle"

            self.thread = threading.Thread(target=_worker, daemon=True)
            self.thread.start()
            return self.status()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "stage": self.stage,
            "completed_iters": self.completed_iters,
            "target_iters": self.target_iters,
            "last_row": self.last_row,
            "error": self.error,
        }


class SimulationManager:
    """Manages background multi-session real-life profit simulations with live streaming."""

    def __init__(self, game_manager: GameManager) -> None:
        self.gm = game_manager
        self.lock = threading.Lock()
        self.running = False
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.config: dict[str, Any] | None = None
        self.seed: int | None = None
        self.summary: dict[str, Any] | None = None
        self.sessions: list[dict[str, Any]] = []
        self.bankroll_curve: list[dict[str, Any]] = []
        self.session_games_map: dict[int, list[dict[str, Any]]] = {}
        self.error: str | None = None

    def start(self, req: SimStartRequest) -> dict[str, Any]:
        with self.lock:
            if self.running:
                raise HTTPException(status_code=409, detail="Simulation already running")
            self.running = True
            self.stop_event.clear()
            self.error = None
            self.sessions = []
            self.bankroll_curve = []
            self.session_games_map = {}
            self.summary = None

            sim_cfg = SimulationConfig(
                num_sessions=req.num_sessions,
                games_per_session=req.games_per_session,
                num_seats=req.num_seats,
                small_blind=req.small_blind,
                big_blind=max(req.small_blind * 2, req.big_blind),
                hero_buyin=req.hero_buyin,
                opp_min_buyin_bb=req.opp_min_buyin_bb,
                opp_max_buyin_bb=max(req.opp_min_buyin_bb, req.opp_max_buyin_bb),
                log_uniform_buyin=req.log_uniform_buyin,
                opponent_mix=req.opponent_mix,
                stop_loss_pct=req.stop_loss_pct,
                take_profit_pct=req.take_profit_pct,
                random_exit_prob=req.random_exit_prob,
                rejoin_prob=req.rejoin_prob,
                hero_auto_rebuy=req.hero_auto_rebuy,
                use_mcts=req.use_mcts,
                mcts_determinizations=req.mcts_determinizations,
                mcts_sims_per_det=req.mcts_sims_per_det,
                seed=req.seed,
            )
            self.config = req.model_dump()

            with self.gm.lock:
                model = self.gm.model

            def _progress(snap: dict[str, Any]) -> None:
                with self.lock:
                    self.summary = snap["summary"]
                    self.sessions = snap["sessions"]
                    self.bankroll_curve = snap["bankroll_curve"]
                    self.session_games_map = dict(snap["session_games_map"])

            def _worker() -> None:
                try:
                    res = run_profit_simulation(
                        model=model,
                        cfg=sim_cfg,
                        stop_event=self.stop_event,
                        progress_cb=_progress,
                    )
                    with self.lock:
                        self.seed = res["seed"]
                        self.config = res["config"]
                        self.summary = res["summary"]
                        self.sessions = res["sessions"]
                        self.bankroll_curve = res["bankroll_curve"]
                        self.session_games_map = dict(res["session_games_map"])
                except Exception as exc:
                    with self.lock:
                        self.error = str(exc)
                finally:
                    with self.lock:
                        self.running = False

            self.thread = threading.Thread(target=_worker, daemon=True)
            self.thread.start()
            return self._snapshot()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        with self.lock:
            return self._snapshot()

    def status(self) -> dict[str, Any]:
        with self.lock:
            return self._snapshot()

    def get_session_games(self, session_num: int) -> dict[str, Any]:
        with self.lock:
            games = self.session_games_map.get(session_num)
            if games is None:
                raise HTTPException(status_code=404, detail=f"Session {session_num} not found")
            sess_meta = next((s for s in self.sessions if s["session"] == session_num), None)
            return {"session": sess_meta, "games": games}

    def _snapshot(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "seed": self.seed,
            "config": self.config,
            "summary": self.summary,
            "sessions": self.sessions,
            "bankroll_curve": self.bankroll_curve,
            "error": self.error,
        }


app = FastAPI(title="AlphaPoker Casino & Self-Play Lab")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

game_manager = GameManager()
training_manager = TrainingManager(game_manager)
simulation_manager = SimulationManager(game_manager)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    with game_manager.lock:
        meta = game_manager.model_meta
        params = game_manager.model.count_parameters()
        ckpt = game_manager.checkpoint_name
    return {
        "checkpoint": ckpt,
        "parameters": params,
        "iteration": meta.get("iteration", 0),
        "total_hands": meta.get("total_hands", 0),
        "elo": meta.get("elo", 1000.0),
        "stage": meta.get("stage", "Untrained"),
        "audit": meta.get("audit"),
        "eval": meta.get("eval"),
        "training": training_manager.status(),
    }


@app.get("/api/challenges")
def api_challenges() -> dict[str, Any]:
    return {"challenges": list_challenges()}


@app.get("/api/metrics")
def api_metrics() -> list[dict[str, Any]]:
    path = CKPT_DIR / "metrics.json"
    if not path.exists():
        return []
    return json.loads(path.read_text())


@app.get("/api/audit")
def api_audit() -> dict[str, Any]:
    path = CKPT_DIR / "audit_report.json"
    if not path.exists():
        return {"cycles": [], "unseen_raw_audit": None, "unseen_mcts_audit": None}
    return json.loads(path.read_text())


@app.post("/api/audit/run")
def api_audit_run(req: AuditRunRequest) -> dict[str, Any]:
    with game_manager.lock:
        model = game_manager.model
    return audit_model(model, hands_per_scenario=req.hands_per_scenario, use_mcts=req.use_mcts, seed=77777)


@app.post("/api/game/new")
def api_game_new(req: NewGameRequest) -> dict[str, Any]:
    return game_manager.new_game(req)


@app.get("/api/game/state")
def api_game_state(xray: bool = False) -> dict[str, Any]:
    return game_manager.get_state(xray=xray)


@app.post("/api/game/action")
def api_game_action(req: ActionRequest, xray: bool = False) -> dict[str, Any]:
    return game_manager.human_action(req, xray=xray)


@app.post("/api/game/step")
def api_game_step(xray: bool = False) -> dict[str, Any]:
    return game_manager.step_ai(xray=xray)


@app.post("/api/game/next_hand")
def api_game_next_hand(xray: bool = False, auto_advance: bool = False) -> dict[str, Any]:
    return game_manager.next_hand(xray=xray, auto_advance=auto_advance)


@app.post("/api/game/next_session")
def api_game_next_session(xray: bool = False) -> dict[str, Any]:
    return game_manager.next_session(xray=xray)


@app.post("/api/game/fast_forward")
def api_game_fast_forward(req: FastForwardRequest, xray: bool = False) -> dict[str, Any]:
    return game_manager.fast_forward(req, xray=xray)


@app.post("/api/game/coach")
def api_game_coach() -> dict[str, Any]:
    return game_manager.coach()


@app.post("/api/train/start")
def api_train_start(req: TrainStartRequest) -> dict[str, Any]:
    return training_manager.start(req)


@app.post("/api/train/stop")
def api_train_stop() -> dict[str, Any]:
    return training_manager.stop()


@app.get("/api/train/status")
def api_train_status() -> dict[str, Any]:
    return training_manager.status()


@app.post("/api/sim/start")
def api_sim_start(req: SimStartRequest) -> dict[str, Any]:
    return simulation_manager.start(req)


@app.post("/api/sim/stop")
def api_sim_stop() -> dict[str, Any]:
    return simulation_manager.stop()


@app.get("/api/sim/status")
def api_sim_status() -> dict[str, Any]:
    return simulation_manager.status()


@app.get("/api/sim/session/{session_num}")
def api_sim_session_games(session_num: int) -> dict[str, Any]:
    return simulation_manager.get_session_games(session_num)
