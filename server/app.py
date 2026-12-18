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

from alphapoker.engine.table import PokerTable, TableConfig
from alphapoker.mcts.ismcts import DeterminizedISMCTS
from alphapoker.model.network import PokerAlphaNet, load_checkpoint
from alphapoker.training.auditor import audit_model
from alphapoker.training.baselines import (
    BaseAgent,
    CallingStationAgent,
    ExploitativeProAgent,
    GTOBalancedAgent,
    LAGAgent,
    NeuralPolicyAgent,
    RandomAgent,
    TAGAgent,
)
from alphapoker.training.simulator import SimulationConfig, run_profit_simulation
from alphapoker.training.trainer import SelfPlayTrainer, TrainConfig

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "checkpoints"
FRONTEND_DIR = ROOT_DIR / "frontend"

torch.set_num_threads(4)


class NewGameRequest(BaseModel):
    mode: str = Field(default="play", pattern="^(play|spectate)$")
    num_seats: int = Field(default=6, ge=2, le=8)
    small_blind: int = Field(default=1, ge=1, le=500000)
    big_blind: int = Field(default=2, ge=2, le=1000000)
    min_buyin_bb: int = Field(default=40, ge=5, le=1000000)
    max_buyin_bb: int = Field(default=200, ge=5, le=2000000)
    log_uniform_buyin: bool = False
    stop_loss_pct: float = Field(default=0.75, ge=0.1, le=1.0)
    random_exit_prob: float = Field(default=0.04, ge=0.0, le=0.5)
    rejoin_prob: float = Field(default=0.40, ge=0.0, le=1.0)
    lineup: str = Field(default="mixed")
    use_mcts: bool = True
    mcts_determinizations: int = Field(default=6, ge=1, le=24)
    mcts_sims_per_det: int = Field(default=12, ge=2, le=40)


class ActionRequest(BaseModel):
    action_id: int = Field(ge=0, le=8)
    custom_raise_to: int | None = None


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
    """Manages live poker table state, AI agents, coach search, and model reloading."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.rng = np.random.default_rng(int(time.time()) % 100000)
        self.model: PokerAlphaNet = PokerAlphaNet()
        self.model_meta: dict[str, Any] = {"iteration": 0, "total_hands": 0, "elo": 1000.0, "stage": "Untrained"}
        self.checkpoint_name = "untrained"
        self.reload_model()

        self.mode = "play"
        self.lineup = "mixed"
        self.use_mcts = True
        self.mcts_determinizations = 6
        self.mcts_sims_per_det = 12
        self.table = PokerTable(TableConfig())
        self.agents: dict[int, BaseAgent] = {}
        self.last_ai_thought: dict[str, Any] | None = None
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

    def _make_agent(self, kind: str, seat_idx: int) -> BaseAgent:
        if kind == "alphapoker":
            return NeuralPolicyAgent(
                model=self.model,
                name="AlphaPoker",
                use_mcts=self.use_mcts,
                num_determinizations=self.mcts_determinizations,
                sims_per_det=self.mcts_sims_per_det,
                temperature=0.55,
            )
        if kind == "tag":
            return TAGAgent()
        if kind == "lag":
            return LAGAgent()
        if kind == "station":
            return CallingStationAgent()
        if kind == "random":
            return RandomAgent()
        if kind == "gto":
            return GTOBalancedAgent()
        if kind == "exploitative":
            return ExploitativeProAgent()
        return NeuralPolicyAgent(
            model=self.model,
            name="AlphaPoker",
            use_mcts=self.use_mcts,
            num_determinizations=self.mcts_determinizations,
            sims_per_det=self.mcts_sims_per_det,
        )

    def _lineup_kind(self, seat_idx: int) -> str:
        if self.lineup == "alphapoker_only" or self.mode == "spectate":
            if self.lineup == "mixed" and self.mode == "spectate":
                cycle = ["alphapoker", "alphapoker", "tag", "lag", "station", "alphapoker", "random", "alphapoker"]
                return cycle[seat_idx % len(cycle)]
            return "alphapoker"
        if self.lineup == "tag_lag":
            return "tag" if seat_idx % 2 == 1 else "lag"
        if self.lineup == "random_stations":
            return "random" if seat_idx % 2 == 1 else "station"
        # Default mixed casino
        cycle = ["human", "alphapoker", "tag", "station", "lag", "alphapoker", "random", "alphapoker"]
        return cycle[seat_idx % len(cycle)]

    def new_game(self, req: NewGameRequest) -> dict[str, Any]:
        with self.lock:
            self.mode = req.mode
            self.lineup = req.lineup
            self.use_mcts = req.use_mcts
            self.mcts_determinizations = req.mcts_determinizations
            self.mcts_sims_per_det = req.mcts_sims_per_det

            cfg = TableConfig(
                num_seats=req.num_seats,
                small_blind=req.small_blind,
                big_blind=max(req.small_blind * 2, req.big_blind),
                min_buyin_bb=req.min_buyin_bb,
                max_buyin_bb=max(req.min_buyin_bb, req.max_buyin_bb),
                log_uniform_buyin=req.log_uniform_buyin,
                stop_loss_pct=req.stop_loss_pct,
                take_profit_pct=2.5,
                random_exit_prob=req.random_exit_prob,
                rejoin_prob=req.rejoin_prob,
            )
            self.table = PokerTable(cfg)
            self.agents = {}
            seat_specs: list[dict[str, Any]] = []
            ai_names = [
                "AlphaZero-1",
                "VegasViper",
                "MacauShark",
                "BellagioPro",
                "AriaAce",
                "WynnWolf",
                "MonteCarlo",
                "TajTitan",
            ]
            for i in range(req.num_seats):
                if self.mode == "play" and i == 0:
                    seat_specs.append({"name": "You (Hero)", "agent_type": "human"})
                else:
                    kind = self._lineup_kind(i)
                    tag = "Alpha" if kind == "alphapoker" else kind.upper()
                    seat_specs.append({"name": f"{ai_names[i % len(ai_names)]} ({tag})", "agent_type": kind})
                    self.agents[i] = self._make_agent(kind, i)

            self.table.start_session(self.rng, seat_specs=seat_specs)
            self.table.start_hand(self.rng)
            self.last_ai_thought = None
            return self._serialize(xray=self.mode == "spectate")

    def _serialize(self, xray: bool = False) -> dict[str, Any]:
        viewer = 0
        effective_xray = xray or (self.mode == "spectate")
        state = self.table.to_dict(viewer_seat=viewer, xray=effective_xray)
        state["mode"] = self.mode
        state["lineup"] = self.lineup
        state["use_mcts"] = self.use_mcts
        state["waiting_for_human"] = (
            self.mode == "play" and (not self.table.hand_over) and (self.table.current_seat == 0)
        )
        state["last_ai_thought"] = self.last_ai_thought
        state["model_stage"] = str(self.model_meta.get("stage", "AlphaPoker"))
        return state

    def get_state(self, xray: bool = False) -> dict[str, Any]:
        with self.lock:
            return self._serialize(xray=xray)

    def human_action(self, req: ActionRequest, xray: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.mode != "play":
                raise HTTPException(status_code=400, detail="Human action only allowed in play mode")
            if self.table.hand_over or self.table.current_seat != 0:
                raise HTTPException(status_code=400, detail="Not human player's turn")
            self.table.step(req.action_id, custom_raise_to=req.custom_raise_to, record_log=True)
            return self._serialize(xray=xray)

    def step_ai(self, xray: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.table.hand_over:
                return self._serialize(xray=xray)
            seat = self.table.current_seat
            if self.mode == "play" and seat == 0:
                return self._serialize(xray=xray)

            agent = self.agents.get(seat)
            if agent is None:
                agent = self._make_agent("alphapoker", seat)
                self.agents[seat] = agent

            legal_amounts = self.table.legal_action_amounts(seat)
            decision = agent.decide(self.table, seat, self.rng)
            stage_label = str(self.model_meta.get("stage", "AlphaPoker"))
            thought = decision.to_dict(legal_amounts=legal_amounts, model_stage=stage_label)
            thought["seat_idx"] = seat
            thought["player_name"] = self.table.seats[seat].name
            self.last_ai_thought = thought

            self.table.step(decision.action, record_log=True)
            return self._serialize(xray=xray)

    def next_hand(self, xray: bool = False) -> dict[str, Any]:
        with self.lock:
            protect = (0,) if self.mode == "play" else ()
            self.table.apply_between_hand_lifecycle(self.rng, protect_seats=protect)
            for s in self.table.seats:
                if s.occupied and s.stats.hands_played == 0 and not (self.mode == "play" and s.seat_idx == 0):
                    kind = self._lineup_kind(s.seat_idx)
                    s.agent_type = kind
                    self.agents[s.seat_idx] = self._make_agent(kind, s.seat_idx)
            self.table.start_hand(self.rng)
            self.last_ai_thought = None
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
            thought = decision.to_dict(
                legal_amounts=legal_amounts,
                model_stage=str(self.model_meta.get("stage", "AlphaPoker Coach")),
            )
            thought["seat_idx"] = seat
            thought["player_name"] = f"Coach ({self.table.seats[seat].name})"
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
def api_game_next_hand(xray: bool = False) -> dict[str, Any]:
    return game_manager.next_hand(xray=xray)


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
