"""
FastAPI & WebSocket Interactive Game & Training Dashboard Server for KataGo Gomoku AI.
Serves Web UI, Real-time Play, Policy Heatmaps, Ownership Overlays, and Training Metrics.
"""

import os
import json
from typing import Optional, Dict, Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
import numpy as np
import torch

from engine.gomoku_board import GomokuBoard
from engine.gomoku_cpp import FastBoard
from engine.heuristic_bot import HeuristicBot
from model.feature_encoder import GomokuFeatureEncoder
from model.gomoku_transformer import KataGoGomokuNet
from mcgs.pure_mcgs import PureMCGS as BatchedMCGS

from model.killer_net import GomokuKillerNet
from mcgs.killer_mcgs import KillerMCGS
from model.killer_feature_encoder import KillerFeatureEncoder
from engine import genius_tss_ext
from training.persistence import load_checkpoint_data
from mcgs.tactical_expert import TacticalMix
from server.play_teacher import WebTacticalTeacher
from runtime_config import ROOT, precision, project_path, startup_inference_lock
import time

STATIC_DIR = ROOT / "static"
CHECKPOINT_DIR = project_path("GOMOKU_CHECKPOINT_DIR", "checkpoints")

app = FastAPI(title="KataGo-Style Gomoku AI Platform")

# Mount static frontend files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Device & Model Initialization
device = torch.device(os.environ.get("GOMOKU_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
autocast_dtype = precision(device)
encoder = GomokuFeatureEncoder()
model = KataGoGomokuNet(
    in_channels=10,
    hidden_size=256,
    num_layers=12,
    num_heads=8,
).to(device)

killer_model = GomokuKillerNet(in_channels=KillerFeatureEncoder.TOTAL_CHANNELS).to(device)
killer_model.eval()
killer_mcgs = KillerMCGS(killer_model, device=device)

loaded_step = 0
WEB_POLICY_PRIOR = 0.75
WEB_PLAY_SIMULATIONS = 1400
_last_killer_mtime = 0.0

def reload_killer_weights():
    global _last_killer_mtime
    k_best = CHECKPOINT_DIR / "killer" / "killer_net_best.pt"
    k_latest = CHECKPOINT_DIR / "killer" / "killer_net_latest.pt"
    target = k_latest if k_latest.exists() else k_best
    if target.exists():
        mtime = target.stat().st_mtime
        if mtime != _last_killer_mtime:
            try:
                ckpt = load_checkpoint_data(target)
                saved_state = ckpt.get("model_state", ckpt)
                killer_model.load_checkpoint_state_dict(saved_state)
                _last_killer_mtime = mtime
                print(f"🗡️ [Killer AI Hot-Reload]: Loaded checkpoint {target.name}")
            except Exception as e:
                print(f"⚠️ Failed to load Killer AI checkpoint: {e}")

_last_model_mtime = 0.0

def reload_model_weights():
    global loaded_step, _last_model_mtime
    best_ckpt = CHECKPOINT_DIR / "best_model.pt"
    latest_ckpt = CHECKPOINT_DIR / "latest_model.pt"
    target_ckpt = latest_ckpt if latest_ckpt.exists() else (best_ckpt if best_ckpt.exists() else None)

    if target_ckpt is not None:
        mtime = target_ckpt.stat().st_mtime
        if mtime != _last_model_mtime:
            try:
                ckpt = load_checkpoint_data(target_ckpt)
                state_dict = ckpt["model_state_dict"]
                model.load_checkpoint_state_dict(state_dict)
                mcts.request_transposition_clear()
                loaded_step = ckpt.get("step", 0)
                _last_model_mtime = mtime
                raw_wr = ckpt.get("winrate", 0.0)
                wr_str = f"{raw_wr * 100:.1f}%" if (raw_wr > 0.0 or loaded_step >= 2000) else "待考 (Arena未开考)"
                print(f"🔄 [Hot-Reload]: Loaded newest checkpoint {target_ckpt.name} (Step: {loaded_step}, Winrate: {wr_str})")
            except Exception as e:
                raise RuntimeError(f"Failed to load checkpoint {target_ckpt}") from e

mcts = BatchedMCGS(model, encoder, device, root_proof_ms=100.0)
analysis_mcts = BatchedMCGS(model, encoder, device, root_proof_ms=100.0)
reload_model_weights()
reload_killer_weights()
model.eval()
try:
    heuristic_bot = HeuristicBot(randomness=0.0)
except FileNotFoundError:
    heuristic_bot = None

# Active Game State
current_board = GomokuBoard(size=15)
human_player = GomokuBoard.BLACK  # Black plays first
current_ai_mode = "mcts"  # 'heuristic' or 'mcts'
current_proven_black = None
current_play_simulations = WEB_PLAY_SIMULATIONS
current_policy_prior = WEB_POLICY_PRIOR
web_teacher = WebTacticalTeacher(CHECKPOINT_DIR, device)


class PlayTeacherSettings(BaseModel):
    enabled: bool = False
    root_cap: float = Field(0.25, ge=0, le=0.25, allow_inf_nan=False)
    leaf_cap: float = Field(0.10, ge=0, le=0.10, allow_inf_nan=False)
    win_threshold: float = Field(0.75, ge=0.50, le=0.99, allow_inf_nan=False)
    policy_threshold: float = Field(0.35, ge=0, le=0.95, allow_inf_nan=False)
    policy_margin: float = Field(0.30, ge=0.01, le=1.0, allow_inf_nan=False)
    power: float = Field(2.0, ge=1, le=4, allow_inf_nan=False)

    def mix(self):
        return TacticalMix(**self.model_dump(exclude={"enabled"}))


current_play_teacher = PlayTeacherSettings()


class PlaySearchSettings(BaseModel):
    simulations: Optional[int] = Field(None, ge=1, le=100000)
    policy_prior: Optional[float] = Field(None, ge=0.0, le=1.0, allow_inf_nan=False)
    teacher: Optional[PlayTeacherSettings] = None


class MoveRequest(PlaySearchSettings):
    row: int
    col: int


class AnalysisRequest(BaseModel):
    size: int = Field(15, ge=5, le=25)
    moves: list[tuple[int, int]] = Field(default_factory=list, max_length=625)
    simulations: int = Field(400, ge=1, le=4000)
    rule: Literal["freestyle", "standard", "renju"] = "freestyle"


class ResetRequest(PlaySearchSettings):
    size: int = Field(15, ge=5, le=25)
    human_color: str = "black"  # 'black' or 'white'
    ai_mode: Literal["mcts", "heuristic"] = "mcts"
    rule: Literal["freestyle", "standard", "renju"] = "freestyle"


board_lock = startup_inference_lock


def _apply_play_settings(req: PlaySearchSettings) -> None:
    global current_play_simulations, current_policy_prior, current_play_teacher
    if req.simulations is not None:
        current_play_simulations = req.simulations
    if req.policy_prior is not None:
        current_policy_prior = req.policy_prior
    if req.teacher is not None:
        current_play_teacher = req.teacher


@app.get("/")
def get_index():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(
            index_path,
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            }
        )
    return HTMLResponse("<h1>Gomoku AI Server Active</h1>")


@app.get("/api/state")
def get_state():
    with board_lock:
        return _build_state_response()


@app.post("/api/reset")
def reset_game(req: ResetRequest):
    global human_player, current_ai_mode, current_board, current_proven_black
    with board_lock:
        if req.rule == "freestyle" and req.ai_mode == "heuristic" and heuristic_bot is None:
            raise HTTPException(status_code=503, detail="RAPFI25 engine binary is not installed.")
        reload_model_weights()
        mcts.clear_transposition_table()
        killer_mcgs.clear_transposition_table()
        if heuristic_bot is not None:
            heuristic_bot.clear_cache()
        current_board = GomokuBoard(req.size, req.rule)
        current_proven_black = None
        human_player = GomokuBoard.BLACK if req.human_color == "black" else GomokuBoard.WHITE
        current_ai_mode = req.ai_mode if req.rule == "freestyle" else "mcts"
        _apply_play_settings(req)

        ai_move_info = None
        # If human chose White, AI plays first move as Black
        if human_player == GomokuBoard.WHITE:
            ai_move_info = _execute_ai_move()

        precomputed = ai_move_info.pop("_nn_analysis", None) if ai_move_info else None
        state = _build_state_response(precomputed_analysis=precomputed)
        state["ai_move_info"] = ai_move_info
        return state


@app.post("/api/move")
def play_human_move(req: MoveRequest):
    global current_proven_black
    with board_lock:
        if current_board.is_game_over:
            raise HTTPException(status_code=400, detail="Game is already finished.")

        if not current_board.is_legal_move(req.row, req.col):
            raise HTTPException(status_code=400, detail=f"Illegal move at ({req.row}, {req.col})")

        _apply_play_settings(req)

        # 1. Play human move
        current_board.step(req.row, req.col)
        current_proven_black = None

        # 2. If game is not over, AI responds
        ai_move_info = None
        if not current_board.is_game_over:
            ai_move_info = _execute_ai_move()

        precomputed = ai_move_info.pop("_nn_analysis", None) if ai_move_info else None
        state = _build_state_response(precomputed_analysis=precomputed)
        state["ai_move_info"] = ai_move_info
        return state


@app.post("/api/analysis")
def analyze_position(req: AnalysisRequest):
    """Analyze a supplied position without changing the interactive game."""
    board = GomokuBoard(req.size, req.rule)
    for row, col in req.moves:
        if not board.is_legal_move(row, col) or board.is_game_over:
            raise HTTPException(status_code=422, detail=f"Illegal move at ({row}, {col})")
        board.step(row, col)
    with board_lock:
        reload_model_weights()
        analysis = analyze_board_with_nn(board)
        if board.is_game_over:
            winner = board.winner or 0
            return {**analysis, **_black_outcome(winner), "winner": winner, "moves": [], "pv": []}
        if req.rule != "freestyle":
            move, value, edges = _search_rule_board(board, req.simulations)
            rows = [{"move": list(divmod(m, req.size)), "visits": n, "edgeVisits": n,
                     "prior": prior, "value": q} for m, n, prior, q in edges]
            rows.sort(key=lambda item: item["edgeVisits"], reverse=True)
            immediate = (move >= 0 and board.native_rule_board().judge(move, board.current_player)
                         == genius_tss_ext.RuleMove.WIN)
            return {**analysis, "rule": req.rule, "value": value, "player": board.current_player,
                    "status": "PROVEN_WIN" if immediate else "UNKNOWN", "endInPly": 1 if immediate else None,
                    "moves": rows, "pv": [list(divmod(move, req.size))] if move >= 0 else []}
        analysis_mcts.search(board, num_simulations=req.simulations, temperature=1.0,
                             anneal_lambda=WEB_POLICY_PRIOR, batch_k=16)
        stats = analysis_mcts.cpp_engine.stats()
        moves = [
            {"move": list(divmod(move, req.size)), "visits": visits, "edgeVisits": edge_visits,
             "prior": prior, "value": value}
            for move, visits, edge_visits, prior, value in zip(
                stats["moves"], stats["child_visits"], stats["edge_visits"], stats["priors"], stats["values"]
            ) if edge_visits
        ]
        moves.sort(key=lambda move: move["edgeVisits"], reverse=True)
        proof = stats["proven"]
        if proof == 1 and not stats["proof_available"]:
            proof = 2
        status = {-1: "PROVEN_LOSS", 0: "PROVEN_DRAW", 1: "PROVEN_WIN", 2: "UNKNOWN"}[proof]
        if proof != 2:
            analysis.update(_black_outcome(proof * board.current_player))
        return {**analysis, "value": stats["root_value"], "player": board.current_player,
                "search_value_black": stats["root_value"] * board.current_player,
                "status": status, "endInPly": stats["end_in_ply"], "moves": moves,
                "pv": [list(divmod(move, req.size)) for move in stats["pv"]]}


@app.get("/api/metrics")
def get_training_metrics():
    metrics_file = CHECKPOINT_DIR / "training_metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@app.get("/api/killer_metrics")
def get_killer_metrics():
    metrics_file = CHECKPOINT_DIR / "killer" / "killer_metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@app.post("/api/killer_solve")
def solve_tactical_killer_puzzle():
    with board_lock:
        if current_board.rule != "freestyle":
            raise HTTPException(
                status_code=400,
                detail=f"Killer tactical solver only supports Freestyle rules (current: {current_board.rule}).",
            )
        board_size = current_board.size
        cur_p = int(current_board.current_player)
        native_board = FastBoard(board_size)
        native_board.set_board(current_board.board, cur_p)
        if native_board.is_game_over:
            return {"status": "terminal", "winner": int(native_board.winner),
                    "best_move": None, "candidates": [], "legal_policy": [],
                    "search_time_ms": 0.0, "simulations": 0}
        reload_killer_weights()
        solver = genius_tss_ext.GeniusPastimeSolver(board_size)
        solver.set_board(current_board.board.astype(np.int32), cur_p)
        c_info = solver.get_parallel_candidates(cur_p, include_sleeping_threes=True)

        t0 = time.perf_counter()
        outcome_p, policy_p, best_mv = killer_mcgs.search(current_board, num_simulations=1400)
        search_ms = (time.perf_counter() - t0) * 1000

        def visit_prob(move: int) -> float:
            return round(float(policy_p[move]), 4) if 0 <= move < len(policy_p) else 0.0

        cands_with_coords = []
        for m in c_info["moves"]:
            cands_with_coords.append({
                "move": m,
                "row": m // board_size,
                "col": m % board_size,
                "prob": visit_prob(m),
            })

        tactical_moves = set(c_info["moves"])
        legal_policy = [
            {
                "move": move,
                "row": move // board_size,
                "col": move % board_size,
                # Keep the underlying policy precision: rounding candidate
                # labels must not hide small nonzero search probabilities.
                "prob": float(policy_p[move]) if move < len(policy_p) else 0.0,
                "is_tactical": move in tactical_moves,
            }
            for move in map(int, np.flatnonzero(current_board.get_legal_mask()))
        ]

        # A legal recommendation need not itself be a tactical candidate.
        best_move = None
        if isinstance(best_mv, (int, np.integer)):
            best_mv = int(best_mv)
            row, col = divmod(best_mv, board_size)
            if current_board.is_legal_move(row, col):
                best_move = {"row": row, "col": col, "index": best_mv, "prob": visit_prob(best_mv)}

        return {
            "status": "success",
            "outcome_probs": {
                "win": float(round(outcome_p[0], 4)),
                "loss": float(round(outcome_p[1], 4)),
                "none": float(round(outcome_p[2], 4)),
            },
            "best_move": best_move,
            "candidates": cands_with_coords,
            "legal_policy": legal_policy,
            "is_immediate_win": bool(c_info["is_immediate_win"]),
            "search_time_ms": round(search_ms, 2),
            "simulations": 1400,
        }


def analyze_board_with_nn(board: GomokuBoard) -> Dict[str, Any]:
    """Evaluates the neural network multi-task heads for real-time frontend visualization."""
    size = board.size
    feat = encoder.encode_torch(board, device, target_size=size)
    legal_mask = torch.from_numpy(board.get_legal_mask().flatten()).unsqueeze(0).to(device)

    with board_lock, torch.no_grad(), torch.autocast(device_type="cuda", dtype=autocast_dtype, enabled=device.type == "cuda"):
        out = model(feat, legal_mask=legal_mask, assume_full_board=True)

        # 1. Next Shape Spatial Location Heatmap (下一步战术焦点定位)
        next_loc_logits = out["next_shape_loc"].squeeze(0).float().cpu().numpy().reshape(size, size)
        next_loc_heatmap = 1.0 / (1.0 + np.exp(-next_loc_logits))  # Sigmoid
        next_loc_heatmap = np.clip(next_loc_heatmap, 0.0, 1.0)

        p_sign = 1.0 if board.current_player == GomokuBoard.BLACK else -1.0

        # 2. Multi-Horizon Future Territory & Board State (4 Channels: +2, +4, +8, Terminal in Black perspective)
        future_maps = []
        if "future_ownership" in out:
            f_own = (out["future_ownership"].squeeze(0).float().cpu().numpy() * p_sign).reshape(size, size, 4)
            future_maps = [f_own[:, :, i].tolist() for i in range(4)]

        occupancy_maps = {}
        if "future_occupancy_probs" in out:
            categorical = out["future_occupancy_probs"][0].float().reshape(size, size, 3, 3).cpu().numpy()
            black, white = (1, 2) if p_sign > 0 else (2, 1)
            occupancy_maps = {
                str(horizon): {"empty": categorical[:, :, i, 0].tolist(),
                               "black": categorical[:, :, i, black].tolist(),
                               "white": categorical[:, :, i, white].tolist()}
                for i, horizon in enumerate((2, 4, 8))
            }

        # 3. Real-Time Candidate Policy Heatmap, Ownership, and Value
        policy_heatmap = out["policy_probs"].squeeze(0).float().cpu().numpy().reshape(size, size).tolist()
        ownership = (out["ownership"].squeeze(0).float().cpu().numpy() * p_sign).reshape(size, size).tolist()
        raw_v = float(out["value"].squeeze().item())
        black_winrate = raw_v * p_sign
        win, draw, loss = out["wdl_probs"][0].tolist()
        if p_sign < 0:
            win, loss = loss, win

    return {
        "policy_heatmap": policy_heatmap,
        "ownership": ownership,
        "winrate": black_winrate,
        "wdl_black": {"win": win, "draw": draw, "loss": loss},
        "next_shape_loc_heatmap": next_loc_heatmap.tolist(),
        "future_ownership_maps": future_maps,
        "future_occupancy_maps": occupancy_maps,
        "model_q_black": float(out["search_value"][0]) * p_sign,
        "moves_left": float(out["moves_left"][0]),
    }


def _search_rule_board(board, simulations):
    def evaluate(features):
        x = torch.from_numpy(features).to(device)
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=autocast_dtype, enabled=device.type == "cuda"
        ):
            out = model(x, assume_full_board=True)
        return out["policy_probs"][0].float().cpu().tolist(), float(out["value"][0, 0])

    return genius_tss_ext.search_rules(board.native_rule_board(), board.current_player, simulations, 1500, evaluate)


def _execute_ai_move() -> Dict[str, Any]:
    global current_proven_black
    reload_model_weights()
    if current_board.is_game_over:
        return {}

    ai_player = current_board.current_player
    size = current_board.size
    searched = False

    if current_ai_mode == "heuristic":
        if heuristic_bot is None:
            raise HTTPException(status_code=503, detail="RAPFI25 engine binary is not installed.")
        move = heuristic_bot.select_move(current_board)
        ai_row, ai_col = move
        current_board.step(ai_row, ai_col)

        # Single focus heatmap on chosen heuristic move
        heatmap = [[0.0 for _ in range(size)] for _ in range(size)]
        heatmap[ai_row][ai_col] = 1.0

        # Continuous spatial territory ownership field for heuristic bot
        ownership = np.zeros((size, size), dtype=np.float32)
        for r in range(size):
            for c in range(size):
                if current_board.board[r, c] != 0:
                    p = current_board.board[r, c]
                    for dr in range(-2, 3):
                        for dc in range(-2, 3):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < size and 0 <= nc < size:
                                dist = max(abs(dr), abs(dc))
                                weight = 1.0 if dist == 0 else (0.6 if dist == 1 else 0.3)
                                ownership[nr, nc] += float(p) * weight
        ownership = np.clip(ownership, -1.0, 1.0)

        nn_analysis = analyze_board_with_nn(current_board)
        if current_board.is_game_over:
            h_winrate = 1.0 if current_board.winner == GomokuBoard.BLACK else (-1.0 if current_board.winner == GomokuBoard.WHITE else 0.0)
        else:
            h_winrate = nn_analysis.get("winrate", 0.0)

        return {
            **nn_analysis,
            "_nn_analysis": dict(nn_analysis),
            "move": [int(ai_row), int(ai_col)],
            "winrate": h_winrate,
            "policy_heatmap": heatmap,
            "ownership": ownership.tolist(),
            "ai_type": "RAPFI25 Engine (0.5s)",
        }
    else:
        # Move 1 Canonical Opening: in Gomoku, Black's very first move is always Tengen (center)
        if len(current_board.move_history) == 0:
            ai_row, ai_col = size // 2, size // 2
            action_probs = np.zeros(size * size, dtype=np.float32)
            action_probs[ai_row * size + ai_col] = 1.0
            black_perspective_winrate = 0.0
            ownership_map = np.zeros((size, size), dtype=np.float32)
            ownership_map[ai_row, ai_col] = 1.0
        elif current_board.rule != "freestyle":
            searched = True
            move, value, edges = _search_rule_board(current_board, 128)
            if move < 0:
                return {}
            ai_row, ai_col = divmod(move, size)
            action_probs = np.zeros(size * size, dtype=np.float32)
            for point, visits, _, _ in edges:
                action_probs[point] = visits
            if action_probs.sum():
                action_probs /= action_probs.sum()
            else:
                action_probs[move] = 1.0
            black_perspective_winrate = float(value * ai_player)
            ownership_map = np.zeros((size, size), dtype=np.float32)
        else:
            searched = True
            opts = current_play_teacher
            advisor = (web_teacher.configure(size, opts.mix())
                       if opts.enabled and (opts.root_cap > 0 or opts.leaf_cap > 0) else None)
            mcts.tactical_expert = advisor
            try:
                action_probs, winrate_val, ownership_map, _ = mcts.search(
                    current_board, num_simulations=current_play_simulations, temperature=0.0, target_size=size,
                    anneal_lambda=current_policy_prior, batch_k=16,
                )
            finally:
                mcts.tactical_expert = None

            best_idx = int(np.argmax(action_probs))
            ai_row = int(best_idx // size)
            ai_col = int(best_idx % size)

            # Normalize winrate to canonical Black perspective for UI winrate bar
            black_perspective_winrate = float(winrate_val if ai_player == GomokuBoard.BLACK else -winrate_val)
            proof = mcts.cpp_engine.root_proof()
            if proof != 2 and (proof != 1 or mcts.cpp_engine.stats()["proof_available"]):
                current_proven_black = proof * ai_player

        # Play AI move
        current_board.step(ai_row, ai_col)

        nn_analysis = analyze_board_with_nn(current_board)

        return {
            **nn_analysis,
            "_nn_analysis": dict(nn_analysis),
            "move": [int(ai_row), int(ai_col)],
            "winrate": black_perspective_winrate,
            "search_value_black": black_perspective_winrate if searched else None,
            "policy_heatmap": action_probs.reshape(size, size).tolist(),
            "ownership": nn_analysis.get("ownership", ownership_map.tolist()),
            "ai_type": f"KataGo MCGS (Step: {loaded_step})",
            "simulations": current_play_simulations if searched and current_board.rule == "freestyle" else None,
            "policy_prior": current_policy_prior if searched and current_board.rule == "freestyle" else None,
        }


def _black_outcome(winner: int) -> Dict[str, Any]:
    return {"winrate": float(winner), "wdl_black": {
        "win": float(winner == GomokuBoard.BLACK), "draw": float(winner == 0),
        "loss": float(winner == GomokuBoard.WHITE),
    }}


def _build_state_response(precomputed_analysis: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    size = int(current_board.size)
    nn_analysis = dict(precomputed_analysis) if precomputed_analysis is not None else analyze_board_with_nn(current_board)
    if current_board.is_game_over:
        winner = current_board.winner if current_board.winner is not None else 0
        nn_analysis.update(_black_outcome(winner))
        nn_analysis["policy_heatmap"] = [[0.0 for _ in range(size)] for _ in range(size)]
        nn_analysis["ownership"] = [[float(winner) for _ in range(size)] for _ in range(size)]
    elif current_proven_black is not None:
        nn_analysis.update(_black_outcome(current_proven_black))

    return {
        "size": size,
        "board": current_board.board.tolist(),
        "current_player": int(current_board.current_player),
        "human_player": int(human_player),
        "ai_mode": current_ai_mode,
        "rule": current_board.rule,
        "play_search": {
            "simulations": current_play_simulations, "policy_prior": current_policy_prior,
            "teacher": {**current_play_teacher.model_dump(), **web_teacher.status(size)},
        },
        "last_move": [int(x) for x in current_board.last_move] if current_board.last_move is not None else None,
        "move_history": [[int(r), int(c)] for r, c in current_board.move_history],
        "is_game_over": bool(current_board.is_game_over),
        "winner": int(current_board.winner) if current_board.winner is not None else None,
        "move_count": int(len(current_board.move_history)),
        **nn_analysis,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8899)
