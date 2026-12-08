"""
RAPFI25 Production Engine Adapter (Gomocup Champion Engine).
Wraps pbrain-rapfi_avx512vnni / avx2 via Gomocup protocol.
Default budget: 500ms per turn. Unconstrained search depth driven by time management.
Supports stochastic exploration with probability: randomness * 0.1 in neighborhood candidates.
No fallback to legacy heuristic engines.
"""

import os
import random
import subprocess
import threading
import time
from queue import Empty, Queue
from pathlib import Path
from typing import Tuple, Optional, List
import numpy as np

from engine.gomoku_board import GomokuBoard
from runtime_config import project_path


def _find_rapfi_executable() -> Tuple[Path, Path]:
    """Locates the RAPFI directory and executable."""
    explicit = os.environ.get("GOMOKU_RAPFI_EXE")
    if explicit:
        executable = Path(explicit).expanduser().resolve()
        return executable.parent, executable
    rapfi_dir = project_path("GOMOKU_RAPFI_DIR", "RAPFI25")
    names = ("pbrain-rapfi", "rapfi", "pbrain-rapfi_avx2.exe",
             "pbrain-rapfi_avxvnni.exe", "pbrain-rapfi_avx512.exe", "pbrain-rapfi_avx512vnni.exe")
    for name in names:
        executable = rapfi_dir / name
        if executable.is_file():
            return rapfi_dir, executable
    raise FileNotFoundError(f"No Rapfi executable in {rapfi_dir}; set GOMOKU_RAPFI_EXE")


def get_nearby_candidates(board: GomokuBoard, distance: int = 2) -> List[Tuple[int, int]]:
    """Returns all empty cells within Chebyshev distance of any placed stone on board."""
    occupied = np.argwhere(board.board != 0)
    if len(occupied) == 0:
        center = board.size // 2
        return [(center, center)]

    candidates = set()
    size = board.size
    for r, c in occupied:
        r_min = max(0, r - distance)
        r_max = min(size - 1, r + distance)
        c_min = max(0, c - distance)
        c_max = min(size - 1, c + distance)
        for nr in range(r_min, r_max + 1):
            for nc in range(c_min, c_max + 1):
                if board.board[nr, nc] == 0:
                    candidates.add((nr, nc))

    if not candidates:
        return board.get_legal_moves()
    return list(candidates)


class RapfiBot:
    """
    Production-grade Bot powered solely by RAPFI25 (Gomocup Champion Engine).
    - time_limit_ms: 500ms time budget per turn.
    - Search depth: Uncapped (driven naturally by time control).
    - randomness: Introduces exploration with probability (randomness * 0.1) in neighborhood.
    - Zero fallback to legacy heuristic engines.
    """

    def __init__(
        self,
        time_limit_ms: int = 500,
        depth: Optional[int] = None,  # Deprecated compatibility: does not limit Rapfi.
        max_branch: Optional[int] = None,  # Deprecated compatibility: does not limit Rapfi.
        board_size: Optional[int] = None,
        rule: int = 0,
        randomness: float = 0.0,
    ):
        self.time_limit_ms = max(10, int(time_limit_ms))
        self.board_size = board_size
        self.rule = rule
        self.randomness = float(randomness)
        self._current_size = board_size
        self.proc: Optional[subprocess.Popen] = None
        self.rapfi_dir, self.rapfi_exe = _find_rapfi_executable()

        if not self.rapfi_exe.exists():
            raise FileNotFoundError(f"RAPFI executable not found: {self.rapfi_exe}")

        # Lazy startup: only start if board_size is explicitly provided; otherwise wait for select_move(board)
        if self._current_size is not None:
            self._start_engine(self._current_size)

    def _start_engine(self, size: Optional[int] = None):
        """Spawns the RAPFI engine process and performs initial handshake."""
        if self.proc is not None:
            self.close()

        target_size = size or self._current_size or 15
        self._current_size = target_size

        popen_kwargs = {
            "cwd": str(self.rapfi_dir),
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,  # Crucial: NEVER use PIPE without draining! Prevents OS pipe buffer deadlock.
            "text": True,
            "bufsize": 1,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        self.proc = subprocess.Popen(
            [str(self.rapfi_exe)],
            **popen_kwargs,
        )
        self._output = Queue()
        process, output = self.proc, self._output

        def read_output():
            try:
                for line in process.stdout:
                    output.put(line.strip())
            finally:
                process.stdout.close()
                output.put(None)

        threading.Thread(target=read_output, name="rapfi-output", daemon=True).start()
        self._start_board(target_size)

    def _start_board(self, size: int):
        self._send(f"START {size}")
        deadline = time.monotonic() + 10
        while self._read_line(deadline).upper() != "OK":
            pass
        self._current_size = size
        self._send(f"INFO rule {self.rule}")
        self._send(f"INFO timeout_turn {self.time_limit_ms}")
        self._send(f"INFO timeout_match {max(300000, self.time_limit_ms * 60)}")

    def _send(self, cmd: str):
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("Rapfi process has no input")
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _read_line(self, deadline):
        try:
            line = self._output.get(timeout=max(0, deadline - time.monotonic()))
        except Empty as error:
            self.close()
            raise TimeoutError("Rapfi did not respond before the protocol deadline") from error
        if line is None or line.startswith("ERROR"):
            self.close()
            raise RuntimeError(line or "Rapfi terminated unexpectedly")
        return line

    def clear_cache(self):
        """Reset game state and clear the persistent Rapfi transposition table."""
        if self.proc and self.proc.poll() is None:
            self._start_board(self._current_size)

    @staticmethod
    def board_records(board: GomokuBoard):
        """Serialize the chronological board with engine-relative colors."""
        history = list(board.move_history)
        played = set(history)
        initial = [[(int(r), int(c)) for r, c in np.argwhere(board.board == player)
                    if (r, c) not in played] for player in (1, -1)]
        for i in range(max(map(len, initial))):
            for stones in initial:
                if i < len(stones):
                    r, c = stones[i]
                    yield f"{c},{r},{1 if board.board[r, c] == board.current_player else 2}"
        for r, c in history:
            if board.board[r, c]:
                yield f"{c},{r},{1 if board.board[r, c] == board.current_player else 2}"

    def select_move(self, board: GomokuBoard) -> Tuple[int, int]:
        """
        Selects move using RAPFI25 (500ms budget).
        With probability (randomness * 0.1), picks an exploratory candidate near placed stones.
        Otherwise, plays 100% RAPFI25 (search time controlled natively by timeout_turn).
        """
        legal_moves = board.get_legal_moves()
        if not legal_moves:
            raise ValueError("No legal moves available on board.")

        # 1. Stochastic exploration with probability: randomness * 0.1
        explore_prob = self.randomness * 0.1
        if explore_prob > 0.0 and random.random() < explore_prob:
            candidates = get_nearby_candidates(board, distance=2)
            if candidates:
                return random.choice(candidates)
            return random.choice(legal_moves)

        if self.proc is None or self.proc.poll() is not None:
            self._start_engine(board.size)
        elif board.size != self._current_size or not np.any(board.board):
            self._start_board(board.size)

        records = list(self.board_records(board))
        if records:
            self._send("BOARD")
            for record in records:
                self._send(record)
            self._send("DONE")
        else:
            self._send("BEGIN")

        deadline = time.monotonic() + max(5.0, self.time_limit_ms / 1000.0 + 3.0)
        while True:
            line = self._read_line(deadline)
            if line.startswith(("MESSAGE", "DEBUG", "OK", "UNKNOWN", "name=")) or "," not in line:
                continue
            try:
                col, row = map(int, line.split(","))
            except ValueError as error:
                raise RuntimeError(f"Invalid Rapfi move: {line}") from error
            if not board.is_legal_move(row, col):
                raise RuntimeError(f"Illegal Rapfi move: {line}")
            return row, col

    def close(self):
        process = getattr(self, "proc", None)
        if process is None:
            return
        try:
            if process.poll() is None:
                self._send("END")
                process.wait(timeout=0.5)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait()
        finally:
            self.proc = None
            process.stdin.close()

    def __del__(self):
        self.close()
