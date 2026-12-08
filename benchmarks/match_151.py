"""Play a checked Freestyle suite against a Gomocup engine."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from queue import Empty, Queue
import re
import statistics
import subprocess
import threading
import time


SIZE = 15
CELLS = SIZE * SIZE
MOVE = re.compile(r"(\d+),(\d+)")
SGF_MOVE = re.compile(r";\s*([BW])\[([a-o])([a-o])\]")


def five(board, move, player):
    row, col = divmod(move, SIZE)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        length = 1
        for sign in (-1, 1):
            r, c = row + sign * dr, col + sign * dc
            while 0 <= r < SIZE and 0 <= c < SIZE and board[r * SIZE + c] == player:
                length += 1
                r, c = r + sign * dr, c + sign * dc
        if length >= 5:
            return True
    return False


@dataclass
class Position:
    id: int
    board: list[int]
    history: list[tuple[int, int]]
    digest: str


def load_positions(directory, expected=151):
    cases = {}
    manifest = directory / "manifest.jsonl"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        identifier = entry["id"]
        if identifier in cases or (entry["size"], entry["rule"], entry["turn"]) != (SIZE, "freestyle", "black"):
            raise ValueError(f"Invalid or repeated benchmark position {identifier}")
        path = (directory / entry["file"]).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f"SGF path must stay inside the benchmark directory: {path}")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != entry["sgf_sha256"]:
            raise ValueError(f"SGF checksum mismatch: {path}")
        board, history = [0] * CELLS, []
        for ply, (color, x, y) in enumerate(SGF_MOVE.findall(raw.decode("utf-8-sig"))):
            move = (ord(y) - 97) * SIZE + ord(x) - 97
            player = 1 if color == "B" else -1
            if color != "BW"[ply % 2] or board[move]:
                raise ValueError(f"Invalid SGF move at ply {ply + 1}: {path}")
            board[move] = player
            if five(board, move, player):
                raise ValueError(f"Terminal starting position: {path}")
            history.append((player, move))
        if len(history) != entry["plies"] or len(history) % 2 or 0 not in board:
            raise ValueError(f"Unexpected move history: {path}")
        cases[identifier] = Position(identifier, board, history, digest)
    if cases.keys() != set(range(1, expected + 1)):
        raise ValueError(f"Expected exactly {expected} positions in {manifest}")
    return tuple(cases[k] for k in sorted(cases))


class GomocupProcess:
    def __init__(self, binary, candidate, budget):
        self.binary = binary
        self.candidate = candidate
        self.budget = budget
        self.output = Queue()
        command = [str(binary), "--shards", "1"] if candidate else [str(binary)]
        self.process = subprocess.Popen(command, cwd=binary.parent, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        text=True, bufsize=1)

        def read_loop():
            for line in self.process.stdout:
                self.output.put(line.strip())
            self.output.put(None)

        self.reader = threading.Thread(target=read_loop, daemon=True)
        self.reader.start()

    def send(self, commands):
        self.process.stdin.write(commands + "\n")
        self.process.stdin.flush()

    def read(self, deadline):
        try:
            message = self.output.get(timeout=max(0, deadline - time.monotonic()))
        except Empty as error:
            raise TimeoutError(f"Gomocup response timed out: {self.binary}") from error
        if message is None or message.startswith("ERROR"):
            raise RuntimeError(f"{self.binary}: {message or 'process exited'}")
        return message

    def reset(self):
        self.send(f"START {SIZE}")
        deadline = time.monotonic() + 30
        while self.read(deadline) != "OK":
            pass
        self.send(f"INFO rule 0\nINFO timeout_turn {self.budget}\nINFO timeout_match 300000\nINFO time_left 300000")
        self.send("YXSHOWINFO 1" if self.candidate else "INFO thread_num 1")

    def move(self, history, player):
        records = [f"{move % SIZE},{move // SIZE},{1 if stone == player else 2}"
                   for stone, move in history]
        start = time.monotonic()
        self.send("\n".join(["BOARD", *records, "DONE"]))
        event, gap = (), False
        while True:
            line = self.read(start + 30)
            if line.startswith("MESSAGE PROVEN_"):
                event = tuple(line.split()[1:])
            if line.startswith("MESSAGE PROOF_GAP "):
                gap = True
            if match := MOVE.fullmatch(line):
                x, y = map(int, match.groups())
                if x >= SIZE or y >= SIZE:
                    raise ValueError(f"Engine gave an out-of-board coordinate: {line}")
                return y * SIZE + x, (time.monotonic() - start) * 1000, event, gap

    def close(self):
        try:
            self.send("END")
            self.process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=2)
        self.process.stdin.close()
        self.process.stdout.close()


def play(cases, candidate, opponent, budget, margin, seat, output):
    stats = Counter()
    times = []
    engines = (candidate, opponent)
    hashes = [hashlib.sha256(exe.read_bytes()).hexdigest() for exe in engines]
    with ExitStack() as stack:
        ours = GomocupProcess(candidate, True, budget)
        stack.callback(ours.close)
        rapfi = GomocupProcess(opponent, False, budget + margin)
        stack.callback(rapfi.close)
        records = stack.enter_context(output.open("x", encoding="utf-8"))
        for case in cases:
            ours.reset()
            rapfi.reset()
            board, history = case.board.copy(), case.history.copy()
            player, winner, rounds, timeline = 1, 0, [], []
            any_gap = False
            while 0 in board:
                actor = ours if player == seat else rapfi
                move, ms, proof, gap = actor.move(history, player)
                if board[move]:
                    raise ValueError(f"Engine returned an occupied move in position {case.id}: {move}")
                timeline.append((player, move, ms, proof, gap))
                board[move] = player
                history.append((player, move))
                if player == seat:
                    times.append(ms)
                    rounds.append(bool(proof) and proof[0] == "PROVEN_WIN")
                    any_gap |= gap
                if five(board, move, player):
                    winner = player
                    break
                player = -player
            declared = any(rounds)
            false_claim = declared and winner != seat
            interrupted = declared and (any_gap or not all(rounds[rounds.index(True):]))
            stats["games"] += 1
            stats["wins"] += winner == seat
            stats["draws"] += winner == 0
            stats["losses"] += winner == -seat
            stats["true_claims"] += declared and not false_claim
            stats["false_claims"] += false_claim
            stats["proof_gaps"] += any_gap
            stats["interrupted_claims"] += interrupted
            record = dict(id=case.id, fixture_sha256=case.digest, binary_sha256=hashes,
                          budget_ms=budget, rapfi_margin_ms=margin, seat=seat, winner=winner,
                          false_claim=false_claim, interrupted_claim=interrupted, timeline=timeline)
            records.write(json.dumps(record, separators=(",", ":")) + "\n")
    p95 = sorted(times)[(len(times) * 95 - 1) // 100] if times else None
    return dict(budget_ms=budget, seat=seat, **stats,
                mean_ms=round(statistics.mean(times), 3) if times else None,
                p95_ms=round(p95, 3) if times else None,
                max_ms=round(max(times), 3) if times else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="Directory with the checked manifest and SGFs")
    parser.add_argument("--engine", type=Path, default=Path("bin/pbrain-gomoku-tactics"))
    parser.add_argument("--rapfi", type=Path, required=True)
    parser.add_argument("--budget-ms", nargs="+", type=int, default=(10, 25, 100))
    parser.add_argument("--rapfi-margin-ms", type=int, default=30,
                        help="Extra turn time for the Rapfi 2025 protocol calibration")
    parser.add_argument("--seat", choices=("black", "white", "both"), default="black")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--expected-positions", type=int, default=151)
    parser.add_argument("--case", type=int, help="Run one position for a smoke check")
    parser.add_argument("--output", type=Path, required=True, help="Destination for new JSONL result files")
    args = parser.parse_args()
    if min(args.budget_ms) <= 0 or args.rapfi_margin_ms < 0 or args.workers <= 0:
        parser.error("budgets and worker count must be positive, with nonnegative margin")
    engine, rapfi = args.engine.resolve(strict=True), args.rapfi.resolve(strict=True)
    if args.expected_positions <= 0 or (args.case is not None and not 1 <= args.case <= args.expected_positions):
        parser.error("case must be within the expected positive suite size")
    cases = load_positions(args.fixtures, args.expected_positions)
    if args.case is not None:
        cases = (cases[args.case - 1],)
    seats = {"black": (1,), "white": (-1,), "both": (1, -1)}[args.seat]
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        jobs = [workers.submit(play, cases, engine, rapfi, budget, args.rapfi_margin_ms, seat,
                               args.output / f"rapfi-{budget}ms-{seat}.jsonl")
                for budget in dict.fromkeys(args.budget_ms) for seat in seats]
        summaries = [job.result() for job in jobs]
    for result in summaries:
        print(json.dumps(result), flush=True)
    return int(any(row["false_claims"] or row["interrupted_claims"] for row in summaries))


if __name__ == "__main__":
    raise SystemExit(main())
