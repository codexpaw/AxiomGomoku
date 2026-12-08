"""Load and validate the shared Freestyle tactical suite format."""

from dataclasses import dataclass
import hashlib
import json
import re


SIZE = 15
CELLS = SIZE * SIZE
KILLER_SUITE_POSITIONS = 151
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


def load_positions(directory, expected=KILLER_SUITE_POSITIONS):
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
