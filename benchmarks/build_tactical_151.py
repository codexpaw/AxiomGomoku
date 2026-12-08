"""Rebuild the checked 151 benchmark from separate upstream source files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.tactical_positions import CELLS, SGF_MOVE, SIZE, five, load_positions

SOURCE_COMMIT = "74ea47e6c2e584cce1f6014cda4141a8a70ffbbf"
SOURCE_HASHES = {
    "board2action_from_dir.txt": "4bc567234c46b1440f507a36f1625958242728b84f977fb15b6f159ec15ce408",
    "manually_added_step_str2move.txt": "fee8211be7c208b06864aa0b849714b0c4cea302c73791d1a161002fe0c45603",
}


def board_for(sequence):
    board = [0] * CELLS
    for i, move in enumerate(sequence):
        if not 0 <= move < CELLS or board[move]:
            raise ValueError(f"Illegal move {move} at ply {i + 1}")
        player = (1, -1)[i % 2]
        board[move] = player
        if five(board, move, player):
            return None
    return board


def signature(board):
    images = []
    for transpose in (False, True):
        for flip_x in (False, True):
            for flip_y in (False, True):
                image = bytearray(b"\x01" * CELLS)
                for point, player in enumerate(board):
                    row, col = divmod(point, SIZE)
                    if transpose:
                        row, col = col, row
                    if flip_x:
                        col = SIZE - 1 - col
                    if flip_y:
                        row = SIZE - 1 - row
                    image[row * SIZE + col] = player + 1
                images.append(image)
    return hashlib.sha256(b"\x02" + bytes(min(images))).hexdigest()


def square(token):
    match = re.fullmatch(r"([a-o])([1-9]|1[0-5])", token)
    if not match:
        raise ValueError(f"Invalid source coordinate {token}")
    return (int(match[2]) - 1) * SIZE + ord(match[1]) - 97


def write_sgf(sequence):
    moves = []
    for ply, point in enumerate(sequence):
        row, col = divmod(point, SIZE)
        moves.append(f';{"BW"[ply % 2]}[{chr(col + 97)}{chr(row + 97)}]')
    return ("(;GM[4]FF[4]CA[UTF-8]SZ[15]RU[Freestyle]" + "".join(moves) + ")\n").encode()


def assemble(pcn, additions):
    selected = []
    seen = set()
    for identifier in range(1, 78):
        path = pcn / f"{identifier}.sgf"
        raw = path.read_bytes()
        history = SGF_MOVE.findall(raw.decode("utf-8-sig"))
        if not history or [kind for kind, *_ in history] != list("BW" * (len(history) // 2)):
            raise ValueError(f"Invalid PCN history: {path}")
        sequence = [(ord(y) - 97) * SIZE + ord(x) - 97 for _, x, y in history]
        board = board_for(sequence)
        if board is None:
            raise ValueError(f"Terminal PCN position: {path}")
        key = signature(board)
        seen.add(key)
        selected.append((raw, len(sequence), key, {"source": "PCN77"}))

    source_seen = set()
    for name, expected_hash in SOURCE_HASHES.items():
        path = additions / name
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_hash:
            raise ValueError(f"Expected {name} from source revision {SOURCE_COMMIT}")
        for line_number, line in enumerate(raw.decode().splitlines(), 1):
            prefix, recommendation = line.strip().split(":")
            sequence = [square(token) for token in prefix.split("_")] if prefix else []
            if len(sequence) % 2:
                raise ValueError(f"Expected black to move in {name}:{line_number}")
            board = board_for(sequence)
            if board is None:
                continue
            if board[square(recommendation)]:
                raise ValueError(f"Occupied reference move in {name}:{line_number}")
            key = signature(board)
            duplicate = key in source_seen or key in seen
            source_seen.add(key)
            if duplicate or len(sequence) < 8:
                continue
            seen.add(key)
            selected.append((write_sgf(sequence), len(sequence), key,
                             {"source": f"fucusy/{name}", "source_commit": SOURCE_COMMIT,
                              "source_line": line_number}))
    if len(selected) != 151:
        raise ValueError(f"Expected 151 positions, selected {len(selected)}")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcn", type=Path, required=True, help="Directory containing the original 1.sgf to 77.sgf")
    parser.add_argument("--additional-source", type=Path, required=True, help="Directory with both pinned source text files")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    cases = assemble(args.pcn, args.additional_source)
    args.output.mkdir(parents=True)
    (args.output / "sgf").mkdir()
    with (args.output / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
        for identifier, (raw, plies, key, source) in enumerate(cases, 1):
            filename = f"sgf/{identifier}.sgf"
            (args.output / filename).write_bytes(raw)
            entry = dict(id=identifier, **source, size=SIZE, rule="freestyle", turn="black", plies=plies,
                         key_d4=key, sgf_sha256=hashlib.sha256(raw).hexdigest(), file=filename)
            manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"Verified {len(load_positions(args.output))} positions in {args.output}")


if __name__ == "__main__":
    main()
