"""Keep the checked 151 and extend with 349 independently selected Freestyle setups."""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import re
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from build_tactical_151 import board_for, signature, write_sgf
from match_151 import SIZE, five, load_positions


VCF_BANK = "实战VCF.json"
REPOSITORY = "lfz084/renju"
REVISION = "4684063ea750b8ce10a367eb97f79c0c30219c82"
GIT_BLOBS = {
    VCF_BANK: "6c08fca061cf67e543f6f179ce92c6c5482939bf",
    "三手胜五子棋题解_puzzle.json": "45c23eba9c3d0c671abe8eca07bd879e098f4144",
    "五子棋发阳论残本1.4_puzzle.json": "b2ccfb6f1c79d109ef068cfdbccf3036acacb132",
    "冈部宽连珠习题_puzzle.json": "d341f04bab961995171a9e0fa4af28832db6612a",
    "坂田吾郎九段连珠教室_puzzle.json": "0b1cac51bc77675fd7b8389720eef1423d48991c",
    "天狗道场_puzzle.json": "15d4b77d1addccdcca75df218c89566243bdf60d",
    "大道五目_puzzle.json": "b080a6df157fb702fb5e7d53028a874c62e648f2",
    "新图巧百番_puzzle.json": "b24572de3ee87e54d84ee43a9d749fb69a6017bc",
}
OTHER_BANKS = (
    "三手胜五子棋题解_puzzle.json", "五子棋发阳论残本1.4_puzzle.json",
    "冈部宽连珠习题_puzzle.json", "坂田吾郎九段连珠教室_puzzle.json",
    "天狗道场_puzzle.json", "大道五目_puzzle.json", "新图巧百番_puzzle.json",
)
STONE = re.compile(r"([A-O])([1-9]|1[0-5])(?=[A-O]|$)")


def checked_blob(name, raw):
    git_object = f"blob {len(raw)}\0".encode() + raw
    if hashlib.sha1(git_object).hexdigest() != GIT_BLOBS[name]:
        raise ValueError(f"Unexpected Git object for {name} at {REVISION}")
    return raw


def fetch_banks(directory):
    directory.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/puzzle/json/{quote(name)}"
        with urlopen(url, timeout=30) as response:
            raw = checked_blob(name, response.read())
        (directory / name).write_bytes(raw)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(fetch, GIT_BLOBS))


def eligible(path, rng):
    raw = checked_blob(path.name, path.read_bytes())
    source_hash = hashlib.sha256(raw).hexdigest()
    rows = []
    for index, item in enumerate(json.loads(raw)["puzzles"], 1):
        if item.get("size") != SIZE or item.get("side") != 1:
            continue
        stones = item.get("stones", "")
        if not isinstance(stones, str):
            continue
        tokens = STONE.findall(stones)
        if "".join(column + row for column, row in tokens) != stones or len(tokens) < 10 or len(tokens) % 2:
            continue
        sequence = [(SIZE - int(row)) * SIZE + ord(column) - 65 for column, row in tokens]
        try:
            board = board_for(sequence)
        except ValueError:
            continue
        if board is None or any(five(board, point, 1) for point, value in enumerate(board) if not value):
            continue
        rows.append((signature(board), sequence, {
            "source": path.name, "source_row": index, "source_sha256": source_hash,
            "source_repository": REPOSITORY, "source_commit": REVISION,
            "source_path": f"puzzle/json/{path.name}", "source_blob": GIT_BLOBS[path.name],
            "source_rule": item.get("rule"), "source_mode": item.get("mode"),
        }))
    rng.shuffle(rows)
    return deque(rows)


def take(banks, count, seen):
    selected = []
    while len(selected) < count:
        if not any(banks):
            raise ValueError(f"Only {len(selected)} eligible distinct positions available, need {count}")
        for bank in banks:
            while bank:
                key, sequence, provenance = bank.popleft()
                if key in seen:
                    continue
                seen.add(key)
                selected.append((key, sequence, provenance))
                break
            if len(selected) == count:
                break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("puzzles", type=Path, help="Directory for the pinned GitHub JSON inputs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--download", action="store_true", help="Fetch all pinned input files directly from GitHub")
    args = parser.parse_args()
    if args.download:
        fetch_banks(args.puzzles)
    initial = load_positions(args.original)
    seen = {signature(case.board) for case in initial}
    if len(seen) != len(initial):
        raise ValueError("Original 151 must have unique D4 board identities")
    rng = random.Random(20261208)
    added = take([eligible(args.puzzles / VCF_BANK, rng)], 170, seen)
    added.extend(take([eligible(args.puzzles / bank, rng) for bank in OTHER_BANKS], 179, seen))
    original_manifest = (args.original / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    args.output.mkdir(parents=True)
    (args.output / "sgf").mkdir()
    with (args.output / "manifest.jsonl").open("x", encoding="utf-8") as stream:
        for line in original_manifest:
            fixture = json.loads(line)["file"]
            (args.output / fixture).write_bytes((args.original / fixture).read_bytes())
            stream.write(line + "\n")
        for identifier, (key, sequence, provenance) in enumerate(added, len(initial) + 1):
            raw, fixture = write_sgf(sequence), f"sgf/{identifier}.sgf"
            (args.output / fixture).write_bytes(raw)
            entry = dict(id=identifier, size=SIZE, rule="freestyle", turn="black", plies=len(sequence),
                         key_d4=key, sgf_sha256=hashlib.sha256(raw).hexdigest(), file=fixture, **provenance)
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    cases = load_positions(args.output, expected=500)
    assert len({signature(case.board) for case in cases}) == 500
    print(f"Verified {len(cases)} positions; additions: {dict(Counter(row[2]['source'] for row in added))}")


if __name__ == "__main__":
    main()
