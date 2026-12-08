"""Read linear Gomoku SGF position records used by the PCN tactical suite."""
import re

import numpy as np


def sgf_positions(directory):
    for path in sorted(directory.rglob("*.sgf")):
        record = path.read_text(encoding="utf-8-sig")
        match = re.search(r"SZ\[(\d+)\]", record)
        if not match or not 5 <= int(match[1]) <= 25:
            raise ValueError(f"Invalid SGF board size in {path}")
        size = int(match[1])
        grid = np.zeros((size, size), dtype=np.int32)
        last = -1
        for color, x, y in re.findall(r";\s*([BW])\[([a-y])([a-y])\]", record):
            last = 1 if color == "B" else -1
            row, col = ord(y) - 97, ord(x) - 97
            if not (row < size and col < size) or grid[row, col]:
                raise ValueError(f"Invalid SGF move in {path}")
            grid[row, col] = last
        to_play = re.search(r"PL\[([BW])\]", record)
        side = (1 if to_play[1] == "B" else -1) if to_play else -last
        yield path, grid, side
