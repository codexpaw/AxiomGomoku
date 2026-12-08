"""Measure graph overhead using a fixed evaluator and fresh search arenas."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module-dir", type=Path, default=Path(__file__).resolve().parents[1] / "engine")
    parser.add_argument("--sims", type=int, default=1400)
    parser.add_argument("--positions", type=int, default=20)
    args = parser.parse_args()
    sys.path.insert(0, str(args.module_dir))
    import mcgs_fast_ext as ext
    torch.set_num_threads(1)
    rng = np.random.default_rng(904)
    center_weights = torch.exp(-0.035 * torch.arange(-7, 8, dtype=torch.float32).square())
    policy = (center_weights[:, None] * center_weights).flatten()

    def dummy(features, legal):
        return policy.expand_as(legal).contiguous(), torch.zeros(features.size(0), dtype=torch.float32)

    boards = []
    for _ in range(args.positions):
        board = ext.FastBoard(15)
        grid = np.zeros(225, dtype=np.int8)
        grid[rng.choice(225, 10, replace=False)] = [1, -1] * 5
        board.set_board(grid.reshape(15, 15), 1)
        boards.append(board)

    engine = ext.FastMCGSEngine(discount_gamma=1.0)
    elapsed = 0.0
    visits = evaluations = skips = hits = 0
    for board in boards:
        engine.reset()
        start = time.perf_counter()
        p, _, move, *_ = engine.search(board, args.sims, 1.0, False, 0.3, 0.25, 15, dummy, -1, 0.75, 16)
        elapsed += time.perf_counter() - start
        assert move >= 0 and np.isclose(np.sum(p), 1.0)
        if hasattr(engine, "stats"):
            stats = engine.stats()
            visits += stats["root_visits"] - 1
            evaluations += stats["evaluations"]
            skips += stats["skipped_playouts"]
            hits += stats["transpositions"]
        else:
            visits += args.sims
    print(f"{visits:,} visits in {elapsed:.3f}s ({visits / elapsed:,.0f}/s); "
          f"{evaluations:,} evaluations, {hits:,} transpositions, {skips:,} catch-up playouts")


if __name__ == "__main__":
    main()
