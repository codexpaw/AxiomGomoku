"""Play the PCN tactical suite against Rapfi with equal per-move time limits."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.tactical_baseline import positions
from engine import genius_tss_ext
from engine.gomoku_board import GomokuBoard
from engine.rapfi_bot import RapfiBot


def play(grid, side, attacker, defender, budget_ms, plies, solver=None):
    board = GomokuBoard(len(grid))
    board.board[:] = grid
    board.current_player = side
    board.compute_zobrist_hash()
    for ply in range(plies):
        if board.current_player == side and solver is not None:
            solver.set_board(board.board, side)
            result = solver.solve(side, budget_ms)
            if result.status != genius_tss_ext.TSS_WIN or result.best_move < 0:
                return False, ply
            move = divmod(result.best_move, board.size)
        else:
            player = attacker if board.current_player == side else defender
            move = player.select_move(board)
        if not board.is_legal_move(*move):
            raise RuntimeError(f"illegal move {move}")
        board.step(*move)
        if board.is_game_over:
            return board.winner == side, ply + 1
    return False, plies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--budget-ms", type=int, default=25)
    parser.add_argument("--rapfi-reserve-ms", type=int, default=30,
                        help="Internal turn reserve observed in the bundled Rapfi build")
    parser.add_argument("--max-plies", type=int, default=24)
    args = parser.parse_args()
    new_wins = rapfi_wins = total = 0
    rapfi_time = args.budget_ms + args.rapfi_reserve_ms
    attacker, defender = RapfiBot(rapfi_time), RapfiBot(rapfi_time)
    solvers = {}
    try:
        for name, grid, side in positions(args.directory):
            n = len(grid)
            if n not in solvers:
                solvers[n] = genius_tss_ext.GeniusPastimeSolver(n)
            defender.clear_cache()
            new, np = play(grid, side, attacker, defender, args.budget_ms, args.max_plies, solvers[n])
            defender.clear_cache()
            attacker.clear_cache()
            rapfi, rp = play(grid, side, attacker, defender, args.budget_ms, args.max_plies)
            new_wins += new
            rapfi_wins += rapfi
            total += 1
            print(f"{name.stem}: proof engine {int(new)} in {np}, Rapfi {int(rapfi)} in {rp}", flush=True)
    finally:
        attacker.close()
        defender.close()
    print(f"Budget: proof engine {args.budget_ms}ms, Rapfi INFO timeout_turn {rapfi_time}ms")
    print(f"Against Rapfi defense: proof engine {new_wins}/{total}, Rapfi {rapfi_wins}/{total}")


if __name__ == "__main__":
    main()
