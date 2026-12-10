"""Start training, the interactive server, or both from the same configuration."""
import argparse
import os
from pathlib import Path
import sys
import threading

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")


def http_bind_url(host: str, port: int) -> str:
    """Format a listening address, including IPv6 literal brackets."""
    address = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"http://{address}:{port}"


def configure_cuda_allocator():
    """Configure the fresh launcher before any CUDA/PyTorch imports."""
    canonical, legacy = "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"
    if canonical in os.environ or legacy in os.environ:
        if canonical in os.environ and legacy in os.environ and os.environ[canonical] != os.environ[legacy]:
            print(f"Conflicting {canonical} and {legacy}; keeping caller settings. Set only {canonical}.", file=sys.stderr)
        return
    if "torch" in sys.modules:
        print(f"PyTorch is already imported; set {canonical} before starting Python to configure the CUDA allocator.", file=sys.stderr)
        return
    os.environ[canonical] = "expandable_segments:True"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "server", "all"), default="all")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=2000, help="0 disables the background Arena")
    parser.add_argument("--eval-sims", type=int, default=1200, help="MCGS simulations per move for both evaluations")
    parser.add_argument("--eval-champ-games", type=int, default=40)
    parser.add_argument("--eval-bot-games", type=int, default=40)
    parser.add_argument("--eval-board-size", type=int, help="Override the main Arena board size (default: stage canonical size)")
    parser.add_argument("--killer-eval-suite", type=Path, help="Directory with the 151-position manifest (default: build/positions151)")
    parser.add_argument("--killer-eval-puzzles", type=int, default=151, help="How many suite positions to use for the Rapfi blind track")
    parser.add_argument("--killer-eval-sims", type=int, help="Killer simulation override (default: --eval-sims)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--muon-lr", type=float, default=None, help="Muon learning rate (defaults to --lr)")
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="muon")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--host", default="127.0.0.1", help="HTTP address (default: local connections only)")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--keep-champions", type=int, default=5)
    parser.add_argument("--local-stem", action="store_true", help="Use the historical MLP with 3x3 residual for comparison")
    parser.add_argument("--device", default=os.environ.get("GOMOKU_DEVICE"))
    parser.add_argument("--eval-device", default=None, help="Evaluation device (default: CUDA when available, otherwise CPU); use cpu to override")
    parser.add_argument("--self-play-workers", type=int, help="Independent self-play graphs (default: 2 on CUDA, 1 on CPU)")
    parser.add_argument("--proof-guide-evals", type=int, help="Optional KillerNet evaluations per guided tactical search")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--compile", dest="compile", action="store_true", help="Use Inductor for CUDA training (default)")
    execution.add_argument("--eager", dest="compile", action="store_false", help="Run training without Inductor")
    parser.set_defaults(compile=True)
    parser.add_argument("--fast-sims", type=int, default=20)
    parser.add_argument("--deep-sims", type=int, default=1400)
    parser.add_argument("--full-search-prob", type=float, default=0.10)
    parser.add_argument("--warmup-samples", type=int, default=1024)
    parser.add_argument("--source", choices=("auto", "self_play", "vs_heuristic"), default="auto")
    server_lifetime = parser.add_mutually_exclusive_group()
    server_lifetime.add_argument("--exit-after-training", action="store_true", default=True)
    server_lifetime.add_argument("--keep-server-after-training", action="store_false", dest="exit_after_training",
                                 help="Keep the web UI up after a completed round")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.fast_sims, args.deep_sims, args.warmup_samples) < 1:
        parser.error("steps, batch size, search budgets and warmup must be positive")
    if args.keep_champions < 1:
        parser.error("--keep-champions must be positive")
    if args.eval_interval < 0 or not 0 <= args.full_search_prob <= 1:
        parser.error("invalid evaluation interval or full-search probability")
    if args.self_play_workers is not None and not 1 <= args.self_play_workers <= 16:
        parser.error("self-play worker count must be in [1, 16]")
    if args.proof_guide_evals is not None:
        if not 0 <= args.proof_guide_evals <= 8:
            parser.error("proof guide evaluation count must be in [0, 8]")
        os.environ["GOMOKU_PROOF_GUIDE_EVALS"] = str(args.proof_guide_evals)
    if args.eval_sims < 1 or (args.killer_eval_sims is not None and args.killer_eval_sims < 1):
        parser.error("evaluation simulations must be positive")
    if not 0 <= args.killer_eval_puzzles <= 151 or any(n < 0 or n % 2 for n in (args.eval_champ_games, args.eval_bot_games)):
        parser.error("evaluation game counts must be nonnegative even integers; puzzle count must be in [0, 151]")
    if args.eval_board_size is not None and not 5 <= args.eval_board_size <= 25:
        parser.error("evaluation board size must be in [5, 25]")
    if args.checkpoint_dir is not None:
        os.environ["GOMOKU_CHECKPOINT_DIR"] = str(args.checkpoint_dir.resolve())
    if args.device is not None:
        os.environ["GOMOKU_DEVICE"] = args.device

    configure_cuda_allocator()
    server = None
    stop_requested = threading.Event()
    trainer = None
    errors = []

    def run_training():
        from runtime_config import project_path
        from training.persistence import training_writer
        with training_writer(project_path("GOMOKU_CHECKPOINT_DIR", "checkpoints")):
            run_owned_training()

    def run_owned_training():
        nonlocal trainer
        from training.train import GomokuTrainer

        trainer = GomokuTrainer(
            lr=args.lr, muon_lr=args.muon_lr, optimizer_type=args.optimizer, device=args.device, compile_enabled=args.compile,
            fast_sims=args.fast_sims, deep_sims=args.deep_sims, eval_sims=args.eval_sims,
            full_search_prob=args.full_search_prob,
            warmup_samples=args.warmup_samples, source_mode=args.source, eval_device=args.eval_device,
            eval_champ_games=args.eval_champ_games,
            eval_bot_games=args.eval_bot_games, eval_board_size=args.eval_board_size, killer_eval_puzzles=args.killer_eval_puzzles,
            killer_eval_sims=args.killer_eval_sims, killer_eval_suite=args.killer_eval_suite,
            self_play_workers=args.self_play_workers, keep_champions=args.keep_champions, local_stem=args.local_stem,
        )
        try:
            if not stop_requested.is_set():
                trainer.train_epoch(total_steps=args.steps, batch_size=args.batch_size, eval_interval=args.eval_interval)
        finally:
            # Also covers startup/warmup failures before training owns a worker finalizer.
            trainer.opponent_pool.close()

    def training_worker():
        try:
            run_training()
        except BaseException as error:
            errors.append(error)
        finally:
            if errors or args.exit_after_training:
                server.should_exit = True

    if args.mode == "train":
        run_training()
        return

    import uvicorn
    from server.app import app

    def request_training_stop():
        if stop_requested.is_set():
            return
        stop_requested.set()
        active = trainer
        if active is not None:
            active.stop_event.set()
            with active.pacing_cond:
                active.pacing_cond.notify_all()

    class TrainingServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started and not self.should_exit and not stop_requested.is_set():
                worker.start()

        def handle_exit(self, sig, frame):
            # Uvicorn can still be draining requests. Signal the training
            # workers now, rather than after the web server has stopped.
            request_training_stop()
            super().handle_exit(sig, frame)

    server_type = TrainingServer if args.mode == "all" else uvicorn.Server
    server = server_type(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning"))
    print(f"Gomoku web server listening on {http_bind_url(args.host, args.port)}")
    if args.mode == "server":
        try:
            server.run()
        except KeyboardInterrupt:
            pass
        return

    worker = threading.Thread(target=training_worker, name="gomoku-trainer")
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        request_training_stop()
        if worker.ident is not None:
            worker.join()
    if errors:
        raise RuntimeError("Training worker failed") from errors[0]


if __name__ == "__main__":
    main()
