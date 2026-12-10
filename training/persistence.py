"""Durable replacement for checkpoints and JSON metrics."""
from contextlib import contextmanager
import json
import os
import re
import shutil
import threading
from pathlib import Path
import tempfile

import torch


@contextmanager
def atomic_file(path, mode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if "b" in mode else {"encoding": "utf-8"}
    temporary = tempfile.NamedTemporaryFile(mode, dir=path.parent, prefix=f".{path.name}.", delete=False, **options)
    try:
        with temporary:
            yield temporary
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, path)
        if hasattr(os, "O_DIRECTORY"):
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


@contextmanager
def training_writer(directory):
    """One process may update one checkpoint directory; OS releases on exit."""
    path = Path(directory) / ".training.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another trainer already owns {path.parent}") from exc
        yield


def save_torch(data, path, *, pickle_protocol=2):
    with atomic_file(path, "wb") as output:
        torch.save(data, output, pickle_protocol=pickle_protocol)


def load_checkpoint_data(path, *, map_location="cpu"):
    """Read model/optimizer state without permitting arbitrary pickle globals."""
    data = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a checkpoint mapping in {path}")
    return data


def save_json(data, path):
    with atomic_file(path, "w") as output:
        json.dump(data, output, indent=2, ensure_ascii=False)


_PROMOTION_LOCK = threading.Lock()
_GENERATION_NAME = re.compile(r"[0-9]{20}\.pt")


def promote_torch(data, path, keep=5):
    """Keep the last accepted champions, in promotion order, including the incumbent."""
    if keep < 1:
        raise ValueError("At least one champion must be retained")
    path = Path(path)
    history = path.parent / f"{path.stem}_history"
    with _PROMOTION_LOCK:
        history.mkdir(parents=True, exist_ok=True)
        generations = sorted(p for p in history.iterdir()
                             if _GENERATION_NAME.fullmatch(p.name) and p.is_file() and not p.is_symlink())

        def archive():
            sequence = int(generations[-1].stem) + 1 if generations else 1
            destination = history / f"{sequence:020d}.pt"
            try:
                os.link(path, destination)
            except OSError:
                with path.open("rb") as source, atomic_file(destination, "wb") as output:
                    shutil.copyfileobj(source, output)
            generations.append(destination)

        # Import an existing incumbent, including a promotion whose history
        # link was interrupted. On filesystems without hardlinks the latest
        # archived copy carries the same file content.
        if path.is_file():
            if not generations or not _same_champion(path, generations[-1]):
                archive()
        save_torch(data, path)
        archive()
        for expired in generations[:-keep]:
            expired.unlink()


def _same_champion(alias, archived):
    if os.path.samefile(alias, archived):
        return True
    if alias.stat().st_size != archived.stat().st_size:
        return False
    with alias.open("rb") as left, archived.open("rb") as right:
        while True:
            chunk = left.read(1024 * 1024)
            if chunk != right.read(1024 * 1024):
                return False
            if not chunk:
                return True


def optimizer_layout_matches(optimizer, saved):
    """Validate or recognize a supported optimizer checkpoint layout."""
    checker = getattr(optimizer, "can_load_state_dict", None)
    if checker is not None:
        return checker(saved)
    current = optimizer.state_dict()

    def group_sizes(state):
        if not isinstance(state, dict) or "param_groups" not in state:
            return None
        return tuple(len(group["params"]) for group in state["param_groups"])

    if not isinstance(saved, dict) or ("adamw" in current) != ("adamw" in saved):
        return False
    if "adamw" not in current:
        return group_sizes(current) == group_sizes(saved)
    return (group_sizes(current["adamw"]) == group_sizes(saved["adamw"]) and
            group_sizes(current.get("muon")) == group_sizes(saved.get("muon")))


def checkpoint_round_state(checkpoint, requested_steps):
    """Read the saved round only when it really has independent progress metadata."""
    total = checkpoint.get("round_total_steps")
    current = checkpoint.get("round_curr_step")
    if type(total) is not int or type(current) is not int or not 0 <= current <= total or total <= 0:
        return requested_steps, 0, False, False
    complete = current == total and checkpoint.get("is_training_completed") is True
    interrupted = current < total or checkpoint.get("is_training_completed") is False
    return total, current, complete, interrupted


def model_sync_pairs(destination, source):
    """Validate an identical live inference shadow once, preserving tensor identities."""
    pairs = []
    if type(destination) is not type(source):
        raise ValueError("Inference shadow and training model types differ")
    # state_dict "keep_vars" returns the live parameters and persistent buffers;
    # avoid copying scratch buffers or revisiting checkpoint migration per sync.
    expected = destination.state_dict(keep_vars=True)
    actual = source.state_dict(keep_vars=True)
    if expected.keys() != actual.keys():
        raise ValueError("Inference shadow and training model tensor names differ")
    for name, dst in expected.items():
        src = actual[name]
        if (dst.shape, dst.dtype, dst.device, dst.layout) != (src.shape, src.dtype, src.device, src.layout):
            raise ValueError(f"Inference shadow tensor mismatch: {name}")
        pairs.append((dst, src))
    return tuple(pairs)
