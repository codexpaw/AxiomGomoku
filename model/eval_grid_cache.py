"""Shared, cross-stream-safe coordinates for dense Gomoku forwards."""
import threading

import torch


def _make_grid(batch, height, width, device):
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.long, device=device),
        torch.arange(width, dtype=torch.long, device=device),
        indexing="ij",
    )
    cells = height * width
    offsets = torch.arange(0, (batch + 1) * cells, cells, dtype=torch.int32, device=device)
    return y.flatten().repeat(batch), x.flatten().repeat(batch), offsets


class DenseEvalGridCache:
    MAX_ENTRIES = 32

    def __init__(self):
        self._lock = threading.Lock()
        self._entries = {}

    def __len__(self):
        with self._lock:
            return len(self._entries)

    def clear(self):
        with self._lock:
            self._entries.clear()

    def get(self, batch, height, width, device):
        if torch.compiler.is_compiling():
            # Model forward may be compiled independently of the native runner.
            return _make_grid(batch, height, width, device)

        key = batch, height, width, device
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry[1] == stream:
                # A CUDA graph normally reads its own side-stream warmup grid.
                return entry[0]

            if stream is not None:
                with torch.cuda.device(device):
                    if torch.cuda.is_current_stream_capturing():
                        # A foreign-stream event or a capture-private tensor
                        # must never leak into the eager shape cache.
                        return _make_grid(batch, height, width, device)

            if entry is None:
                grid = _make_grid(batch, height, width, device)
                if len(self._entries) < self.MAX_ENTRIES:
                    event = None
                    if stream is not None:
                        event = torch.cuda.Event()
                        event.record(stream)
                    self._entries[key] = (grid, stream, event)
                return grid

        grid, _, event = entry
        stream.wait_event(event)
        for tensor in grid:
            tensor.record_stream(stream)
        return grid


class DenseEvalGridOwner:
    """Do not share runtime coordinates or synchronization on module copies."""

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_eval_grid_cache", None)
        state.pop("_grid_cache_lock", None)
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self.__dict__.pop("_grid_cache_lock", None)
        self._eval_grid_cache = DenseEvalGridCache()

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._eval_grid_cache.clear()
        return result
