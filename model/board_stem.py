"""Depthwise directional convolution on packed square-board tokens."""

import threading

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.spatial_kernels import depthwise_cuda
from model.board_features import MAIN_LIVE_COLUMNS, live_main_linear


class GomokuConvStem(nn.Module):
    """Four nine-point line filters followed by a local intersection filter."""

    MAX_SIDE = 25
    DENSE_INDEX_CACHE_LIMIT = 8

    def __init__(self, in_channels, hidden_size, norm):
        super().__init__()
        width = max(16, min(64, hidden_size // 4))
        width = (width + 3) // 4 * 4
        self.width = width
        self.register_buffer("live_columns", torch.tensor(MAIN_LIVE_COLUMNS), persistent=False)
        self.input_proj = nn.Linear(in_channels, hidden_size, bias=False)
        self.input_norm = norm(hidden_size)
        self.reduce = nn.Linear(in_channels, width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.expand = nn.Linear(width, hidden_size, bias=False)
        self.line_kernel = nn.Parameter(torch.empty(4, 9, width // 4))
        self.cross_kernel = nn.Parameter(torch.empty(9, width))
        nn.init.normal_(self.line_kernel, std=9 ** -0.5)
        nn.init.normal_(self.cross_kernel, std=9 ** -0.5)
        self.register_buffer("line_offsets", torch.tensor([
            (i * dy, i * dx) for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1))
            for i in range(-4, 5)
        ]), persistent=False)
        self.register_buffer("cross_offsets", torch.tensor([
            (dy, dx) for dy in range(-1, 2) for dx in range(-1, 2)
        ]), persistent=False)
        self.register_buffer("directions", torch.arange(4)[None, :, None], persistent=False)
        self._reset_dense_cache()

    def _reset_dense_cache(self):
        self._dense_indices = {}
        self._dense_indices_lock = threading.Lock()

    def __getstate__(self):
        # Copy/pickle only model state; cache entries can contain CUDA events,
        # and neither the cache nor a lock belongs in a new module/shadow.
        state = super().__getstate__()
        state.pop("_dense_indices", None)
        state.pop("_dense_indices_lock", None)
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._reset_dense_cache()

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        with self._dense_indices_lock:
            self._dense_indices.clear()
        return result

    def _spatial_indices(self, grid_y, grid_x, sample_ids, batch):
        side = self.MAX_SIDE
        n = grid_y.shape[0]
        base = sample_ids * (side * side)
        vertex = base + grid_y * side + grid_x
        lookup = vertex.new_full((batch * side * side,), n)
        lookup = lookup.scatter(0, vertex, torch.arange(n, device=vertex.device, dtype=vertex.dtype))

        def neighbors(offsets):
            y = grid_y[:, None] + offsets[:, 0]
            x = grid_x[:, None] + offsets[:, 1]
            valid = (y >= 0) & (x >= 0) & (y < side) & (x < side)
            addr = base[:, None] + y.clamp(0, side - 1) * side + x.clamp(0, side - 1)
            return torch.where(valid, lookup[addr], n)

        return neighbors(self.line_offsets).reshape(-1, 4, 9), neighbors(self.cross_offsets)

    def _project(self, raw, index):
        line_idx, cross_idx = index
        center = live_main_linear(self.input_proj, raw, self.live_columns)
        low = F.silu(live_main_linear(self.reduce, raw, self.live_columns))
        fused = raw.is_cuda and not self.training and torch.is_inference_mode_enabled() and depthwise_cuda is not None
        if fused:
            along = depthwise_cuda(low, line_idx, self.line_kernel, 4)
        else:
            lines = low.reshape(-1, 4, self.width // 4)
            lines = torch.cat((lines, lines.new_zeros((1, 4, self.width // 4))))
            along = lines[line_idx, self.directions]
            along = (along * self.line_kernel.to(low.dtype)).sum(dim=2).reshape(-1, self.width)
        mixed = F.silu(self.mix(low + F.silu(along)))
        if fused:
            cross = depthwise_cuda(mixed, cross_idx, self.cross_kernel, 1)
        else:
            padded = torch.cat((mixed, mixed.new_zeros((1, self.width))))
            cross = (padded[cross_idx] * self.cross_kernel.to(mixed.dtype)).sum(dim=1)
        return center + self.expand(mixed + F.silu(cross))

    def project_packed(self, raw, grid_y, grid_x, sample_ids, batch):
        return self._project(raw, self._spatial_indices(grid_y, grid_x, sample_ids, batch))

    def forward(self, raw, grid_y, grid_x, sample_ids, batch):
        return self.input_norm(F.silu(self.project_packed(raw, grid_y, grid_x, sample_ids, batch)))

    def dense_indices(self, batch, height, width, device):
        y, x = torch.meshgrid(torch.arange(height, device=device),
                              torch.arange(width, device=device), indexing="ij")
        area = height * width
        ids = torch.arange(batch, device=device).repeat_interleave(area)
        return self._spatial_indices(y.flatten().repeat(batch), x.flatten().repeat(batch), ids, batch)

    def _uncached_dense_indices(self, grid_y, grid_x, batch, area):
        ids = torch.arange(batch, device=grid_y.device).repeat_interleave(area)
        return self._spatial_indices(grid_y, grid_x, ids, batch)

    def _eager_dense_indices(self, grid_y, grid_x, batch, height, width, device):
        stream = None
        area = height * width
        if device.type == "cuda":
            with torch.cuda.device(device):
                # A graph's dedicated static input is supplied by the normal
                # runner. Do not publish transient graph allocations otherwise.
                if torch.cuda.is_current_stream_capturing():
                    return self._uncached_dense_indices(grid_y, grid_x, batch, area)
                stream = torch.cuda.current_stream(device)

        key = (batch, height, width, device)
        with self._dense_indices_lock:
            entry = self._dense_indices.get(key)
            if entry is None:
                index = self._uncached_dense_indices(grid_y, grid_x, batch, area)
                event = None
                if stream is not None:
                    event = torch.cuda.Event()
                    event.record(stream)
                entry = (index, stream, event)
                if len(self._dense_indices) >= self.DENSE_INDEX_CACHE_LIMIT:
                    del self._dense_indices[next(iter(self._dense_indices))]
                self._dense_indices[key] = entry

        index, producer, event = entry
        if stream is not None and stream != producer:
            # Publication means the kernels have been queued, not completed.
            # A consumer also outlives the cache entry if another thread evicts it.
            stream.wait_event(event)
            for tensor in index:
                tensor.record_stream(stream)
        return index

    def forward_dense(self, raw, grid_y, grid_x, batch, height, width, frozen_indices=None):
        if frozen_indices is not None:
            index = frozen_indices
        elif torch.compiler.is_compiling():
            # Do not trace Python synchronization or specialize on cache contents.
            index = self._uncached_dense_indices(grid_y, grid_x, batch, height * width)
        else:
            index = self._eager_dense_indices(grid_y, grid_x, batch, height, width, raw.device)
        return self.input_norm(F.silu(self._project(raw, index)))
