"""Replay hot, fixed-shape CUDA search batches with the eager network's kernels."""

from collections import OrderedDict
from dataclasses import dataclass
from copy import copy
import os
from concurrent.futures import Future
import threading
import time
from weakref import WeakKeyDictionary

import torch


@dataclass
class WeightMirrors:
    entries: tuple
    versions: tuple


@dataclass
class Capture:
    graph: torch.cuda.CUDAGraph
    features: torch.Tensor
    mask: torch.Tensor
    outputs: dict[str, torch.Tensor]
    last_replay: torch.cuda.Event
    angles: tuple[torch.Tensor, torch.Tensor] | None
    rope_version: tuple[int, ...] | None
    stem_indices: tuple[torch.Tensor, torch.Tensor] | None
    weight_mirrors: WeightMirrors
    host_rows: torch.Tensor | None
    host_layout: tuple
    storage_refs: tuple[torch.Tensor, ...]
    shadow: torch.nn.Module
    pending: bool = False

    def wait(self):
        if self.pending:
            self.last_replay.synchronize()
            self.pending = False

    def __del__(self):
        # Weak-key caches can disappear when the live model is collected.
        # The graph and its static tensors must outlive any queued clones.
        try:
            self.wait()
        except Exception:
            # CUDA may have already shut down during interpreter teardown.
            pass


_CACHES = WeakKeyDictionary()
_CACHES_LOCK = threading.Lock()
_CAPTURE_LOCK = threading.Lock()
_GRAPH_BUCKETS = (1, 4, 8, 16, 32, 64)
_GRAPH_CACHE_LIMIT = len(_GRAPH_BUCKETS)
_GRAPH_KEY_HISTORY = _GRAPH_CACHE_LIMIT * 8
_GRAPH_WARMUPS = 6


def _bucket_size(batch: int) -> int:
    if batch < 1:
        return 0
    for size in _GRAPH_BUCKETS:
        if batch <= size:
            return size
    return 0


def _rope_version(rope):
    return tuple(parameter._version for parameter in (*rope.parameters(), *rope.buffers()))


def _autocast_weight_mirrors(model, dtype):
    """Use the same autocast conversions, but persist them across graph replays."""
    items=[]
    for prefix, module in model.named_modules():
        if type(module) not in (torch.nn.Linear, torch.nn.Conv2d):
            continue
        for name, p in module.named_parameters(recurse=False):
            if p.dtype != torch.float32 or not p.is_cuda:
                continue
            # Versions are needed for hot checkpoint sync. Do not memoize
            # inference tensors without version counters.
            if torch.is_inference(p):
                continue
            items.append((prefix+"."+name, p, p.detach().to(dtype)))
    return tuple(items)


def _refresh_mirrors(cache):
    versions=tuple(param._version for _,param,_ in cache.entries)
    if versions != cache.versions:
        for (_,param,low), old, new in zip(cache.entries,cache.versions,versions):
            if old!=new:
                low.copy_(param)
        cache.versions=versions


def _inference_shadow(module, weights, prefix=""):
    # Copy only the module topology: captured inference must never temporarily
    # swap parameters on the live model (which can also serve eager readers).
    result=copy(module)
    result._parameters=dict(module._parameters)
    result._buffers=dict(module._buffers)
    if (hasattr(module, "_eval_grid_cache")
            and result._eval_grid_cache is module._eval_grid_cache):
        # Side warmups create their own coordinates; never use another
        # streaming eager reader's not-yet-produced grid.
        result._eval_grid_cache = type(module._eval_grid_cache)()
        if hasattr(module, "_grid_cache_lock"):
            result._grid_cache_lock = threading.Lock()
    for key in result._parameters:
        chosen=weights.get(prefix + key)
        if chosen is not None:
            result._parameters[key]=chosen
    result._modules={key:(_inference_shadow(child, weights, prefix+key+".") if child is not None else None)
                     for key,child in module._modules.items()}
    return result


def _capture_angles(rope, features, dtype):
    board = torch.arange(features.shape[-1], device=features.device)
    y, x = torch.meshgrid(board, board, indexing="ij")
    phase = rope._phase(y.flatten(), x.flatten(), features.device)
    batch = features.shape[0]
    return phase.cos().to(dtype).repeat(batch, 1, 1), phase.sin().to(dtype).repeat(batch, 1, 1)


class SearchGraphs:
    def __init__(self):
        self.lock = threading.Lock()
        self.captures = OrderedDict()
        self.seen = OrderedDict()
        self.disabled = OrderedDict()
        self.parameter_addresses = None
        self.mirror_by_stream = {}

    @staticmethod
    def _remember(history, key, value):
        history[key] = value
        history.move_to_end(key)
        if len(history) > _GRAPH_KEY_HISTORY:
            history.popitem(last=False)

    def _evict_one(self, shape):
        # Prefer the previous curriculum size, then genuine LRU even when
        # every capture has the same board size (stream/options can differ).
        key = next((k for k,c in self.captures.items() if c.features.shape[-2:] != shape),
                   next(iter(self.captures)))
        old = self.captures[key]
        old.wait()
        del self.captures[key]
        self.seen.pop(key, None)
        mirror_key = key[:3]
        if not any(k[:3] == mirror_key for k in self.captures):
            self.mirror_by_stream.pop(mirror_key, None)

    def _clear(self):
        for capture in self.captures.values():
            capture.wait()
        self.captures.clear()
        self.mirror_by_stream.clear()
        self.seen.clear()
        self.disabled.clear()

    def forward(self, model, features, mask, dtype, options, outputs, to_host=False):
        stream = torch.cuda.current_stream(features.device)
        batch = features.shape[0]
        bucket = _bucket_size(batch)
        bucket_shape = (bucket, *features.shape[1:])
        mask_name, mask_tensor = next(iter(mask.items()))
        key = (features.device, stream.cuda_stream, dtype, features.dtype, bucket_shape,
               mask_name, mask_tensor.dtype, tuple(mask_tensor.shape[1:]), tuple(options.items()), tuple(outputs), to_host)
        addresses = tuple(tensor.data_ptr() for tensor in (*model.parameters(), *model.buffers()))
        with self.lock:
            if addresses != self.parameter_addresses:
                self._clear()
                self.parameter_addresses = addresses
            ready = self.captures.get(key)
            if ready is None:
                if key in self.disabled:
                    self.disabled.move_to_end(key)
                    return model(features, **options, **mask)
                count = self.seen.get(key, 0) + 1
                self._remember(self.seen, key, count)
                if count < _GRAPH_WARMUPS:
                    return model(features, **options, **mask)
                if len(self.captures) >= _GRAPH_CACHE_LIMIT:
                    self._evict_one(features.shape[-2:])
                try:
                    mirror_key=key[:3]
                    mirrors=self.mirror_by_stream.get(mirror_key)
                    if mirrors is None:
                        entries=_autocast_weight_mirrors(model,dtype)
                        mirrors=WeightMirrors(entries,tuple(param._version for _,param,_ in entries))
                    _refresh_mirrors(mirrors)
                    ready = self.capture(
                        model, features, mask_tensor, mask_name, bucket, dtype, options, outputs, stream, to_host, mirrors
                    )
                    self.mirror_by_stream[mirror_key]=mirrors
                except RuntimeError:
                    self._remember(self.disabled, key, None)
                    return model(features, **options, **mask)
                self.captures[key] = ready
                self.seen.pop(key, None)
            self.captures.move_to_end(key)
            try:
                if batch < bucket:
                    ready.features[:batch].copy_(features)
                    ready.features[batch:].copy_(features[-1:])
                    ready.mask[:batch].copy_(mask_tensor)
                    ready.mask[batch:].copy_(mask_tensor[-1:])
                else:
                    ready.features.copy_(features)
                    ready.mask.copy_(mask_tensor)
                if ready.angles is not None:
                    version = _rope_version(model.rope_2d)
                    if version != ready.rope_version:
                        for fixed, current in zip(ready.angles, _capture_angles(model.rope_2d, ready.features, dtype)):
                            fixed.copy_(current)
                        ready.rope_version = version
                _refresh_mirrors(ready.weight_mirrors)
                ready.graph.replay()
                if to_host:
                    # A new CPU buffer for each call; never return graph storage.
                    rows = ready.host_rows[:batch].cpu()
                    return {name: rows[:, start:end].reshape(batch, *shape)
                            for name,start,end,shape in ready.host_layout}
                # Clones are queued after replay on the same caller stream.
                return {name: value[:batch].clone() for name, value in ready.outputs.items()}
            finally:
                # Include copies/refreshes issued before an exception, plus the
                # output clones issued after replay, in the lifetime fence.
                ready.last_replay.record(stream)
                ready.pending = True

    @staticmethod
    def capture(model, features, mask, mask_name, bucket, dtype, options, outputs, stream, to_host, mirrors):
        if torch.cuda.mem_get_info(features.device)[0] < 768 * 1024**2:
            raise RuntimeError("Insufficient space for a CUDA search graph")
        graph = torch.cuda.CUDAGraph()
        batch = features.shape[0]
        if batch < bucket:
            fixed_x = features.new_empty((bucket, *features.shape[1:]))
            fixed_x[:batch].copy_(features)
            fixed_x[batch:].copy_(features[-1:])
            fixed_mask = mask.new_empty((bucket, *mask.shape[1:]))
            fixed_mask[:batch].copy_(mask)
            fixed_mask[batch:].copy_(mask[-1:])
        else:
            fixed_x, fixed_mask = features.clone(), mask.clone()
        # On larger waves the compute already hides this overhead. Use
        # the original replay kernels there to keep the graph buffers compact.
        angles = _capture_angles(model.rope_2d, fixed_x, dtype) if bucket < 16 else None
        version = _rope_version(model.rope_2d) if angles is not None else None
        stem = model.token_stem
        stem_indices = (stem.dense_indices(bucket, features.shape[-2], features.shape[-1], features.device)
                        if hasattr(stem, "dense_indices") else None)
        frozen_model = _inference_shadow(model, {key: low for key,_,low in mirrors.entries})
        # Keep a detached reference to the exact storage read by the graph:
        # holding the Parameter object alone is insufficient if its .data is
        # replaced, and the model can outlive an old registered buffer.
        storage_refs = tuple(t.detach() for t in (*frozen_model.parameters(), *frozen_model.buffers()))
        side = torch.cuda.Stream(device=features.device)
        side.wait_stream(stream)

        def forward():
            result = frozen_model(fixed_x, **options, **{mask_name: fixed_mask}, inference_angles=angles,
                                  replayable=angles is None, stem_indices=stem_indices)
            result = {name: result[name] for name in outputs}
            host_rows = None
            if to_host:
                host_rows = torch.cat(tuple(v.reshape(bucket, -1).float() for v in result.values()), dim=1)
            return result, host_rows

        try:
            with _CAPTURE_LOCK, torch.autocast("cuda", dtype=dtype, cache_enabled=False):
                with torch.cuda.stream(side):
                    forward()
                    forward()
                stream.wait_stream(side)
                with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
                    result, host_rows = forward()
        except Exception:
            # Side warmups may have consumed tensors allocated by the caller
            # stream. Do not release those tensors while it is still running.
            side.synchronize()
            raise
        layout=[]
        if to_host:
            i=0
            for k,v in result.items():
                n=v.numel()//bucket
                layout.append((k,i,i+n,v.shape[1:]))
                i+=n
        return Capture(graph, fixed_x, fixed_mask, result, torch.cuda.Event(), angles, version,
                       stem_indices, mirrors, host_rows, tuple(layout), storage_refs, frozen_model)


def search_forward(model, features, mask, dtype, *, tactical=False, full_board=True, ownership=False, to_host=False):
    if tactical:
        kwargs = {"candidate_mask": mask}
        options = {"search_only": True}
        outputs = ("policy_probs", "outcome_probs")
    else:
        kwargs = {"legal_mask": mask}
        options = {"assume_full_board": full_board, "search_only": True, "need_ownership": ownership}
        outputs = (("policy_probs", "value", "wdl_probs", "moves_left_fraction", "ownership")
                   if ownership else ("policy_probs", "value", "wdl_probs", "moves_left_fraction"))

    if (not features.is_cuda or model.training or not full_board
            or _bucket_size(features.shape[0]) == 0
            or features.shape[-1] != features.shape[-2] or features.shape[-1] > 19
            or os.environ.get("GOMOKU_CUDA_GRAPH", "1") == "0"):
        return model(features, **options, **kwargs)
    with _CACHES_LOCK:
        cache = _CACHES.get(model)
        if cache is None:
            cache = _CACHES[model] = SearchGraphs()
    return cache.forward(model, features, kwargs, dtype, options, outputs, to_host)


def pack_cuda_search_outputs(outputs):
    """Transfer eager search outputs once without repacking graph results."""
    if not outputs["policy_probs"].is_cuda:
        return outputs
    items = [(name, value.float()) for name, value in outputs.items()]
    packed = torch.cat([value.flatten() for _, value in items]).cpu()
    result = {}
    start = 0
    for name, value in items:
        end = start + value.numel()
        result[name] = packed[start:end].view(value.shape)
        start = end
    return result


class BatchInferenceServer:
    """Coalesce concurrent search worker requests into shared GPU batches."""
    def __init__(self, model, device, dtype, model_lock, max_batch: int = 64, max_wait_s: float = 0.0005, *, tactical: bool = False):
        self.model = model
        self.device = torch.device(device)
        self.dtype = dtype
        self.model_lock = model_lock
        self.max_batch = max_batch
        self.max_wait_s = max_wait_s
        self.tactical = tactical
        self._cond = threading.Condition()
        self._pending = []
        self._closed = False
        self._thread = None

    def submit(self, features_cpu, mask_cpu, *, full_board: bool = True, ownership: bool = False):
        fut = Future()
        item = (features_cpu, mask_cpu, full_board, ownership, fut)
        with self._cond:
            if self._closed:
                raise RuntimeError("BatchInferenceServer is closed")
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="gomoku-batch-infer", daemon=True)
                self._thread.start()
            self._pending.append(item)
            self._cond.notify()
        return fut.result()

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join()

    def _loop(self):
        while True:
            with self._cond:
                while not self._pending and not self._closed:
                    self._cond.wait()
                if not self._pending and self._closed:
                    return
                deadline = time.monotonic() + self.max_wait_s
                while len(self._pending) < 2 and not self._closed:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._cond.wait(timeout=rem)
                head = self._pending.pop(0)
                key = (tuple(head[0].shape[1:]), head[2], head[3])
                group = [head]
                total = head[0].shape[0]
                remaining = []
                for req in self._pending:
                    req_key = (tuple(req[0].shape[1:]), req[2], req[3])
                    if not head[3] and req_key == key and total + req[0].shape[0] <= self.max_batch:
                        group.append(req)
                        total += req[0].shape[0]
                    else:
                        remaining.append(req)
                self._pending = remaining
            self._dispatch(group)

    def _dispatch(self, group):
        try:
            if len(group) == 1:
                features_cpu, masks_cpu = group[0][:2]
            else:
                features_cpu = torch.cat([g[0] for g in group], dim=0)
                masks_cpu = torch.cat([g[1] for g in group], dim=0)
            feats = features_cpu.to(self.device, non_blocking=True)
            masks = masks_cpu.to(self.device, non_blocking=True)
            full_board, want_own = group[0][2], group[0][3]
            with self.model_lock, torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=self.dtype, enabled=self.device.type == "cuda"
            ):
                infer_net = getattr(self.model, "_orig_mod", self.model)
                out = search_forward(infer_net, feats, masks, self.dtype, tactical=self.tactical,
                                     full_board=full_board, ownership=want_own, to_host=True)
                # The callers may use different streams: finish any eager CUDA
                # output transfer before releasing the model lock.
                if out["policy_probs"].is_cuda:
                    out = pack_cuda_search_outputs(out)
            offset = 0
            for feat_i, _, _, _, fut in group:
                n = feat_i.shape[0]
                sl = slice(offset, offset + n)
                sliced = {k: v[sl] for k, v in out.items()}
                fut.set_result(sliced)
                offset += n
        except BaseException as exc:
            for _, _, _, _, fut in group:
                if not fut.done():
                    fut.set_exception(exc)
