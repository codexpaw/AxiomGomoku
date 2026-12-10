"""Frozen per-round KillerNet teacher and sparse, non-proof MCGS hints."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import threading
import time

import numpy as np
import torch

from engine import genius_tss_ext
from engine.gomoku_board import GomokuBoard
from model.feature_encoder import main_tail_offset
from model.killer_feature_encoder import KillerFeatureEncoder
from model.killer_net import GomokuKillerNet
from training.persistence import load_checkpoint_data, save_torch

LOG = logging.getLogger(__name__)


def freeze_teacher(checkpoint_dir, round_base, expected=None):
    """Publish one immutable teacher per main round. Never load running weights."""
    root = Path(checkpoint_dir)
    snapshot = root / "tactical_teacher" / f"round-{round_base:012d}.pt"
    if snapshot.exists():
        data = load_checkpoint_data(snapshot)
        if data["round_base"] != round_base or (expected and data["revision"] != expected):
            raise RuntimeError("Killer teacher does not match the resumed main round")
        return data
    if expected:
        raise FileNotFoundError(f"Pinned Killer teacher is missing: {snapshot}")
    for name in ("killer_net_best.pt", "killer_net_latest.pt"):
        try:
            data = read_trained_teacher(root / "killer" / name, round_base)
        except FileNotFoundError:
            continue
        if data is not None:
            save_torch(data, snapshot)
            return data
    return None


def read_trained_teacher(source, round_base=0):
    """Read a trained checkpoint without publishing a round snapshot."""
    checkpoint = load_checkpoint_data(source)
    step = int(checkpoint.get("step_count", 0))
    if step <= 0:
        return None
    state = {k.removeprefix("_orig_mod."): v for k, v in checkpoint["model_state"].items()}
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite Killer teacher tensor: {key}")
        h.update(repr((key, str(value.dtype), tuple(value.shape))).encode())
        h.update(memoryview(value.contiguous().reshape(-1).view(torch.uint8).numpy()))
    return {"revision": h.hexdigest(), "round_base": round_base, "model_state": state,
            "source": source.name, "step_count": step}


@dataclass(frozen=True)
class TacticalMix:
    root_cap: float = 0.25
    leaf_cap: float = 0.10
    win_threshold: float = 0.75
    policy_threshold: float = 0.35
    policy_margin: float = 0.30
    power: float = 2.0


DEFAULT_MIX = TacticalMix()


@dataclass(frozen=True)
class ConfiguredTeacher:
    """Per-consumer immutable controls; shared raw predictions may be reused."""
    expert: "TacticalExpert"
    mix: TacticalMix

    @property
    def revision(self):
        return self.expert.revision, self.mix

    def session(self, size, target):
        return self.expert.session(size, target, mix=self.mix)



def hints_from_predictions(policy, outcome, masks, *, root, mix=DEFAULT_MIX):
    """Global WIN and policy sharpness are gating signals, not point-win odds."""
    hints = torch.zeros((len(policy), 2), dtype=torch.float32)
    hints[:, 0] = -1
    for i, (p, o, mask) in enumerate(zip(policy, outcome, masks, strict=True)):
        if not np.isfinite(p).all() or not np.isfinite(o).all() or min(o) < 0 or max(o) > 1:
            continue
        if o[0] <= mix.win_threshold or (p < 0).any() or np.count_nonzero(mask) <= 1:
            continue
        p = np.where(mask, p, 0)
        mass = p.sum()
        if mass <= 0:
            continue
        p = p / mass
        pick = int(np.argmax(p))
        first, second = p[pick], np.partition(p, -2)[-2]
        cap = mix.root_cap if root else mix.leaf_cap
        confidence = ((o[0] - mix.win_threshold) / (1.0 - mix.win_threshold)) ** mix.power
        policy_gate = np.clip((first - mix.policy_threshold) / (1.0 - mix.policy_threshold), 0, 1)
        margin_gate = np.clip((first - second) / mix.policy_margin, 0, 1)
        beta = cap * confidence * policy_gate * margin_gate
        if beta > 0:
            hints[i, 0] = pick
            hints[i, 1] = beta
    return hints


def probe_boards(size):
    rng = np.random.default_rng(701 + size)
    encoder = KillerFeatureEncoder()
    board = GomokuBoard(size)
    result = [encoder.encode(board)[0]]
    for _ in range(7):
        move = int(rng.choice(np.flatnonzero(board.get_legal_mask())))
        board.step(*divmod(move, size))
        if len(board.move_history) in (3, 5, 7):
            result.append(encoder.encode(board)[0])
    return torch.from_numpy(np.stack(result))


class TacticalExpert:
    def __init__(self, snapshot, checkpoint_dir, device, board_sizes=(9, 15, 19)):
        self.revision = snapshot["revision"]
        self.device = torch.device(device)
        self.lock = threading.Lock()
        self.local = threading.local()
        self.cache = OrderedDict()
        self.trt = None
        self.failures = set()
        state = snapshot["model_state"]
        gain = state["layers.0.attn.q_head_gain"]
        layers = {i.split(".")[1] for i in state if i.startswith("layers.")}
        cpu_model = GomokuKillerNet(hidden_size=gain.numel(), num_heads=gain.shape[0],
                                   num_layers=len(layers)).eval().requires_grad_(False)
        cpu_model.load_checkpoint_state_dict(state)
        if self.device.type == "cuda":
            from mcgs.tensorrt_expert import TensorRTTeacher
            try:
                with torch.cuda.device(self.device):
                    self.trt = TensorRTTeacher(cpu_model, self.revision, self.device,
                                               Path(checkpoint_dir) / "tactical_teacher" / "engines")
                    for size in board_sizes:
                        try:
                            self.trt.prepare(size, probe_boards(size))
                        except Exception as exc:
                            self.failures.add(size)
                            LOG.warning("TensorRT %sx%s unavailable; using same frozen teacher in PyTorch: %s",
                                        size, size, exc)
            except (ImportError, OSError, RuntimeError) as exc:
                LOG.warning("TensorRT unavailable; using same frozen teacher in PyTorch: %s", exc)
        # Preserve one real fallback on the training device; free the CPU copy
        # held for build/verification, and never use the live Killer trainer.
        self.model = cpu_model.to(self.device)
        if self.trt is not None:
            self.trt.net = None
        active = sorted(self.trt.engines) if self.trt is not None else []
        print(f"[Killer teacher] round base={snapshot['round_base']}, "
              f"{snapshot['source']} @ {snapshot['step_count']}, rev={self.revision[:12]}, "
              f"TensorRT boards={active}; PyTorch for other boards", flush=True)

    def _encode(self, grid, black):
        size = grid.shape[0]
        local = self.local
        if not hasattr(local, "encoder"):
            local.encoder = KillerFeatureEncoder()
            local.solvers = {}
        if size not in local.solvers:
            local.solvers[size] = genius_tss_ext.GeniusPastimeSolver(size)
        board = GomokuBoard(size)
        board.current_player = 1 if black else -1
        board.board = grid
        return local.encoder.encode(board, local.solvers[size])[0]

    @torch.inference_mode()
    def _infer(self, x):
        size = x.shape[-1]
        if self.trt is not None and size in self.trt.engines:
            try:
                return tuple(v.numpy() for v in self.trt.infer(x))
            except (RuntimeError, OSError) as exc:
                # Never repoint to an old engine/checkpoint on a backend error.
                self.trt.engines.pop(size, None)
                LOG.warning("TensorRT inference failed for board %s, same-snapshot fallback: %s", size, exc)
        batch = x.to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            out = self.model(batch, batch[:, 7] > 0.5, search_only=True)
        merged = torch.cat((out["policy_probs"].float(), out["outcome_probs"].float()), -1).cpu().numpy()
        return merged[:, :-3], merged[:, -3:]

    def session(self, size, target, *, mix=DEFAULT_MIX):
        """Per-search controls; the identity key is exact and canonical."""
        remaining = 16
        leaf_seconds = 0.0
        shift = (target - size) // 2
        area = slice(shift, shift + size)

        def advise(features, legal, root):
            nonlocal remaining, leaf_seconds
            started = time.perf_counter()
            hints = torch.zeros((len(features), 2), dtype=torch.float32)
            hints[:, 0] = -1
            if (mix.root_cap if root else mix.leaf_cap) <= 0:
                return hints
            if not root and (not remaining or leaf_seconds >= 0.012):
                return hints
            planes = features.numpy()
            masks = legal.numpy().reshape(len(features), target, target)[:, area, area]
            tail = main_tail_offset(planes.shape[1])
            records = []
            for i, f in enumerate(planes):
                if not root and (not remaining or time.perf_counter() - started + leaf_seconds >= 0.012):
                    break
                if np.count_nonzero(masks[i]) <= 1:
                    continue
                own = f[0, area, area] > 0.5
                opp = f[1, area, area] > 0.5
                if own.sum() < 2 or (not root and own.sum() + opp.sum() < 7):
                    continue
                black = bool(f[tail, shift, shift] > 0.5)
                # Native callback is already in the tree's canonical frame.
                grid = (own.astype(np.int8) - opp.astype(np.int8)) * (1 if black else -1)
                if not root:
                    remaining -= 1
                key = (size, black, grid.tobytes())
                with self.lock:
                    value = self.cache.get(key)
                    if value is not None:
                        self.cache.move_to_end(key)
                if value is None:
                    x = self._encode(grid, black)
                    active = x[10:18] if root else x[10:16]
                    if not active.any():
                        continue
                    records.append((i, key, x, None))
                else:
                    # A cached quiet-at-leaf position is still eligible at root.
                    if root or value[2]:
                        records.append((i, key, None, value))
                if len(records) == 8:
                    break

            missing = [(i, key, x) for i, key, x, saved in records if saved is None]
            fresh = {}
            if missing:
                with self.lock:
                    pol, out = self._infer(torch.from_numpy(np.stack([x for _, _, x in missing])))
                    for (i, key, x), p, o in zip(missing, pol, out, strict=True):
                        value = (p.copy(), o.copy(), bool(x[10:16].any()))
                        self.cache[key] = fresh[i] = value
                        self.cache.move_to_end(key)
                    while len(self.cache) > 2048:
                        self.cache.popitem(last=False)
            if records:
                indices = [i for i, _, _, _ in records]
                entries = [fresh[i] if saved is None else saved for i, _, _, saved in records]
                pol, out, _ = zip(*entries)
                got = hints_from_predictions(pol, out, masks[indices].reshape(len(indices), -1), root=root, mix=mix)
                valid = got[:, 0] >= 0
                pos = got[valid, 0].to(torch.int64)
                got[valid, 0] = ((pos // size + shift) * target + pos % size + shift).to(got.dtype)
                hints[indices] = got
            if not root:
                leaf_seconds += time.perf_counter() - started
            return hints
        return advise
