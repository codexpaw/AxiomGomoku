"""Read-only teacher discovery and inference for web games, not training."""
from importlib.util import find_spec
import logging
from pathlib import Path
import re

import torch

from mcgs.tactical_expert import ConfiguredTeacher, TacticalExpert, read_trained_teacher
from mcgs.tensorrt_expert import BOARD_SIZES as TRT_SIZES, MAX_SIDE, MIN_SIDE
from runtime_config import ROOT
from training.persistence import load_checkpoint_data

LOG = logging.getLogger(__name__)
ROUND_FILE = re.compile(r"round-[0-9]{12}\.pt")


class WebTacticalTeacher:
    """One web-only expert, scoped to frozen weights and the active size group."""

    def __init__(self, checkpoint_dir, device):
        self.checkpoints = Path(checkpoint_dir)
        self.device = torch.device(device)
        self.prepared = None
        self.failed = None
        self.expert = None
        self.source = None

    def _candidates(self):
        teacher_dir = self.checkpoints / "tactical_teacher"
        if teacher_dir.is_dir():
            yield from sorted((p for p in teacher_dir.iterdir() if ROUND_FILE.fullmatch(p.name) and p.is_file()),
                              reverse=True)
        for name in ("killer_net_best.pt", "killer_net_latest.pt"):
            p = self.checkpoints / "killer" / name
            if p.is_file():
                yield p

    @staticmethod
    def _size_group(size):
        return "dynamic" if size in TRT_SIZES else "eager"

    @classmethod
    def _key(cls, path, size):
        st = path.stat()
        return path, cls._size_group(size), st.st_ino, st.st_size, st.st_mtime_ns

    def status(self, size):
        from engine import mcgs_fast_ext

        candidates = list(self._candidates())
        path = candidates[0] if candidates else None
        current = None
        if self.prepared and self.prepared[0] in candidates:
            try:
                if self.prepared == self._key(self.prepared[0], size):
                    current = self.expert
            except FileNotFoundError:
                pass
        cache = self.checkpoints / "tactical_teacher" / "engines"
        runtime_dir = ROOT / "build" / "tensorrt-runtime"
        runtime_present = any(find_spec(name) is not None or (runtime_dir / name / "__init__.py").is_file()
                              for name in ("tensorrt", "tensorrt_rtx"))
        backend = None
        if current is not None:
            backend = "pytorch"
            if current.trt is not None and current.trt.supports(size):
                backend = "tensorrt_rtx" if current.trt.rtx else "tensorrt"
        return {"native_supported": getattr(mcgs_fast_ext, "TACTICAL_EXPERT_ABI", 0) == 1,
                "checkpoint_present": path is not None, "runtime_present": runtime_present,
                "cached_plan_present": size in TRT_SIZES and cache.is_dir() and
                any(cache.glob(f"*-dynamic-{MIN_SIDE}-{MAX_SIDE}.plan")),
                "cuda": self.device.type == "cuda", "tensorrt_size": size in TRT_SIZES,
                "backend": backend, "source": self.source if current is not None else None,
                "error": self.failed is not None and self.failed[0] == path and self.failed[1] == self._size_group(size) and current is None}

    def configure(self, size, mix):
        from engine import mcgs_fast_ext

        if getattr(mcgs_fast_ext, "TACTICAL_EXPERT_ABI", 0) != 1:
            LOG.warning("Web teacher requires a rebuild of mcgs_fast_ext")
            return None
        # A completed round's frozen snapshot takes precedence; if none
        # exists, web play can use the trained champion without pinning a round.
        unavailable = None
        for path in self._candidates():
            key = None
            try:
                key = self._key(path, size)
                if key == self.prepared:
                    return _WebAdvisor(ConfiguredTeacher(self.expert, mix), self, key)
                if key == self.failed:
                    return None
                if ROUND_FILE.fullmatch(path.name):
                    snapshot = load_checkpoint_data(path)
                else:
                    snapshot = read_trained_teacher(path)
                if snapshot is None:
                    unavailable = unavailable or key
                    continue
                expert = TacticalExpert(snapshot, self.checkpoints, self.device,
                                        enable_tensorrt=size in TRT_SIZES)
                self.prepared, self.expert = key, expert
                self.source = {"checkpoint": snapshot["source"], "step": snapshot["step_count"],
                               "revision": snapshot["revision"][:12]}
                self.failed = None
                return _WebAdvisor(ConfiguredTeacher(expert, mix), self, key)
            except FileNotFoundError:
                continue
            except Exception as exc:
                self.failed = key
                LOG.warning("Web teacher unavailable: %s", exc)
                # Do not substitute different weights for a broken snapshot.
                return None
        self.failed = unavailable
        return None


class _WebAdvisor:
    """If inference cannot run, leave the main search and proofs intact."""

    def __init__(self, teacher, owner, key):
        self.teacher, self.owner, self.key = teacher, owner, key
        self.revision = teacher.revision

    def session(self, size, target):
        callback = self.teacher.session(size, target)
        failed = False

        def advise(features, legal, root):
            nonlocal failed
            if not failed:
                try:
                    return callback(features, legal, root)
                except (RuntimeError, OSError) as exc:
                    failed = True
                    if self.owner.prepared == self.key:
                        self.owner.failed = self.key
                        self.owner.prepared = self.owner.expert = self.owner.source = None
                    LOG.warning("Web teacher inference stopped for this checkpoint: %s", exc)
            result = torch.zeros((len(features), 2), dtype=torch.float32)
            result[:, 0] = -1
            return result

        return advise
