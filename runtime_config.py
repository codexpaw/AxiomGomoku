"""Project paths and runtime settings shared by the entry points."""
import os
import math
import threading
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
# The first compiled CUDA trace must run without concurrent web inference.
startup_inference_lock = threading.RLock()


def project_path(variable: str, relative_default: str) -> Path:
    override = os.environ.get(variable)
    if override:
        return Path(override).expanduser().resolve()
    return ROOT / relative_default


def annealed_policy_weight(progress: float, retraining: bool = False) -> float:
    progress = max(0.0, min(1.0, float(progress)))
    start = 0.5 if retraining else 0.05
    return start + (1.0 - start) * 0.5 * (1.0 - math.cos(math.pi * progress ** 0.8))


def precision(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    with torch.cuda.device(device):
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
