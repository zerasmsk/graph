"""Deterministic seed control across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random
import hashlib
import numpy as np


def stable_seed(*parts: object) -> int:
    """Derive a process-independent uint32 seed from structured identifiers.

    Python's built-in ``hash`` is intentionally randomized between processes,
    so it is unsuitable for reproducible per-case masking. SHA-256 gives a
    stable mapping across machines and Python versions.
    """
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little", signed=False) % (2**32 - 1)


def set_global_seed(seed: int, deterministic_torch: bool = False) -> None:
    """Set random seeds across all supported backends for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
