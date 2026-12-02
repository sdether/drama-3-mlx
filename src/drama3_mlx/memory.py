"""Memory safety: preflight check and MLX memory limits.

Loading a 35B MoE model on top of other resident models (ComfyUI, etc.) can
exhaust unified memory and hang or panic the whole machine. These helpers make
the process fail early with a clear error instead.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import mlx.core as mx

GiB = 1024**3
OVERRIDE_ENV = "DRAMA3_SKIP_MEMORY_CHECK"


class InsufficientMemoryError(MemoryError):
    pass


def available_memory_bytes() -> int | None:
    """Free + reclaimable (inactive, speculative, purgeable) memory, or None if unknown."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        pages = 0
        for label in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(rf"{label}:\s+(\d+)", out)
            if m:
                pages += int(m.group(1))
        return pages * page
    except Exception:
        return None


def estimate_model_bytes(model_dir: str | Path) -> int:
    return sum(f.stat().st_size for f in Path(model_dir).expanduser().glob("*.safetensors"))


def apply_memory_limits(fraction: float = 0.85, cache_gib: float = 4.0) -> None:
    """Cap MLX allocations so overuse raises an error rather than starving the OS."""
    try:
        total = mx.device_info()["max_recommended_working_set_size"]
    except Exception:
        return
    mx.set_memory_limit(int(total * fraction))
    mx.set_cache_limit(int(cache_gib * GiB))


def check_memory(model_dir: str | Path, headroom_gib: float = 4.0, force: bool = False) -> None:
    """Raise InsufficientMemoryError if the model likely won't fit in available memory."""
    if force or os.environ.get(OVERRIDE_ENV):
        return
    need = estimate_model_bytes(model_dir) + int(headroom_gib * GiB)
    avail = available_memory_bytes()
    if avail is None or need <= avail:
        return
    raise InsufficientMemoryError(
        f"Not enough free memory to load the model: need ~{need / GiB:.1f} GiB "
        f"(weights + {headroom_gib:.0f} GiB headroom), only ~{avail / GiB:.1f} GiB available. "
        "Quit other apps holding models (ComfyUI, etc.), use a quantized model, "
        f"or override with --force / {OVERRIDE_ENV}=1."
    )


def prepare(model_dir: str | Path, force: bool = False) -> None:
    check_memory(model_dir, force=force)
    apply_memory_limits()
