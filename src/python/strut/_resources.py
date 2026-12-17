"""Resource limits and retry defaults for the Python tools."""

import os

GIB = 1 << 30
GPU_CONTEXT_OVERHEAD_BYTES = 512 << 20
GPU_MIN_POOL_BYTES = 256 << 20
GPU_OTHER_JOB_MIN_VRAM_BYTES = 64 << 20
GPU_DEFAULT_VRAM_BUDGET_GIB = 3
GPU_MIN_FREE_VRAM_GIB = 2
GPU_MIN_AVAILABLE_RAM_GIB = 6
GPU_POLL_MS = 50
GPU_POOL_ENV = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE"
GPU_GUARD_PID_ENV = "_STRUT_GPU_GUARD_PID"
SQLITE_BUSY_TIMEOUT_SECONDS = 10
SQLITE_WAL_RETRY_INTERVAL_SECONDS = 0.025


def gpu_vram_budget_gib() -> float:
    return float(
        os.environ.get("STRUT_GPU_VRAM_BUDGET_GIB", str(GPU_DEFAULT_VRAM_BUDGET_GIB))
    )


def gpu_vram_limit(
    total_bytes: int, used_bytes: int, budget_gib: float, min_free_gib: float
) -> int:
    """Return the maximum total VRAM use allowed while a Strut job runs."""
    return min(
        used_bytes + int(budget_gib * GIB), total_bytes - int(min_free_gib * GIB)
    )


def gpu_pool_bytes(vram_limit_bytes: int, used_bytes: int) -> int:
    """Return the MAX pool bytes after allowing for the device context."""
    return vram_limit_bytes - used_bytes - GPU_CONTEXT_OVERHEAD_BYTES


def capped_gpu_pool_bytes(available: int) -> int:
    """Apply an inherited pool limit without exceeding the guarded allowance."""
    raw = os.environ.get(GPU_POOL_ENV)
    if raw is None:
        return available
    try:
        configured = int(raw)
    except ValueError as exc:
        raise ValueError(f"{GPU_POOL_ENV} must be a positive byte count") from exc
    if configured <= 0:
        raise ValueError(f"{GPU_POOL_ENV} must be a positive byte count")
    return min(available, configured)


def gpu_pool_class() -> int | None:
    """Bucket pool sizes to avoid recalibrating on minor desktop VRAM changes."""
    raw = os.environ.get(GPU_POOL_ENV, "")
    try:
        pool = int(raw)
    except ValueError:
        return None
    if pool <= 0 or pool >= 1 << 63:
        return None
    bucket = 64 << 20
    return pool // bucket * bucket if pool >= bucket else pool
