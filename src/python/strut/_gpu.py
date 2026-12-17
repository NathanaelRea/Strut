"""First-use GPU setup for the installed CLI and Python API."""

import fcntl
import os
import sys
from pathlib import Path

from . import _resources as resources

_lease = None


def requested(args: list[str]) -> bool:
    if args == ["--check-gpu"]:
        return True
    for i, arg in enumerate(args):
        if arg == "--backend":
            return args[i + 1 : i + 2] == ["gpu"]
        if arg.startswith("--backend="):
            return arg == "--backend=gpu"
    return os.environ.get("STRUT_BACKEND") == "gpu"


def _under_guard() -> bool:
    # The guard starts the command in a new session. Its descendants may
    # include a Python script, a CLI launcher and the compiler.
    parent = os.environ.get(resources.GPU_GUARD_PID_ENV)
    if not parent or not os.environ.get(resources.GPU_POOL_ENV):
        return False
    try:
        status = Path(f"/proc/{os.getsid(0)}/status").read_text()
    except OSError:
        return False
    return f"PPid:\t{parent}\n" in status


def _reserve_pool():
    """Hold the GPU lock and bound MAX for the lifetime of a Python process."""
    from . import _gpu_guard as guard

    devices = guard.gpu_devices()
    if not devices:
        raise RuntimeError("No AMD GPU with VRAM counters found")
    lock_path = guard.cache_root() / "gpu.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise RuntimeError("Another Strut GPU process is running") from exc
    try:
        min_ram_gib = resources.GPU_MIN_AVAILABLE_RAM_GIB
        if (
            guard.other_gpu_jobs()
            or guard.mem_available() < min_ram_gib * resources.GIB
        ):
            raise RuntimeError(
                f"GPU is busy or less than {min_ram_gib} GiB of RAM is available"
            )
        device = devices[0]
        total = guard.read_int(device / "mem_info_vram_total")
        used = guard.read_int(device / "mem_info_vram_used")
        limit = resources.gpu_vram_limit(
            total,
            used,
            resources.gpu_vram_budget_gib(),
            resources.GPU_MIN_FREE_VRAM_GIB,
        )
        pool = resources.gpu_pool_bytes(limit, used)
        if pool < resources.GPU_MIN_POOL_BYTES:
            raise RuntimeError("Insufficient free VRAM for the Strut GPU backend")
        os.environ[resources.GPU_POOL_ENV] = str(
            min(pool, int(os.environ.get(resources.GPU_POOL_ENV, pool)))
        )
    except BaseException:
        lock.close()
        raise
    return lock


def prepare(*, cli: bool = False) -> None:
    global _lease
    from . import _gpu_calibration
    from ._gpu_build import build_plugin

    if not Path(__file__).with_name("_gpu_guard.py").is_file():
        raise RuntimeError("GPU setup requires the packaged strut-fea[gpu] wheel.")
    if not _under_guard() and _lease is None:
        if cli:
            # Run the whole command under the same monitor used in development.
            guard = Path(__file__).with_name("_gpu_guard.py")
            os.execv(
                sys.executable,
                [
                    sys.executable,
                    str(guard),
                    "--",
                    sys.executable,
                    "-m",
                    "strut._cli",
                    *sys.argv[1:],
                ],
            )
        _lease = _reserve_pool()
    try:
        plugin = build_plugin()
        os.environ["STRUT_GPU_LIBRARY"] = str(plugin)
        # Calibration runs the GPU, so it must stay inside the guard or lease.
        _gpu_calibration.apply(plugin, Path(__file__).resolve().with_name("strut"))
    except BaseException:
        if _lease is not None:
            _lease.close()
            _lease = None
        raise
