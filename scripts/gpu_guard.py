#!/usr/bin/env python3
"""Run one GPU command at a time without starving the desktop of memory.

On a workstation the compute GPU often also drives the display. A job that
takes most of the VRAM forces the compositor's buffers into system RAM, and
the desktop crashes when the kernel cannot place them. This wrapper:

* runs one GPU job at a time;
* refuses to start when free RAM or VRAM is already low;
* caps the MAX device allocator with MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE;
* polls VRAM and MemAvailable, and kills the job before either runs out.

Usage: uv run scripts/gpu_guard.py [options] -- command [args...]
"""

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

if __package__ == "strut":
    from . import _resources as resources
elif Path(__file__).name == "_gpu_guard.py":
    import _resources as resources
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/python"))
    from strut import _resources as resources


def cache_root() -> Path:
    explicit = os.environ.get("STRUT_CACHE_DIR")
    if explicit:
        return Path(explicit).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "strut"


def mem_available() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def gpu_devices() -> list[Path]:
    """Return the sysfs directories of AMD GPUs that report VRAM, largest first."""
    devices = []
    for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        device = card / "device"
        if card.name.count("-") == 0 and (device / "mem_info_vram_total").exists():
            devices.append(device.resolve())
    devices = sorted(set(devices), key=lambda d: -read_int(d / "mem_info_vram_total"))
    return devices


def read_int(path: Path) -> int:
    return int(path.read_text().strip())


def process_vram(proc: Path) -> int:
    """Sum the VRAM a process holds through its DRM file descriptors (fdinfo)."""
    total = 0
    for fd in (proc / "fdinfo").iterdir():
        try:
            for line in fd.read_text().splitlines():
                if line.startswith("drm-memory-vram:"):
                    value, unit = line.split()[1:3]
                    total += int(value) * {"KiB": 1 << 10, "MiB": 1 << 20}.get(unit, 1)
        except (OSError, ValueError):
            continue
    return total


def other_gpu_jobs(min_vram: int = resources.GPU_OTHER_JOB_MIN_VRAM_BYTES) -> list[str]:
    """List other processes that have the compute device open and hold VRAM.

    The Mojo compiler and test runner open /dev/kfd to probe for a GPU without
    allocating, so only count processes holding at least ``min_vram``.
    """
    jobs = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if not any(os.readlink(fd) == "/dev/kfd" for fd in (proc / "fd").iterdir()):
                continue
            vram = process_vram(proc)
            if vram >= min_vram:
                cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ")
                text = cmd.decode(errors="replace")[:100]
                jobs.append(f"{proc.name} ({vram / resources.GIB:.2f} GiB VRAM) {text}")
        except OSError:
            continue
    return jobs


def kill_group(child: subprocess.Popen) -> None:
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--vram-budget-gib",
        type=float,
        default=resources.gpu_vram_budget_gib(),
        help=f"VRAM this job may add on top of what is already in use (default {resources.GPU_DEFAULT_VRAM_BUDGET_GIB})",
    )
    parser.add_argument(
        "--min-free-vram-gib",
        type=float,
        default=resources.GPU_MIN_FREE_VRAM_GIB,
        help="kill the job when less VRAM than this is left for the desktop (default %(default)s)",
    )
    parser.add_argument(
        "--min-available-ram-gib",
        type=float,
        default=resources.GPU_MIN_AVAILABLE_RAM_GIB,
        help="refuse to start, or kill the job, below this MemAvailable (default %(default)s)",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="wait for the lock instead of failing when another GPU job runs",
    )
    parser.add_argument("--poll-ms", type=int, default=resources.GPU_POLL_MS)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing command")

    devices = gpu_devices()
    if not devices:
        print("gpu_guard: no AMD GPU with VRAM counters found", file=sys.stderr)
        return 2
    device = devices[0]
    vram_total = read_int(device / "mem_info_vram_total")

    lock_path = cache_root() / "gpu.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait else fcntl.LOCK_NB))
        except BlockingIOError:
            print(f"gpu_guard: another GPU job holds {lock_path}", file=sys.stderr)
            return 75
        return run_guarded(args, command, device, vram_total)


def run_guarded(args, command: list[str], device: Path, vram_total: int) -> int:
    others = other_gpu_jobs()
    if others:
        print("gpu_guard: other processes are using the GPU:", file=sys.stderr)
        for job in others:
            print(f"  {job}", file=sys.stderr)
        return 75

    available = mem_available()
    if available < args.min_available_ram_gib * resources.GIB:
        print(
            f"gpu_guard: only {available / resources.GIB:.1f} GiB of RAM available "
            f"(need {args.min_available_ram_gib} GiB)",
            file=sys.stderr,
        )
        return 75
    vram_start = read_int(device / "mem_info_vram_used")
    vram_limit = resources.gpu_vram_limit(
        vram_total, vram_start, args.vram_budget_gib, args.min_free_vram_gib
    )
    pool = resources.gpu_pool_bytes(vram_limit, vram_start)
    if pool < resources.GPU_MIN_POOL_BYTES:
        print(
            f"gpu_guard: only {(vram_total - vram_start) / resources.GIB:.1f} GiB of VRAM free",
            file=sys.stderr,
        )
        return 75

    env = os.environ.copy()
    env[resources.GPU_GUARD_PID_ENV] = str(os.getpid())
    # MAX reserves this whole pool at the first allocation; unset, it takes 90% of
    # the free VRAM. Leave room for the ~200 MB device context itself.
    try:
        env[resources.GPU_POOL_ENV] = str(resources.capped_gpu_pool_bytes(pool))
    except ValueError as exc:
        print(f"gpu_guard: {exc}", file=sys.stderr)
        return 2
    child = subprocess.Popen(command, env=env, start_new_session=True)
    peak_vram = vram_start
    low_ram = available
    reason = ""
    try:
        while child.poll() is None:
            vram = read_int(device / "mem_info_vram_used")
            available = mem_available()
            peak_vram = max(peak_vram, vram)
            low_ram = min(low_ram, available)
            if vram > vram_limit:
                reason = f"VRAM in use reached {vram / resources.GIB:.2f} GiB (limit {vram_limit / resources.GIB:.2f})"
            elif available < args.min_available_ram_gib * resources.GIB:
                reason = f"MemAvailable fell to {available / resources.GIB:.2f} GiB"
            if reason:
                kill_group(child)
                break
            time.sleep(args.poll_ms / 1000)
    except KeyboardInterrupt:
        kill_group(child)
        reason = "interrupted"
    status = child.wait()
    print(
        f"gpu_guard: VRAM {vram_start / resources.GIB:.2f} -> peak {peak_vram / resources.GIB:.2f} GiB, "
        f"lowest MemAvailable {low_ram / resources.GIB:.1f} GiB",
        file=sys.stderr,
    )
    if reason:
        print(f"gpu_guard: killed the job: {reason}", file=sys.stderr)
        return 137
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    raise SystemExit(main())
