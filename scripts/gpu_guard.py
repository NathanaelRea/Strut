#!/usr/bin/env python3
"""Run one GPU command at a time without starving the desktop of memory.

On a workstation the compute GPU often also drives the display. A job that
takes most of the VRAM forces the compositor's buffers into system RAM, and
the desktop crashes when the kernel cannot place them. This wrapper:

* takes a lock shared by every worktree, so GPU jobs never overlap, plus the
  heavy-job lock (heavy_lock.py), so they never run next to a big CPU benchmark;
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

from heavy_lock import cache_root, heavy_job

GIB = 1 << 30
CONTEXT_OVERHEAD = 512 << 20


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


def other_gpu_jobs(min_vram: int = 64 << 20) -> list[str]:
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
                jobs.append(f"{proc.name} ({vram / GIB:.2f} GiB VRAM) {text}")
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
        default=float(os.environ.get("STRUT_GPU_VRAM_BUDGET_GIB", "3")),
        help="VRAM this job may add on top of what is already in use (default 3)",
    )
    parser.add_argument(
        "--min-free-vram-gib",
        type=float,
        default=2,
        help="kill the job when less VRAM than this is left for the desktop (default 2)",
    )
    parser.add_argument(
        "--min-available-ram-gib",
        type=float,
        default=6,
        help="refuse to start, or kill the job, below this MemAvailable (default 6)",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="wait for the lock instead of failing when another GPU job runs",
    )
    parser.add_argument("--poll-ms", type=int, default=50)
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
    lock = lock_path.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait else fcntl.LOCK_NB))
    except BlockingIOError:
        print(f"gpu_guard: another GPU job holds {lock_path}", file=sys.stderr)
        return 75
    try:
        with heavy_job("gpu_guard " + " ".join(command)[:80], wait=args.wait):
            return run_guarded(args, command, device, vram_total)
    except BlockingIOError:
        print(
            "gpu_guard: a heavy benchmark is running (heavy_lock.py)", file=sys.stderr
        )
        return 75


def run_guarded(args, command: list[str], device: Path, vram_total: int) -> int:
    others = other_gpu_jobs()
    if others:
        print("gpu_guard: other processes are using the GPU:", file=sys.stderr)
        for job in others:
            print(f"  {job}", file=sys.stderr)
        return 75

    available = mem_available()
    if available < args.min_available_ram_gib * GIB:
        print(
            f"gpu_guard: only {available / GIB:.1f} GiB of RAM available "
            f"(need {args.min_available_ram_gib} GiB)",
            file=sys.stderr,
        )
        return 75
    vram_start = read_int(device / "mem_info_vram_used")
    budget = int(args.vram_budget_gib * GIB)
    vram_limit = min(
        vram_start + budget, vram_total - int(args.min_free_vram_gib * GIB)
    )
    if vram_limit <= vram_start:
        print(
            f"gpu_guard: only {(vram_total - vram_start) / GIB:.1f} GiB of VRAM free",
            file=sys.stderr,
        )
        return 75

    env = os.environ.copy()
    # MAX reserves this whole pool at the first allocation; unset, it takes 90% of
    # the free VRAM. Leave room for the ~200 MB device context itself.
    pool = max(256 << 20, vram_limit - vram_start - CONTEXT_OVERHEAD)
    env.setdefault("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE", str(pool))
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
                reason = f"VRAM in use reached {vram / GIB:.2f} GiB (limit {vram_limit / GIB:.2f})"
            elif available < args.min_available_ram_gib * GIB:
                reason = f"MemAvailable fell to {available / GIB:.2f} GiB"
            if reason:
                kill_group(child)
                break
            time.sleep(args.poll_ms / 1000)
    except KeyboardInterrupt:
        kill_group(child)
        reason = "interrupted"
    status = child.wait()
    print(
        f"gpu_guard: VRAM {vram_start / GIB:.2f} -> peak {peak_vram / GIB:.2f} GiB, "
        f"lowest MemAvailable {low_ram / GIB:.1f} GiB",
        file=sys.stderr,
    )
    if reason:
        print(f"gpu_guard: killed the job: {reason}", file=sys.stderr)
        return 137
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    raise SystemExit(main())
