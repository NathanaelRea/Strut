"""Measure once per machine where GPU material sweeps start to beat the CPU.

The native `strut --calibrate-gpu` command times beam fibers and layered shells at several
sizes. This module caches its measurements next to the compiled plugin and
passes the resulting slot floors to the solver in `STRUT_GPU_MIN_<FAMILY>`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

FAMILIES = ("steel02", "concrete01", "concrete02", "shell")
# A floor the solver never reaches, so the family stays on the CPU.
NO_WIN = 8_000_001
FLOORS = (*FAMILIES, "overlap")
_MIN_RATIO = 1.1
_CACHE_FORMAT = 3
_TIMEOUT_SECONDS = 600
_VISIBLE_DEVICES = (
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)
_GPU_ATTRIBUTES = (
    "vendor",
    "device",
    "revision",
    "subsystem_device",
    "mem_info_vram_total",
)
_DRM = Path("/sys/class/drm")
_CPUINFO = Path("/proc/cpuinfo")


def env_name(family: str) -> str:
    return f"STRUT_GPU_MIN_{family.upper()}"


def _measure(row: dict[str, str]) -> tuple[int, bool]:
    """Return a row's slot count and whether the GPU won there."""
    slots = int(row["slots"])
    if slots <= 0:
        raise ValueError("slots must be positive")
    ratio = float(row["ratio"])
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("invalid timing ratio")
    valid = row["valid"] == "1" and row["mismatches"] == "0"
    won = valid and ratio >= _MIN_RATIO
    return slots, won


def parse_rows(output: str) -> list[dict[str, str]]:
    """Return the fields of every `crossover` line for a known family."""
    rows = []
    for line in output.splitlines():
        tokens = line.split()
        if tokens[:1] != ["crossover"]:
            continue
        row = dict(token.partition("=")[::2] for token in tokens[1:])
        try:
            _measure(row)
            known = row["family"] in FAMILIES
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Malformed calibration line: {line}") from exc
        if known:
            rows.append(row)
    return rows


def thresholds(rows: list[dict[str, str]]) -> dict[str, int]:
    """Return each family's lowest slot count from which the GPU always won."""
    floors = dict.fromkeys(FLOORS, NO_WIN)
    for family in FLOORS:
        sizes: dict[int, bool] = {}
        for row in rows:
            if family == "overlap" and row["family"] == "steel02":
                # When a prior batch already overlaps with assembly, only the
                # trial blocks consumption. The device commit is asynchronous.
                if "gpu_trial_ms" not in row or "cpu_ms" not in row:
                    continue
                trial = float(row["gpu_trial_ms"])
                cpu = float(row["cpu_ms"])
                if not 0 < trial < math.inf or not 0 < cpu < math.inf:
                    raise ValueError("invalid overlap timing")
                slots, won = _measure({**row, "ratio": str(cpu / trial)})
            elif row["family"] == family:
                slots, won = _measure(row)
                # The shell microbenchmark omits the two assembly passes
                # over element geometry. Require more headroom here.
                if family == "shell":
                    won = won and float(row["ratio"]) >= 1.5
            else:
                continue
            sizes[slots] = sizes.get(slots, True) and won
        for slots in sorted(sizes, reverse=True):
            if not sizes[slots]:
                break
            floors[family] = min(slots, NO_WIN)
    return floors


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def _machine(host: Path) -> dict:
    """Describe everything outside the plugin that can move the crossover."""
    with host.open("rb") as handle:
        host_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    cpu = {
        line.partition(":")[2].strip()
        for line in _read(_CPUINFO).splitlines()
        if line.startswith("model name")
    }
    gpus = [
        [_read(card / "device" / name) for name in _GPU_ATTRIBUTES]
        for card in _DRM.glob("card[0-9]*")
        if "-" not in card.name
    ]
    return {
        "format": _CACHE_FORMAT,
        "host": host_digest,
        "version": sorted(
            path.name for path in host.parent.parent.glob("strut_fea-*.dist-info")
        ),
        "cpu": sorted(cpu),
        "affinity": sorted(os.sched_getaffinity(0)),
        "threads": os.environ.get("STRUT_THREADS", ""),
        "gpus": sorted(gpus),
        "visible": {name: os.environ.get(name, "") for name in _VISIBLE_DEVICES},
    }


def _load(path: Path) -> dict[str, int] | None:
    try:
        floors = json.loads(path.read_text())["thresholds"]
        if (
            isinstance(floors, dict)
            and set(floors) == set(FLOORS)
            and all(
                type(floor) is int and 0 < floor <= NO_WIN for floor in floors.values()
            )
        ):
            return floors
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _store(path: Path, data: dict) -> None:
    descriptor, temp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(data, handle, indent=1)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def calibrate(plugin: Path | None, host: Path) -> tuple[dict[str, int], str]:
    """Return the slot floors and cache status for this machine, measuring them on a miss."""
    machine = _machine(host)
    key = hashlib.sha256(json.dumps(machine, sort_keys=True).encode()).hexdigest()
    if plugin is None:
        from ._gpu_build import _cache_root

        directory = _cache_root() / "gpu/direct"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    else:
        directory = plugin.parent
    cache = directory / f"calibration-{key}.json"
    with (directory / "calibration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        floors = _load(cache)
        if floors is not None:
            return floors, "cached"

        print(
            "Calibrating Strut GPU material sweeps for this GPU and CPU thread setting. "
            "Results will be cached for future runs...",
            file=sys.stderr,
            flush=True,
        )
        stale = {env_name(family) for family in FLOORS}
        env = {name: value for name, value in os.environ.items() if name not in stale}
        if plugin is not None:
            env["STRUT_GPU_LIBRARY"] = str(plugin)
        result = subprocess.run(
            [host, "--calibrate-gpu"],
            env=env,
            check=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_TIMEOUT_SECONDS,
        )
        rows = parse_rows(result.stdout)
        if not rows:
            raise ValueError("The calibration printed no crossover measurements.")
        floors = thresholds(rows)
        try:
            _store(cache, {"machine": machine, "rows": rows, "thresholds": floors})
        except OSError as exc:
            print(
                f"Warning: could not cache the Strut GPU calibration. {exc}",
                file=sys.stderr,
            )
        return floors, "measured"


def apply(plugin: Path | None, host: Path) -> str:
    """Export slot floors and report whether they were measured, cached or skipped."""
    if (
        (os.environ.get("STRUT_GPU_FIBERS") or "auto") != "auto"
        or os.environ.get("STRUT_GPU_STEEL") == "0"
        or os.environ.get("STRUT_GPU_CALIBRATE") == "0"
    ):
        for family in FLOORS:
            os.environ.pop(env_name(family), None)
        return "skipped"
    try:
        floors, status = calibrate(plugin, host)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        detail = str(exc)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            detail = f"{detail} {exc.stderr.strip()}"
        print(
            "Warning: Strut GPU calibration failed, so material sweeps stay on the "
            f"CPU. {detail}",
            file=sys.stderr,
        )
        status = "failed"
        floors = dict.fromkeys(FLOORS, NO_WIN)
    # Always write all floors so inherited values never reach the solver.
    for family in FLOORS:
        os.environ[env_name(family)] = str(floors[family])
    return status
