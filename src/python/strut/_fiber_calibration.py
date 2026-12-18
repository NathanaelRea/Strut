"""Measure the CPU crossover between banked and deferred fiber history."""

import subprocess
from pathlib import Path
from statistics import median

_LIMIT_BYTES = 128 * 1024**2
_MIN_GAIN = 1.05
_SAMPLES = 3


def _parse(output: str, target: int) -> dict:
    rounds: dict[int, list[tuple[int, int]]] = {0: [], 1: []}
    footprint = None
    for line in output.splitlines():
        if not line.startswith("fiber-history "):
            continue
        size, run, banks, defer = map(int, line.split()[1:])
        if (
            run not in rounds
            or not target // 2 <= size <= target
            or (footprint is not None and size != footprint)
            or min(size, banks, defer) <= 0
        ):
            raise ValueError("Invalid CPU fiber history timing")
        footprint = size
        rounds[run].append((banks, defer))
    if any(len(samples) != _SAMPLES for samples in rounds.values()):
        raise ValueError("Incomplete CPU fiber history timings")
    return {"state_bytes": footprint, "samples_ns": list(rounds.values())}


def _winner(measurement: dict) -> str | None:
    ratios = []
    for samples in measurement["samples_ns"]:
        banks, defer = zip(*samples)
        ratios.append(median(banks) / median(defer))
    if min(ratios) >= _MIN_GAIN:
        return "defer"
    if max(ratios) <= 1 / _MIN_GAIN:
        return "banks"
    return None


def _crossover(measurements: list[dict]) -> int | None:
    winners = [_winner(sample) for sample in measurements]
    # Confirm both a lower banked win and a sustained deferred win.
    for index in range(1, len(winners) - 1):
        if "banks" in winners[:index] and all(
            winner == "defer" for winner in winners[index:]
        ):
            return measurements[index]["state_bytes"]
    return None


def measure(
    host: Path,
    env: dict[str, str],
    cache_bytes: int,
    *,
    memory_limit_bytes: int | None = None,
) -> tuple[int | None, list[dict]]:
    if "STRUT_FIBER_DEFER_HISTORY" in env or "STRUT_FIBER_HISTORY_MIN_BYTES" in env:
        return None, []
    # Allow headroom for the committed state, trial banks and runtime overhead.
    limit = (
        min(_LIMIT_BYTES, memory_limit_bytes // 8)
        if memory_limit_bytes
        else _LIMIT_BYTES
    )
    targets = sorted(
        {min(limit, cache_bytes * fraction // 3) for fraction in (1, 2, 3, 4)}
    )
    if len(targets) < 3 or targets[0] < 64 * 1024:
        return None, []
    measurements = []
    for target in targets:
        run = subprocess.run(
            [host, "--calibrate-cpu-fiber"],
            check=True,
            text=True,
            capture_output=True,
            timeout=30,
            env={
                **env,
                "STRUT_BACKEND": "cpu",
                "STRUT_FIBER_CALIBRATION_BYTES": str(target),
            },
        )
        measurements.append(_parse(run.stdout, target))
    if len({sample["state_bytes"] for sample in measurements}) != len(measurements):
        return None, measurements
    return _crossover(measurements), measurements
