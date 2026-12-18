"""Measure CPU settings using the portable solver."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from ._cpu import bundled_directory
from ._gpu_build import _cache_root
from ._hardware import hardware_env, hardware_profile

_FORMAT = 2
# Require a material advantage before replacing a default with a noisy timing.
_MIN_GAIN = 1.05
_MAX_WORKERS = 1 << 16
# Keep the sweep aligned with the packed panel limit in tuning/sparse.mojo.
_CACHE_ROW_STEP = 1 << 6
_CACHE_ROWS = tuple(blocks * _CACHE_ROW_STEP for blocks in (1, 2, 3))
_BASELINE_PERCENT = 100
_MAX_LDLT_PERCENT = 4 * _BASELINE_PERCENT
_LDLT_PERCENT_CHOICES = (_BASELINE_PERCENT // 2, 2 * _BASELINE_PERCENT)
_ASSEMBLY = {
    "frame2d": "STRUT_FRAME2D_MIN_WORK",
    "frame3d": "STRUT_FRAME3D_MIN_WORK",
    "continuum": "STRUT_CONTINUUM_MIN_WORK",
    "surface": "STRUT_SURFACE_MIN_WORK",
}
_QUICK = {"copy": "STRUT_BULK_MIN_ELEMENTS", "shell": "STRUT_SHELL_MIN_WORK"}
_LIMITS = {
    **dict.fromkeys(_ASSEMBLY.values(), 1 << 30),
    "STRUT_ASSEMBLY_CACHE_BYTES": 1 << 30,
    "STRUT_FIBER_HISTORY_MIN_BYTES": 1 << 30,
    "STRUT_BULK_ELEMENTS_PER_WORKER": 1 << 26,
    "STRUT_LDLT_SOLVE_PERCENT": _MAX_LDLT_PERCENT,
    "STRUT_LDLT_DAG_PERCENT": _MAX_LDLT_PERCENT,
    "STRUT_BULK_WORKERS": _MAX_WORKERS,
    "STRUT_BULK_MIN_ELEMENTS": 1 << 26,
    "STRUT_SHELL_MIN_WORK": 1 << 20,
    "STRUT_LDLT_WORK_PERCENT": _MAX_LDLT_PERCENT,
    "STRUT_LDLT_WAIT_PERCENT": _MAX_LDLT_PERCENT,
    "STRUT_LDLT_CACHE_ROWS": max(_CACHE_ROWS),
}


def solver_host() -> Path:
    bundled = bundled_directory(Path(__file__).parent) / "strut"
    if bundled.is_file():
        return bundled
    return Path(__file__).resolve().parents[3] / "build/strut/strut"


def _path(host: Path, profile: dict) -> Path:
    # Avoid hashing a large binary on every short solve. A rebuild or
    # replacement changes the identity even at the same package version.
    info = host.stat()
    identity = [
        _FORMAT,
        profile,
        str(host.resolve()),
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        os.getenv("STRUT_THREADS", ""),
        {
            k: os.getenv(k)
            for k in (*_LIMITS, *hardware_env(profile), "STRUT_FIBER_DEFER_HISTORY")
        },
    ]
    shared = host.with_name("_native.so")
    try:
        library = shared.stat()
    except FileNotFoundError:
        pass
    else:
        identity.extend((library.st_ino, library.st_size, library.st_mtime_ns))
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return _cache_root() / "cpu" / (key + ".json")


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
        hints = data["settings"]
        if isinstance(hints, dict) and all(
            k in _LIMITS
            and type(v) is int
            and (25 if k.endswith("_PERCENT") else 1) <= v <= _LIMITS[k]
            for k, v in hints.items()
        ):
            return data
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def defaults(host: Path, *, gpu: bool = False) -> dict[str, str]:
    profile = hardware_profile()
    settings = hardware_env(profile)
    if not gpu and os.getenv("STRUT_CPU_CALIBRATE") != "0":
        try:
            data = _read(_path(host, profile))
        except (OSError, RuntimeError):
            data = None
        if data:
            settings.update({k: str(v) for k, v in data["settings"].items()})
    return settings


def prepare(*, gpu: bool = False) -> None:
    for key, value in defaults(solver_host(), gpu=gpu).items():
        os.environ.setdefault(key, value)


def _crossovers(
    output: str, families: dict[str, str] = _QUICK, dispatch_ns: float = 0
) -> dict[str, int]:
    samples = defaultdict(list)
    for line in output.splitlines():
        if line.partition(" ")[0] in families:
            family, size, workers, elapsed = line.split()
            if int(size) <= 0 or workers not in ("1", "2") or int(elapsed) <= 0:
                raise ValueError("Invalid CPU crossover timing")
            samples[family, int(size), int(workers)].append(int(elapsed))
    settings = {}
    for family, key in families.items():
        sizes = sorted({size for name, size, _ in samples if name == family})
        if len(sizes) < 2:
            raise ValueError("Missing CPU crossover samples")
        previous = None
        for size in sizes:
            one, two = (samples[family, size, n] for n in (1, 2))
            if len(one) != len(two) or len(one) < 3:
                raise ValueError("Incomplete CPU crossover samples")
            # Even a perfectly balanced split can only save half the serial time.
            wins = median(one) >= max(2 * dispatch_ns, _MIN_GAIN * median(two))
            # Confirm a win at the next larger size before moving the threshold.
            if wins and previous is not None and key not in settings:
                settings[key] = previous if family == "copy" else (previous + 1) // 2
            previous = size if wins else None
    return settings


def _timings(host, env, flag, workers):
    from ._gpu_calibration import tuning

    return subprocess.run(
        [host, flag],
        check=True,
        text=True,
        capture_output=True,
        timeout=tuning.HYBRID_PROBE_TIMEOUT_SECONDS,
        env={**env, "STRUT_THREADS": str(workers)},
    ).stdout


def _parallel_trials(host, env, quick):
    """Only trust a crossover reproduced in at least two independent runs."""
    from ._gpu_calibration import tuning

    latencies = []
    trials = []
    for _ in range(3):
        output = _timings(host, env, "--calibrate-cpu-shells", 2)
        dispatch = [
            int(line.split()[2])
            for line in output.splitlines()
            if line.startswith("dispatch 2 ")
        ]
        if len(dispatch) != tuning.BANDWIDTH_CALIBRATION_STEPS or min(dispatch) <= 0:
            raise ValueError("Incomplete CPU dispatch timing")
        latency = median(dispatch)
        latencies.append(latency)
        trial = _crossovers(output, _QUICK, latency)
        if not quick:
            assembly = _timings(host, env, "--calibrate-cpu-assembly", 2)
            trial.update(_crossovers(assembly, _ASSEMBLY, latency))
        trials.append(trial)
    votes = Counter(item for trial in trials for item in trial.items())
    settings = {key: size for (key, size), count in votes.items() if count >= 2}
    return settings, median(latencies), trials


def _solve_time(host, env, workers, shape):
    from ._gpu_calibration import tuning

    flag = "--calibrate-solve" if shape == "tall" else f"--calibrate-solve-{shape}"
    samples = []
    for line in _timings(host, env, flag, workers).splitlines():
        if line.startswith("solve "):
            _, team, ns = line.split()
            if int(team) != workers or int(ns) <= 0:
                raise ValueError("Invalid CPU solve timing")
            samples.append(int(ns))
    if len(samples) != tuning.HYBRID_CALIBRATION_STEPS:
        raise ValueError("Incomplete CPU solve timing")
    return median(samples)


def _sweep(settings, env, candidates, score):
    best = score(settings)
    for key, choices in candidates.items():
        if key in env:
            continue
        elapsed, choice = min((score({**settings, key: v}), v) for v in choices)
        if elapsed * _MIN_GAIN < best:
            # Reverse the order to reject one-off wins during clock ramp or load spikes.
            confirm = score({**settings, key: choice})
            best = score(settings)
            if confirm * _MIN_GAIN < best:
                settings[key] = choice
                best = confirm


def _measure(host: Path, profile: dict, quick: bool) -> dict:
    from ._gpu_calibration import _bandwidth, _probe

    env = {**hardware_env(profile), **os.environ, "STRUT_BACKEND": "cpu"}
    workers = int(env.get("STRUT_THREADS") or env["STRUT_CPU_WORKERS"])
    if not 1 <= workers <= _MAX_WORKERS:
        raise ValueError("Invalid CPU worker count")
    settings = {}
    results = {"settings": settings, "workers": workers, "quick": quick}
    if workers > 1:
        choices, results["dispatch_ns"], results["crossover_trials"] = _parallel_trials(
            host, env, quick
        )
        settings.update(choices)
        if (
            "STRUT_BULK_MIN_ELEMENTS" in settings
            and "STRUT_BULK_MIN_ELEMENTS" not in env
        ):
            settings["STRUT_BULK_ELEMENTS_PER_WORKER"] = (
                settings["STRUT_BULK_MIN_ELEMENTS"] // 2
            )
        teams = {1, workers}
        if not quick:
            teams.update(1 << i for i in range(1, workers.bit_length()))
        rates = {
            n: _bandwidth(host, env, n)["median_bytes_per_ns"] for n in sorted(teams)
        }
        results["bandwidth_gb_s"] = rates
        settings["STRUT_BULK_WORKERS"] = min(
            n for n, v in rates.items() if v * _MIN_GAIN >= max(rates.values())
        )

    if not quick:
        from . import _fiber_calibration

        l3 = env.get("STRUT_L3_BYTES", "")
        if l3.isdecimal() and len(l3) <= 16 and 0 < int(l3) <= 1 << 40:
            threshold, results["fiber_trials"] = _fiber_calibration.measure(
                host, env, int(l3), memory_limit_bytes=profile.get("memory_limit_bytes")
            )
            if threshold is not None:
                settings["STRUT_FIBER_HISTORY_MIN_BYTES"] = threshold

        def score(options, *, solve=False):
            candidate = {**{k: str(v) for k, v in options.items()}, **env}
            times = [
                _solve_time(host, candidate, workers, shape)
                if solve
                else _probe(host, candidate, workers, 0, shape)["median_ns"]
                for shape in ("tall", "wide", "solid")
            ]
            trials = results.setdefault(
                "solve_trials" if solve else "factor_trials", []
            )
            trials.append({"settings": options.copy(), "median_ns": times})
            return geometric_mean(times)

        factors = {"STRUT_LDLT_CACHE_ROWS": _CACHE_ROWS}
        if workers > 1:
            factors.update(
                dict.fromkeys(
                    (
                        "STRUT_LDLT_WORK_PERCENT",
                        "STRUT_LDLT_WAIT_PERCENT",
                        "STRUT_LDLT_DAG_PERCENT",
                    ),
                    _LDLT_PERCENT_CHOICES,
                )
            )
        _sweep(settings, env, factors, score)
        if workers > 1 and "STRUT_LDLT_SOLVE_PERCENT" not in env:
            _sweep(
                settings,
                env,
                {"STRUT_LDLT_SOLVE_PERCENT": _LDLT_PERCENT_CHOICES},
                lambda options: score(options, solve=True),
            )
    for name in list(settings):
        if name in os.environ:
            del settings[name]
    return results


def store(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "results.json"
        temporary.write_text(json.dumps(data))
        temporary.replace(path)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="strut calibrate", description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--quick",
        action="store_true",
        help="measure copy, shell, dispatch and endpoint bandwidth only",
    )
    modes.add_argument(
        "--show", action="store_true", help="show hardware and matching CPU results"
    )
    modes.add_argument(
        "--reset", action="store_true", help="remove matching CPU results"
    )
    args = parser.parse_args(argv)
    host = solver_host()
    profile = hardware_profile()
    try:
        path = _path(host, profile)
        if args.reset:
            path.unlink(missing_ok=True)
            return
        if args.show:
            print(
                json.dumps({"hardware": profile, "calibration": _read(path)}, indent=2)
            )
            return
        data = _measure(host, profile, args.quick)
        store(path, data)
        print(json.dumps(data, indent=2))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise SystemExit(f"CPU calibration failed: {detail}") from None
