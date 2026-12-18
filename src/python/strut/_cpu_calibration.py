"""Measure CPU settings using the portable solver."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from ._cpu import bundled_directory
from ._gpu_build import _cache_root
from ._hardware import hardware_env, hardware_profile

_FORMAT = 1
# Require a material advantage before replacing a default with a noisy timing.
_MIN_GAIN = 1.05
_MAX_WORKERS = 1 << 16
# Keep the sweep aligned with the packed panel limit in tuning/sparse.mojo.
_CACHE_ROW_STEP = 1 << 6
_CACHE_ROWS = tuple(blocks * _CACHE_ROW_STEP for blocks in (1, 2, 3))
_BASELINE_PERCENT = 100
_MAX_LDLT_PERCENT = 4 * _BASELINE_PERCENT
_LDLT_PERCENT_CHOICES = (_BASELINE_PERCENT // 2, 2 * _BASELINE_PERCENT)
_LIMITS = {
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
        {k: os.getenv(k) for k in (*_LIMITS, *hardware_env(profile))},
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
            k in _LIMITS and type(v) is int and 0 < v <= _LIMITS[k]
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


def _crossovers(output: str) -> dict[str, int]:
    samples = defaultdict(list)
    for line in output.splitlines():
        if line.startswith(("copy ", "shell ")):
            family, size, workers, elapsed = line.split()
            if int(size) <= 0 or workers not in ("1", "2") or int(elapsed) <= 0:
                raise ValueError("Invalid CPU crossover timing")
            samples[family, int(size), int(workers)].append(int(elapsed))
    settings = {}
    for family, key in (
        ("copy", "STRUT_BULK_MIN_ELEMENTS"),
        ("shell", "STRUT_SHELL_MIN_WORK"),
    ):
        sizes = sorted({size for name, size, _ in samples if name == family})
        if len(sizes) < 2:
            raise ValueError("Missing CPU crossover samples")
        previous = None
        for size in sizes:
            one, two = (samples[family, size, n] for n in (1, 2))
            if len(one) != len(two) or len(one) < 3:
                raise ValueError("Incomplete CPU crossover samples")
            wins = median(one) >= _MIN_GAIN * median(two)
            # Confirm a win at the next larger size before moving the threshold.
            if wins and previous is not None and key not in settings:
                settings[key] = previous if family == "copy" else previous // 2
            previous = size if wins else None
    return settings


def _measure(host: Path, profile: dict, quick: bool) -> dict:
    from ._gpu_calibration import _bandwidth, _probe, tuning

    env = {**hardware_env(profile), **os.environ, "STRUT_BACKEND": "cpu"}
    workers = int(env.get("STRUT_THREADS") or env["STRUT_CPU_WORKERS"])
    if not 1 <= workers <= _MAX_WORKERS:
        raise ValueError("Invalid CPU worker count")
    settings = {}
    results = {"settings": settings, "workers": workers, "quick": quick}
    if workers > 1:
        run = subprocess.run(
            [host, "--calibrate-cpu-shells"],
            check=True,
            text=True,
            capture_output=True,
            timeout=tuning.HYBRID_PROBE_TIMEOUT_SECONDS,
            env={**env, "STRUT_THREADS": "2"},
        )
        settings.update(_crossovers(run.stdout))
        dispatch = [
            int(line.split()[2])
            for line in run.stdout.splitlines()
            if line.startswith("dispatch 2 ")
        ]
        if len(dispatch) != tuning.BANDWIDTH_CALIBRATION_STEPS or min(dispatch) <= 0:
            raise ValueError("Incomplete CPU dispatch timing")
        results["dispatch_ns"] = median(dispatch)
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
        # Change one decision at a time. Every timing includes both solves
        # and a checked residual, with GPU work explicitly disabled.
        trials = []
        results["factor_trials"] = trials

        def score(options):
            candidate = {**{k: str(v) for k, v in options.items()}, **env}
            times = [
                _probe(host, candidate, workers, 0, shape)["median_ns"]
                for shape in ("tall", "wide", "solid")
            ]
            trials.append({"settings": options.copy(), "median_ns": times})
            return geometric_mean(times)

        best = score(settings)
        for key, choices in (
            ("STRUT_LDLT_CACHE_ROWS", _CACHE_ROWS),
            ("STRUT_LDLT_WORK_PERCENT", _LDLT_PERCENT_CHOICES),
            ("STRUT_LDLT_WAIT_PERCENT", _LDLT_PERCENT_CHOICES),
        ):
            if key in env or (workers == 1 and key.endswith("PERCENT")):
                continue
            elapsed, choice = min((score({**settings, key: v}), v) for v in choices)
            if elapsed * _MIN_GAIN < best:
                # Reverse the order to reject a one-off win during clock ramp
                # or a temporary change in load on a shared host.
                confirm = score({**settings, key: choice})
                best = score(settings)
                if confirm * _MIN_GAIN < best:
                    settings[key] = choice
                    best = confirm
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
        "--quick", action="store_true", help="skip sparse factorization sweeps"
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
