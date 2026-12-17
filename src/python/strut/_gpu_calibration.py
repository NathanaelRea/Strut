"""Choose hybrid workers, factorization split and material placement on first GPU use.

Cache solver timings beside the compiled plugin. Use the selected worker count
for all material comparisons and pass the settings to the native solver.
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
from ast import literal_eval
from pathlib import Path
from statistics import geometric_mean, median
from types import SimpleNamespace


def _calibration_defaults(package: Path) -> SimpleNamespace:
    """Read shared literal defaults from the wheel's Mojo sources or the checkout."""
    source = package / "gpu_src/heuristics.mojo"
    if not source.is_file():
        source = package.parents[1] / "mojo/heuristics.mojo"
    text = source.read_text(encoding="utf-8")
    start = text.index("# BEGIN PYTHON EXPORT")
    end = text.index("# END PYTHON EXPORT", start)
    defaults = {}
    for line in text[start:end].splitlines():
        if line.startswith("comptime "):
            name, value = line.removeprefix("comptime ").split(" = ", 1)
            defaults[name] = literal_eval(value)
    return SimpleNamespace(**defaults)


tuning = _calibration_defaults(Path(__file__).resolve().parent)

FAMILIES = ("steel02", "concrete01", "concrete02", "shell")
# A floor the solver never reaches, so the family stays on the CPU.
NO_WIN = tuning.GPU_FIBER_MAX_SLOTS + 1
FLOORS = (*FAMILIES, "overlap")
_CACHE_FORMAT = 6
_WORKERS = "STRUT_GPU_WORKERS"
_PREFIX = "STRUT_GPU_TUNED_PREFIX"
_TREE = "STRUT_GPU_TREE_CACHE"
_TREE_WORKERS = "STRUT_GPU_TREE_WORKERS"
_SHAPES = ("tall", "wide", "shell", "solid", "bridge")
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
    won = valid and ratio >= tuning.GPU_MIN_SPEEDUP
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
                    won = won and float(row["ratio"]) >= tuning.GPU_SHELL_MIN_SPEEDUP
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


def _cpu_limit() -> int:
    """Respect Linux affinity and any tighter cgroup v2 CPU quota."""
    limit = len(os.sched_getaffinity(0))
    root = Path("/sys/fs/cgroup")
    relative = next(
        (
            line[3:]
            for line in _read(Path("/proc/self/cgroup")).splitlines()
            if line.startswith("0::")
        ),
        "/",
    )
    path = root / relative.lstrip("/")
    if ".." in path.parts:
        path = root
    while True:
        values = _read(path / "cpu.max").split()
        if len(values) == 2 and all(v.isdecimal() for v in values) and int(values[1]):
            limit = min(limit, max(1, int(values[0]) // int(values[1])))
        if path == root:
            return max(1, limit)
        path = path.parent


def _candidates() -> list[int]:
    if explicit := os.getenv("STRUT_THREADS"):
        workers = int(explicit)
        if workers < 1:
            raise ValueError("STRUT_THREADS must be positive")
        return [workers]
    limit = _cpu_limit()
    topology = Path("/sys/devices/system/cpu")
    cores = len(
        {
            _read(topology / f"cpu{i}/topology/thread_siblings_list") or str(i)
            for i in os.sched_getaffinity(0)
        }
    )
    return sorted(
        {
            min(limit, max(1, round(cores * ratio)))
            for ratio in tuning.HYBRID_WORKER_RATIOS
        }
    )


def _probe(host: Path, env: dict, workers: int, share: int, shape: str) -> dict | None:
    flag = "--calibrate-hybrid" if shape == "tall" else f"--calibrate-hybrid-{shape}"
    try:
        run = subprocess.run(
            [host, flag],
            env={**env, "STRUT_THREADS": str(workers), _PREFIX: str(share)},
            check=True,
            capture_output=True,
            text=True,
            timeout=tuning.HYBRID_PROBE_TIMEOUT_SECONDS,
        )
    except subprocess.CalledProcessError as exc:
        # An otherwise valid lattice can have no independent host work at
        # this budget. Skip only that result, never a numerical/device error.
        if (
            share > 0
            and exc.returncode == 2
            and (exc.stderr or "").strip()
            == "Calibration requires independent CPU and GPU subtrees"
        ):
            return None
        raise
    samples = []
    cuts = set()
    for line in run.stdout.splitlines():
        if line.startswith("hybrid "):
            _, count, cut, ns = line.split()
            panels = int(cut)
            if (
                int(count) != workers
                or int(ns) <= 0
                or (panels <= 0 if share else panels != 0)
            ):
                raise ValueError("Invalid hybrid timing")
            samples.append(int(ns))
            cuts.add(panels)
    if len(samples) != tuning.HYBRID_CALIBRATION_STEPS or len(cuts) != 1:
        raise ValueError("Incomplete hybrid timing")
    return {
        "workers": workers,
        "prefix_percent": share,
        "panels": cuts.pop(),
        "shape": shape,
        "samples_ns": samples,
        "median_ns": median(samples),
    }


def _bandwidth(host: Path, env: dict, workers: int) -> dict:
    run = subprocess.run(
        [host, "--calibrate-bandwidth"],
        env={**env, "STRUT_THREADS": str(workers), _PREFIX: "0"},
        check=True,
        capture_output=True,
        text=True,
        timeout=tuning.HYBRID_PROBE_TIMEOUT_SECONDS,
    )
    samples = []
    for line in run.stdout.splitlines():
        if line.startswith("bandwidth "):
            _, count, size, ns = line.split()
            size, ns = int(size), int(ns)
            if int(count) != workers or size <= 0 or ns <= 0:
                raise ValueError("Invalid bandwidth timing")
            samples.append({"bytes": size, "ns": ns})
    if len(samples) != tuning.BANDWIDTH_CALIBRATION_STEPS:
        raise ValueError("Incomplete bandwidth timing")
    return {
        "workers": workers,
        "samples": samples,
        "median_bytes_per_ns": median(row["bytes"] / row["ns"] for row in samples),
    }


def _tune(
    host: Path, env: dict, candidates: list[int]
) -> tuple[int, int, list[dict], list[dict]]:
    cpu = {
        workers: {shape: _probe(host, env, workers, 0, shape) for shape in _SHAPES}
        for workers in candidates
    }
    bandwidth = [_bandwidth(host, env, workers) for workers in candidates]
    trials = [row for shapes in cpu.values() for row in shapes.values()]

    # Each benchmark contributes equally regardless of its absolute throughput.
    rates = {
        row["workers"]: [
            *(1 / result["median_ns"] for result in cpu[row["workers"]].values()),
            row["median_bytes_per_ns"],
        ]
        for row in bandwidth
    }
    peaks = [max(column) for column in zip(*rates.values(), strict=True)]
    scores = {
        workers: geometric_mean(
            rate / peak for rate, peak in zip(team_rates, peaks, strict=True)
        )
        for workers, team_rates in rates.items()
    }
    best = max(scores.values())
    workers = min(
        n for n, score in scores.items() if score >= best / tuning.HYBRID_WORKER_SLACK
    )
    if workers == 1:
        return workers, 0, trials, bandwidth

    # Seed the per-tree search with the budget that transfers best across shapes.
    # An unavailable split leaves that shape at its measured CPU throughput.
    splits = {}
    for index, shape in enumerate(_SHAPES):
        budgets = (
            tuning.HYBRID_PREFIX_PERCENTAGES
            if index % 2 == 0
            else reversed(tuning.HYBRID_PREFIX_PERCENTAGES)
        )
        splits[shape] = {}
        for share in budgets:
            row = _probe(host, env, workers, share, shape)
            if row is not None:
                trials.append(row)
            splits[shape][share] = (row or cpu[workers][shape])["median_ns"]

    fastest = {shape: min(times.values()) for shape, times in splits.items()}
    share = min(
        tuning.HYBRID_PREFIX_PERCENTAGES,
        key=lambda budget: max(
            times[budget] / fastest[shape] for shape, times in splits.items()
        ),
    )
    return workers, share, trials, bandwidth


def _tree_workers(workers: int, candidates: list[int]) -> str:
    ordered = sorted(candidates)
    index = ordered.index(workers)
    neighbors = ordered[max(0, index - 1) : index] + ordered[index + 1 : index + 2]
    return ",".join(map(str, [workers, *neighbors]))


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
        # Policy changes can select a different plan with the same binary.
        "tuning": {
            "worker_slack": tuning.HYBRID_WORKER_SLACK,
            "prefix_percentages": list(tuning.HYBRID_PREFIX_PERCENTAGES),
            "min_speedup": tuning.GPU_MIN_SPEEDUP,
            "shell_min_speedup": tuning.GPU_SHELL_MIN_SPEEDUP,
        },
        "host": host_digest,
        "version": sorted(
            path.name for path in host.parent.parent.glob("strut_fea-*.dist-info")
        ),
        "cpu": sorted(cpu),
        "affinity": sorted(os.sched_getaffinity(0)),
        "threads": os.environ.get("STRUT_THREADS", ""),
        "candidates": _candidates(),
        "gpus": sorted(gpus),
        "visible": {name: os.environ.get(name, "") for name in _VISIBLE_DEVICES},
    }


def _load(path: Path, machine: dict) -> dict | None:
    try:
        data = json.loads(path.read_text())
        floors = data["thresholds"]
        if (
            data["machine"] == machine
            and type(data["workers"]) is int
            and data["workers"] in machine["candidates"]
            and type(data["prefix_percent"]) is int
            and data["prefix_percent"]
            in ((0,) if data["workers"] == 1 else tuning.HYBRID_PREFIX_PERCENTAGES)
            and isinstance(floors, dict)
            and set(floors) == set(FLOORS)
            and all(
                type(floor) is int and 0 < floor <= NO_WIN for floor in floors.values()
            )
        ):
            return data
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


def calibrate(plugin: Path | None, host: Path) -> tuple[dict, str]:
    """Return the tuning results and cache status for this machine, measuring them on a miss."""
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
        tree_path = str(directory / f"tree-{key}")
        data = _load(cache, machine)
        if data is not None:
            return {**data, "tree_path": tree_path}, "cached"

        print(
            "Calibrating Strut GPU scheduling, CPU workers and material placement. "
            "Results will be cached for future runs...",
            file=sys.stderr,
            flush=True,
        )
        stale = {env_name(family) for family in FLOORS}
        env = {name: value for name, value in os.environ.items() if name not in stale}
        if plugin is not None:
            env["STRUT_GPU_LIBRARY"] = str(plugin)
        workers, share, trials, bandwidth = _tune(host, env, machine["candidates"])
        env["STRUT_THREADS"] = str(workers)
        seed = f" and a {share}% initial GPU work budget" if share else ""
        print(
            f"Strut GPU selected {workers} CPU workers{seed}. Measuring material crossovers...",
            file=sys.stderr,
            flush=True,
        )
        result = subprocess.run(
            [host, "--calibrate-gpu"],
            env=env,
            check=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=tuning.GPU_CALIBRATION_TIMEOUT_SECONDS,
        )
        rows = parse_rows(result.stdout)
        if not rows:
            raise ValueError("The calibration printed no crossover measurements.")
        if any(int(row["workers"]) != workers for row in rows):
            raise ValueError("Material benchmark used a different worker count")
        data = {
            "machine": machine,
            "workers": workers,
            "prefix_percent": share,
            "hybrid": trials,
            "bandwidth": bandwidth,
            "rows": rows,
            "thresholds": thresholds(rows),
        }
        try:
            _store(cache, data)
        except OSError as exc:
            print(
                f"Warning: could not cache the Strut GPU calibration. {exc}",
                file=sys.stderr,
            )
        return {**data, "tree_path": tree_path}, "measured"


def apply(plugin: Path | None, host: Path) -> str:
    """Export slot floors and report whether they were measured, cached or skipped."""
    os.environ.pop(_TREE, None)
    os.environ.pop(_TREE_WORKERS, None)
    os.environ.pop(_WORKERS, None)
    os.environ.pop(_PREFIX, None)
    if (
        (os.environ.get("STRUT_GPU_FIBERS") or "auto") != "auto"
        or os.environ.get("STRUT_GPU_STEEL") == "0"
        or os.environ.get("STRUT_GPU_CALIBRATE") == "0"
    ):
        for family in FLOORS:
            os.environ.pop(env_name(family), None)
        return "skipped"
    try:
        data, status = calibrate(plugin, host)
        floors = data["thresholds"]
        os.environ[_WORKERS] = str(data["workers"])
        os.environ[_TREE_WORKERS] = _tree_workers(
            data["workers"], data["machine"]["candidates"]
        )
        if data["workers"] > 1:
            os.environ[_PREFIX] = str(data["prefix_percent"])
            os.environ[_TREE] = data["tree_path"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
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
