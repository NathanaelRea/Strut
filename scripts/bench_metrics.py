"""Child-process resource usage and solver phase timings for benchmark scripts.

`run_child` runs a command like `subprocess.run` and also returns the child's
`rusage` from `os.wait4`. On Linux the rusage `wait4` returns for a child is
`RUSAGE_BOTH`: the child's own usage plus that of every descendant it waited
for. So when `perf stat` wraps the solver, CPU time, page faults and context
switches are the solver's plus perf's own small, constant overhead, and the
peak RSS is the larger of the two processes' peaks. Linux also carries the peak
RSS across `exec`, so a child's peak is never below the RSS of the process that
forked it: about 50 MiB under `perf stat` and the Python runner's RSS otherwise.
Peaks below that floor read as the floor.

The solver writes `phase_times_us.json` beside its outputs. `flatten_phases`,
`aggregate_phases` and `diff_phases` compare every numeric key in it, nested
dicts included, without a fixed key list. A key ending in `_us`, or nested in a
dict whose key does, is a time; any other number is a count.
"""

from __future__ import annotations

import json
import os
import select
import signal
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

PHASE_FILE = "phase_times_us.json"

USAGE_KEYS = (
    "peak_rss_mib",
    "minor_page_faults",
    "major_page_faults",
    "voluntary_context_switches",
    "involuntary_context_switches",
    "user_cpu_s",
    "system_cpu_s",
    "wall_s",
    "cpu_utilization",
)


def maxrss_to_mib(max_rss: float) -> float:
    """`ru_maxrss` is KiB on Linux and bytes on macOS."""
    return max_rss / (1024.0 * 1024.0) if sys.platform == "darwin" else max_rss / 1024.0


def usage_from_rusage(rusage, wall_s: float) -> dict[str, float]:
    cpu_s = rusage.ru_utime + rusage.ru_stime
    return {
        "peak_rss_mib": maxrss_to_mib(rusage.ru_maxrss),
        "minor_page_faults": rusage.ru_minflt,
        "major_page_faults": rusage.ru_majflt,
        "voluntary_context_switches": rusage.ru_nvcsw,
        "involuntary_context_switches": rusage.ru_nivcsw,
        "user_cpu_s": rusage.ru_utime,
        "system_cpu_s": rusage.ru_stime,
        "wall_s": wall_s,
        # Average busy cores: near the thread count when threads scale.
        "cpu_utilization": cpu_s / wall_s if wall_s > 0 else 0.0,
    }


@dataclass
class ChildResult:
    returncode: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    wall_s: float = 0.0
    usage: dict[str, float] | None = None


def _drain(stream, sink: list[str]) -> None:
    sink.append(stream.read())
    stream.close()


def _wait_for_exit(pid: int, timeout: float | None) -> bool:
    """Wait without reaping, so `wait4` can still collect the rusage."""
    if timeout is None:
        return True
    try:
        pidfd = os.pidfd_open(pid)
    except (AttributeError, OSError):
        pidfd = None
    if pidfd is not None:
        try:
            ready, _, _ = select.select([pidfd], [], [], max(0.0, timeout))
            return bool(ready)
        finally:
            os.close(pidfd)
    # Without pidfd (macOS), poll; waitid with WNOWAIT leaves the child unreaped.
    deadline = time.monotonic() + timeout
    while True:
        try:
            if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                return True
        except (AttributeError, ChildProcessError):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.005)


def run_child(
    command: list[str],
    *,
    timeout: float | None = None,
    env: dict | None = None,
    cwd: Path | str | None = None,
    stdout: int | None = subprocess.PIPE,
    stderr: int | None = subprocess.PIPE,
    errors: str = "replace",
) -> ChildResult:
    """Run `command` to completion and return its output and rusage.

    Pipes are drained on threads, so a chatty child cannot fill one and block.
    On timeout the child is killed, as `subprocess.run` does, and the result
    has `timed_out` set and no usage.
    """
    start = time.perf_counter()
    proc = subprocess.Popen(
        command,
        stdout=stdout,
        stderr=stderr,
        env=env,
        cwd=cwd,
        text=True,
        errors=errors,
    )
    sinks: dict[str, list[str]] = {}
    readers = []
    for name, stream in (("stdout", proc.stdout), ("stderr", proc.stderr)):
        if stream is not None:
            sinks[name] = []
            reader = threading.Thread(target=_drain, args=(stream, sinks[name]))
            reader.daemon = True
            reader.start()
            readers.append(reader)
    timed_out = not _wait_for_exit(proc.pid, timeout)
    if timed_out:
        # Not proc.kill(): its poll() could reap the child before wait4 does.
        # The child is unreaped, so its pid cannot have been reused.
        os.kill(proc.pid, signal.SIGKILL)
    _, status, rusage = os.wait4(proc.pid, 0)
    wall_s = time.perf_counter() - start
    # Tell Popen the child is reaped so it never waits on a reused pid.
    proc.returncode = os.waitstatus_to_exitcode(status)
    for reader in readers:
        # A grandchild that outlives a killed child (the solver under perf)
        # can hold the pipes open; do not wait on it.
        reader.join(timeout=5.0 if timed_out else None)
    return ChildResult(
        returncode=proc.returncode,
        stdout="".join(sinks.get("stdout", [])),
        stderr="".join(sinks.get("stderr", [])),
        timed_out=timed_out,
        wall_s=wall_s,
        usage=None if timed_out else usage_from_rusage(rusage, wall_s),
    )


# ---------------------------------------------------------------- phases


def load_phase_times(out_dir: Path) -> dict | None:
    path = Path(out_dir) / PHASE_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def flatten_phases(
    data: dict, prefix: str = ""
) -> tuple[dict[str, float], dict[str, str]]:
    """Numeric leaves and string leaves, keyed by dotted path."""
    numbers: dict[str, float] = {}
    labels: dict[str, str] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            sub_numbers, sub_labels = flatten_phases(value, path + ".")
            numbers.update(sub_numbers)
            labels.update(sub_labels)
        elif isinstance(value, bool):
            labels[path] = str(value)
        elif isinstance(value, (int, float)):
            numbers[path] = value
        elif isinstance(value, str):
            labels[path] = value
    return numbers, labels


def is_time_key(key: str) -> bool:
    return any(part.endswith("_us") for part in key.split("."))


@dataclass
class PhaseStat:
    median: float
    low: float
    high: float
    runs: int

    @property
    def varies(self) -> bool:
        return self.low != self.high


@dataclass
class PhaseSummary:
    values: dict[str, PhaseStat] = field(default_factory=dict)
    # A label (such as the linear solver's name) per run; a set when runs differ.
    labels: dict[str, str] = field(default_factory=dict)

    def to_json(self) -> dict:
        """Compact: medians, plus the range of any key that varied between runs."""
        return {
            "runs": max((stat.runs for stat in self.values.values()), default=0),
            "medians": {key: stat.median for key, stat in self.values.items()},
            "ranges": {
                key: [stat.low, stat.high]
                for key, stat in self.values.items()
                if stat.varies
            },
            "labels": self.labels,
        }


def aggregate_phases(runs: list[dict]) -> PhaseSummary:
    """Median of each key over the runs that report it."""
    collected: dict[str, list[float]] = {}
    labels: dict[str, set[str]] = {}
    for run in runs:
        numbers, strings = flatten_phases(run)
        for key, value in numbers.items():
            collected.setdefault(key, []).append(value)
        for key, value in strings.items():
            labels.setdefault(key, set()).add(value)
    return PhaseSummary(
        values={
            key: PhaseStat(statistics.median(vals), min(vals), max(vals), len(vals))
            for key, vals in collected.items()
        },
        labels={key: " | ".join(sorted(vals)) for key, vals in labels.items()},
    )


@dataclass
class PhaseDelta:
    key: str
    kind: str  # "time" or "count"
    base: float | None
    cand: float | None
    base_varies: bool = False
    cand_varies: bool = False

    @property
    def delta(self) -> float | None:
        if self.base is None or self.cand is None:
            return None
        return self.cand - self.base

    @property
    def delta_pct(self) -> float | None:
        if self.delta is None or not self.base:
            return None
        return 100.0 * self.delta / self.base

    def to_json(self) -> dict:
        return {
            "key": self.key,
            "kind": self.kind,
            "baseline": self.base,
            "candidate": self.cand,
            "delta": self.delta,
            "delta_pct": self.delta_pct,
            "baseline_varies": self.base_varies,
            "candidate_varies": self.cand_varies,
        }


def diff_phases(base: PhaseSummary, cand: PhaseSummary) -> list[PhaseDelta]:
    """Every key on either side; a key one side lacks has None there."""
    rows = []
    for key in sorted(set(base.values) | set(cand.values)):
        b, c = base.values.get(key), cand.values.get(key)
        rows.append(
            PhaseDelta(
                key=key,
                kind="time" if is_time_key(key) else "count",
                base=b.median if b else None,
                cand=c.median if c else None,
                base_varies=bool(b and b.varies),
                cand_varies=bool(c and c.varies),
            )
        )
    return rows


def label_changes(base: PhaseSummary, cand: PhaseSummary) -> dict[str, list]:
    """Labels present on both sides that differ."""
    return {
        key: [base.labels[key], cand.labels[key]]
        for key in sorted(set(base.labels) & set(cand.labels))
        if base.labels[key] != cand.labels[key]
    }


# Defaults for which phase changes are worth a reader's attention.
PHASE_MIN_US = 2_000.0
PHASE_MIN_SHARE = 0.02


def material_phases(
    rows: list[PhaseDelta],
    total_us: float | None,
    min_pct: float,
    min_us: float = PHASE_MIN_US,
    min_share: float = PHASE_MIN_SHARE,
) -> list[PhaseDelta]:
    """Times that moved by at least `min_pct`, `min_us` and `min_share` of
    `total_us`, and every count that changed.

    A changed count usually explains a time change, or reveals that the
    candidate did different work.
    """
    picked = []
    for row in rows:
        if row.delta is None:
            continue
        if row.kind == "count":
            if row.delta != 0:
                picked.append(row)
            continue
        # Growth from zero has no percentage; the absolute floors still apply.
        if row.delta_pct is not None and abs(row.delta_pct) < min_pct:
            continue
        if row.delta_pct is None and row.base != 0:
            continue
        if abs(row.delta) < min_us:
            continue
        if total_us and max(row.base, row.cand) < min_share * total_us:
            continue
        picked.append(row)
    return picked


def phase_total_us(summary: PhaseSummary) -> float | None:
    for key in ("total_case_us", "analysis_us"):
        stat = summary.values.get(key)
        if stat is not None:
            return stat.median
    return None


# ---------------------------------------------------------------- usage


def aggregate_usage(runs: list[dict]) -> dict[str, float] | None:
    if not runs:
        return None
    return {
        key: statistics.median(run[key] for run in runs)
        for key in USAGE_KEYS
        if all(key in run for run in runs)
    }


def diff_usage(
    base: dict[str, float] | None, cand: dict[str, float] | None
) -> dict[str, dict] | None:
    if not base or not cand:
        return None
    out = {}
    for key in USAGE_KEYS:
        if key not in base or key not in cand:
            continue
        b, c = base[key], cand[key]
        out[key] = {
            "baseline": b,
            "candidate": c,
            "delta": c - b,
            "delta_pct": 100.0 * (c - b) / b if b else None,
        }
    return out


# (relative %, absolute) a usage delta must exceed in both to be reported.
USAGE_THRESHOLDS = {
    "peak_rss_mib": (10.0, 16.0),
    "minor_page_faults": (25.0, 5_000.0),
    "major_page_faults": (50.0, 100.0),
    "voluntary_context_switches": (50.0, 1_000.0),
    "involuntary_context_switches": (50.0, 1_000.0),
}


def material_usage(diff: dict[str, dict] | None) -> dict[str, dict]:
    if not diff:
        return {}
    picked = {}
    for key, (min_pct, min_abs) in USAGE_THRESHOLDS.items():
        row = diff.get(key)
        if row is None:
            continue
        # Growth from zero has no percentage; the absolute floor still applies.
        relative = row["delta_pct"] is None or abs(row["delta_pct"]) >= min_pct
        if relative and abs(row["delta"]) >= min_abs:
            picked[key] = row
    return picked


USAGE_LABELS = {
    "peak_rss_mib": "peak RSS (MiB)",
    "minor_page_faults": "minor page faults",
    "major_page_faults": "major page faults",
    "voluntary_context_switches": "voluntary context switches",
    "involuntary_context_switches": "involuntary context switches",
    "user_cpu_s": "user CPU (s)",
    "system_cpu_s": "system CPU (s)",
    "wall_s": "wall (s)",
    "cpu_utilization": "CPU/wall",
}


def fmt_usage_change(row: dict) -> str:
    """A usage delta as a percentage, or "new" when the baseline was zero."""
    if row["delta_pct"] is None:
        return "new"
    return f"{row['delta_pct']:+.1f}%"


def fmt_usage(key: str, value: float) -> str:
    if key == "peak_rss_mib":
        return f"{value:.1f}"
    if key in ("user_cpu_s", "system_cpu_s", "wall_s", "cpu_utilization"):
        return f"{value:.2f}"
    return f"{value:,.0f}"


def fmt_phase(row_kind: str, value: float | None) -> str:
    if value is None:
        return "-"
    if row_kind == "time":
        ms = value / 1000.0
        return f"{ms:.0f}" if ms >= 100 else f"{ms:.1f}" if ms >= 10 else f"{ms:.2f}"
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"


def phase_label(row: PhaseDelta) -> str:
    unit = " ms" if row.kind == "time" else ""
    # Times always vary between runs; a count that varies is worth flagging.
    varies = (
        " (varies)"
        if row.kind == "count" and (row.base_varies or row.cand_varies)
        else ""
    )
    return f"{row.key}{unit}{varies}"
