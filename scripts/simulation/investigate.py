"""Replay one immutable input with paired timing, profile traces or first-parent bisection."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import benchmark_policy
from ci_benchmark import _seeded_case
from profile_hotspots import _compute_frame_times

from .timing import expected_recorders

ROOT = Path(__file__).resolve().parents[2]


def phases(trace, warmup, steps):
    frames = trace["shared"]["frames"]
    events = []
    index = 0
    active = False
    for event in trace["profiles"][0]["events"]:
        name = frames[event["frame"]]["name"]
        if name == "transient_step" and event["type"] == "O":
            index += 1
            active = index > warmup
        if active:
            events.append(event)
        if name == "transient_step" and event["type"] == "C":
            active = False
    if active or index != warmup + steps:
        raise ValueError(f"expected {warmup + steps} transient frames, found {index}")
    sample = {
        "shared": trace["shared"],
        "profiles": [{"events": events, "endValue": events[-1]["at"]}],
    }
    return _compute_frame_times(sample)[1]


def compare(entry, base, candidate, out, profile=False):
    args = argparse.Namespace(
        baseline=base,
        candidate=candidate,
        repeat=8,
        adaptive=False,
        legacy_baseline=False,
        timeout=benchmark_policy.SOLVER_TIMEOUT_SECONDS,
        rtol=benchmark_policy.SOLVER_OUTPUT_RTOL,
        atol=benchmark_policy.SOLVER_OUTPUT_ATOL,
    )
    out.mkdir(parents=True, exist_ok=True)
    row = _seeded_case(args, entry, out)
    (out / "comparison.json").write_text(json.dumps(row, indent=2))
    if row["error"]:
        raise ValueError(row["error"])
    print(
        f"{out.name} {row['ratio'] - 1:+.1%}, 95% interval {row['ci'][0] - 1:+.1%} to {row['ci'][1] - 1:+.1%}",
        flush=True,
    )
    if profile:
        breakdown = {}
        for side, binary in (("baseline", base), ("candidate", candidate)):
            trace = out / f"{side}.speedscope.json"
            subprocess.run(
                [
                    binary,
                    *entry["args"],
                    "--output",
                    out / f"{side}-profile",
                    "--profile",
                    trace,
                ],
                env=dict(os.environ, STRUT_THREADS=str(entry["threads"])),
                check=True,
                timeout=args.timeout,
            )
            if not trace.exists():
                raise ValueError(
                    "profiling requires two STRUT_PROFILE=1 builds (strut_profile)"
                )
            breakdown[side] = phases(
                json.loads(trace.read_text()), entry["warmup_steps"], entry["steps"]
            )
        (out / "phases.json").write_text(json.dumps(breakdown, indent=2))
        for name in sorted(set().union(*breakdown.values())):
            a, b = [side.get(name, 0) / entry["steps"] for side in breakdown.values()]
            print(f"{name:36} {a:10.2f} -> {b:10.2f} us/step")
    return row


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


@contextmanager
def build(sha):
    # The repository build script fingerprints sources, target and compiler in its shared cache.
    with tempfile.TemporaryDirectory(prefix="strut-bisect-") as tmp:
        path = Path(tmp) / "source"
        git("worktree", "add", "--detach", str(path), sha)
        try:
            env = os.environ.copy()
            env.pop("VIRTUAL_ENV", None)
            env.pop("UV_PROJECT_ENVIRONMENT", None)
            subprocess.run(
                ["uv", "run", "--locked", "python", "scripts/build_mojo_solver.py"],
                cwd=path,
                env=env,
                check=True,
            )
            yield path / "build/strut/strut"
        finally:
            git("worktree", "remove", "--force", str(path))


def locate(commits, measure):
    last = len(commits) - 1
    endpoint = measure(commits[last])
    if endpoint["ci"][0] <= 1 or endpoint["ratio"] < 1.05:
        raise ValueError(
            "inconclusive endpoint slowdown (need at least 5% and interval above 1)"
        )
    cut = (1 + endpoint["ratio"]) / 2
    left, right = 0, last
    while right - left > 1:
        mid = (left + right) // 2
        row = measure(commits[mid])
        lo, hi = row["ci"]
        if lo <= cut <= hi:
            raise ValueError(
                f"inconclusive midpoint {commits[mid]} between {commits[left]} and {commits[right]}"
            )
        if lo > cut:
            right = mid
        else:
            left = mid
    return commits[left], commits[right]


def bisect(entry, good, bad, out):
    start, end = [
        git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
        for ref in (good, bad)
    ]
    commits = git("rev-list", "--first-parent", end).splitlines()
    if start == end or start not in commits:
        raise ValueError("good must precede bad on its first-parent history")
    commits = list(reversed(commits[: commits.index(start) + 1]))
    with build(start) as base:

        def measure(sha):
            try:
                with build(sha) as candidate:
                    return compare(entry, base, candidate, out / sha)
            except (ValueError, subprocess.SubprocessError) as exc:
                raise ValueError(f"inconclusive at {sha}: {exc}") from exc

        parent, child = locate(commits, measure)
    with build(parent) as base, build(child) as candidate:
        check = compare(entry, base, candidate, out / "confirmation")
    if check["ci"][0] <= 1:
        raise ValueError(f"no confirmed single jump between {parent} and {child}")
    print(f"Confirmed first-parent transition {parent} -> {child}")


def investigate(args, scenario):
    if args.input:
        raw = args.input.read_bytes()
    else:
        raw = json.dumps(scenario.generate(), allow_nan=False).encode()
    data = json.loads(raw)
    stages = data["analysis"].get("stages", [data])
    total = sum(
        s["analysis"]["steps"]
        for s in stages
        if s["analysis"]["type"].startswith("transient")
    )
    warmup = args.warmup if args.warmup is not None else 10
    if total <= warmup:
        raise ValueError("input has no measured transient steps")
    args.output.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="investigate_", dir=args.output.resolve()))
    path = out / "input.json"
    path.write_bytes(raw)
    print(f"Frozen input {path}", flush=True)
    entry = {
        "args": ["--input", str(path)],
        "threads": args.threads,
        "steps": total - warmup,
        "warmup_steps": warmup,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "expected_recorders": expected_recorders(data),
    }
    if args.bisect:
        bisect(entry, args.good, args.bad, out)
    else:
        compare(
            entry, args.baseline.resolve(), args.candidate.resolve(), out, args.profile
        )
