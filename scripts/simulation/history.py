"""Compare a frozen workload and require two independent signals before alerting."""

import hashlib
import json
from pathlib import Path

from .timing import expected_recorders


def replay_rows(report: Path):
    for row in json.loads(report.read_text())["cases"]:
        if "input" not in row:
            continue
        path = (report.parent / row["input"]).resolve()
        if not path.is_relative_to(report.parent.resolve()):
            raise ValueError("input must be inside the report directory")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"modified input {path}")
        yield {
            **{
                k: row[k]
                for k in (
                    "name",
                    "domain",
                    "size",
                    "seed",
                    "steps",
                    "warmup_steps",
                    "threads",
                    "reproduce",
                    "coverage",
                    "sha256",
                )
            },
            "args": ["--input", str(path)],
            "expected_recorders": expected_recorders(json.loads(raw)),
        }


def large(row):
    return (
        row.get("ratio", 0) >= 1.15
        and row.get("ci", [0])[0] > 1.10
        and row["baseline_median_ns_per_step"] * row["steps"] >= 10_000_000
    )


def confirm(row, rerun):
    if not large(row):
        return
    second = rerun()
    if second["error"]:
        row["error"] = "confirmation failed: " + second["error"]
        return
    row["confirmation"] = {
        key: second[key]
        for key in ("ratio", "ci", "baseline_windows", "candidate_windows")
    }
    row["confirmed"] = large(second)
