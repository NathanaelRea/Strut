#!/usr/bin/env python3
"""Read normalized main benchmark history or encode a row for the main benchmark job."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def record(args: argparse.Namespace) -> None:
    comparison = json.loads(args.comparison.read_text())
    cases = {}
    for case in comparison["cases"]:
        if case["ratio"] is None:
            continue
        fields = ("ratio", "ci_low", "ci_high", "instructions_ratio")
        cases[case["case"]] = {
            field: case[field] for field in fields if case[field] is not None
        }
    row = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "main_sha": args.main_sha,
        "anchor_sha": args.anchor_sha,
        "cpu_model": comparison["cpu_model"],
        "cpu_fingerprint": comparison["cpu_fingerprint"],
        "cases": cases,
        "geomean": comparison["geomean"],
    }
    if "cpu_simd" in comparison:
        row["cpu_simd"] = comparison["cpu_simd"]
    print(json.dumps(row, separators=(",", ":")))


def _cell(stats: dict | None) -> str:
    if not stats:
        return "—"
    change = f"{(stats['ratio'] - 1) * 100:+.1f}%"
    if "ci_low" not in stats:
        return change
    low, high = ((stats[key] - 1) * 100 for key in ("ci_low", "ci_high"))
    return f"{change} [{low:+.1f}, {high:+.1f}]"


def show(limit: int) -> None:
    subprocess.run(
        [
            "git",
            "fetch",
            "origin",
            "refs/heads/bench-data:refs/remotes/origin/bench-data",
        ],
        check=True,
    )
    history = subprocess.check_output(
        ["git", "show", "origin/bench-data:history.jsonl"], text=True
    )
    groups: dict[str, list[dict]] = {}
    for line in history.splitlines()[-limit:]:
        row = json.loads(line)
        groups.setdefault(row["anchor_sha"], []).append(row)
    for anchor, rows in groups.items():
        print(f"Anchor {anchor}")
        headings = [f"{row['date'][:10]} {row['main_sha'][:8]}" for row in rows]
        print("| " + " | ".join(["Case", *headings]) + " |")
        print("|" + "---|" * (len(rows) + 1))
        print("| Geomean | " + " | ".join(_cell(row["geomean"]) for row in rows) + " |")
        for name in sorted({name for row in rows for name in row["cases"]}):
            print(
                f"| {name} | "
                + " | ".join(_cell(row["cases"].get(name)) for row in rows)
                + " |"
            )
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--limit", type=int, default=5)
    subparsers = parser.add_subparsers(dest="command")
    writer = subparsers.add_parser("record")
    writer.add_argument("comparison", type=Path)
    writer.add_argument("main_sha")
    writer.add_argument("anchor_sha")
    args = parser.parse_args()
    if args.command == "record":
        record(args)
    elif args.limit < 1:
        parser.error("--limit must be positive")
    else:
        show(args.limit)


if __name__ == "__main__":
    main()
