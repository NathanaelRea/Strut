#!/usr/bin/env python3
"""Benchmark parity-checked OpenSeesPy scripts in fresh CPU subprocesses."""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from heavy_lock import heavy_job
from python_benchmark_models import MODELS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "validation"))
from openseespy_examples import DOCS_ROOT, EXAMPLE_XFAIL, default_examples  # noqa: E402
from openseespy_oracle import (  # noqa: E402
    CORPUS_XFAIL,
    REFERENCE_BACKEND,
    STRUT_BACKEND,
    capture,
    cases,
    compare,
    reference,
    require_reference_backend,
)

ENGINES = {"openseespy": REFERENCE_BACKEND, "strut": STRUT_BACKEND}
THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "STRUT_THREADS": "1"}
SUMMARY_COLUMNS = (
    "case",
    "engine",
    "mode",
    "repeat",
    "warmup",
    "mean_s",
    "median_s",
    "min_s",
    "max_s",
    "startup_median_s",
    "import_median_s",
)


def run_case(case, warmup, repeat, env):
    options = {"env": env}
    if case in MODELS:
        options["script"] = Path(__file__).with_name("python_benchmark_models.py")
        options["script_args"] = [case]
    with TemporaryDirectory(prefix=f"strut-python-benchmark-{case}-") as directory:
        root = Path(directory)
        if case in MODELS:
            baseline = root / "reference"
            baseline.mkdir()
            expected = capture(case, REFERENCE_BACKEND, baseline, **options)
        else:
            expected = reference(case)
        samples = {engine: [] for engine in ENGINES}
        for iteration in range(warmup + repeat):
            order = list(ENGINES)
            if iteration % 2:
                order.reverse()
            for engine in order:
                with TemporaryDirectory(dir=root) as work:
                    actual = capture(
                        case,
                        ENGINES[engine],
                        Path(work),
                        timed=iteration >= warmup,
                        **options,
                    )
                    if failures := compare(expected, actual):
                        raise RuntimeError(
                            f"{case}, {engine}, run {iteration + 1}: {failures[0]}"
                        )
                    if iteration >= warmup:
                        samples[engine].append(asdict(actual.timing))

    rows = []
    for engine, runs in samples.items():
        walls = [run["wall_s"] for run in runs]
        rows.append(
            {
                "case": case,
                "engine": engine,
                "mode": "python-e2e",
                "repeat": repeat,
                "warmup": warmup,
                "mean_s": mean(walls),
                "median_s": median(walls),
                "min_s": min(walls),
                "max_s": max(walls),
                "startup_median_s": median(run["startup_s"] for run in runs),
                "import_median_s": median(run["import_s"] for run in runs),
            }
        )
    return rows, samples


def _cpu_name():
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor()


def print_case(rows):
    left, right = rows

    def duration(row, field):
        return 1000 * row[field]

    def wall(row):
        return (
            f"{duration(row, 'median_s'):.2f} "
            f"[{duration(row, 'min_s'):.2f}, {duration(row, 'max_s'):.2f}]"
        )

    print(
        f"| `{left['case']}` | {wall(left)} | {wall(right)} | "
        f"{duration(left, 'startup_median_s'):.2f} / {duration(left, 'import_median_s'):.2f} | "
        f"{duration(right, 'startup_median_s'):.2f} / {duration(right, 'import_median_s'):.2f} | "
        f"{left['median_s'] / right['median_s']:.2f}× |",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="Select a case. Repeatable.")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "benchmark/results-python"
    )
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup nonnegative")
    if (not args.case or any(case.startswith("doc_") for case in args.case)) and (
        not DOCS_ROOT.is_dir()
    ):
        parser.error(
            "install the pinned documentation fixtures with scripts/setup_reference_data.py"
        )
    available = [
        *(case for case in cases() if case not in CORPUS_XFAIL),
        *(case for case in default_examples() if case not in EXAMPLE_XFAIL),
        *MODELS,
    ]
    selected = args.case or available
    if unknown := set(selected) - set(available):
        parser.error(
            f"unknown or excluded parity case(s): {', '.join(sorted(unknown))}"
        )
    require_reference_backend()
    env = {**os.environ, **THREAD_ENV}
    metadata = {
        "cpu": _cpu_name(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mojo": version("mojo"),
        "openseespy": version("openseespy"),
        "thread_env": THREAD_ENV,
        "repeat": args.repeat,
        "warmup": args.warmup,
    }
    rows = []
    results = []
    failures = {}
    print(
        "| Case | OpenSeesPy wall (ms) | Strut wall (ms) | OpenSeesPy startup / import (ms) | Strut startup / import (ms) | OpenSeesPy / Strut |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for case in selected:
        try:
            case_rows, samples = run_case(case, args.warmup, args.repeat, env)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            failures[case] = str(exc)
            print(f"{case}: {exc}", file=sys.stderr)
            continue
        rows.extend(case_rows)
        result = {"name": case, "parity": "pass"}
        for row in case_rows:
            engine = row["engine"]
            result[engine] = {key: row[key] for key in SUMMARY_COLUMNS[5:]} | {
                "samples": samples[engine]
            }
        results.append(result)
        print_case(case_rows)

    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "mode": "python-e2e",
                "metadata": metadata,
                "cases": results,
                "failures": failures,
            },
            indent=2,
        )
        + "\n"
    )
    (args.output_root / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    with (args.output_root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return int(bool(failures))


if __name__ == "__main__":
    with heavy_job("python-benchmarks"):
        sys.exit(main())
