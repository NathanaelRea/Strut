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

import benchmark_policy
from json_to_tcl import emit_case
from opensees_script_writer import PythonWriter
from python_benchmark_models import MODELS
from validate_json_to_py import compare_generated

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "validation"))
from opensees_source_python import (
    SOURCE_MPI_CASE,
    SOURCE_UNBENCHMARKABLE,
    source_examples,
)
from openseespy_examples import (
    DOCS_ROOT,
    EXAMPLE_XFAIL,
    LIVE_EXAMPLES,
    MPI_EXAMPLES,
    default_examples,
)
from openseespy_oracle import (
    CORPUS_BLOCKERS,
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
    "analyze_median_s",
    "eigen_median_s",
    "calls_median_s",
)


def run_case(
    case,
    warmup,
    repeat,
    env,
    engines,
    *,
    source=None,
    timeout=benchmark_policy.PYTHON_TIMEOUT_SECONDS,
    mpi_launcher=None,
):
    options = {"env": env, "timeout": timeout, "mpi_launcher": mpi_launcher}
    capture_name = f"json:{case}" if source else case
    if not source and case in MODELS:
        options["script"] = Path(__file__).with_name("python_benchmark_models.py")
        options["script_args"] = [case]
    with TemporaryDirectory(prefix=f"strut-python-benchmark-{case}-") as directory:
        root = Path(directory)
        data = None
        if source:
            data = json.loads(source.read_text())
            options["script"] = root / "model.py"
            emit_case(source, options["script"], PythonWriter)
        if (
            source
            or case in MODELS
            or case in LIVE_EXAMPLES
            or mpi_launcher is not None
            or case in source_examples()
        ):
            baseline = root / "reference"
            baseline.mkdir()
            expected = capture(capture_name, REFERENCE_BACKEND, baseline, **options)
        else:
            expected = reference(case)
        samples = {engine: [] for engine in engines}
        for iteration in range(warmup + repeat):
            order = list(engines)
            if iteration % 2:
                order.reverse()
            for engine in order:
                with TemporaryDirectory(dir=root) as work:
                    actual = capture(
                        capture_name,
                        ENGINES[engine],
                        Path(work),
                        timed=iteration >= warmup,
                        **options,
                    )
                    failures = (
                        compare_generated(
                            data,
                            expected,
                            actual,
                            baseline / "work",
                            Path(work) / "work",
                        )
                        if source
                        else compare(expected, actual)
                    )
                    if failures:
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
                "analyze_median_s": median(
                    run["call_s"].get("analyze", 0.0) for run in runs
                ),
                "eigen_median_s": median(
                    run["call_s"].get("eigen", 0.0) for run in runs
                ),
                "calls_median_s": median(sum(run["call_s"].values()) for run in runs),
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
    by_engine = {row["engine"]: row for row in rows}
    left = by_engine.get("openseespy")
    right = by_engine.get("strut")

    def duration(row, field):
        return 1000 * row[field]

    def wall(row):
        if row is None:
            return "—"
        return (
            f"{duration(row, 'median_s'):.2f} "
            f"[{duration(row, 'min_s'):.2f}, {duration(row, 'max_s'):.2f}]"
        )

    def startup(row):
        if row is None:
            return "—"
        return f"{duration(row, 'startup_median_s'):.2f} / {duration(row, 'import_median_s'):.2f}"

    comparison = (
        f"{left['median_s'] / right['median_s']:.2f}×" if left and right else "—"
    )
    print(
        f"| `{rows[0]['case']}` | {wall(left)} | {wall(right)} | "
        f"{startup(left)} | {startup(right)} | {comparison} |",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        help="Select a corpus case, source example (source_*), or solver JSON path. Repeatable.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=benchmark_policy.PYTHON_TIMEOUT_SECONDS,
        help="Seconds per engine and trial.",
    )
    parser.add_argument(
        "--benchmark-suite",
        choices=("opensees_source",),
        help="Run the eligible Python programs from the OpenSees EXAMPLES tree.",
    )
    parser.add_argument(
        "--mpi-launcher",
        type=Path,
        help="Use this MPICH-compatible mpiexec for the two-rank truss cases.",
    )
    parser.add_argument("--repeat", type=int, default=benchmark_policy.PYTHON_REPEAT)
    parser.add_argument("--warmup", type=int, default=benchmark_policy.PYTHON_WARMUP)
    parser.add_argument("--threads", choices=("1", "8", "default"), default="1")
    parser.add_argument("--engine", choices=("both", *ENGINES), default="both")
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "benchmark/results-python"
    )
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup nonnegative")
    if args.benchmark_suite and args.case:
        parser.error("--benchmark-suite cannot be combined with --case")
    mpi_cases = MPI_EXAMPLES | {SOURCE_MPI_CASE}
    if args.mpi_launcher and args.case and mpi_cases.isdisjoint(args.case):
        parser.error("--mpi-launcher requires a two-rank truss example")
    needs_docs = not args.benchmark_suite and (
        not args.case or any(case.startswith("doc_") for case in args.case)
    )
    if needs_docs and not DOCS_ROOT.is_dir():
        parser.error(
            "install the pinned documentation fixtures with scripts/setup_reference_data.py"
        )
    source_cases = [
        case
        for case in source_examples()
        if case not in SOURCE_UNBENCHMARKABLE
        and (case != SOURCE_MPI_CASE or args.mpi_launcher)
    ]
    if args.benchmark_suite:
        available = source_cases
    else:
        if args.case or os.getenv("STRUT_RUN_SOURCE_EXAMPLES", "1") == "1":
            selected_source_cases = source_cases
        elif args.mpi_launcher:
            selected_source_cases = [SOURCE_MPI_CASE]
        else:
            selected_source_cases = []
        available = [
            *(
                case
                for case in cases()
                if args.engine == "openseespy"
                or case not in (CORPUS_XFAIL.keys() | CORPUS_BLOCKERS.keys())
            ),
            *(case for case in default_examples() if case not in EXAMPLE_XFAIL),
            *(sorted(MPI_EXAMPLES) if args.mpi_launcher else []),
            *selected_source_cases,
            *MODELS,
        ]
    selected = args.case or available
    sources = {
        case: Path(case).resolve()
        for case in selected
        if Path(case).suffix == ".json" and Path(case).is_file()
    }
    if unknown := set(selected) - set(available) - sources.keys():
        reasons = SOURCE_UNBENCHMARKABLE | {
            case: "The published script requires --mpi-launcher." for case in mpi_cases
        }
        details = "; ".join(
            f"{case}: {reasons[case]}" if case in reasons else case
            for case in sorted(unknown)
        )
        parser.error(f"unknown or excluded parity case(s): {details}")
    require_reference_backend()
    thread_env = THREAD_ENV.copy()
    if args.threads == "default":
        del thread_env["STRUT_THREADS"]
    else:
        thread_env["STRUT_THREADS"] = args.threads
    env = {**os.environ, **thread_env}
    if args.threads == "default":
        env.pop("STRUT_THREADS", None)
    engines = tuple(ENGINES) if args.engine == "both" else (args.engine,)
    metadata = {
        "cpu": _cpu_name(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mojo": version("mojo"),
        "openseespy": version("openseespy"),
        "thread_env": thread_env,
        "blas_coretype": env.get("OPENBLAS_CORETYPE"),
        "strut_threads": args.threads,
        "benchmark_suite": args.benchmark_suite,
        "mpi_launcher": str(args.mpi_launcher.resolve()) if args.mpi_launcher else None,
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
    for selected_case in selected:
        source = sources.get(selected_case)
        case = source.stem if source else selected_case
        try:
            case_rows, samples = run_case(
                case,
                args.warmup,
                args.repeat,
                env,
                engines,
                source=source,
                timeout=args.timeout,
                mpi_launcher=(
                    args.mpi_launcher.resolve()
                    if args.mpi_launcher and case in mpi_cases
                    else None
                ),
            )
        except (
            RuntimeError,
            subprocess.TimeoutExpired,
            OSError,
            ValueError,
            KeyError,
        ) as exc:
            failures[selected_case] = str(exc)
            print(f"{selected_case}: {exc}", file=sys.stderr)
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
    sys.exit(main())
