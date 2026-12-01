#!/usr/bin/env python3
"""Compare generated OpenSees Tcl and Python scripts and the Strut Python backend."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_case import _compare_output_dirs
from heavy_lock import heavy_job
from json_to_tcl import emit_case
from opensees_script_writer import PythonWriter
from run_benchmarks import _opensees_binary, discover_all_cases, filter_cases_by_enabled

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "validation"))
from openseespy_oracle import (
    REFERENCE_BACKEND,
    STRUT_BACKEND,
    capture,
    compare,
    require_reference_backend,
)

THREAD_ENV = {
    "OPENBLAS_CORETYPE": "Haswell",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "STRUT_THREADS": "1",
}
TCL_COMPLETE = "Generated OpenSees Tcl script completed"


def validation_cases(*, include_disabled=False):
    cases = [
        case
        for case in discover_all_cases(ROOT / "tests" / "validation")
        if case.json_path is not None and case.tcl_path is None
    ]
    enabled, _, _ = filter_cases_by_enabled(cases, include_disabled=include_disabled)
    return [case.json_path for case in enabled]


def compare_generated(data, reference, candidate, reference_dir, candidate_dir):
    # Keep the oracle's call and exact return-type checks. The JSON case
    # defines recorder-specific tolerances and its response comparison mode.
    return compare(
        replace(reference, files={}), replace(candidate, files={})
    ) + _compare_output_dirs(data, reference_dir, candidate_dir)


def validate_case(path, scratch, *, timeout=180):
    """Return failures by comparison, keeping independent results on errors."""
    failures = {"tcl_vs_openseespy": [], "openseespy_vs_strut": []}
    env = {**os.environ, **THREAD_ENV}
    data = json.loads(path.read_text())
    tcl_work = scratch / "tcl"
    tcl_work.mkdir()
    tcl_script = tcl_work / "model.tcl"
    emit_case(path, tcl_script)
    with tcl_script.open("a") as stream:
        stream.write(f'puts stderr "{TCL_COMPLETE}"\n')
    try:
        result = subprocess.run(
            [_opensees_binary(ROOT), tcl_script.name],
            env=env,
            cwd=tcl_work,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode or TCL_COMPLETE not in result.stderr:
            failures["tcl_vs_openseespy"].append(
                f"Tcl did not complete (exit {result.returncode})\n{result.stderr}"
            )
    except subprocess.TimeoutExpired as exc:
        failures["tcl_vs_openseespy"].append(f"Tcl: {exc}")

    python_script = scratch / "model.py"
    emit_case(path, python_script, PythonWriter)
    outputs = {}
    for name, backend in (("openseespy", REFERENCE_BACKEND), ("strut", STRUT_BACKEND)):
        workspace = scratch / name
        workspace.mkdir()
        try:
            # An explicit script uses the same injection and trace capture as the corpus.
            outputs[name] = capture(
                f"json:{path.stem}",
                backend,
                workspace,
                script=python_script,
                env=env,
                timeout=timeout,
            )
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            reported = f"{name}: {exc}"
            if name == "openseespy":
                failures["tcl_vs_openseespy"].append(reported)
            failures["openseespy_vs_strut"].append(reported)
    openseespy_work = scratch / "openseespy" / "work"
    if not failures["tcl_vs_openseespy"]:
        failures["tcl_vs_openseespy"] = _compare_output_dirs(
            data, tcl_work, openseespy_work
        )
    if not failures["openseespy_vs_strut"]:
        reference, candidate = outputs["openseespy"], outputs["strut"]
        failures["openseespy_vs_strut"] = compare_generated(
            data, reference, candidate, openseespy_work, scratch / "strut" / "work"
        )
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases",
        nargs="*",
        type=Path,
        help="Defaults to the Tcl benchmark runner's solver JSON validation cases.",
    )
    parser.add_argument(
        "--timeout", type=float, default=180, help="Seconds per engine and case."
    )
    parser.add_argument("--include-disabled", action="store_true")
    parser.add_argument("--report", type=Path, help="Write the detailed JSON results.")
    args = parser.parse_args()
    require_reference_backend()
    results = {}
    for path in args.cases or validation_cases(include_disabled=args.include_disabled):
        path = path.resolve()
        with TemporaryDirectory(prefix="strut-json-python-parity-") as tmp:
            try:
                failures = validate_case(path, Path(tmp), timeout=args.timeout)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                failures = {"generation_or_comparison": [str(exc)]}
        results[str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)] = (
            failures
        )
        summaries = [
            f"{pair} {'pass' if not errors else f'failed ({len(errors)})'}"
            for pair, errors in failures.items()
        ]
        print(f"{path.stem} " + ", ".join(summaries), flush=True)
    if args.report:
        args.report.write_text(json.dumps(results, indent=2) + "\n")
    return int(any(errors for result in results.values() for errors in result.values()))


if __name__ == "__main__":
    with heavy_job("validate-json-to-py"):
        sys.exit(main())
