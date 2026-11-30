#!/usr/bin/env python3
"""Report native Tcl support for enabled staged direct-Tcl validation cases."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from heavy_lock import heavy_job
from run_benchmarks import (
    _direct_tcl_case_spec,
    _prepare_direct_tcl_entry,
    _resolve_direct_tcl_source_files,
)
from solver_runner import find_solver, lower_one_dimensional_case
from tcl_to_strut import TclToStrutError, convert_tcl_to_solver_input

ROOT = Path(__file__).resolve().parents[1]


def staged_case(manifest: Path, directory: Path) -> Path:
    case = _direct_tcl_case_spec(manifest)
    return _prepare_direct_tcl_entry(
        case.tcl_path,
        directory,
        _resolve_direct_tcl_source_files(case),
        manifest_path=manifest,
    )


def assert_case_input_matches(solver: Path, entry: Path, native_dump: Path) -> None:
    oracle = convert_tcl_to_solver_input(entry, ROOT)
    lower_one_dimensional_case(oracle)
    source = native_dump.with_name("python.json")
    source.write_text(json.dumps(oracle))
    expected = native_dump.with_name("python-input.txt")
    subprocess.run(
        [solver, "--input", source, "--dump-case-input", expected], check=True
    )
    from difflib import unified_diff

    actual = native_dump.read_bytes()
    oracle = expected.read_bytes()
    if actual != oracle:
        raise AssertionError(
            "".join(
                unified_diff(
                    oracle.decode().splitlines(keepends=True),
                    actual.decode().splitlines(keepends=True),
                    fromfile="Python",
                    tofile="Tcl",
                )
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare supported cases")
    args = parser.parse_args()
    solver = find_solver(ROOT)
    counts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    mismatches: list[str] = []
    for manifest in sorted((ROOT / "tests/validation").glob("*/direct_tcl_case.json")):
        data = json.loads(manifest.read_text())
        if not data.get("enabled", True):
            continue
        name = data.get("name", manifest.parent.name)
        reason = ""
        with TemporaryDirectory(prefix="strut-tcl-coverage-") as temp:
            directory = Path(temp)
            dump = directory / "native.txt"
            if data.get("opensees_only"):
                result, reason = "reference only", "OpenSees only"
            elif data.get("interactive_tcl") or data.get("replay_tcl"):
                result, reason = "fallback", "interactive or replay Tcl"
            else:
                try:
                    entry = staged_case(manifest, directory / "bundle")
                except (OSError, ValueError) as exc:
                    result, reason = "unavailable", str(exc)
                else:
                    proc = subprocess.run(
                        [solver, "--input-tcl", entry, "--dump-case-input", dump],
                        capture_output=True,
                        text=True,
                    )
                    if proc.returncode == 78:
                        result = "fallback"
                        reason = proc.stderr.strip().removeprefix(
                            "native Tcl fallback: "
                        )
                    elif proc.returncode != 0:
                        result, reason = "error", proc.stderr.strip()
                    else:
                        result = "native"
                        if args.check:
                            try:
                                assert_case_input_matches(solver, entry, dump)
                            except (
                                AssertionError,
                                ValueError,
                                TclToStrutError,
                                subprocess.CalledProcessError,
                            ) as error:
                                mismatches.append(name)
                                print(
                                    f"{name} oracle mismatch\n{error}", file=sys.stderr
                                )
        counts[result] += 1
        if result == "fallback":
            reasons[reason.split(":")[0]] += 1
        print(f"{name}\t{result}\t{reason}")
    print(f"Totals {dict(counts)}")
    print(f"Top reasons {reasons.most_common(10)}")
    if mismatches:
        raise SystemExit(
            f"Oracle mismatches ({len(mismatches)}): {', '.join(mismatches)}"
        )


if __name__ == "__main__":
    with heavy_job("native Tcl coverage"):
        main()
