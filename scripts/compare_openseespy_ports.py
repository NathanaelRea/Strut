#!/usr/bin/env python3
"""Compare committed OpenSeesPy ports with fresh OpenSees Tcl benchmark output."""

import argparse
import json
import sys
from pathlib import Path

from compare_case import (
    ABS_TOL,
    DEFAULT_RECORDER_TOLERANCES,
    REL_TOL,
    _compare_output_file,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "validation"))
from openseespy_oracle import (
    GENERATED_RECORDERS,
    compare_response_recorders,
    recorder_digest,
    recorder_types,
    reference,
    tcl_response_metadata,
)

PORTS = (
    "rc_frame3d_force_5x5x8",
    "rc_frame3d_disp_pdelta_5x5x8",
    "ex5_frame2d_analyze_static_push",
    "ex6_genericframe2d_analyze_static_push",
    "ex7_frame3d_analyze_dynamic_eq_uniform",
    "ex7_frame3d_analyze_dynamic_eq_bidirect",
    "ex8_genericframe3d_analyze_dynamic_eq_uniform",
    "ex8_genericframe3d_analyze_static_push",
    "total_stress_single",
)


def tcl_recorders(case, tcl_root):
    if case.startswith("rc_"):
        return tcl_root / case, None
    name = "opensees_example_" + case
    manifest_path = ROOT / "tests" / "validation" / name / "direct_tcl_case.json"
    case_root = tcl_root / "opensees" / name
    first = "Gdisplacement.out" if case == "total_stress_single" else "Data/DFree.out"
    matches = list(case_root.rglob(first))
    if len(matches) != 1:
        raise SystemExit(
            f"Expected one {first} below {case_root}, found {len(matches)}"
        )
    return matches[0].parents[len(Path(first).parts) - 1], manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, help="Output root from run_benchmarks.py --e2e"
    )
    parser.add_argument(
        "--case", action="append", choices=PORTS, help="Repeat to select cases"
    )
    args = parser.parse_args()
    passed = True
    for case in args.case or PORTS:
        expected = reference(case)
        source, manifest_path = tcl_recorders(case, args.results / "tcl")
        manifest = json.loads(manifest_path.read_text()) if manifest_path else {}
        kinds = recorder_types(expected.calls)
        failures, metrics = [], []
        files = expected.files
        if expected.file_digests is not None:
            files = {
                name: GENERATED_RECORDERS / case / name
                for name in expected.file_digests
            }
            if any(
                not path.is_file()
                or recorder_digest(path) != expected.file_digests[name]
                for name, path in files.items()
            ):
                raise SystemExit(
                    f"Generate the full local history with "
                    f"uv run scripts/generate_openseespy_references.py {case}"
                )
        if manifest.get("parity_mode") == "response":
            failures = compare_response_recorders(
                {name: source / name for name in files},
                files,
                tcl_response_metadata(manifest_path, files),
                metrics=metrics,
            )
        else:
            for name, path in files.items():
                tolerances = DEFAULT_RECORDER_TOLERANCES.get(kinds.get(name), {})
                _compare_output_file(
                    source / name,
                    path,
                    name,
                    failures,
                    tolerances.get("rtol", REL_TOL),
                    tolerances.get("atol", ABS_TOL),
                    "step",
                )
        maximum = (
            f", peak normalized response error {max(metric[2] for metric in metrics):.3g}"
            if metrics
            else ""
        )
        print(
            f"{case}: {'FAIL' if failures else 'PASS'} ({len(files)} file histories{maximum})"
        )
        if failures:
            passed = False
            print("\n".join(failures))
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
