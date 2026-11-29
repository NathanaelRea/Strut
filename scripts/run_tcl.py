#!/usr/bin/env python3
"""Run an OpenSees Tcl model with the Strut solver."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from solver_runner import find_solver, lower_one_dimensional_case, run_solver


def run_tcl_case(
    input_tcl: Path, output: str | None = None, *, compute_only: bool = False
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    verbose = os.getenv("STRUT_VERBOSE") == "1"
    solver = find_solver(repo_root, verbose=verbose)
    output = input_tcl.stem if output is None else output
    input_tcl = input_tcl.resolve()
    if os.getenv("STRUT_TCL_FRONTEND") != "python":
        cmd = [
            str(solver),
            "--input-tcl",
            str(input_tcl),
            "--output",
            output,
        ]
        if compute_only:
            cmd.append("--compute-only")
        completed = subprocess.run(cmd, check=False)
        if completed.returncode == 0:
            print("Strut Tcl frontend: native", file=sys.stderr)
            return
        if completed.returncode != 78:
            completed.check_returncode()
    print("Strut Tcl frontend: Python", file=sys.stderr)
    from tcl_to_strut import convert_tcl_to_solver_input

    case = convert_tcl_to_solver_input(input_tcl.resolve(), repo_root, compute_only)
    lower_one_dimensional_case(case)
    run_solver(
        solver,
        "-",
        output,
        compute_only=compute_only,
        verbose=verbose,
        input_data=json.dumps(case).encode() + b"\n",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_tcl", type=Path, help="OpenSees Tcl script to run")
    parser.add_argument(
        "--output", help="output directory (defaults to the filename stem)"
    )
    parser.add_argument("--compute-only", action="store_true")
    args = parser.parse_args()
    run_tcl_case(args.input_tcl, args.output, compute_only=args.compute_only)


if __name__ == "__main__":
    main()
