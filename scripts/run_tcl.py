#!/usr/bin/env python3
"""Run an OpenSees Tcl model with the Strut solver."""

import argparse
import json
import os
from pathlib import Path

from solver_runner import find_solver, lower_one_dimensional_case, run_solver


def run_tcl_case(
    input_tcl: Path, output: str | None = None, *, compute_only: bool = False
) -> None:
    from tcl_to_strut import convert_tcl_to_solver_input

    repo_root = Path(__file__).resolve().parents[1]
    verbose = os.getenv("STRUT_VERBOSE") == "1"
    solver = find_solver(repo_root, verbose=verbose)
    case = convert_tcl_to_solver_input(input_tcl.resolve(), repo_root, compute_only)
    lower_one_dimensional_case(case)
    run_solver(
        solver,
        "-",
        input_tcl.stem if output is None else output,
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
