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
    input_tcl: Path,
    output: str | None = None,
    *,
    compute_only: bool = False,
    interactive: bool = False,
    replay_mode: str | None = None,
    backend: str | None = None,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    verbose = os.getenv("STRUT_VERBOSE") == "1"
    interactive = interactive or replay_mode is not None
    solver = find_solver(
        repo_root, verbose=verbose, gpu=interactive and backend == "gpu"
    )
    output = input_tcl.stem if output is None else output
    input_tcl = input_tcl.resolve()
    if os.getenv("STRUT_TCL_FRONTEND") != "python" and not (
        interactive and backend == "gpu"
    ):
        cmd = [
            str(solver),
            "--interactive-tcl" if interactive else "--input-tcl",
            str(input_tcl),
            "--output",
            output,
        ]
        if replay_mode:
            cmd.extend(("--replay-mode", replay_mode))
        if interactive and backend:
            cmd.extend(("--backend", backend))
        if compute_only:
            cmd.append("--compute-only")
        completed = subprocess.run(cmd, check=False)
        if completed.returncode == 0:
            print("Strut Tcl frontend: native", file=sys.stderr)
            return
        if completed.returncode != 78:
            completed.check_returncode()
    print("Strut Tcl frontend: Python", file=sys.stderr)
    if interactive:
        from interactive_tcl_runner import run_interactive_tcl_case

        run_interactive_tcl_case(
            input_tcl, Path(output), repo_root, solver, replay_mode=replay_mode
        )
        return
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
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--replay-mode", choices=("domains", "live"))
    args = parser.parse_args()
    run_tcl_case(
        args.input_tcl,
        args.output,
        compute_only=args.compute_only,
        interactive=args.interactive,
        replay_mode=args.replay_mode,
    )


if __name__ == "__main__":
    main()
