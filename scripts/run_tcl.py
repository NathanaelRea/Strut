#!/usr/bin/env python3
"""Run an OpenSees Tcl model with the Strut solver."""

import argparse
import os
import sys
from pathlib import Path

from solver_runner import find_solver, solver_environment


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
        repo_root, verbose=verbose, gpu=not interactive and backend == "gpu"
    )
    output = input_tcl.stem if output is None else output
    input_tcl = input_tcl.resolve()
    cmd = [
        str(solver),
        "--interactive-tcl" if interactive else "--input-tcl",
        str(input_tcl),
        "--output",
        output,
    ]
    if replay_mode:
        cmd.extend(("--replay-mode", replay_mode))
    if backend:
        cmd.extend(("--backend", backend))
    if compute_only:
        cmd.append("--compute-only")
    if backend == "gpu" or solver.name.startswith("strut_gpu"):
        guard = Path(__file__).with_name("gpu_guard.py")
        cmd = [sys.executable, str(guard), "--wait", "--", *cmd]
    os.execve(cmd[0], cmd, solver_environment())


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
