#!/usr/bin/env python3
"""Measure wall time for the grouped MegaTall Tcl benchmark on Strut Hybrid."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

from run_megatall import CASE, GPU_PANEL_SPLIT, GPU_TUNING_VARS, ROOT, prepare_gpu

sys.path.insert(0, str(ROOT / "scripts"))
from run_benchmarks import _check_grouped_recorders
from solver_runner import solver_environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=CASE, help="MegaTall case JSON")
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "benchmark/results-megatall-40steps"
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if min(args.threads, args.repeat) < 1:
        parser.error("--threads and --repeat must be positive")
    if not os.getenv("_STRUT_GPU_GUARD_PID"):
        parser.error("run through scripts/gpu_guard.py")
    root = args.output_root.resolve()
    tcl = root / "tcl" / args.case.stem / "model.tcl"
    if not tcl.is_file():
        parser.error(f"run the CPU MegaTall benchmark first to generate {tcl}")
    solver = ROOT / "build/strut/strut_gpu"
    if not solver.is_file():
        parser.error("build the GPU solver with scripts/build_mojo_solver.py --gpu")

    case = json.loads(args.case.read_text())
    setup = prepare_gpu(args.threads)
    env = solver_environment(solver, gpu=True)
    env = {
        key: value for key, value in env.items() if not key.startswith("STRUT_GPU_MIN_")
    }
    for name in GPU_TUNING_VARS:
        env.pop(name, None)
    env.update(setup["thresholds"])
    env.update(setup["tuning"])
    env.update(STRUT_THREADS=str(args.threads), STRUT_VERBOSE="1")
    runs = Path(mkdtemp(prefix="hybrid-", dir=root))
    times = []
    plan = None
    for index in range(args.repeat + 1):
        output = runs / ("warmup" if index == 0 else f"run-{index}")
        output.mkdir()
        log_path = output / "solver.log"
        with log_path.open("w") as log:
            start = time.perf_counter()
            subprocess.run(
                [str(solver), str(tcl), "--output", str(output), "--backend", "gpu"],
                env=env,
                cwd=output,
                stdout=log,
                stderr=log,
                check=True,
            )
            elapsed = time.perf_counter() - start
        _check_grouped_recorders(case, output)
        log_text = log_path.read_text()
        splits = set(GPU_PANEL_SPLIT.findall(log_text))
        if len(splits) != 1:
            raise RuntimeError(f"Expected one factorization plan in {log_path}")
        split = splits.pop()
        if index == 0:
            plan = split
            print(
                f"Warmup {elapsed:.3f} s. Panel split and workers {split}.", flush=True
            )
        else:
            if (
                split != plan
                or "Calibrating Strut GPU for this elimination tree" in log_text
            ):
                raise RuntimeError(
                    f"Factorization plan changed during timing in {log_path}"
                )
            times.append(elapsed)
            print(f"Trial {index} took {elapsed:.3f} s", flush=True)
    (runs / "hybrid-times.json").write_text(json.dumps(times) + "\n")
    (runs / "hybrid-times.json").replace(root / "hybrid-times.json")


if __name__ == "__main__":
    main()
