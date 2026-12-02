"""Time a staged Tcl model on OpenSees and Strut, one CPU thread each."""

import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from solver_runner import find_solver

ROOT = SCRIPTS.parent
GALLERY = ROOT / "build/example-gallery"
ENGINES = ("reference", "strut")
SINGLE_THREAD = {
    "OPENBLAS_NUM_THREADS": "1",
    "OPENBLAS_CORETYPE": "Haswell",
    "OMP_NUM_THREADS": "1",
    "STRUT_THREADS": "1",
}


def strut_completed(output: Path) -> bool:
    progress = json.loads((output / "run_progress.json").read_text())
    return progress["status"] == "completed"


def run(
    results: Path,
    stage: Callable[[Path], Path],
    collect: Callable[[str, Path], dict[str, np.ndarray]],
    repeat: int = 1,
    warmup: int = 0,
) -> dict[str, list[float]]:
    """Run both engines warmup + repeat times and keep the last histories.

    ``stage(work)`` copies inputs into ``work`` and returns the entry script.
    ``collect(engine, work)`` reads and checks that engine's recorder output.
    Strut writes recorder files under ``work / "out"``. Engine order alternates
    between samples. The clock covers process launch through recorder output.
    """
    binaries = {
        "reference": subprocess.check_output(
            [sys.executable, SCRIPTS / "setup_opensees.py", "path"], text=True
        ).strip(),
        "strut": str(find_solver(ROOT)),
    }
    env = {**os.environ, **SINGLE_THREAD}
    results.mkdir(parents=True, exist_ok=True)
    timings = {engine: [] for engine in ENGINES}
    for sample in range(warmup + repeat):
        order = ENGINES if sample % 2 == 0 else ENGINES[::-1]
        for engine in order:
            with tempfile.TemporaryDirectory(dir=results) as scratch:
                work = Path(scratch)
                entry = stage(work)
                cmd = (
                    [binaries[engine], entry.name]
                    if engine == "reference"
                    else [
                        binaries[engine],
                        "--input-tcl",
                        entry,
                        "--output",
                        work / "out",
                    ]
                )
                with (work / "run.log").open("w") as log:
                    start = time.perf_counter()
                    result = subprocess.run(
                        cmd,
                        check=False,
                        cwd=work,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    elapsed = time.perf_counter() - start
                if result.returncode:
                    tail = (work / "run.log").read_text()[-2400:]
                    raise RuntimeError(f"{engine} exited {result.returncode}\n{tail}")
                data = collect(engine, work)
                for key, values in data.items():
                    if not np.isfinite(values).all():
                        raise ValueError(f"{engine} returned non-finite {key}")
                if sample >= warmup:
                    timings[engine].append(elapsed)
                if sample + 1 == warmup + repeat:
                    np.savez(results / f"{engine}.npz", **data)
    (results / "times.json").write_text(json.dumps(timings, indent=2) + "\n")
    for engine, samples in timings.items():
        print(f"{results.name} {engine}: median {np.median(samples):.3f} s {samples}")
    return timings
