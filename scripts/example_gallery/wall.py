"""Run the full eight-level RW2 wall protocol on both CPU engines."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from heavy_lock import heavy_job
from solver_runner import find_solver

ROOT = SCRIPTS.parent
SOURCE = ROOT / "tests/fixtures/opensees/OpenSeesWallExamples/MVLEM_RW2"
RESULTS = ROOT / "build/example-gallery/rw2"
HEIGHT_IN = 144.0
FIBER_WIDTHS_IN = (7.5, 1.5, 7.5, 7.5, 7.5, 7.5, 1.5, 7.5)
NODE_Y_IN = (
    0,
    1.25,
    1.75,
    2,
    5.25,
    9,
    18,
    30,
    36,
    37.25,
    37.75,
    54,
    72,
    90,
    108,
    126,
    144,
)


def stage(directory: Path) -> Path:
    for source_file in SOURCE.glob("*.tcl"):
        shutil.copyfile(source_file, directory / source_file.name)
    # Keep identical global response channels and precision on both engines.
    model = directory / "MVLEM_RW2.tcl"
    lines = []
    for line in model.read_text().splitlines():
        if line.startswith("recorder "):
            if "/MVLEM_Dtop.out" in line or "/MVLEM_Fgl.out" in line:
                line = line.replace(" -file ", " -precision 17 -file ")
            else:
                continue
        lines.append(line)
    model.write_text("\n".join(lines) + "\n")
    driver = directory / "dispControl.tcl"
    # GeneratePeaks starts each excursion with duplicate zero targets.
    # Use the same nonzero increments as the short validation fixture.
    command = "set Dincr [expr $D1 - $D0]"
    text = driver.read_text()
    if text.count(command) != 1:
        raise ValueError("RW2 displacement driver has changed")
    driver.write_text(
        text.replace(command, command + "\n            if {$Dincr == 0.0} {continue}")
    )
    return driver


def run(repeat: int, warmup: int):
    reference_bin = subprocess.check_output(
        [sys.executable, SCRIPTS / "setup_opensees.py", "path"], text=True
    ).strip()
    strut_bin = find_solver(ROOT)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OPENBLAS_CORETYPE": "Haswell",
        "OMP_NUM_THREADS": "1",
        "STRUT_THREADS": "1",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    timings = {"reference": [], "strut": []}
    for sample in range(warmup + repeat):
        order = list(timings) if sample % 2 == 0 else list(reversed(timings))
        for engine in order:
            with tempfile.TemporaryDirectory(dir=RESULTS) as scratch:
                work = Path(scratch)
                driver = stage(work)
                cmd = (
                    [reference_bin, driver.name]
                    if engine == "reference"
                    else [strut_bin, "--input-tcl", driver, "--output", work / "out"]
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
                    raise RuntimeError(
                        f"{engine} exited {result.returncode}\n{(work / 'run.log').read_text()[-2400:]}"
                    )
                if engine == "reference":
                    files = (
                        work / "MVLEM_RW2/MVLEM_Dtop.out",
                        work / "MVLEM_RW2/MVLEM_Fgl.out",
                    )
                    disp = np.loadtxt(files[0], usecols=1)
                    shear = -np.loadtxt(files[1], usecols=1)
                    complete = "DONE Cyclic analysis" in (work / "run.log").read_text()
                else:
                    disp = np.loadtxt(work / "out/MVLEM_Dtop_node17.out")
                    shear = -np.loadtxt(work / "out/MVLEM_Fgl_ele1.out", usecols=0)
                    complete = (
                        json.loads((work / "out/run_progress.json").read_text())[
                            "status"
                        ]
                        == "completed"
                    )
                if not complete or disp.shape != (70258,) or shear.shape != disp.shape:
                    raise ValueError(f"{engine} did not finish the full RW2 protocol")
                if not np.isfinite(disp).all() or not np.isfinite(shear).all():
                    raise ValueError(f"{engine} returned non-finite recorder data")
                if sample >= warmup:
                    timings[engine].append(elapsed)
                if sample + 1 == warmup + repeat:
                    np.savez(
                        RESULTS / f"{engine}.npz",
                        drift_pct=disp * 100 / HEIGHT_IN,
                        base_shear_kip=shear,
                    )
    (RESULTS / "times.json").write_text(json.dumps(timings, indent=2) + "\n")
    print(RESULTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("repeat must be positive and warmup nonnegative")
    with heavy_job("RW2 wall comparison"):
        run(args.repeat, args.warmup)
