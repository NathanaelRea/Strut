"""Run the full eight-level RW2 wall protocol on both CPU engines."""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]
from example_gallery import engines
from heavy_lock import heavy_job

SOURCE = engines.ROOT / "tests/fixtures/opensees/OpenSeesWallExamples/MVLEM_RW2"
RESULTS = engines.GALLERY / "rw2"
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


def collect(engine: str, work: Path) -> dict[str, np.ndarray]:
    if engine == "reference":
        disp = np.loadtxt(work / "MVLEM_RW2/MVLEM_Dtop.out", usecols=1)
        shear = -np.loadtxt(work / "MVLEM_RW2/MVLEM_Fgl.out", usecols=1)
        complete = "DONE Cyclic analysis" in (work / "run.log").read_text()
    else:
        disp = np.loadtxt(work / "out/MVLEM_Dtop_node17.out")
        shear = -np.loadtxt(work / "out/MVLEM_Fgl_ele1.out", usecols=0)
        complete = engines.strut_completed(work / "out")
    if not complete or disp.shape != (70258,) or shear.shape != disp.shape:
        raise ValueError(f"{engine} did not finish the full RW2 protocol")
    return {"drift_pct": disp * 100 / HEIGHT_IN, "base_shear_kip": shear}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("repeat must be positive and warmup nonnegative")
    with heavy_job("RW2 wall comparison"):
        engines.run(RESULTS, stage, collect, args.repeat, args.warmup)
