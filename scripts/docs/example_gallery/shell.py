"""Roll a flat cantilever strip into a ring with corotational ASDShellQ4 elements.

The STAIRlab gallery script has no recorders. Both engines run a copy that
records the displacement and rotation of every node after each load step.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]
from example_gallery import engines
from heavy_lock import heavy_job

SOURCE = (
    engines.ROOT
    / "tests/fixtures/opensees/STAIRlabGallery/content/en/examples/ShellCircle/circle.tcl"
)
RESULTS = engines.GALLERY / "shell"
LENGTH, WIDTH, THICKNESS, MODULUS = 20.0, 1.0, 1.0, 10000.0
NODES = range(1, 43)  # 21 along each long edge.
STEPS, LOAD_STEP = 40, 0.025
END_MOMENT = 2 * 261.79938779914943  # Two loaded nodes at the free end.
# Bending stiffness of the strip and the moment that closes it into one ring.
EI = MODULUS * WIDTH * THICKNESS**3 / 12
RING_MOMENT = 2 * np.pi * EI / LENGTH


def stage(work: Path) -> Path:
    text = SOURCE.read_text()
    if text.count("\nanalyze 40\n") != 1:
        raise ValueError("ShellCircle script has changed")
    tags = " ".join(map(str, NODES))
    recorders = (
        f"recorder Node -precision 12 -file shell.out -node {tags} -dof 1 2 3 5 disp\n"
    )
    entry = work / SOURCE.name
    entry.write_text(text.replace("\nanalyze 40\n", f"\n{recorders}analyze 40\n"))
    return entry


def collect(engine: str, work: Path) -> dict[str, np.ndarray]:
    if engine == "reference":
        disp = np.loadtxt(work / "shell.out", ndmin=2).reshape(-1, len(NODES), 4)
    else:
        if not engines.strut_completed(work / "out"):
            raise ValueError("Strut did not complete the shell")
        disp = np.stack(
            [np.loadtxt(work / f"out/shell_node{tag}.out", ndmin=2) for tag in NODES],
            axis=1,
        )
    if disp.shape != (STEPS, len(NODES), 4):
        raise ValueError(f"{engine} shell recorder shape {disp.shape}")
    return {
        "load_factor": LOAD_STEP * np.arange(1, STEPS + 1),
        "displacement": disp[..., :3],
        "rotation_y": disp[..., 3],
    }


def initial_coordinates() -> np.ndarray:
    tags = np.array(NODES) - 1
    return np.column_stack(
        [tags % 21 * LENGTH / 20, tags // 21 * WIDTH, np.zeros(len(tags))]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("repeat must be positive and warmup nonnegative")
    with heavy_job("shell ring comparison"):
        engines.run(RESULTS, stage, collect, args.repeat, args.warmup)
