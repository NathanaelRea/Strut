"""Run the 5 x 5 bay, 8-story synthetic RC fiber frame on both CPU engines.

The benchmark case `rc_frame3d_force_5x5x8` runs 40 steps. This run uses the
same generator and settings with 400 steps, so the swept ground motion lasts
4 s. Both engines read the same Tcl, emitted once by `json_to_tcl.py`.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]
from example_gallery import engines
from gen_synthetic_case import build_rc_frame3d
from heavy_lock import heavy_job

NAME = "rc_frame3d_force_5x5x8"
RESULTS = engines.GALLERY / "frame3d"
BAYS, STORIES = 5, 8
BAY_IN, STORY_IN = 288.0, 144.0
STEPS, DT = 400, 0.01
FREE_DOFS = 1728


def node(i: int, k: int, j: int) -> int:
    return j * (BAYS + 1) ** 2 + k * (BAYS + 1) + i + 1


CORNER = [node(BAYS, BAYS, j) for j in range(1, STORIES + 1)]
BASE = [node(i, k, 0) for k in range(BAYS + 1) for i in range(BAYS + 1)]


def case() -> dict:
    args = argparse.Namespace(
        bays=BAYS,
        bays_z=BAYS,
        stories=STORIES,
        steps=STEPS,
        dt=DT,
        peak_accel=0.4,
        fiber_subdiv=20,
        int_pts=5,
        element="forceBeamColumn3d",
        geom_transf="Linear",
        system="SparseSYM",
        algorithm="Newton",
        rigid_diaphragm=False,
        gravity="nodal",
        name=NAME,
    )
    model = build_rc_frame3d(args)
    model["recorders"] = [
        {
            "type": "node_displacement",
            "nodes": CORNER,
            "dofs": [1],
            "output": "corner_disp",
            "precision": 12,
        },
        {
            "type": "node_reaction",
            "nodes": BASE,
            "dofs": [1],
            "output": "base_reaction",
            "precision": 12,
        },
    ]
    return model


def emit() -> Path:
    """Write the case JSON and the Tcl both engines run."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    model = RESULTS / f"{NAME}.json"
    model.write_text(json.dumps(case()) + "\n")
    tcl = RESULTS / f"{NAME}.tcl"
    subprocess.check_call(
        [sys.executable, engines.SCRIPTS / "json_to_tcl.py", model, tcl]
    )
    return tcl


def collect(engine: str, work: Path) -> dict[str, np.ndarray]:
    out = work if engine == "reference" else work / "out"
    if engine == "strut" and not engines.strut_completed(out):
        raise ValueError("Strut did not complete the frame")

    def series(stem: str, tag: int) -> np.ndarray:
        # Strut appends the node tag to each single-node recorder file.
        name = f"{stem}_node{tag}" + (f"_node{tag}" if engine == "strut" else "")
        values = np.loadtxt(out / f"{name}.out", ndmin=1)
        # Ten gravity steps precede the transient record.
        if values.shape != (10 + STEPS,):
            raise ValueError(f"{engine} {stem} node {tag}: shape {values.shape}")
        return values[10:]

    disp = np.column_stack([series("corner_disp", tag) for tag in CORNER])
    shear = -sum(series("base_reaction", tag) for tag in BASE)
    return {
        "time_s": DT * np.arange(1, STEPS + 1),
        "floor_disp_in": disp,
        "base_shear_kip": shear,
    }


def geometry() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Node coordinates (x, y up, z) and element connectivity from the case."""
    model = case()
    tags = {n["id"]: i for i, n in enumerate(model["nodes"])}
    xyz = np.array([(n["x"], n["y"], n["z"]) for n in model["nodes"]])
    lines = [(tags[a], tags[b]) for a, b in (e["nodes"] for e in model["elements"])]
    return xyz, lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("repeat must be positive and warmup nonnegative")
    with heavy_job("3D RC frame comparison"):
        tcl = emit()

        def stage(work: Path) -> Path:
            return Path(shutil.copy(tcl, work / tcl.name))

        engines.run(RESULTS, stage, collect, args.repeat, args.warmup)
