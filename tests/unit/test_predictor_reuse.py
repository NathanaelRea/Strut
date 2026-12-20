"""The first Newmark sweep must reproduce a fresh trial after each commit."""

import json
import os
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from scripts.gen_synthetic_case import build_rc_frame3d
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("algorithm", ["Newton", "NewtonLineSearch"])
def test_newmark_predictor_matches_fresh_frame_assembly(tmp_path, algorithm):
    case = build_rc_frame3d(
        Namespace(
            name="predictor_reuse",
            bays=1,
            bays_z=1,
            stories=1,
            element="dispBeamColumn3d",
            geom_transf="PDelta",
            int_pts=5,
            fiber_subdiv=8,
            gravity="nodal",
            rigid_diaphragm=False,
            algorithm=algorithm,
            system="SparseSYM",
            steps=24,
            dt=0.01,
            peak_accel=0.4,
        )
    )
    case["analysis"]["stages"][1]["analysis"]["test_type"] = "NormDispIncr"
    for material in case["materials"]:
        if material["type"] == "Concrete02":
            material["type"] = "Concrete01"
            for key in ("rat", "ft", "Ets"):
                del material["params"][key]

    # Mix retained products with a force-based member that always needs a trial.
    elements = case["elements"]
    elements[-1]["type"] = "forceBeamColumn3d"
    elements.append(
        {
            "id": len(elements) + 1,
            "type": "truss",
            "nodes": [1, 6],
            "material": 3,
            "area": 1.0,
        }
    )
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    solver = find_solver(ROOT)
    records = []
    traces = []
    # With eager history there are no eligible frames, so every sweep runs.
    # The small cache budget forces the parallel path to scatter several batches.
    for threads, deferred in [(1, 0), (1, 1), (8, 1)]:
        output = tmp_path / f"run_{threads}_{deferred}"
        trace = output.with_suffix(".bin")
        subprocess.run(
            [solver, "--input", path, "--output", output],
            cwd=tmp_path,
            check=True,
            env=dict(
                os.environ,
                STRUT_THREADS=str(threads),
                STRUT_FIBER_DEFER_HISTORY=str(deferred),
                STRUT_ASSEMBLY_CACHE_BYTES="8192",
                STRUT_FRAME3D_MIN_WORK="1",
                STRUT_LINEAR_TRACE=str(trace),
            ),
        )
        records.append({p.name: p.read_bytes() for p in output.glob("*.out")})
        traces.append(trace.read_bytes())

    assert records[0] and all(records[0].values())
    assert records[0] == records[1] == records[2]
    # Compare the tangent, residual and solution before text formatting.
    assert traces[0] and traces[0] == traces[1] == traces[2]
