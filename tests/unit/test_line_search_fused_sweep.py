"""NewtonLineSearch forms each trial state's tangent in the sweep that updates it.

The update's sweep stands in for the next iteration's sweep, or for the
accepted-state sweep, at the same displacement. STRUT_FUSE_LINE_SEARCH_SWEEP=0
keeps the separate sweeps. Both paths must write the same bytes, including
when line search moves discard a tangent formed at the update.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = (
    ROOT / "tests/fixtures/strut_parity/analysis_nonlinear_transient_benchmark.tcl"
)
CASE = "tests/validation/strut_parity_analysis_transient_line_search_{}/direct_tcl_case.json"
LINE_SEARCH = "algorithm NewtonLineSearch -type InitialInterpolated -tol 0.01"


def _case_prelude(name):
    return json.loads((ROOT / CASE.format(name)).read_text())["tcl_prelude"]


PRELUDES = {
    # The test passes on the correction: the update's sweep forms the tangent
    # that committed-stiffness damping takes at commit.
    "committed_damping": _case_prelude("committed_damping"),
    # No damping term reads the accepted tangent: the update's sweep forms
    # forces only and stands in for the accepted-state sweep.
    "mass_damping": _case_prelude("mass_damping"),
    # NormUnbalance reads the residual at the start of the next iteration,
    # where support motion also filters the support columns.
    "unbalance": _case_prelude("unbalance"),
    # Tests that read the residual after the update, with line search moves.
    "energy": [
        f"set algoCmd {{{LINE_SEARCH}}}",
        "set testCmd {test EnergyIncr 1.0e-12 60 0}",
        "set rayleighCmd {rayleigh 0.3 0.0 0.0 0.002}",
        "set constraintsCmd {constraints Penalty 1.0e12 1.0e12}",
        "set pushAlgoCmd {}",
    ],
    "relative": [
        f"set algoCmd {{{LINE_SEARCH}}}",
        "set testCmd {test RelativeNormDispIncr 1.0e-6 60 0}",
        "set rayleighCmd {rayleigh 0.3 0.0 0.0 0.002}",
        "set constraintsCmd {constraints Lagrange}",
        "set systemCmd {system UmfPack}",
        "set pushAlgoCmd {}",
    ],
}


def _run(command, cwd, output, fused):
    env = {**os.environ, "STRUT_THREADS": "1"}
    env.pop("STRUT_FUSE_LINE_SEARCH_SWEEP", None)
    if not fused:
        env["STRUT_FUSE_LINE_SEARCH_SWEEP"] = "0"
    subprocess.run(command, cwd=cwd, env=env, check=True, capture_output=True)
    outputs = {
        path.relative_to(output).as_posix(): path.read_bytes()
        for path in output.rglob("*.out")
    }
    assert outputs
    return outputs


@pytest.mark.parametrize("mode", ["staged", "live"])
@pytest.mark.parametrize("variant", sorted(PRELUDES))
def test_tcl_line_search_fused_sweep_matches_separate_sweeps(variant, mode, tmp_path):
    prelude = PRELUDES[variant]
    if mode == "live":
        # Live sessions reject this fixture's support motion.
        prelude = [line for line in prelude if line != "set supportMotion 1"]
    script = tmp_path / "model.tcl"
    script.write_text("\n".join(prelude) + "\n" + FIXTURE.read_text())
    results = []
    for fused in (False, True):
        output = tmp_path / f"fused{int(fused)}"
        if mode == "staged":
            command = [find_solver(ROOT), "--input-tcl", script, "--output", output]
        else:
            command = [
                find_solver(ROOT),
                "--interactive-tcl",
                script,
                "--replay-mode",
                "live",
                "--output",
                output,
            ]
        results.append(_run(command, tmp_path, output, fused))
    assert results[0] == results[1]


def test_json_max_disp_incr_line_search_fused_sweep_matches_separate_sweeps(tmp_path):
    # MaxDispIncr is a JSON-only test that, like NormDispIncr, reads only the
    # correction. A yielding truss under ground motion makes the line search move.
    case = {
        "schema_version": "1.0",
        "metadata": {"name": "line_search_max_disp_incr", "units": "SI"},
        "model": {"ndm": 2, "ndf": 2},
        "nodes": [
            {"id": 1, "x": 0.0, "y": 0.0, "constraints": [1, 2]},
            {"id": 2, "x": 1.0, "y": 0.0, "constraints": [2]},
        ],
        "materials": [
            {"id": 1, "type": "Steel01", "params": {"Fy": 0.2, "E0": 100.0, "b": 0.01}}
        ],
        "elements": [
            {"id": 1, "type": "truss", "nodes": [1, 2], "area": 1.0, "material": 1}
        ],
        "masses": [{"node": 2, "dof": 1, "value": 1.0}],
        "time_series": [
            {
                "type": "Path",
                "tag": 1,
                "dt": 0.05,
                "values": [0.0, 0.6, 1.0, 0.4, -0.5, -1.0, -0.3, 0.5, 0.9, 0.0],
            }
        ],
        "pattern": {"type": "UniformExcitation", "tag": 1, "direction": 1, "accel": 1},
        "rayleigh": {"alphaM": 0.1, "betaK": 0.0, "betaKInit": 0.0, "betaKComm": 0.01},
        "analysis": {
            "type": "transient_nonlinear",
            "constraints": "Plain",
            "numberer": "Plain",
            "system": "BandGeneral",
            "steps": 40,
            "dt": 0.02,
            "integrator": {"type": "Newmark", "gamma": 0.5, "beta": 0.25},
            "algorithm": "NewtonLineSearch",
            "algorithm_options": {"type": "InitialInterpolated", "tol": 0.001},
            "test_type": "MaxDispIncr",
            "tol": 1.0e-12,
            "max_iters": 50,
        },
        "recorders": [
            {"type": "node_displacement", "nodes": [2], "dofs": [1], "output": "disp"},
            {"type": "element_force", "elements": [1], "output": "force"},
        ],
    }
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case))
    results = []
    for fused in (False, True):
        output = tmp_path / f"fused{int(fused)}"
        command = [find_solver(ROOT), "--input", path, "--output", output]
        results.append(_run(command, tmp_path, output, fused))
    assert results[0] == results[1]
