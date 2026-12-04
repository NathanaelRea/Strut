import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_hysteretic_sm_limit_states.tcl"
RECORDERS = {
    "MUy": 1,
    "MU1": 1,
    "defoPlastic": 1,
    "thetaP": 1,
    "defoDCR": 7,
    "defoLimitStates": 3,
    "defoLimitStatesDCR": 3,
    "defoLimitStatesDCRMax": 3,
    "defoLimitStatesDCRMaxAbs": 3,
    "forceLimitStates": 2,
    "forceLimitStatesDCR": 2,
    "AllData": 48,
}


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_hysteretic_sm_limit_state_recorders(tmp_path, mode):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    reference_output = tmp_path / "reference"
    reference_output.mkdir()
    strut_output = tmp_path / "strut"
    subprocess.run(
        [reference, FIXTURE], cwd=reference_output, capture_output=True, check=True
    )
    subprocess.run(
        [find_solver(ROOT), mode, FIXTURE, "--output", strut_output],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )
    suffix = "_ele1" if mode == "--input-tcl" else ""
    for response, width in RECORDERS.items():
        expected = np.loadtxt(reference_output / f"{response}.out", ndmin=2)
        observed = np.loadtxt(strut_output / f"{response}{suffix}.out", ndmin=2)
        assert expected.shape == (89, width)
        np.testing.assert_allclose(
            observed, expected, rtol=1e-6, atol=1e-6, err_msg=response
        )


def _hysteretic_sm_query_history(ops):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    ops.node(1, 0.0, 0.0)
    ops.node(2, 1.0, 0.0)
    ops.fix(1, 1, 1)
    ops.fix(2, 0, 1)
    ops.uniaxialMaterial(
        "HystereticSM",
        8,
        "-posEnv",
        10,
        0.01,
        12,
        0.03,
        "-defoLimitStates",
        0.01,
        -0.03,
        "-forceLimitStates",
        10,
        -12,
    )
    ops.element("truss", 1, 1, 2, 1.0, 8)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-12, 40, 0)
    ops.algorithm("Newton")
    ops.integrator("DisplacementControl", 2, 1, 0.001)
    ops.analysis("Static")
    values = {
        name: []
        for name in (
            "defoDCRMax",
            "defoLimitStatesDCRMax",
            "forceLimitStatesDCR",
            "AllData",
        )
    }
    for step, count in [(0.001, 20), (-0.001, 45), (0.001, 50)]:
        ops.integrator("DisplacementControl", 2, 1, step)
        assert ops.analyze(count) == 0
        for name, rows in values.items():
            rows.append(ops.eleResponse(1, "material", name))
    ops.wipe()
    return values


def test_hysteretic_sm_python_material_queries():
    import openseespy.opensees as opensees
    import strut.opensees as strut

    reference = _hysteretic_sm_query_history(opensees)
    observed = _hysteretic_sm_query_history(strut)
    assert np.asarray(reference["defoDCRMax"]).shape == (3, 14)
    for name, values in reference.items():
        np.testing.assert_allclose(
            observed[name], values, rtol=1e-6, atol=1e-6, err_msg=name
        )
