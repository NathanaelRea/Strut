import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = """\
wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0.3
node 3 0 0 0.3
fix 1 1 1 1 1 1 1
fix 2 0 0 0 1 1 1
fix 3 1 1 1 1 1 1
mass 2 .05 .05 .05 0 0 0
uniaxialMaterial Elastic 1 40000
uniaxialMaterial Elastic 2 5000
uniaxialMaterial Elastic 3 100
setTime 0.01
element TripleFrictionPendulumX 1 1 2 1 PLATE 2 2 2 2 PRESSURE TEMPERATURE VELOCITY 0.025 0.048 0.086 0.35 1.55 2.6 0.02 0.065 0.12 0.16 0.3 0.3 0.02 0.02 300 0.001 0.01 0.03 1e-9 500 300 300 4.44e-6 0.04 20 100 MODEL 2
element zeroLength 2 3 2 -mat 3 3 -dir 1 2
timeSeries Linear 1
pattern Plain 1 1 {load 2 0 0 -300 0 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-11 80 0
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 5 .2] != 0} {error "bearing preload failed"}

# Rewind and replace the early heat history with samples at positive times.
loadConst -time .01
if {[analyze 4 .2] != 0} {error "bearing warmup failed"}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file parameters.out -ele 1 parameters
recorder Element -precision 16 -file comp.out -ele 1 compDisplacement

timeSeries Path 2 -time {0 1.01 66.01 196.01 331.01 401.01} -values {0 0 5 -5 5 0} -useLast
pattern Plain 2 2 {load 2 1 0.62 0 0 0 0}
if {[analyze 96 1] != 0} {error "bearing load reversal failed"}
"""


@pytest.mark.parametrize(
    "pressure,temperature,velocity,plate,model",
    [
        pytest.param(1, 0, 0, 1, 1, id="pressure"),
        pytest.param(0, 0, 1, 1, 1, id="velocity"),
        pytest.param(0, 1, 0, 1, 2, id="half-space-thermal"),
        pytest.param(0, 1, 0, 2, 3, id="finite-plate-thermal"),
        pytest.param(1, 1, 1, 2, 1, id="coupled"),
    ],
)
def test_triple_pendulum_x_sliding_laws(
    tmp_path, pressure, temperature, velocity, plate, model
):
    opensees = os.environ.get("OPENSEES_BIN")
    if not opensees:
        result = subprocess.run(
            [sys.executable, ROOT / "scripts/setup_opensees.py", "path"],
            capture_output=True,
            check=False,
            text=True,
        )
        if result.returncode:
            pytest.skip("The pinned OpenSees binary is unavailable.")
        opensees = result.stdout.strip()
    script = tmp_path / "sliding.tcl"
    script.write_text(
        SCRIPT.replace("PLATE", str(plate))
        .replace("PRESSURE", str(pressure))
        .replace("TEMPERATURE", str(temperature))
        .replace("VELOCITY", str(velocity))
        .replace("MODEL", str(model))
    )
    reference = tmp_path / "reference"
    reference.mkdir()
    # Pinned OpenSees reads an uninitialized inner-slider history
    # (docs/opensees-bugs.md). Stale heap values can make the inner temperature
    # infinite. Fill fresh allocations with near-zero bytes so the reference
    # matches Strut's zero-initialized history.
    run = subprocess.run(
        [opensees, script],
        cwd=reference,
        capture_output=True,
        check=True,
        env={**os.environ, "MALLOC_PERTURB_": "85"},
    )
    assert b"failed" not in run.stderr

    from scripts.solver_runner import find_solver

    actual = tmp_path / "native"
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--output",
            actual,
            "--backend",
            "cpu",
        ],
        cwd=tmp_path,
        check=True,
    )
    for name, width, atol in [
        ("disp", 3, 1.0e-9),
        ("force", 12, 1.0e-7),
        ("comp", 12, 1.0e-9),
    ]:
        expected = np.loadtxt(reference / f"{name}.out")
        got = np.loadtxt(actual / f"{name}.out")
        assert expected.shape == got.shape == (96, width)
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(got, expected, rtol=1.0e-8, atol=atol)

    expected = np.loadtxt(reference / "parameters.out")
    got = np.loadtxt(actual / "parameters.out")
    assert expected.shape == got.shape == (96, 20)
    assert np.isfinite(expected).all()
    assert np.max(expected[:, 8:11]) > 1.0e-3
    if pressure:
        assert np.min(expected[:, 11:14]) < 0.98
    if temperature:
        assert np.max(expected[:, 0:3]) > 20.0001
    if velocity:
        assert np.max(expected[:, 17:20]) > 0.504
    np.testing.assert_allclose(got[:, :8], expected[:, :8], rtol=1.0e-9, atol=2.0e-9)
    np.testing.assert_allclose(
        got[:, 8:11], expected[:, 8:11], rtol=1.0e-8, atol=4.0e-8
    )
    np.testing.assert_allclose(got[:, 11:], expected[:, 11:], rtol=1.0e-8, atol=2.0e-9)
