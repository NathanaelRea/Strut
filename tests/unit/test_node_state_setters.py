from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
TCL = """model basic -ndm 1 -ndf 1
node 1 0
node 2 1 -mass 2
fix 1 1
uniaxialMaterial Elastic 1 20
element truss 1 1 2 1 1
proc state {} {puts "ROW [nodeDisp 2 1] [nodeVel 2 1] [nodeAccel 2 1]"}
setNodeDisp 2 1 .12
setNodeVel 2 1 .75
state
setNodeAccel 2 1 -.3 -commit
state
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
integrator Newmark .5 .25
test NormUnbalance 1e-12 15
analysis Transient
if {[analyze 1 .1] != 0} {error "first step failed"}
state
setNodeVel 2 1 .4 -commit
state
if {[analyze 1 .1] != 0} {error "second step failed"}
state
setNodeVel 2 1 .5 -commit
integrator Newmark .5 .25
if {[analyze 1 .1] != 0} {error "third step failed"}
state
"""


def test_node_state_setters_tcl(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees is unavailable")
    script = tmp_path / "node_state.tcl"
    script.write_text(TCL)

    def rows(argv):
        result = subprocess.run(argv, capture_output=True, text=True, check=True)
        values = [
            [float(x) for x in line.split()[1:]]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(values) == 6
        return values

    expected = rows([pinned, script])
    observed = rows(
        [
            find_solver(ROOT),
            "--replay-mode",
            "live",
            "--interactive-tcl",
            script,
            "--output",
            tmp_path / "strut",
        ]
    )
    np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=1e-10)


def _python_history(ops):
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 2)
    ops.node(1, 0)
    rows = []

    def state():
        rows.append([*ops.nodeDisp(1), *ops.nodeVel(1), *ops.nodeAccel(1)])

    ops.setNodeDisp(1, 1, 3)
    ops.setNodeVel(1, 2, 4)
    state()
    ops.setNodeDisp(1, 2, 5, "-commit")
    state()
    ops.setNodeAccel(1, 1, 6)
    ops.setNodeVel(1, 99, 9, "-commit")
    state()
    ops.setNodeVel(1, 1, 7, "-ignored")
    state()
    ops.wipe()
    return rows


def test_node_state_setters_python():
    import openseespy.opensees as opensees
    import strut.opensees as strut

    expected = _python_history(opensees)
    assert expected[1] == [0, 5, 0, 4, 0, 0]
    assert expected[2] == [0, 5, 0, 4, 6, 0]
    np.testing.assert_allclose(_python_history(strut), expected)
