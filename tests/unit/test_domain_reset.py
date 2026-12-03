from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = """
if {![catch {revertToStart}]} {error "unexpected reset alias"}
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0 -mass 2 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Steel01 1 .8 20 .05
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 5 0}
recorder Node -file {TRACE_PATH} -time -node 2 -dof 1 disp
recorder EnvelopeNode -file {ENVELOPE_PATH} -node 2 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 30
algorithm Newton
integrator LoadControl .1
analysis Static
proc row {} {
    puts "STATE [getTime] [nodeDisp 2 1] [nodeVel 2 1] [nodeAccel 2 1] [eleResponse 1 axialForce]"
}
if {[analyze 3] != 0} {error "first analysis failed"}
row
setNodeVel 2 1 2 -commit
setNodeDisp 2 1 4
if {[reset] ne ""} {error "expected empty reset result"}
row
if {[analyze 2] != 0} {error "second analysis failed"}
row
"""


def test_reset_tcl_retains_recorders(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")

    def run(command, path):
        path.mkdir()
        script = path / "reset.tcl"
        trace = path / "trace.out"
        envelope = path / "envelope.out"
        script.write_text(
            SCRIPT.replace("TRACE_PATH", str(trace)).replace(
                "ENVELOPE_PATH", str(envelope)
            )
        )
        proc = subprocess.run(
            command(script), capture_output=True, text=True, check=True
        )
        states = [
            [float(value) for value in line.split()[1:]]
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith("STATE ")
        ]
        return states, np.loadtxt(trace), np.loadtxt(envelope)

    expected = run(lambda path: [pinned, path], tmp_path / "reference")
    actual = run(
        lambda path: [
            find_solver(ROOT),
            "--interactive-tcl",
            path,
            "--replay-mode",
            "live",
            "--output",
            path.parent / "result",
        ],
        tmp_path / "strut",
    )
    np.testing.assert_allclose(
        expected[0], [[0.3, 0.74, 0, 0, 1.5], [0, 0, 0, 0, 0], [0.2, 0.24, 0, 0, 1]]
    )
    np.testing.assert_allclose(
        expected[1], [[0.1, 0.025], [0.2, 0.24], [0.3, 0.74], [0.1, 0.025], [0.2, 0.24]]
    )
    np.testing.assert_allclose(expected[2], [0.025, 0.24, 0.24])
    for values, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(values, reference, rtol=1e-9, atol=1e-10)


def test_reset_python_restarts_newmark():
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def rows(ops):
        ops.wipe()
        assert ops.reset() is None
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0, 0)
        ops.node(2, 1, 0, "-mass", 2, 0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Steel01", 1, 0.8, 20, 0.05)
        ops.element("truss", 1, 1, 2, 1, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 100, 0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-12, 30)
        ops.algorithm("Newton")
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")

        def row():
            return [
                ops.getTime(),
                ops.nodeDisp(2, 1),
                ops.nodeVel(2, 1),
                ops.nodeAccel(2, 1),
                *ops.eleResponse(1, "axialForce"),
            ]

        assert ops.analyze(2, 0.1) == 0
        first = row()
        assert ops.reset() is None
        zero = row()
        assert ops.analyze(2, 0.1) == 0
        again = row()
        ops.wipe()
        return first, zero, again

    expected = rows(pinned)
    assert expected[0][1] > 0.04
    np.testing.assert_allclose(expected[1], [0, 0, 0, 0, 0], atol=1e-10)
    np.testing.assert_allclose(expected[2], expected[0], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(rows(strut), expected, rtol=1e-9, atol=1e-10)
