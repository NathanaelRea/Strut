from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
MODEL = """model basic -ndm 1 -ndf 1
node 1 0 -mass 7
node 2 1 -mass 2
fix 1 1
uniaxialMaterial Elastic 1 20
element truss 1 1 2 1 1
"""
ANALYSIS = """constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
"""
RESPONSE = (
    """proc row {} {
    for {set code 1} {$code <= 8} {incr code} {
        puts "VALUE [nodeResponse 2 1 $code]"
    }
    puts "VALUE [nodeUnbalance 2 1]"
}
rayleigh .4 0 0 0
setNodeVel 2 1 3
setNodeDisp 2 1 2
row
setNodeDisp 2 1 5
row
setNodeAccel 2 1 1 -commit
row
setNodeDisp 2 1 4
row
timeSeries Linear 1
timeSeries Constant 2 -factor .5
pattern Plain 1 1 {load 2 10}
pattern Plain 2 2 {load 2 4}
"""
    + ANALYSIS
    + """integrator LoadControl .5
analysis Static
if {[analyze 1] != 0} {error "node response solve"}
row
reactions
row
"""
)
EXCITATION = (
    """timeSeries Linear 1 -factor 3
timeSeries Constant 2 -factor .5
pattern Plain 8 2 {load 2 4}
pattern UniformExcitation 9 1 -accel 1
"""
    + ANALYSIS
    + """integrator Newmark .5 .25
analysis Transient
for {set step 0} {$step < 2} {incr step} {
    if {[analyze 1 .1] != 0} {error "node excitation solve"}
    puts "VALUE [nodeUnbalance 1 1]"
    puts "VALUE [nodeResponse 2 1 7]"
}
"""
)


@pytest.mark.parametrize(
    "script_body", [RESPONSE, EXCITATION], ids=["all_codes", "excitation"]
)
def test_node_response_tcl(tmp_path, script_body):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "response.tcl"
    model = (
        MODEL.replace("element truss 1 1 2 1 1", "element truss 1 1 2 1 1 -rho 30")
        if script_body == EXCITATION
        else MODEL
    )
    script.write_text(model + script_body)

    def rows(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        values = [
            float(line.split()[1])
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("VALUE ")
        ]
        assert len(values) == (4 if script_body == EXCITATION else 54)
        return values

    expected = rows([pinned, script])
    if script_body == EXCITATION:
        assert expected == pytest.approx([-2.1, 1.4, -4.2, 0.8])
    actual = rows(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "result",
        ]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def _python_response(ops):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    ops.node(1, 0, 0, "-mass", 2, 3)
    ops.rayleigh(0.4, 0, 0, 0)
    ops.setNodeVel(1, 2, 3)
    ops.setNodeDisp(1, 1, 2)
    ops.setNodeDisp(1, 2, 4)
    values = [
        ops.nodeResponse(1, 1, 4),
        ops.nodeResponse(1, 1, 5),
        ops.nodeResponse(1, 2, 4),
        ops.nodeResponse(1, 2, 5),
        ops.nodeResponse(1, 2, 8),
        *ops.nodeUnbalance(1),
    ]
    ops.setNodeVel(1, -1, 0, "-commit")
    values.extend([ops.nodeResponse(1, 2, code) for code in range(1, 9)])
    ops.wipe()
    return values


def test_node_response_python():
    import openseespy.opensees as pinned
    import strut.opensees as strut

    expected = _python_response(pinned)
    assert expected[:7] == pytest.approx([0, -2, 4, 4, -3.6, 0, 0])
    np.testing.assert_allclose(_python_response(strut), expected)
