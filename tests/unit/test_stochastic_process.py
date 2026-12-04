from pathlib import Path
import subprocess

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


def test_tcl_stochastic_processes(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "stochastic.tcl"
    script.write_text("""
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 20
element truss 1 1 2 1 1
reliability
filter 1 standard 1 .05
modulatingFunction 1 constant 1 1
spectrum 1 narrowband 1 3 0
randomNumberGenerator CStdLib
timeSeries DiscretizedRandomProcess 2 3 1
pattern Plain 1 0 {load 2 1 0}
pattern Plain 2 {SimulatedRandomProcess 1 .25 2} {load 2 1 0}
parameter 41 loadPattern 1 timeSeries kickIn .05 1
parameter 42 loadPattern 1 timeSeries kickIn .15 2
updateParameter 41 1.5
updateParameter 42 -.5
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 20
algorithm Newton
integrator LoadControl .1
analysis Static
for {set i 0} {$i < 5} {incr i} {
    if {$i == 2} {updateParameter 41 .75}
    puts "RESULT [analyze 1] [getLoadFactor 1] [getLoadFactor 2] [nodeDisp 2 1]"
}
""")

    def run(command):
        output = subprocess.run(command, text=True, capture_output=True, check=True)
        return [
            float(value)
            for line in (output.stdout + output.stderr).splitlines()
            if line.startswith("RESULT ")
            for value in line.split()[1:]
        ]

    expected = run([pinned, script])
    assert len(expected) == 20
    assert expected[:4] == pytest.approx(
        [0, 3.3672484081001146, 0.25, 0.18086242040500574]
    )
    actual = run(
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
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-11)


def test_python_tagged_discretized_process():
    import openseespy.opensees as pinned
    import strut.opensees as native

    def run(ops):
        ops.wipe()
        ops.wipeReliability()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0, 0)
            ops.node(2, 1, 0)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.uniaxialMaterial("Elastic", 1, 20)
            ops.element("truss", 1, 1, 2, 1, 1)
            ops.filter(1, "standard", 1, 0.05)
            ops.modulatingFunction(1, "constant", 1, 1)
            ops.timeSeries("DiscretizedRandomProcess", 5, 2, 3, 1)
            ops.pattern("Plain", 1, 5)
            ops.load(2, 1, 0)
            ops.parameter(41, "loadPattern", 1, "timeSeries", "kickIn", ".05", "1")
            ops.updateParameter(41, 1.5)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.test("NormDispIncr", 1e-12, 20)
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 0.1)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            return ops.getLoadFactor(1), ops.nodeDisp(2, 1)
        finally:
            ops.wipe()
            ops.wipeReliability()

    assert run(native) == pytest.approx(run(pinned), rel=1e-10, abs=1e-11)
