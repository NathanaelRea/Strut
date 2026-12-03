import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
STEPS = (0.1,) * 6 + (0.075,) * 3


@pytest.mark.parametrize("integrator", ["TRBDF3", "Bathe3"])
def test_python_trbdf3_oscillator(integrator):
    pinned = pytest.importorskip("openseespy.opensees")
    from strut import opensees as actual

    def run(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 1, "-ndf", 1)
            ops.node(1, 0)
            ops.node(2, 0)
            ops.fix(1, 1)
            ops.mass(2, 2)
            ops.uniaxialMaterial("Elastic", 1, 30)
            ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
            ops.rayleigh(0.4, 0, 0, 0)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 3)
            ops.system("BandGeneral")
            ops.numberer("Plain")
            ops.constraints("Plain")
            ops.test("NormUnbalance", 1e-11, 20)
            ops.algorithm("Newton")
            ops.integrator(integrator)
            ops.analysis("Transient")
            result = []
            for dt in STEPS:
                assert ops.analyze(1, dt) == 0
                result.append(
                    [
                        ops.getTime(),
                        ops.nodeDisp(2, 1),
                        ops.nodeVel(2, 1),
                        ops.nodeAccel(2, 1),
                    ]
                )
            return result
        finally:
            ops.wipe()

    expected = run(pinned)
    assert expected[-1] == pytest.approx(
        [0.825, 0.07706573892695837, 0.1805230046991196, 0.00930471421597634]
    )
    np.testing.assert_allclose(run(actual), expected, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("integrator", ["TRBDF3", "Bathe3"])
def test_tcl_trbdf3_oscillator(tmp_path, integrator):
    script = tmp_path / "oscillator.tcl"
    script.write_text(
        f"""
model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
mass 2 2
uniaxialMaterial Elastic 1 30
element zeroLength 1 1 2 -mat 1 -dir 1
rayleigh .4 0 0 0
timeSeries Linear 1
pattern Plain 1 1 {{load 2 3}}
system BandGeneral
numberer Plain
constraints Plain
test NormUnbalance 1e-11 20
algorithm Newton
integrator {integrator}
analysis Transient
foreach dt {{{" ".join(map(str, STEPS))}}} {{
    if {{[analyze 1 $dt] != 0}} {{error "transient step failed"}}
    puts "ROW [getTime] [nodeDisp 2 1] [nodeVel 2 1] [nodeAccel 2 1]"
}}
"""
    )

    def rows(command):
        proc = subprocess.run(command, capture_output=True, text=True, check=True)
        return [
            [float(value) for value in line.split()[1:]]
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith("ROW ")
        ]

    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    expected = rows([pinned, script])
    assert len(expected) == len(STEPS)
    native = rows(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "native",
        ]
    )
    np.testing.assert_allclose(native, expected, atol=1e-11, rtol=1e-10)
