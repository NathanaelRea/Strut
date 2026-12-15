import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]

MODEL = """
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0 -mass 2 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Steel01 1 .8 20 .1
uniaxialMaterial Elastic 2 4
element truss 1 1 2 1 1 -rho 3 -cMass 1 -doRayleigh 1
element truss 2 1 2 1 2 -rho 6
"""
STEPS = """
timeSeries Path 1 -dt .1 -values {0 1 3 4 2 -1 -4 -3 1 3 2 1 0 0 0 0}
pattern Plain 1 1 {load 2 4 0}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
test NormUnbalance 1e-11 30
integrator Newmark .5 .25
analysis Transient
for {set i 0} {$i < 30} {incr i} {
    if {[analyze 1 .04] != 0} {error "Rayleigh transient failed"}
    puts "ROW [nodeDisp 2 1] [nodeVel 2 1] [nodeAccel 2 1]"
}
"""


@pytest.mark.parametrize(
    "alias", ["setElementRayleighDampingFactors", "setElementRayleighFactors"]
)
@pytest.mark.parametrize("last", ["element", "region", "global"])
def test_element_rayleigh_tcl(tmp_path, alias, last):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    global_damping = "rayleigh .04 .008 .002 .001"
    assignment = f"{alias} 1 .35 .028 .018 .013"
    region = "region 7 -eleOnly 1 -rayleigh .16 .023 .017 .011"
    commands = {
        "element": [global_damping, region, assignment],
        "region": [global_damping, assignment, region],
        "global": [assignment, region, global_damping],
    }[last]
    script = tmp_path / "damping.tcl"
    script.write_text(MODEL + "\n".join(commands) + "\n" + STEPS)

    _compare_transient(reference, script, tmp_path)


def test_force_beam_3d_committed_region_damping(tmp_path):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    # Only one of the two yielding beams contributes committed stiffness.
    model = """
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 1 0 0 -mass 2 0 0 0 0 0
fix 1 1 1 1 1 1 1
fix 2 0 1 1 1 1 1
uniaxialMaterial Steel01 1 .8 20 .1
section Fiber 1 -GJ 10 {patch rect 1 2 2 -.5 -.5 .5 .5}
geomTransf Linear 1 0 0 1
element forceBeamColumn 1 1 2 1 Lobatto 1 3
element forceBeamColumn 2 1 2 1 Lobatto 1 3
region 7 -ele 1 -rayleigh 0 0 0 .05
"""
    script = tmp_path / "region.tcl"
    script.write_text(model + STEPS.replace("load 2 4 0", "load 2 4 0 0 0 0 0"))
    _compare_transient(reference, script, tmp_path)


def test_overlapping_rayleigh_regions(tmp_path):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    model = MODEL.replace("1 2 -rho 6", "1 2 -rho 6 -doRayleigh 1")
    script = tmp_path / "regions.tcl"
    script.write_text(
        model
        + """
rayleigh .04 .008 .002 .001
region 7 -ele 2 99 1 2 -rayleigh .16 .023 .017 .011
region 8 -node 2 99 1 2 -rayleigh .18 .021 .019 .013
region 9 -nodeOnly 2 99 1 2 -rayleigh .04 0 0 0
recorder Element -file element-region.out -precision 16 -region 7 axialForce
recorder Element -file node-region-elements.out -precision 16 -region 8 axialForce
recorder Node -file node-region.out -precision 16 -region 9 -dof 1 disp
"""
        + STEPS
    )
    for name, command in (
        ("reference", [reference]),
        ("native", [find_solver(ROOT), "--interactive-tcl"]),
    ):
        directory = tmp_path / name
        directory.mkdir()
        flags = ["--output", "."] if name == "native" else []
        subprocess.run(
            [*command, script, *flags],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
        )

    for path in ("element-region.out", "node-region-elements.out", "node-region.out"):
        expected = np.loadtxt(tmp_path / "reference" / path)
        assert expected.shape == (30, 2)
        np.testing.assert_allclose(
            np.loadtxt(tmp_path / "native" / path), expected, atol=1e-8, rtol=1e-8
        )


def _compare_transient(reference, script, tmp_path):
    def rows(argv):
        result = subprocess.run(argv, capture_output=True, text=True, check=True)
        values = [
            [float(value) for value in line.split()[1:]]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert np.asarray(values).shape == (30, 3)
        return values

    expected = rows([reference, script])
    actual = rows(
        [
            find_solver(ROOT),
            "--replay-mode",
            "live",
            "--interactive-tcl",
            script,
            "--output",
            tmp_path / "native",
        ]
    )
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize(
    "alias", ["setElementRayleighDampingFactors", "setElementRayleighFactors"]
)
def test_element_rayleigh_python(alias):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def run(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0, 0)
        ops.node(2, 1, 0, "-mass", 2, 0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, 20)
        ops.element("truss", 1, 1, 2, 1.0, 1, "-rho", 3, "-cMass", 1, "-doRayleigh", 1)
        getattr(ops, alias)(1, 0.2, 0.01, 0.03, 0.04)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 5, 0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.algorithm("Newton")
        ops.test("NormUnbalance", 1e-12, 20)
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")
        values = []
        for step in range(12):
            if step == 4:
                ops.rayleigh(0.08, 0.01, 0.0, 0.0)
            elif step == 8:
                getattr(ops, alias)(1, 0.0, 0.0, 0.0, 0.0)
            assert ops.analyze(1, 0.08) == 0
            values.append([ops.nodeDisp(2, 1), ops.nodeVel(2, 1), ops.nodeAccel(2, 1)])
        ops.wipe()
        return values

    np.testing.assert_allclose(run(strut), run(pinned), atol=1e-8, rtol=1e-8)
