import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from solver_runner import find_solver


def _history(ops, element, excitation, element_override):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0, 0)
        ops.node(2, 0 if element == "zeroLength" else 2, 0)
        ops.fix(1, 1, 1, 1)
        ops.fix(2, 0, 1, 1)
        ops.mass(2, 5.0, 0.0, 0.0)
        ops.uniaxialMaterial("Elastic", 1, 300.0)
        ops.uniaxialMaterial("Viscous", 2, 2.0, 1.0)
        if element == "elasticBeamColumn":
            ops.geomTransf("Linear", 1)
            ops.element(element, 1, 1, 2, 2.0, 300.0, 10.0, 1, "-mass", 4.0, "-cMass")
        elif element == "twoNodeLink":
            ops.element(
                element, 1, 1, 2, "-mat", 1, "-dir", 1, "-mass", 8.0, "-doRayleigh"
            )
        elif element == "zeroLength":
            ops.element(element, 1, 1, 2, "-mat", 1, 2, "-dir", 1, 1, "-doRayleigh", 1)
        else:
            ops.element(
                element, 1, 1, 2, 2.0, 1, "-rho", 4.0, "-cMass", 1, "-doRayleigh", 1
            )
        ops.rayleigh(0.1, 0.004, 0.002, 0.003)
        if element_override:
            ops.setElementRayleighDampingFactors(1, 0.08, 0.006, 0.004, 0.002)
        ops.timeSeries(
            "Path",
            1,
            "-dt",
            0.1,
            "-values",
            0.0,
            25.0,
            -15.0,
            12.0,
            -6.0,
            0.0,
            4.0,
            -4.0,
            0.0,
        )
        if excitation:
            ops.pattern("UniformExcitation", 1, 1, "-accel", 1)
        else:
            ops.pattern("Plain", 1, 1)
            ops.load(2, 1.0, 0.0, 0.0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormUnbalance", 1.0e-10, 20)
        ops.algorithm("Newton")
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")
        values = []
        for _ in range(12):
            assert ops.analyze(1, 0.05) == 0
            full = ops.eleDynamicalForce(1)
            scalar = ops.eleDynamicalForce(1, 4)
            assert isinstance(scalar, list) and len(scalar) == 1
            assert scalar[0] == pytest.approx(full[3])
            assert len(full) == 6
            values.append([*full, ops.nodeVel(2, 1), ops.nodeAccel(2, 1)])
        return values
    finally:
        ops.wipe()


@pytest.mark.parametrize(
    "element,excitation,element_override",
    [
        ("truss", False, False),
        ("truss", False, True),
        ("corotTruss", False, False),
        ("elasticBeamColumn", False, False),
        ("twoNodeLink", False, False),
        ("zeroLength", False, False),
        ("elasticBeamColumn", True, False),
    ],
)
def test_ele_dynamical_force(element, excitation, element_override):
    from openseespy import opensees as reference
    from strut import opensees as actual

    expected = np.asarray(_history(reference, element, excitation, element_override))
    assert np.max(np.abs(expected[:, 0])) > 0.1
    assert np.any(expected[:, 7] > 0) and np.any(expected[:, 7] < 0)
    np.testing.assert_allclose(
        _history(actual, element, excitation, element_override),
        expected,
        rtol=1.0e-8,
        atol=1.0e-9,
    )


@pytest.mark.parametrize("algorithm", ["Linear", "Newton"])
def test_tcl_ele_dynamical_force(tmp_path, algorithm):
    script = tmp_path / "force.tcl"
    script.write_text(
        """
proc printForce {label} {
    set full [eleDynamicalForce 1]
    if {[llength $full] != 6} {error "invalid force vector length"}
    set component [eleDynamicalForce 1 4]
    set zero [eleDynamicalForce 1 0]
    if {[llength $zero] != 6} {error "invalid zero-component force vector length"}
    puts "force $label [join $full ,] $component [join $zero ,]"
}
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
fix 2 0 1 1
mass 2 5 0 0
uniaxialMaterial Elastic 1 300
element truss 1 1 2 2 1 -rho 4 -cMass 1 -doRayleigh 1
rayleigh .1 .004 .002 .003
printForce initial
setNodeVel 2 1 .2 -commit
setNodeAccel 2 1 .3 -commit
printForce edited
setNodeVel 2 1 0 -commit
setNodeAccel 2 1 0 -commit
timeSeries Path 1 -dt .1 -values {0 25 -15 12 -6 0 4 -4 0}
pattern Plain 1 1 {load 2 1 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1.e-10 20
algorithm ALGORITHM
integrator Newmark .5 .25
analysis Transient
if {[analyze 3 .05] != 0} {error "dynamic step failed"}
printForce active
setTime [getTime]
printForce idle
rayleigh 0 0 0 0
printForce changed
""".replace("ALGORITHM", algorithm)
    )
    opensees = subprocess.check_output(
        [
            "bash",
            "-c",
            'source "$1"; strut_resolve_opensees_binary OpenSees "${OPENSEES_BIN:-}"',
            "bash",
            str(ROOT / "scripts/opensees_env.sh"),
        ],
        text=True,
    ).strip()
    if not Path(opensees).is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")

    def histories(*command):
        run = subprocess.run(command, check=True, capture_output=True, text=True)
        rows = {}
        for line in (run.stdout + run.stderr).splitlines():
            if not line.startswith("force "):
                continue
            _, label, values, *rest = line.split()
            component, zero = rest
            row = [float(number) for number in values.split(",")]
            assert float(component) == pytest.approx(row[3])
            np.testing.assert_allclose(
                [float(number) for number in zero.split(",")], row
            )
            rows[label] = row
        assert list(rows) == ["initial", "edited", "active", "idle", "changed"]
        return rows

    reference = histories(opensees, script)
    assert reference["edited"][3] > 1.0
    assert reference["active"][3] != reference["changed"][3]
    np.testing.assert_allclose(reference["active"], reference["idle"])
    actual = histories(
        find_solver(ROOT), "--interactive-tcl", script, "--output", tmp_path / "native"
    )
    for label in reference:
        np.testing.assert_allclose(
            actual[label], reference[label], rtol=1.0e-8, atol=1.0e-9
        )


def _spatial_history(ops):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        ops.node(1, 0.0, 0.0, 0.0)
        ops.node(2, 2.0, 0.5, 0.25)
        ops.fix(1, 1, 1, 1, 1, 1, 1)
        ops.fix(2, 0, 1, 0, 1, 1, 1)
        ops.mass(2, 5.0, 0.0, 3.0, 0.0, 0.0, 0.0)
        ops.geomTransf("Linear", 1, 0.0, 0.0, 1.0)
        ops.element(
            "elasticBeamColumn",
            1,
            1,
            2,
            2.0,
            300.0,
            125.0,
            6.0,
            4.0,
            3.0,
            1,
            "-mass",
            4.0,
        )
        ops.rayleigh(0.1, 0.004, 0.002, 0.003)
        ops.timeSeries(
            "Path",
            1,
            "-dt",
            0.1,
            "-values",
            0.0,
            25.0,
            -15.0,
            12.0,
            -6.0,
            0.0,
            4.0,
            -4.0,
            0.0,
        )
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1.0, 0.0, -0.65, 0.0, 0.0, 0.0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormUnbalance", 1.0e-10, 20)
        ops.algorithm("Newton")
        ops.integrator("Newmark", 0.5, 0.25)
        ops.analysis("Transient")
        result = []
        for _ in range(12):
            assert ops.analyze(1, 0.05) == 0
            force = ops.eleDynamicalForce(1)
            assert len(force) == 12
            result.append(force)
        return result
    finally:
        ops.wipe()


def test_spatial_beam_ele_dynamical_force():
    from openseespy import opensees as reference
    from strut import opensees as actual

    np.testing.assert_allclose(
        _spatial_history(actual), _spatial_history(reference), rtol=1.0e-8, atol=1.0e-9
    )
