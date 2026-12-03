import math

import pytest


@pytest.mark.parametrize("integrator", ["HarmonicSteadyState", "HarmonicSS"])
@pytest.mark.parametrize("period", [math.pi, 2 * math.pi])
@pytest.mark.parametrize("consistent_mass", [0, 1])
def test_python_harmonic_tangent_excludes_nodal_mass(
    integrator, period, consistent_mass
):
    pinned = pytest.importorskip("openseespy.opensees")
    from strut import opensees as actual

    def run(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0, 0)
            ops.node(2, 1, 0)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.mass(2, 15, 15)
            ops.uniaxialMaterial("Elastic", 1, 100)
            ops.element("truss", 1, 1, 2, 1, 1, "-rho", 2, "-cMass", consistent_mass)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 10, 0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("FullGeneral")
            ops.algorithm("Linear")
            ops.integrator(integrator, 1, period)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            return ops.nodeDisp(2, 1), ops.printA("-ret")
        finally:
            ops.wipe()

    disp, stiffness = run(pinned)
    element_mass = 2 / 3 if consistent_mass else 1
    expected = 100 - (2 * math.pi / period) ** 2 * element_mass
    assert stiffness == pytest.approx([expected], abs=1e-12)
    assert disp == pytest.approx(10 / expected, abs=1e-12)
    actual_disp, actual_stiffness = run(actual)
    assert actual_stiffness == pytest.approx(stiffness, abs=1e-12)
    assert actual_disp == pytest.approx(disp, abs=1e-12)
