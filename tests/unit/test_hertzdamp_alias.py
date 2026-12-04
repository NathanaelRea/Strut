import numpy as np
import pytest


@pytest.mark.parametrize(
    ("spelling", "exponent"), [("Hertzdamp", ()), ("HertzDamp", (1.5,))]
)
def test_hertzdamp_python_impact_and_opening(spelling, exponent):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def rows(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.uniaxialMaterial(spelling, 1, 100, 0.1, -0.01, *exponent)
        ops.testUniaxialMaterial(1)
        result = []
        for strain, rate in [
            (0, 0),
            (-0.02, -0.1),
            (-0.03, -0.2),
            (-0.02, 0.2),
            (0, 0.1),
            (-0.02, 0),
        ]:
            ops.setStrain(strain, rate)
            result.append([ops.getStress(), ops.getTangent()])
        ops.wipe()
        return result

    expected = rows(pinned)
    np.testing.assert_allclose(expected[1], [-0.11, -16.5])
    np.testing.assert_allclose(expected[-2:], [[0, 0], [-0.1, -15]])
    np.testing.assert_allclose(rows(strut), expected, rtol=1e-11, atol=1e-12)
