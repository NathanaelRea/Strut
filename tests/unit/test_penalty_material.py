import numpy as np
import pytest


@pytest.mark.parametrize("option", [(), ("-noStress",)])
def test_penalty_material_wraps_cyclic_path(option):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    strains = [0, 0.02, 0.07, -0.03, -0.07, 0.02]

    def response(ops, scale, no_stress):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.uniaxialMaterial("Steel01", 1, 0.8, 20, 0.05)
        if scale:
            ops.uniaxialMaterial("Penalty", 2, 1, scale, *no_stress)
            ops.uniaxialMaterial("Penalty", 3, 2, 2)
        ops.testUniaxialMaterial(3 if scale else 1)
        rows = []
        for strain in strains:
            ops.setStrain(strain)
            rows.append([ops.getStress(), ops.getTangent()])
        ops.wipe()
        return rows

    plain = np.asarray(response(pinned, 0, ()))
    expected = np.asarray(response(pinned, 7, option))
    assert plain[2, 1] == 1
    np.testing.assert_allclose(
        expected[:, 0], plain[:, 0] + (2 if option else 9) * np.array(strains)
    )
    np.testing.assert_allclose(expected[:, 1], plain[:, 1] + 9)
    np.testing.assert_allclose(
        response(strut, 7, option), expected, rtol=1e-11, atol=1e-12
    )
