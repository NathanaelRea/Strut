import numpy as np
import pytest

from strut import opensees as ops


def test_ndtest_elastic_prototype_update_and_wipe():
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module):
        module.wipe()
        module.model("basic", "-ndm", 3, "-ndf", 3)
        module.nDMaterial("ElasticIsotropic3D", 1, 1500.0, 0.25)
        module.nDMaterial("ElasticIsotropic3D", 2, 2000.0, 0.3)
        strain = (0.01, 0.002, 0.0, 0.004, 0.001, 0.003)
        assert module.NDTest("SetStrain", 1, *strain) is None
        assert module.NDTest("GetStrain", 1) == list(strain)
        assert module.NDTest("GetResponse", 1, "strain") == list(strain)
        assert module.NDTest("GetStress", 2) == [0.0] * 6
        before = module.NDTest("GetResponse", 1, "stress")
        assert module.NDTest("UpdateDoubleParameter", 1, 1, 2000.0) is None
        assert module.NDTest("CommitState", 1) is None
        after = module.NDTest("GetStress", 1)
        tangent = module.NDTest("GetTangentStiffness", 1)
        module.wipeAnalysis()
        assert module.NDTest("GetStrain", 1) == list(strain)
        module.wipe()
        module.model("basic", "-ndm", 3, "-ndf", 3)
        module.nDMaterial("ElasticIsotropic3D", 1, 1500.0, 0.25)
        assert module.NDTest("GetStrain", 1) == [0.0] * 6
        module.wipe()
        return before + after + tangent

    expected = run(pinned)
    assert expected[0] == pytest.approx(19.2)
    assert expected[6] == pytest.approx(25.6)
    np.testing.assert_allclose(run(ops), expected, atol=1e-11, rtol=1e-12)


def test_ndtest_pimy_stage_switch_trial_and_committed_history():
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module):
        module.wipe()
        module.model("basic", "-ndm", 3, "-ndf", 3)
        module.nDMaterial(
            "PressureIndependMultiYield",
            1,
            3,
            1.8,
            40000.0,
            120000.0,
            12.0,
            0.1,
            0,
            100,
            0,
            20,
        )
        module.NDTest("SetStrain", 1, -0.001, -0.001, -0.001, 0.0, 0.0, 0.0)
        module.NDTest("GetStress", 1)
        module.NDTest("CommitState", 1)
        assert module.NDTest("UpdateIntegerParameter", 1, 1, 1) is None
        rows = []
        previous = 0.0
        for shear in (0.0001, 0.002, 0.005, -0.001, -0.007, 0.0):
            module.NDTest("SetStrain", 1, -0.001, -0.001, -0.001, shear, 0.0, 0.0)
            committed = module.NDTest("GetStrain", 1)
            assert committed[3] == pytest.approx(previous)
            stress = module.NDTest("GetStress", 1)
            tangent = module.NDTest("GetTangentStiffness", 1)
            module.NDTest("CommitState", 1)
            recorded = module.NDTest("GetResponse", 1, "stress")
            assert len(recorded) == 7
            rows.append(stress + tangent + recorded)
            previous = shear
        module.NDTest("SetStrain", 1, -0.001, -0.001, -0.001, 0.002, 0.0, 0.0)
        module.NDTest("CommitState", 1)
        assert module.NDTest("GetStrain", 1)[3] == pytest.approx(0.002)
        assert module.NDTest("GetResponse", 1, "stress") == rows[-1][-7:]
        module.wipe()
        return rows

    expected = run(pinned)
    assert expected[2][3] > 10.0
    assert expected[4][3] < -10.0
    assert expected[1][6 + 21] < 1000.0
    np.testing.assert_allclose(run(ops), expected, atol=2e-9, rtol=1e-8)


@pytest.mark.parametrize(
    ("parameter", "strength"), [(12, 28.0), (13, 28.0), (12, 0.0), (13, 0.0)]
)
@pytest.mark.parametrize("update_before_plasticity", [True, False])
def test_ndtest_pimy_updates_strength_surfaces(
    parameter, strength, update_before_plasticity
):
    pinned = pytest.importorskip("openseespy.opensees")

    def run(module, update):
        module.wipe()
        module.model("basic", "-ndm", 3, "-ndf", 3)
        module.nDMaterial(
            "PressureIndependMultiYield",
            1,
            3,
            1.8,
            40000.0,
            120000.0,
            12.0,
            0.1,
            18.0,
            100.0,
            0.3,
            20,
        )
        rows = []

        def step(shear):
            module.NDTest("SetStrain", 1, -0.001, -0.001, -0.001, shear, 0.0, 0.0)
            rows.extend(module.NDTest("GetStress", 1))
            rows.extend(module.NDTest("GetTangentStiffness", 1))
            module.NDTest("CommitState", 1)
            rows.extend(module.NDTest("GetResponse", 1, "stress"))

        def change_strength():
            assert (
                module.NDTest("UpdateDoubleParameter", 1, parameter, strength) is None
            )

        try:
            step(0.0)
            if update and update_before_plasticity:
                change_strength()
            module.NDTest("UpdateIntegerParameter", 1, 1, 1)
            step(0.0017)
            if update and not update_before_plasticity:
                change_strength()
            rows.extend(module.NDTest("GetTangentStiffness", 1))
            rows.extend(module.NDTest("GetResponse", 1, "stress"))
            for shear in (0.0022, 0.006, -0.004, 0.0001):
                step(shear)
            return rows
        finally:
            module.wipe()

    expected = run(pinned, True)
    assert np.max(np.abs(np.asarray(expected) - run(pinned, False))) > 100.0
    np.testing.assert_allclose(run(ops, True), expected, atol=2e-9, rtol=1e-8)
