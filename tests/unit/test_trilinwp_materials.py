import numpy as np
import pytest


POSITIVE = (60.0, 0.01, 100.0, 0.035, 120.0, 0.08)
NEGATIVE = (-55.0, -0.012, -90.0, -0.04, -110.0, -0.09)
PINCHING = (0.4, 0.6, 0.04, 0.015, 0.3, 100.0, -180.0)
PROTOCOL = [
    (0.005, 0.0),
    (0.018, 12.0),
    (0.026, -20.0),
    (0.015, -75.0),
    (-0.01, -140.0),
    (-0.035, -210.0),
    (-0.01, 120.0),
    (0.025, 0.0),
    (0.06, 12.0),
    (0.07, -75.0),
    (-0.06, -210.0),
    (-0.08, 0.0),
]
FLEXURE_CYCLE = [
    (0.005, 0.0),
    (0.018, 0.0),
    (0.026, 100.0),
    (0.015, 0.0),
    (-0.01, 0.0),
    (-0.035, 0.0),
    (-0.01, 120.0),
    (0.025, 0.0),
    (0.06, 0.0),
    (0.11, 100.0),
    (-0.12, 0.0),
    (0.13, 120.0),
]


def response(ops, kind, behavior, protocol):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        data = (
            POSITIVE + NEGATIVE + PINCHING
            if kind == "Trilinwp"
            else POSITIVE + PINCHING + (-250.0, 130.0)
        )
        ops.uniaxialMaterial(kind, 1, *data, behavior)
        ops.testUniaxialMaterial(1)
        results = []
        for strain, rate in protocol:
            ops.setStrain(strain, rate)
            results.append((ops.getStress(), ops.getTangent()))
        return np.array(results)
    finally:
        ops.wipe()


def assert_parity(kind, behavior, protocol):
    reference = pytest.importorskip("openseespy.opensees")
    strut = pytest.importorskip("strut.opensees", exc_type=ImportError)
    np.testing.assert_allclose(
        response(strut, kind, behavior, protocol),
        response(reference, kind, behavior, protocol),
        rtol=1e-9,
        atol=1e-10,
    )


@pytest.mark.parametrize("kind", ["Trilinwp", "Trilinwp2"])
@pytest.mark.parametrize("behavior", [0, 2])
def test_trilinwp_axial_force_and_cyclic_pinching(kind, behavior):
    assert_parity(kind, behavior, PROTOCOL)


@pytest.mark.parametrize("kind", ["Trilinwp", "Trilinwp2"])
def test_trilinwp_flexure_cyclic_pinching(kind):
    # At zero axial load and at or above the tension limit the reference
    # retains its initialized third rotation, including after reversals.
    assert_parity(kind, 1, FLEXURE_CYCLE)


@pytest.mark.parametrize("kind", ["Trilinwp", "Trilinwp2"])
@pytest.mark.parametrize(
    "axial_force",
    [0.0, 12.0, 100.0, 120.0, -20.0, -60.0, -75.0, -90.0, -140.0, -180.0, -210.0],
)
@pytest.mark.parametrize("direction", [-1, 1])
def test_trilinwp_flexure_axial_backbone(kind, axial_force, direction):
    # Fresh monotonic loading up to yield uses the first two segments.
    # The reference's uninitialized ductility only defines the third rotation.
    assert_parity(
        kind, 1, [(direction * strain, axial_force) for strain in (0.001, 0.034, 0.035)]
    )
