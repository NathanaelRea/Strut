import numpy as np
import pytest


@pytest.fixture(scope="module")
def ops():
    from strut import opensees

    return opensees


def _configure_cantilever(module, properties, flange_thickness=0.035, axial_load=0.0):
    module.model("basic", "-ndm", 2, "-ndf", 3)
    for tag, x in ((1, 0.0), (2, 1.0), (3, 2.0)):
        module.node(tag, x, 0.0)
    module.fix(1, 1, 1, 1)
    module.uniaxialMaterial("Hardening", 1, 200_000.0, 250.0, 800.0, 4_000.0)
    module.section("WFSection2d", 1, 1, 0.5, 0.08, 0.22, flange_thickness, 8, 2)
    module.geomTransf("Corotational", 1)
    module.beamIntegration("Legendre", 1, 1, 5)
    for tag in (1, 2):
        module.element("dispBeamColumn", tag, tag, tag + 1, 1, 1)

    parameters = range(1, len(properties) + 1)
    for parameter, targets in zip(parameters, properties, strict=True):
        module.parameter(parameter)
        for element in (1, 2):
            for property_name in targets:
                module.addToParameter(parameter, "element", element, property_name)

    module.timeSeries("Linear", 1)
    module.pattern("Plain", 1, 1)
    module.load(3, axial_load, 1.2, 0.0)
    module.constraints("Transformation")
    module.numberer("RCM")
    module.system("BandGeneral")
    module.test("NormDispIncr", 1e-12, 20, 0)
    module.algorithm("Newton")
    module.integrator("LoadControl", 0.1)
    module.analysis("Static")
    return parameters


def _cantilever_history(module, properties, **section_options):
    module.wipe()
    try:
        parameters = _configure_cantilever(module, properties, **section_options)
        module.sensitivityAlgorithm("-computeAtEachStep")

        rows = []
        for _ in range(10):
            assert module.analyze(1) == 0
            gradients = [
                module.sensNodeDisp(3, 2, parameter) for parameter in parameters
            ]
            for parameter, expected in zip(parameters, gradients, strict=True):
                assert module.sensNodeDisp(3, 2, parameter) == expected
            rows.append([module.nodeDisp(3, 2), *gradients])
        return np.asarray(rows)
    finally:
        module.wipe()


def test_grouped_wide_flange_sensitivity_through_yield(ops):
    pinned = pytest.importorskip("openseespy.opensees")

    properties = (
        ("d",),
        ("tf",),
        ("bf",),
        ("tw",),
        ("E",),
        ("Fy",),
        ("Hiso",),
        ("Hkin",),
    )
    expected = _cantilever_history(pinned, properties)
    assert expected[0, 1] < 0.0
    assert expected[0, 6] == 0.0
    assert expected[-1, 6] < 0.0
    np.testing.assert_allclose(
        _cantilever_history(ops, properties), expected, rtol=1e-8, atol=1e-12
    )


@pytest.mark.parametrize(
    "target",
    [("loadPattern", 1, "loadAtNode", 3, 2), ("node", 3, "coord", 1)],
    ids=["nodal-load", "nodal-coordinate"],
)
def test_planar_fiber_sensitivity_without_section_or_material_parameters(ops, target):
    pinned = pytest.importorskip("openseespy.opensees")

    def history(module):
        module.wipe()
        try:
            _configure_cantilever(module, ())
            module.parameter(1, *target)
            module.sensitivityAlgorithm("-computeAtEachStep")
            gradients = []
            for _ in range(10):
                assert module.analyze(1) == 0
                gradients.append(module.sensNodeDisp(3, 2, 1))
            return gradients
        finally:
            module.wipe()

    expected = history(pinned)
    assert expected[0] > 0.0
    np.testing.assert_allclose(history(ops), expected, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("initial_step", [False, True])
def test_planar_fiber_sensitivity_is_active_on_one_integrator(
    capsys, ops, initial_step
):
    pinned = pytest.importorskip("openseespy.opensees")

    def history(module):
        module.wipe()
        try:
            _configure_cantilever(module, (("d",),))
            module.sensitivityAlgorithm("-computeAtEachStep")
            if initial_step:
                assert module.analyze(1) == 0
            previous = module.sensNodeDisp(3, 2, 1)

            module.integrator("DisplacementControl", 3, 2, 0.001)
            assert module.analyze(1) == 0
            assert module.sensNodeDisp(3, 2, 1) == previous
            assert module.sensLambda(1, 1) == 0.0

            if module is ops:
                with pytest.raises(ops.OpenSeesError):
                    ops.sensitivityAlgorithm("-computeAtEachStep")
                assert (
                    "solid sensitivity analysis requires LoadControl"
                    in capsys.readouterr().err
                )

            module.integrator("LoadControl", 0.1)
            assert module.analyze(1) == 0
            assert module.sensNodeDisp(3, 2, 1) == previous
            module.sensitivityAlgorithm("-computeAtEachStep")
            assert module.analyze(1) == 0
            resumed = module.sensNodeDisp(3, 2, 1)
            assert resumed < previous
            return previous, resumed
        finally:
            module.wipe()

    np.testing.assert_allclose(history(ops), history(pinned), rtol=1e-8, atol=1e-12)


def test_planar_fiber_sensitivity_combines_section_and_material_targets(ops):
    pinned = pytest.importorskip("openseespy.opensees")
    properties = (("d",), ("Fy",), ("d", "Fy"), ("Fy", "d"))

    expected = _cantilever_history(pinned, properties)
    assert expected[-1, 2] < 0.0
    np.testing.assert_allclose(
        expected[:, 3], expected[:, 1] + expected[:, 2], rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        _cantilever_history(ops, properties), expected, rtol=1e-8, atol=1e-12
    )


def test_planar_fiber_zero_web_sensitivity_tracks_axial_stress(ops):
    pinned = pytest.importorskip("openseespy.opensees")
    properties = (("d",), ("tf",), ("tw",), ("Fy",))
    options = {"flange_thickness": 0.25, "axial_load": 31.0}

    expected = _cantilever_history(pinned, properties, **options)
    assert expected[0, 4] == 0.0
    assert abs(expected[-1, 4]) > 1e-6
    np.testing.assert_allclose(
        _cantilever_history(ops, properties, **options), expected, rtol=1e-8, atol=1e-12
    )
