import numpy as np
import pytest


def _pipe_history(
    ops, kind, pressure, thermal, intersection, distributed, change_temperature=False
):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        ops.uniaxialMaterial(
            "Pipe", 1, 2, 0.0, 200000.0, 0.28, 1.1e-5, 200.0, 180000.0, 0.29, 1.3e-5
        )
        ops.section("Pipe", 2, 0.5, 0.04, "-defaultAlphaV", "-rho", 20.0)
        ops.node(1, 2.0, 0.0, 0.0)
        curved = kind == "CurvedPipe"
        ops.node(2, *([0.0, 2.0, 0.0] if curved else [4.0, 0.0, 0.0]))
        ops.setNodeTemperature(1, 125.0)
        ops.setNodeTemperature(2, 150.0)
        args = []
        if curved:
            args.extend([2.0, 2.0, 0.0, "-TI"] if intersection else [0.0] * 3)
        if not thermal:
            args.append("-noThermalLoad")
        if not pressure:
            args.append("-noPressureLoad")
        ops.element(kind, 3, 1, 2, 1, 2, *args, "-p", 30.0, "-T0", 20.0)
        assert ops.eleType(3) == ("CurvedPipe" if curved else "Pipe")
        assert ops.getEleClassTags() == ([270] if curved else [269])
        assert ops.classType("uniaxialMaterial", 1) == "PipeMaterial"
        assert ops.classType("section", 2) == "PipeSection"
        ops.fix(1, 1, 1, 1, 1, 1, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 20.0, 4.0, 7.0, 3.0, 5.0, 4.0)
        if distributed:
            ops.eleLoad("-ele", 3, "-type", "-beamUniform", 4.0, -9.0, 2.0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormUnbalance", 1.0e-8, 20)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.25)
        ops.analysis("Static")
        result = []
        for step in range(4):
            if change_temperature and step == 1:
                ops.setNodeTemperature(1, 75.0)
                ops.setNodeTemperature(2, 80.0)
            assert ops.analyze(1) == 0
            result.extend(ops.nodeDisp(2))
            result.extend(ops.eleForce(3))
            local = ops.eleResponse(3, "localForce")
            basic = ops.eleResponse(3, "basicForce")
            assert len(local) == (0 if curved else 12)
            assert len(basic) == (0 if curved else 6)
            result.extend(local)
            result.extend(basic)
        return result
    finally:
        ops.wipe()


@pytest.mark.parametrize(
    "kind,pressure,thermal,intersection,distributed",
    [
        ("Pipe", True, True, False, True),
        ("pipe", True, False, False, False),
        ("Pipe", False, True, False, False),
        ("CurvedPipe", True, True, False, True),
        ("CurvedPipe", True, False, True, True),
        ("CurvedPipe", False, True, False, False),
    ],
)
def test_pipe_elements(kind, pressure, thermal, intersection, distributed):
    from openseespy import opensees as reference

    from strut import opensees as actual

    expected = _pipe_history(
        reference, kind, pressure, thermal, intersection, distributed
    )
    np.testing.assert_allclose(
        _pipe_history(actual, kind, pressure, thermal, intersection, distributed),
        expected,
        rtol=1.0e-8,
        atol=1.0e-10,
    )


@pytest.mark.parametrize("kind", ["Pipe", "CurvedPipe"])
def test_pipe_temperature_update(kind):
    from openseespy import opensees as reference
    from strut import opensees as actual

    expected = _pipe_history(
        reference, kind, True, True, False, False, change_temperature=True
    )
    np.testing.assert_allclose(
        _pipe_history(actual, kind, True, True, False, False, change_temperature=True),
        expected,
        rtol=1e-8,
        atol=1e-10,
    )
