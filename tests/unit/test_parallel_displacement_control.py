import pytest


def run(p, kind, args):
    p.wipe()
    p.model("basic", "-ndm", 1, "-ndf", 1)
    p.node(1, 0)
    p.node(2, 0)
    p.fix(1, 1)
    p.uniaxialMaterial("Steel01", 1, 1.0, 10.0, 0.15)
    p.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
    p.timeSeries("Linear", 1)
    p.pattern("Plain", 1, 1)
    p.load(2, 2)
    p.constraints("Transformation")
    p.numberer("Plain")
    p.system("BandGeneral")
    p.test("NormDispIncr", 1e-13, 30)
    p.algorithm("Newton")
    p.integrator(kind, 2, 1, *args)
    p.analysis("Static")
    rows = []
    for _ in range(24):
        assert p.analyze(1) == 0
        rows.append([p.getTime(), p.nodeDisp(2, 1), p.eleForce(1, 2)])
    return rows


@pytest.mark.parametrize(
    "args", [(0.02,), (-0.02,), (0.02, 3, 0.005, 0.06), (-0.02, 3, -0.06, -0.005)]
)
def test_single_rank_parallel_displacement_control(args):
    from openseespy import opensees as reference
    from strut import opensees as actual

    try:
        expected = run(reference, "ParallelDisplacementControl", args)
        history = run(actual, "ParallelDisplacementControl", args)
        for row, expected_row in zip(history, expected, strict=True):
            assert row == pytest.approx(expected_row, rel=1e-10, abs=1e-10)
    finally:
        actual.wipe()
        reference.wipe()
