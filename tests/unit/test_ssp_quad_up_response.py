from pathlib import Path

import pytest

STRESS = ("stress", "stresses", "stress2D3")
STRAIN = ("strain", "strains", "strain2D3")


def _pm4sand_gravity(ops, work: Path):
    ops.wipe()
    work.mkdir()
    paths = {kind: work / f"{kind}.out" for kind in ("stress", "strain")}
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        for tag, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)), 1):
            ops.node(tag, x, y)
            ops.fix(tag, int(tag <= 2), int(tag <= 2), 1)
        ops.equalDOF(3, 4, 1, 2)

        # Material, element and integration parameters from PM4Sand_Cyc_Cal.py.
        ops.nDMaterial(
            "PM4Sand",
            1,
            0.5,
            476.0,
            0.53,
            1.42,
            101.325,
            -1.0,
            0.8,
            0.5,
            0.5,
            0.1,
            -1.0,
            -1.0,
            250.0,
            -1.0,
            26.0,
            1.0 / 3.0,
            2.0,
            -1.0,
            -1.0,
            10.0,
            1.5,
            0.01,
            -1.0,
            -1.0,
        )
        ops.element(
            "SSPquadUP", 1, 1, 2, 3, 4, 1, 1.0, 2.2e6, 1.0, 1e-9, 1e-9, 0.65, 1e-5
        )
        for kind, path in paths.items():
            ops.recorder(
                "Element",
                "-file",
                str(path),
                "-precision",
                16,
                "-time",
                "-ele",
                1,
                kind,
            )
        ops.constraints("Transformation")
        ops.test("NormDispIncr", 1e-5, 35)
        ops.algorithm("Newton")
        ops.numberer("RCM")
        ops.system("FullGeneral")
        ops.integrator("Newmark", 5.0 / 6.0, 4.0 / 9.0)
        damping = 0.04 / 20.2
        ops.rayleigh(damping, damping * 4.0, 0.0, 0.0)
        ops.analysis("Transient")
        ops.timeSeries("Path", 1, "-values", 0, 1, 1, "-time", 0.0, 100.0, 1e10)
        ops.pattern("Plain", 1, 1)
        ops.load(3, 0.0, -101.325, 0.0)
        ops.load(4, 0.0, -101.325, 0.0)
        ops.updateMaterialStage("-material", 1, "-stage", 0)
        assert ops.analyze(100, 1.0) == 0
        assert ops.getTime() == 100.0
        response = {kind: ops.eleResponse(1, kind) for kind in (*STRESS, *STRAIN)}
    finally:
        ops.wipe()
    recorder = {
        kind: [float(value) for value in path.read_text().splitlines()[-1].split()]
        for kind, path in paths.items()
    }
    return response, recorder


def test_ssp_quad_up_queries_match_pm4sand_gravity_recorders(tmp_path):
    from openseespy import opensees as pinned
    from strut import opensees as native

    expected, reference_recorders = _pm4sand_gravity(pinned, tmp_path / "pinned")
    result, native_recorders = _pm4sand_gravity(native, tmp_path / "native")
    assert expected["stress"] == pytest.approx(
        [-101.3169742500416, -202.63394850008322, 0]
    )
    for kind in (*STRESS, *STRAIN):
        field = "stress" if kind in STRESS else "strain"
        assert reference_recorders[field][0] == native_recorders[field][0] == 100.0
        assert expected[kind] == pytest.approx(reference_recorders[field][1:])
        assert result[kind] == pytest.approx(
            native_recorders[field][1:], rel=1e-10, abs=1e-12
        )
        assert result[kind] == pytest.approx(expected[kind], rel=1e-8, abs=1e-10)
