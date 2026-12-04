from pathlib import Path

import pytest


def _spectrum_model(ops):
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0.0)
    ops.node(2, 0.0)
    ops.fix(1, 1)
    ops.mass(2, 2.0)
    ops.uniaxialMaterial("Elastic", 1, 40.0)
    ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)


def _rows(filename):
    return [
        tuple(map(float, line.split())) for line in filename.read_text().splitlines()
    ]


@pytest.mark.parametrize("time_options", [("-time", 0.0, 1.0, 2.0), ("-dt", 1.0)])
def test_path_response_spectrum_interpolates_raw_series(time_options):
    from openseespy import opensees as pinned
    from strut import opensees as native

    def run(ops):
        _spectrum_model(ops)
        try:
            ops.timeSeries(
                "Path", 11, *time_options, "-values", 2, 4, 10, "-factor", 1.5
            )
            assert ops.eigen("-fullGenLapack", 1) == pytest.approx([20.0])
            ops.modalProperties()
            ops.responseSpectrumAnalysis(11, 1, "-mode", 1)
            return ops.nodeDisp(2, 1)
        finally:
            ops.wipe()

    expected = run(pinned)
    period = 2 * 3.141592653589793 / 20**0.5
    assert expected == pytest.approx(1.5 * (4 + 6 * (period - 1)) / 20)
    assert run(native) == pytest.approx(expected)


@pytest.mark.parametrize("record_before_remove", [False, True])
def test_remove_tagged_recorder_after_eigen(tmp_path, record_before_remove):
    from openseespy import opensees as pinned
    from strut import opensees as native

    def run(ops, directory: Path):
        _spectrum_model(ops)
        directory.mkdir()
        removed, kept = directory / "removed.out", directory / "kept.out"
        try:
            removed_tag = ops.recorder(
                "Node", "-file", str(removed), "-time", "-node", 2, "-dof", 1, "disp"
            )
            ops.recorder(
                "Node", "-file", str(kept), "-time", "-node", 2, "-dof", 1, "disp"
            )
            ops.eigen("-fullGenLapack", 1)
            ops.modalProperties()
            if record_before_remove:
                ops.responseSpectrumAnalysis(1, "-Tn", 0.0, 2.0, "-Sa", 4.0, 4.0)
            assert ops.remove("recorder", removed_tag) is None
            ops.responseSpectrumAnalysis(1, "-Tn", 0.0, 2.0, "-Sa", 8.0, 8.0)
        finally:
            ops.wipe()
        return _rows(removed), _rows(kept)

    expected = run(pinned, tmp_path / "pin")
    assert expected[0] == ([(0.0, 0.2)] if record_before_remove else [])
    assert expected[1] == ([(0.0, 0.2)] if record_before_remove else []) + [(0.0, 0.4)]
    assert run(native, tmp_path / "strut") == expected
