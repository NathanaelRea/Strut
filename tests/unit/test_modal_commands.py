import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from solver_runner import find_solver


def test_tcl_modal_report_and_response_spectrum(tmp_path):
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            ROOT / "tests/fixtures/strut_parity/modal_commands.tcl",
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "results",
        ],
        check=True,
    )


def test_python_modal_report_and_response_spectrum(tmp_path):
    from openseespy import opensees as reference
    from strut import opensees as actual

    def run(ops, filename):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 1, "-ndf", 1)
            ops.node(1, 0)
            ops.node(2, 0)
            ops.fix(1, 1)
            ops.mass(1, 7)
            ops.mass(2, 2)
            ops.uniaxialMaterial("Elastic", 1, 40)
            ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
            assert ops.eigen("-fullGenLapack", 1) == pytest.approx([20.0])
            vector = ops.nodeEigenvector(2, 1)
            assert list(map(abs, vector)) == pytest.approx([2**-0.5])
            assert ops.modalProperties("-file", str(filename)) is None
            assert "MODAL ANALYSIS REPORT" in filename.read_text()
            raw = ops.modalProperties("-return")
            normalized = ops.modalProperties("-unorm", "-return")
            assert (
                ops.responseSpectrumAnalysis(
                    1,
                    "-Tn",
                    0.1,
                    0.5,
                    2.0,
                    "-Sa",
                    9.8,
                    5.0,
                    2.0,
                    "-mode",
                    1,
                    "-scale",
                    3,
                )
                is None
            )
            table_response = [*ops.nodeDisp(2), *ops.eleForce(1), ops.getTime()]
            ops.timeSeries("Constant", 11, "-factor", 6)
            assert ops.responseSpectrumAnalysis(11, 1) is None
            return raw, normalized, table_response, ops.nodeDisp(2)
        finally:
            ops.wipe()

    expected = run(reference, tmp_path / "pinned.txt")
    result = run(actual, tmp_path / "strut.txt")
    for modal, pinned in zip(result[:2], expected[:2], strict=True):
        assert modal.keys() == pinned.keys()
        for key, column in modal.items():
            assert isinstance(column, list)
            assert column == pytest.approx(pinned[key], abs=1e-11, rel=1e-11)
    for value, pinned in zip(result[2:], expected[2:], strict=True):
        assert value == pytest.approx(pinned, abs=1e-11, rel=1e-11)


def test_consistent_mass_modal_report():
    from openseespy import opensees as reference
    from strut import opensees as actual

    def run(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 3)
            ops.node(1, 0, 0)
            ops.node(2, 2, 0)
            ops.fix(1, 1, 1, 1)
            ops.mass(2, 2, 3, 1)
            ops.geomTransf("Linear", 1)
            ops.element("elasticBeamColumn", 1, 1, 2, 2, 90, 4, 1, "-mass", 5, "-cMass")
            ops.eigen("-fullGenLapack", 3)
            return ops.modalProperties("-unorm", "-return")
        finally:
            ops.wipe()

    pinned = run(reference)
    modal = run(actual)
    assert modal.keys() == pinned.keys()
    for key, actual_values in modal.items():
        expected_values = pinned[key]
        if key.startswith("partiFactor"):
            # Both eigensolvers may choose either sign for an eigenvector.
            actual_values = list(map(abs, actual_values))
            expected_values = list(map(abs, expected_values))
        assert actual_values == pytest.approx(expected_values, abs=1e-8, rel=1e-8)


def test_modal_damping_q_single_correction():
    from openseespy import opensees as reference
    from strut import opensees as actual

    def displacements(ops, damping):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 1, "-ndf", 1)
            ops.node(1, 0.0)
            ops.node(2, 0.0, "-mass", 1.0)
            ops.fix(1, 1)
            ops.uniaxialMaterial("Elastic", 1, 25.0)
            ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
            ops.timeSeries("Constant", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 1.0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.algorithm("Linear")
            ops.integrator("Newmark", 0.5, 0.25)
            ops.analysis("Transient")
            ops.eigen("-fullGenLapack", 1)
            getattr(ops, damping)(0.25)
            values = []
            for _ in range(4):
                assert ops.analyze(1, 0.1) == 0
                values.append(ops.nodeDisp(2, 1))
            return values
        finally:
            ops.wipe()

    expected = displacements(reference, "modalDampingQ")
    assert expected != pytest.approx(displacements(reference, "modalDamping"))
    assert displacements(actual, "modalDampingQ") == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("flags", [[], ["--replay-mode", "live"]])
def test_largest_eigenvectors_without_a_recorder(tmp_path, flags):
    from scripts.centrifuge_recon.verify import opensees_executable

    script = tmp_path / "modes.tcl"
    script.write_text("""wipe
model BasicBuilder -ndm 1 -ndf 1
node 1 0
fix 1 1
foreach tag {2 3 4 5} k {10 40 90 160} {
    node $tag 0 -mass 2
    uniaxialMaterial Elastic $tag $k
    element zeroLength $tag 1 $tag -mat $tag -dir 1
}
constraints Plain
numberer Plain
system BandGeneral
puts "ROW [eigen -genBandArpack -findLargest 2]"
foreach mode {1 2} {
    puts "ROW [nodeEigenvector 2 $mode] [nodeEigenvector 3 $mode] [nodeEigenvector 4 $mode 1] [nodeEigenvector 5 $mode 1]"
}
""")

    def rows(cmd):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return [
            [abs(float(v)) for v in line.split()[1:]]
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith("ROW ")
        ]

    pinned = rows([opensees_executable(), script])
    assert pinned[0] == pytest.approx([45, 80])
    assert len(pinned) == 3
    native = rows(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            *flags,
            "--output",
            tmp_path / "native",
        ]
    )
    # The sign of each eigenvector is arbitrary. These modes have distinct nonzero DOFs.
    for row, expected in zip(native, pinned, strict=True):
        assert row == pytest.approx(expected, abs=1e-12)
