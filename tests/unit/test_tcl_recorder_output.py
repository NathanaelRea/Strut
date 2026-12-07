import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
MODEL = """model BasicBuilder -ndm 2 -ndf 3
file mkdir Data
node 1 0 0
node 2 0 100
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 10 1000 1000 1
pattern Plain 1 Linear {load 2 1 0 0}
system BandGeneral
numberer Plain
constraints Plain
algorithm Linear
integrator LoadControl 0.5
analysis Static
"""


@pytest.mark.parametrize("flags", [[], ["--interactive-tcl"], ["--input-tcl"]])
@pytest.mark.parametrize(
    ("recorders", "files"),
    [
        (
            """recorder Node -time -file disp.out -node 2 -dof 1 disp
recorder EnvelopeElement -load -file env.out -ele 1 localForce
recorder Node -load -file loaded.out -node 2 -dof 1 disp
recorder Drift -load -file drift.out -iNode 1 -jNode 2 -dof 1 -perpDirn 2
""",
            {"disp.out": 2, "env.out": 12, "loaded.out": 2, "drift.out": 1},
        ),
        (
            """recorder Node -file Data/DFree.out -time -node 2 1 -dof 3 1 disp
recorder Element -file Data/Force.out -load -ele 99 1 localForce
recorder Drift -file Data/Drift.out -time -iNode 1 -jNode 2 -dof 1 -perpDirn 2
""",
            {"Data/DFree.out": 5, "Data/Force.out": 7, "Data/Drift.out": 2},
        ),
        (
            """recorder Element -file missing.out -time -ele 99 globalForce
recorder Element -file empty.out -ele 99 globalForce
""",
            {"missing.out": 1, "empty.out": 0},
        ),
        (
            """recorder Element -file section.out -time -ele 1 section 1 force
recorder Element -file empty.out -ele 1 section 1 force
""",
            {"section.out": 1, "empty.out": 0},
        ),
    ],
    ids=["time-and-load", "paths-and-column-order", "missing-element", "empty-section"],
)
def test_recorder_files_match_opensees(tmp_path, flags, recorders, files):
    opensees = opensees_executable()
    if not opensees.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    reference = tmp_path / "reference"
    reference.mkdir()
    script = reference / "recorder.tcl"
    # A tip moment keeps every envelope value above roundoff. Otherwise the zero
    # tip moment is +/-1e-14 noise whose envelope time depends on the BLAS kernel.
    model = MODEL.replace("{load 2 1 0 0}", "{load 2 1 0 10}")
    script.write_text(
        model + recorders + 'if {[analyze 2] != 0} {error "analysis failed"}\n'
    )
    subprocess.run([opensees, script], cwd=reference, check=True, capture_output=True)

    output = tmp_path / "native"
    subprocess.run(
        [find_solver(ROOT), *flags, script, "--output", output],
        cwd=reference,
        check=True,
        capture_output=True,
    )
    assert {
        str(path.relative_to(output)) for path in output.rglob("*.out")
    } == files.keys()
    for filename, width in files.items():
        if width == 0:
            assert (
                (output / filename).read_bytes()
                == (reference / filename).read_bytes()
                == b""
            )
            continue
        expected = np.loadtxt(reference / filename, ndmin=2)
        observed = np.loadtxt(output / filename, ndmin=2)
        assert (
            observed.shape
            == expected.shape
            == (3 if filename == "env.out" else 2, width)
        )
        np.testing.assert_allclose(observed, expected, rtol=5e-6, atol=1e-12)


def test_staged_explicit_record_groups_nodes_and_writes_time(tmp_path):
    script = tmp_path / "record.tcl"
    script.write_text(
        MODEL
        + """recorder Node -file disp.out -time -node 2 1 -dof 1 disp
record
record
analyze 2
"""
    )
    output = tmp_path / "native"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", script, "--output", output],
        check=True,
        capture_output=True,
    )
    np.testing.assert_allclose(
        np.loadtxt(output / "disp.out"),
        [[0, 0, 0], [0, 0, 0], [0.5, 1 / 6, 0], [1, 1 / 3, 0]],
        atol=1e-12,
    )


@pytest.mark.parametrize("flags", [[], ["--input-tcl"], ["--interactive-tcl"]])
def test_tcl_xml_recorder_reports_unsupported(tmp_path, flags):
    from xml.etree import ElementTree

    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "model.tcl"
    script.write_text(
        MODEL + "recorder Node -xml disp.xml -time -node 2 -dof 1 disp\nanalyze 1\n"
    )
    subprocess.run([pinned, script], cwd=tmp_path, capture_output=True, check=True)
    reference = ElementTree.parse(tmp_path / "disp.xml").getroot()
    assert reference.tag == "OpenSees"
    assert reference.find("Data") is not None

    output = tmp_path / "native"
    result = subprocess.run(
        [find_solver(ROOT), *flags, script, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "recorder: unsupported Tcl -xml recorder output" in result.stderr
    assert not (output / "disp.xml").exists()


def test_staged_envelope_retains_samples_after_analysis_failure(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "model.tcl"
    script.write_text("""\
model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
uniaxialMaterial ElasticPP 1 100 0.02
element zeroLength 1 1 2 -mat 1 -dir 1
pattern Plain 1 Linear {load 2 1}
constraints Plain
numberer Plain
system ProfileSPD
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 0.5
analysis Static
recorder EnvelopeNode -file envelope.out -node 2 -dof 1 -time disp
puts "STATUS [analyze 6]"
""")
    reference = subprocess.run(
        [pinned, script], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "STATUS -3" in reference.stdout + reference.stderr
    expected = np.loadtxt(tmp_path / "envelope.out", ndmin=2)
    assert expected.shape == (3, 2)

    output = tmp_path / "native"
    result = subprocess.run(
        [find_solver(ROOT), "--input-tcl", script, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "did not converge" in result.stderr
    np.testing.assert_allclose(
        np.loadtxt(output / "envelope.out", ndmin=2), expected, rtol=5e-6, atol=1e-12
    )
