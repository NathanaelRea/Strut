import subprocess
from pathlib import Path
from xml.etree import ElementTree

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
        (
            """node 3 0 200
element elasticBeamColumn 2 2 3 10 1000 1000 1
recorder Node -file nodes.out -node 2 99 1 2 -dof 1 disp
recorder Element -file elements.out -ele 2 99 1 2 localForce
recorder Element -file range.out -eleRange 1 3 localForce
""",
            {"nodes.out": 3, "elements.out": 18, "range.out": 12},
        ),
    ],
    ids=[
        "time-and-load",
        "paths-and-column-order",
        "missing-element",
        "empty-section",
        "multi-selection",
    ],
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


def _assert_xml_recorder(reference, actual, columns, expected_metadata):
    expected = ElementTree.parse(reference).getroot()
    result = ElementTree.parse(actual).getroot()
    assert result.tag == expected.tag == "OpenSees"

    def metadata(root):
        return [
            (node.tag, node.attrib, (node.text or "").strip())
            for node in root.iter()
            if node.tag != "Data"
        ]

    assert metadata(result) == metadata(expected)
    assert [
        node.text for node in result.findall(".//ResponseType")
    ] == expected_metadata
    rows = [line.split() for line in result.findtext("Data").strip().splitlines()]
    expected_rows = [
        line.split() for line in expected.findtext("Data").strip().splitlines()
    ]
    values = np.asarray(rows, dtype=float)
    assert values.shape == (2, columns)
    assert np.any(values != 0)
    np.testing.assert_allclose(
        values, np.asarray(expected_rows, dtype=float), rtol=1e-5, atol=1e-8
    )


@pytest.mark.parametrize("flags", [[], ["--input-tcl"], ["--interactive-tcl"]])
@pytest.mark.parametrize(
    "kind", ["node-and-beam", "shell", "truss", "force-beam-3d", "fiber-3d"]
)
def test_tcl_xml_recorder_matches_opensees(tmp_path, flags, kind):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    reference = tmp_path / "reference"
    reference.mkdir()
    script = reference / "model.tcl"
    if kind == "shell":
        model = """model Basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 1 0 0
node 3 1 1 0
node 4 0 1 0
fix 1 1 1 1 1 1 1
fix 4 1 1 1 1 1 1
nDMaterial ElasticIsotropic 1 1000 0.2
nDMaterial ElasticIsotropic 2 1500 0.25
section LayeredShell 11 4 1 0.01 2 0.04 2 0.04 1 0.01
element ASDShellQ4 1 1 2 3 4 11
pattern Plain 1 Linear {
    load 2 1 0 0.01 0 0 0
    load 3 1 0 0.01 0 0 0
}
system BandGeneral
numberer Plain
constraints Plain
algorithm Linear
integrator LoadControl 0.5
analysis Static
recorder Element -xml force.xml -ele 1 force
recorder Element -xml section.xml -time -ele 1 material 1 force
recorder Element -xml fiber.xml -precision 10 -ele 1 material 1 fiber 1 stress
recorder Element -xml inner.xml -precision 10 -ele 1 material 3 fiber 2 stress
recorder Element -file badPoint.out -time -ele 1 material 5 fiber 1 stress
recorder Element -file badFiber.out -time -ele 1 material 1 fiber 5 stress
"""
        files = {
            "force.xml": (24, [f"P{i}" for i in range(1, 25)]),
            "section.xml": (
                9,
                ["time", "Fxx", "Fyy", "Fxy", "Mxx", "Myy", "Mxy", "Vxz", "Vyz"],
            ),
            "fiber.xml": (5, ["UnknownStress"] * 5),
            "inner.xml": (5, ["UnknownStress"] * 5),
        }
    elif kind == "force-beam-3d":
        model = """model Basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1 1 1 1
section Elastic 1 1000 2 3 4 500 6
geomTransf Linear 1 0 0 1
element forceBeamColumn 1 1 2 1 Lobatto 1 4
pattern Plain 1 Linear {load 2 1 2 3 4 5 6}
system BandGeneral
numberer Plain
constraints Plain
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 0.5
analysis Static
recorder Element -xml force.xml -time -ele 1 force
recorder Element -xml local.xml -ele 1 localForce
recorder Element -xml basic.xml -ele 1 basicForce
recorder Element -xml deformation.xml -time -ele 1 basicDeformation
"""
        files = {
            "force.xml": (
                13,
                ["time"]
                + [
                    f"{c}_{i}"
                    for i in (1, 2)
                    for c in ("Px", "Py", "Pz", "Mx", "My", "Mz")
                ],
            ),
            "local.xml": (
                12,
                [
                    f"{c}_{i}"
                    for i in (1, 2)
                    for c in ("N", "Vy", "Vz", "T", "My", "Mz")
                ],
            ),
            "basic.xml": (6, ["N", "Mz_1", "Mz_2", "My_1", "My_2", "T"]),
            "deformation.xml": (
                7,
                [
                    "time",
                    "eps",
                    "thetaZ_1",
                    "thetaZ_2",
                    "thetaY_1",
                    "thetaY_2",
                    "thetaX",
                ],
            ),
        }
    elif kind == "fiber-3d":
        model = """model Basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1 1 1 1
uniaxialMaterial Steel02 1 50 20000 0.01
uniaxialMaterial Fatigue 2 1
uniaxialMaterial Elastic 3 40000
section Fiber 5 -GJ 500 {
    patch rect 2 3 2 -1 -1 1 1
    fiber 1.5 .3 .1 3
}
geomTransf Linear 1 0 0 1
element forceBeamColumn 1 1 2 1 Lobatto 5 3
pattern Plain 1 Linear {load 2 1 2 3 4 5 6}
system BandGeneral
numberer Plain
constraints Plain
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 0.5
analysis Static
analyze 1
recorder Element -xml section.xml -time -ele 1 section 1 forceAndDeformation
recorder Element -xml fiber.xml -time -ele 1 section 1 fiber 3 stressStrain
recorder Element -xml direct.xml -time -ele 1 section 1 fiber 0 stressStrain
"""
        files = {
            "section.xml": (
                9,
                ["time", "eps", "kappaZ", "kappaY", "theta", "P", "Mz", "My", "T"],
            ),
            "fiber.xml": (3, ["time", "sig11", "eps11"]),
            "direct.xml": (3, ["time", "sig11", "eps11"]),
        }
    elif kind == "truss":
        model = """model Basic -ndm 2 -ndf 2
node 1 0 0
node 2 2 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 1000
element truss 1 1 2 1 1
element corotTruss 2 1 2 2 1
pattern Plain 1 Linear {load 2 3 0}
system BandGeneral
numberer Plain
constraints Plain
algorithm Linear
integrator LoadControl 0.5
analysis Static
recorder Element -xml force.xml -ele 2 1 globalForce
recorder Element -xml basic.xml -time -ele 1 2 basicForce
recorder Element -xml deformation.xml -ele 2 1 deformation
"""
        files = {
            "force.xml": (8, ["P1_1", "P1_2", "P2_1", "P2_2"] * 2),
            "basic.xml": (3, ["time", "N", "N"]),
            "deformation.xml": (2, ["U", "U"]),
        }
    else:
        model = MODEL + (
            "recorder Node -xml disp.xml -precision 10 -time -node 2 1 -dof 1 2 disp\n"
            "recorder Node -xml reactions.xml -time -node 2 1 -dof 1 2 reaction\n"
            "recorder Element -xml force.xml -ele 1 globalForce\n"
        )
        files = {
            "disp.xml": (5, ["time", "D1", "D2", "D1", "D2"]),
            "reactions.xml": (5, ["time", "R1", "R2", "R1", "R2"]),
            "force.xml": (6, ["Px_1", "Py_1", "Mz_1", "Px_2", "Py_2", "Mz_2"]),
        }
    script.write_text(model + 'if {[analyze 2] != 0} {error "analysis failed"}\n')
    subprocess.run([pinned, script], cwd=reference, capture_output=True, check=True)
    output = tmp_path / "native"
    subprocess.run(
        [find_solver(ROOT), *flags, script, "--output", output],
        cwd=reference,
        capture_output=True,
        text=True,
        check=True,
    )
    for path, (columns, metadata) in files.items():
        _assert_xml_recorder(reference / path, output / path, columns, metadata)
    if kind == "shell":
        for filename in ("badPoint.out", "badFiber.out"):
            expected = np.loadtxt(reference / filename, ndmin=2)
            np.testing.assert_array_equal(expected, [[0.5], [1.0]])
            np.testing.assert_array_equal(
                np.loadtxt(output / filename, ndmin=2), expected
            )


@pytest.mark.parametrize("selection", ["", "-dof 0", "-dof 4"])
def test_tcl_xml_rejects_unsupported_node_dofs(tmp_path, selection):
    script = tmp_path / "model.tcl"
    script.write_text(
        MODEL + f"recorder Node -xml node.xml -node 2 {selection} disp\nanalyze 1\n"
    )
    output = tmp_path / "native"
    result = subprocess.run(
        [find_solver(ROOT), "--input-tcl", script, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode > 0
    assert "recorder: unsupported Tcl -xml node recorder" in result.stderr
    assert not (output / "node.xml").exists()


@pytest.mark.parametrize("flags", [[], ["--input-tcl"], ["--interactive-tcl"]])
def test_tcl_xml_rejects_unsupported_response(tmp_path, flags):
    script = tmp_path / "model.tcl"
    script.write_text(
        MODEL + "recorder Element -xml section.xml -ele 1 section 1 force\nanalyze 1\n"
    )
    output = tmp_path / "native"
    result = subprocess.run(
        [find_solver(ROOT), *flags, script, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "recorder: unsupported Tcl -xml recorder" in result.stderr
    assert not (output / "section.xml").exists()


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
