"""Compare recorder and environment commands against batch conversion."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from report_native_tcl import (
    ROOT,
    assert_case_input_matches,
    staged_case,
    trace_blockers,
)
from solver_runner import find_solver

MODEL = """
model basic -ndm 2 -ndf 2
node 2 1 0
node 1 0 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 0}
integrator LoadControl 0.25
analysis Static
"""


@pytest.mark.parametrize(
    "commands",
    [
        "recorder Node -file folder/disp.txt -node all -dof 1 disp",
        "recorder Node -nodeRange 2 1 -file vel -time -dT 0.5 -dof 1 vel",
        "recorder Node -file accel.out -node 2 81 -timeSeries 1 -dof 1 accel",
        "recorder Node -xml reaction.xml -node 1 -dof 1 -precision 6 -closeOnWrite reaction",
        'recorder Node -file eigen.out -node 2 -dof 1 "eigen 1"',
        "recorder EnvelopeNode -file env.out -nodes 2 1 -load -dof 1 disp",
        "recorder EnvelopeNode -file env.out -node 2 -dof 1 -dT 0.1 -timeSeries 1 accel",
        "recorder Drift -file drift.out -iNode 1 -jNode 2 -dof 1 -perpDirn 1",
        "recorder Element -file ele.out -eleRange 1 2 -dof 1 -dT 0.5 globalForces",
        "recorder Element -file ele.out -ele 1 localForce",
        "recorder Element -file ele.out -ele 1 basicForces",
        "recorder Element -file ele.out -ele 1 axialForce",
        "recorder Element -file ele.out -ele 1 material stress",
        "recorder Element -file ele.out -ele 1 basicDeformations",
        "recorder Element -file fiber.out -ele 1 section 1 fiber 0 0 stressStrain",
        "recorder Element -file rotation.out -ele 1 plasticRotation",
        "recorder EnvelopeElement -file env.out -ele 1 -dT 0.1 force",
        "recorder EnvelopeElement -file env.out -ele 1 localForce",
        """
if {[getNodeTags] ne {1 2}} {error "node tags"}
if {[lindex [nodeBounds] 3] != 1.0} {error "node bounds"}
if {[getTime] != 0.0} {error "initial time"}
file mkdir Data
puts stdout [format "%.2f" [getTime]]
print -node 2
exit
display 1 2 3
if {[recorder display title 0 0 200 200] ne ""} {error "display recorder result"}
if {[recorder Node -file disp.out -node 2 -dof 1 disp] != 0} {error "first recorder tag"}
""",
    ],
)
def test_tcl_recorder_environment_input(tmp_path, commands):
    entry = tmp_path / "input.tcl"
    entry.write_text(
        MODEL + commands + '\nanalyze 4\nif {[getTime] != 1.0} {error "final time"}\n'
    )
    dump = tmp_path / "native.txt"
    solver = find_solver(ROOT)
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    "name",
    [
        "strut_parity_elem_zero_length_nd_material_2d",
        "strut_parity_elem_zero_length_nd_material_3d",
        "strut_parity_geo_asd_concrete_3d_brick",
        "strut_parity_geo_asd_concrete_3d_implex",
    ],
)
def test_native_material_recorder_input(tmp_path, name):
    manifest = ROOT / "tests" / "validation" / name / "direct_tcl_case.json"
    entry = staged_case(manifest, tmp_path / "bundle")
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        (
            "recorder Node -binary disp.out -node 2 -dof 1 disp",
            "Node recorder flag -binary",
        ),
        (
            "recorder Node -file disp.out -node 2 -dof 1 incrDisp",
            "Node recorder response incrDisp",
        ),
        (
            "geomTransf Linear 1 -jntOffset 0 0 0 0",
            "geomTransf -jntOffset in positional orientation",
        ),
    ],
)
def test_tcl_recorder_unsupported_forms(tmp_path, command, reason):
    entry = tmp_path / "input.tcl"
    entry.write_text(MODEL + command + "\nanalyze 4\n")
    proc = subprocess.run(
        [
            find_solver(ROOT),
            "--input-tcl",
            entry,
            "--dump-case-input",
            tmp_path / "native.txt",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 78
    assert reason in proc.stderr


def test_report_traces_nested_and_later_blockers(tmp_path):
    entry = tmp_path / "input.tcl"
    entry.write_text(
        MODEL + "if {1} {updateMaterialStage -material 1 -stage 1}\n"
        "load 2 1 0\n"
        "recorder Node -file disp.out -node 2 -dof 1 incrDisp\n"
        "recorder Node -binary disp.out -node 2 -dof 1 disp\nanalyze 4\n"
    )
    blockers, stopped = trace_blockers(
        find_solver(ROOT), entry, tmp_path / "native.txt"
    )
    assert stopped == ""
    assert blockers == [
        "updateMaterialStage: unsupported material for updateMaterialStage",
        "recorder: unsupported Node recorder response incrDisp",
        "recorder: unsupported Node recorder flag -binary",
    ]


@pytest.mark.parametrize(
    "response", ["section 1 force", "section 1 deformation", "basicForces"]
)
def test_tcl_beam_recorder_with_ignored_joint_offsets(tmp_path, response):
    entry = tmp_path / "input.tcl"
    helper = tmp_path / "beam.tcl"
    helper.write_text(
        """
model basic -ndm 3
node 1 0 0 0
node 2 1 0 0
fix 1 1 1 1 1 1 1
geomTransf Linear 1 0 0 1 -jntOffset 0 0 0 0 0.25 0
element elasticBeamColumn 1 1 2 2 10000 4000 0.5 0.3 0.5 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 0 1 0 0 0 0}
integrator LoadControl 1
analysis Static
"""
    )
    entry.write_text(
        f"source beam.tcl\nrecorder Element -file beam.out -ele 1 {response}\nanalyze 1\n"
    )
    dump = tmp_path / "native.txt"
    solver = find_solver(ROOT)
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


def test_staged_entry_reads_and_writes_a_sibling_motion_directory(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    motions = tmp_path / "motions"
    motions.mkdir()
    (motions / "samples.txt").write_text("0 1 0\n")
    source = scripts / "source.tcl"
    source.write_text(
        MODEL
        + """
set input [open ../motions/samples.txt r]
set output [open ../motions/generated.txt w]
puts $output [read $input]
close $input
close $output
timeSeries Path 2 -dt .1 -filePath ../motions/generated.txt
analyze 4
"""
    )
    entry = scripts / "__strut_source_entry.tcl"
    entry.write_text("source source.tcl\n")
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    oracle = tmp_path / "equivalent.tcl"
    oracle.write_text(source.read_text().replace("../motions/", "motions/"))
    assert_case_input_matches(solver, oracle, dump)


def test_force_beam_section_fiber_recorder_input(tmp_path):
    entry = tmp_path / "input.tcl"
    entry.write_text("""model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 1 0 0
fix 1 1 1 1 1 1 1
uniaxialMaterial Elastic 1 1000
uniaxialMaterial Elastic 2 2000
section Fiber 1 -GJ 1000 {
    fiber -1 -1 1 1
    fiber  1  1 1 1
    fiber -1  1 1 2
    fiber  1 -1 1 2
}
geomTransf Linear 1 0 0 1
element nonlinearBeamColumn 1 1 2 3 1 1
recorder Element -file fiber.out -time -dT .1 -ele 1 section 1 fiber -1 -1 1 stressStrain
timeSeries Linear 1
pattern Plain 1 1 {load 2 3 0 0 0 0 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 10
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
""")
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


def test_tri6n_integration_point_recorder_input(tmp_path):
    manifest = (
        ROOT / "tests/validation/strut_parity_elem_tri6n_cyclic/direct_tcl_case.json"
    )
    entry = staged_case(manifest, tmp_path / "bundle")
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)
