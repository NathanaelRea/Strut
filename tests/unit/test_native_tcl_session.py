import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
TRUSS = """model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100.0
element truss 1 1 2 1.0 1
timeSeries Linear 1
pattern Plain 1 1 { load 2 20.0 0.0 }
recorder Node -file disp.out -time -node 2 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 4
algorithm Newton
integrator LoadControl 0.25
analysis Static
"""
LOOP = """for {set i 0} {$i < 3} {incr i} {
    if {[analyze 1] != 0} { error "analysis failed" }
    if {[nodeDisp 2 1] <= 0.0} { error "missing displacement" }
    eleResponse 1 axialForce
}
"""
BEAM = """\
model basic -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 1.0 100.0 1.0 1
timeSeries Linear 1
pattern Plain 1 1 { load 2 0.0 -20.0 0.0 }
recorder Node -file disp.out -time -node 2 -dof 2 disp
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 4
algorithm Newton
integrator LoadControl 0.25
analysis Static
for {set i 0} {$i < 3} {incr i} {
    if {[analyze 1] != 0} { error "beam analysis failed" }
    if {[nodeDisp 2 2] >= 0.0} { error "missing beam displacement" }
    eleResponse 1 basicDeformation
    eleResponse 1 localForce
}
"""
FIBER_BEAM = BEAM.replace(
    "element elasticBeamColumn 1 1 2 1.0 100.0 1.0 1",
    """uniaxialMaterial Elastic 1 100
section Fiber 1 {fiber -1 0 .5 1; fiber 1 0 .5 1}
element forceBeamColumn 1 1 2 1 Lobatto 1 3
recorder Element -file stress.out -time -ele 1 section 1 fiber -1 0 1 stressStrain""",
)
HINGE_BEAM_3D = """\
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 4 0 0
fix 1 1 1 1 1 1 1
section Elastic 1 200 2 3 4 100 5
geomTransf Linear 1 0 0 1
element beamWithHinges 1 1 2 1 .25 1 .5 200 2 3 4 100 5 1 -mass 4 -iter 10 1e-10
pattern Plain 1 Linear {load 2 10 -20 5 2 0 0}
recorder Node -file disp.out -time -node 2 -dof 1 2 3 disp
recorder Element -file force.out -time -ele 1 localForce
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 4
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 2] != 0} {error "3D beam analysis failed"}
"""
NEWMARK = TRUSS.replace(
    "recorder Node -file disp.out -time -node 2 -dof 1 disp",
    """mass 2 1.0 0.0
recorder Node -file disp.out -time -node 2 -dof 1 disp
recorder Node -file vel.out -time -node 2 -dof 1 vel
recorder Node -file accel.out -time -node 2 -dof 1 accel""",
).replace(
    "integrator LoadControl 0.25\nanalysis Static",
    "rayleigh 0.1 0.0 0.0 0.0\nintegrator Newmark 0.5 0.25\nanalysis Transient",
)
TRANSIENT_LOOP = """\
for {set i 0} {$i < 4} {incr i} {
    if {[analyze 1 0.01] != 0} { error "Newmark step failed" }
    nodeDisp 2 1
    nodeVel 2 1
    nodeAccel 2 1
    getTime
}
"""
DISPLACEMENT_CONTROL = BEAM.replace(
    "integrator LoadControl 0.25", "integrator DisplacementControl 2 2 -0.01"
)
LIVE_READ = """\
analyze 1
set fd [open disp.out]
set rows [read $fd]
if {[llength $rows] != 1 || [lindex $rows 0] != [nodeDisp 2 1]} {
    error "the first recorder read did not see the committed step"
}
analyze 1
set rows [read $fd]
if {[llength $rows] != 1 || [lindex $rows 0] != [nodeDisp 2 1]} {
    error "the open channel did not see the next committed step"
}
close $fd
"""
RENAMED = "rename model original_model\n" + TRUSS.replace(
    "model basic", "original_model basic", 1
)
MODAL = (
    TRUSS.replace(
        "recorder Node -file disp.out -time -node 2 -dof 1 disp",
        "mass 2 2.0 0.0\nrecorder Node -file modal.out -node 2 -dof 1 eigen 0",
    )
    + """\
analyze 1
set lambda [eigen 1]
if {abs($lambda - 50.0) > 1e-12} { error "unexpected truss eigenvalue" }
set vector [nodeEigenvector 2 1 1]
if {abs($vector) < 0.5} { error "missing mode shape" }
record
analyze 1
"""
)
INITIAL_MODAL = (
    TRUSS
    + """\
set lambda [eigen -standard 1]
if {abs($lambda - 100.0) > 1e-12} { error "unexpected initial truss eigenvalue" }
analyze 1
nodeDisp 2 1
"""
)
INITIAL_PLANAR_MODAL = (
    TRUSS.replace("node 2 1.0 0.0", "node 2 1.0 0.0 -mass 2.0 0.0")
    + """\
set lambda [eigen 1]
if {abs($lambda - 50.0) > 1e-12} { error "unexpected planar generalized eigenvalue" }
analyze 1
nodeDisp 2 1
"""
)
PATTERN_CHANGE = """\
analyze 1
loadConst -time 0.0
pattern Plain 2 Linear { load 2 10.0 0.0 }
recorder Node -file later.out -node 2 -dof 1 disp
analyze 1
nodeDisp 2 1
getTime
"""
PATTERN_REMOVAL = """\
analyze 1
remove loadPattern 1
pattern Plain 2 Linear { load 2 10.0 0.0 }
analyze 1
nodeDisp 2 1
getTime
"""
GENERATED_MOTION = NEWMARK.replace(
    "timeSeries Linear 1\npattern Plain 1 1 { load 2 20.0 0.0 }",
    """set signal [open motion.txt w]
foreach point {0.0 0.5 1.0 -0.5 0.0} { puts $signal $point }
close $signal
timeSeries Path 1 -dt 0.01 -filePath motion.txt
pattern UniformExcitation 1 1 -accel 1""",
)
REMOVE_TOPOLOGY = (
    BEAM.split("for {set i", 1)[0].replace(
        "element elasticBeamColumn 1 1 2 1.0 100.0 1.0 1",
        """element elasticBeamColumn 1 1 2 1.0 100.0 1.0 1
element elasticBeamColumn 2 1 2 1.0 100.0 1.0 1""",
    )
    + """\
analyze 1
remove element 2
analyze 1
nodeDisp 2 2
"""
)
FALLBACK = """test NormDispIncr 1e-12 1
if {[analyze 1] != 0} {
    algorithm Newton
    test NormDispIncr 1e-12 5
    if {[analyze 1] != 0} { error "retry failed" }
}
nodeDisp 2 1
eleResponse 1 axialForce
getTime
"""


@pytest.fixture(scope="module")
def driver():
    return find_solver(ROOT)


@pytest.mark.parametrize(
    "script",
    [
        TRUSS + LOOP,
        TRUSS.replace(
            "element truss 1 1 2 1.0 1",
            """section Fiber 2 { patch rect 1 1 1 -0.5 -0.5 0.5 0.5 }
element truss 1 1 2 2""",
        )
        + LOOP,
        BEAM,
        FIBER_BEAM,
        HINGE_BEAM_3D,
        NEWMARK + TRANSIENT_LOOP,
        DISPLACEMENT_CONTROL,
        TRUSS + LIVE_READ,
        TRUSS + "initialize\nanalyze 1\nrecord\nanalyze 1\n",
        RENAMED + LOOP,
        MODAL,
        INITIAL_MODAL,
        INITIAL_PLANAR_MODAL,
        TRUSS + PATTERN_CHANGE,
        TRUSS + PATTERN_REMOVAL,
        GENERATED_MOTION + TRANSIENT_LOOP,
        TRUSS + FALLBACK,
        "wipe\n" + TRUSS + LOOP + "wipe\n" + TRUSS.replace("20.0", "10.0") + LOOP,
    ],
    ids=[
        "truss-loop",
        "fiber-section-truss",
        "beam-loop",
        "force-beam-fiber-recorder",
        "3d-elastic-hinge-beam",
        "newmark-loop",
        "displacement-control",
        "live-recorder-read",
        "explicit-static-record",
        "renamed-builder-command",
        "modal-recorder",
        "initial-standard-eigen",
        "initial-planar-generalized-eigen",
        "pattern-and-recorder-change",
        "pattern-removal",
        "generated-ground-motion",
        "failed-step-retry",
        "wipe-rebuild",
    ],
)
def test_native_interactive_tcl_matches_python(driver, tmp_path, script):
    source_dir = tmp_path / "script"
    source_dir.mkdir()
    source = source_dir / "case.tcl"
    source.write_text(script)
    native = tmp_path / "native"
    oracle = tmp_path / "oracle"
    subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            native,
            "--replay-mode",
            "live",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/run_strut_case.py",
            "--interactive-tcl",
            source,
            "--replay-mode",
            "live",
            "--output",
            oracle,
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "STRUT_TCL_SESSION": "required",
            "STRUT_TCL_FRONTEND": "python",
        },
        check=True,
    )
    expected = json.loads((oracle / ".direct_tcl_recorders.json").read_text())
    actual = json.loads((native / ".direct_tcl_recorders.json").read_text())
    assert actual == expected
    for name in expected:
        assert (native / name).read_bytes() == (oracle / name).read_bytes(), name


@pytest.mark.parametrize(
    ("mass_flag", "solver_option", "expected"),
    [
        ("-lMass", "-fullGenLapack", [1.44, 8.0]),
        ("-cMass", "", [2.995246116900908, 12.0]),
        ("-cMass", "-UmfPack", [2.995246116900908, 12.0]),
        ("-cMass", "-SuperLU", [2.995246116900908, 12.0]),
        ("-cMass", "-ProfileSPD", [2.995246116900908, 12.0]),
        ("-cMass", "-fullGenLapack", [2.995246116900906, 12.0, 290.7647538830987]),
    ],
)
def test_initial_planar_element_mass_eigen(
    driver, tmp_path, mass_flag, solver_option, expected
):
    source = tmp_path / "case.tcl"
    source.write_text(
        f"""model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 3 4
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 200 3 1 -mass 4 {mass_flag}
puts [eigen {solver_option} {len(expected)}]
"""
    )
    result = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            tmp_path / "native",
            "--replay-mode",
            "live",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert [float(value) for value in result.stdout.split()] == pytest.approx(
        expected, rel=1e-10
    )


def test_interactive_beam_basic_deformation(driver, tmp_path):
    source = tmp_path / "case.tcl"
    script = BEAM.replace(
        "    eleResponse 1 basicDeformation\n    eleResponse 1 localForce",
        """    lassign [eleResponse 1 basicDeformation] axial first second
    set expectedFirst [expr {($i + 1) / 60.0}]
    set expectedSecond [expr {-($i + 1) / 120.0}]
    if {abs($axial) > 1e-12 || abs($first - $expectedFirst) > 1e-12
        || abs($second - $expectedSecond) > 1e-12} {
        error "unexpected beam deformation: $axial $first $second"
    }""",
    )
    source.write_text(script)
    subprocess.run(
        [driver, "--interactive-tcl", source, "--output", tmp_path / "native"],
        check=True,
    )


@pytest.mark.parametrize(
    ("script", "recorder", "batch_recorder"),
    [
        ("pressure_dependent_elastic_brick.tcl", "disp.out", "disp_node5.out"),
        ("sspquadup_cyclic.tcl", "strain.out", "strain_ele1.out"),
    ],
)
def test_interactive_staged_parameters(
    driver, tmp_path, script, recorder, batch_recorder
):
    fixture = ROOT / "tests/fixtures/strut_parity_geo" / script
    source = tmp_path / script
    source.write_text(
        fixture.read_text().replace("updateMaterialStage -material 1 -stage 1\n", "")
    )
    output = tmp_path / "native"
    subprocess.run(
        [driver, "--interactive-tcl", source, "--output", output],
        check=True,
    )
    oracle = tmp_path / "python"
    subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/run_strut_case.py",
            "--input-tcl",
            source,
            "--output",
            oracle,
        ],
        cwd=ROOT,
        env={**os.environ, "STRUT_TCL_FRONTEND": "python"},
        check=True,
    )
    actual = [float(value) for value in (output / recorder).read_text().split()]
    expected = [float(value) for value in (oracle / batch_recorder).read_text().split()]
    assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_unported_replay_falls_back(driver, tmp_path):
    proc = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            tmp_path / "unused.tcl",
            "--output",
            tmp_path / "output",
            "--replay-mode",
            "invalid",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 78
    assert proc.stderr == "native Tcl fallback: replay mode invalid\n"


def test_unported_elastic_beam_section_response_falls_back(driver, tmp_path):
    source = tmp_path / "beam.tcl"
    source.write_text(BEAM + "\neleResponse 1 section 1 force\n")
    run = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            tmp_path / "output",
            "--replay-mode",
            "live",
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 78
    assert run.stderr == (
        "native Tcl fallback: eleResponse: unsupported eleResponse section for elasticBeamColumn2d\n"
    )


def test_wrapper_replays_native_fallback(tmp_path):
    script_dir = tmp_path / "script"
    script_dir.mkdir()
    source = script_dir / "truss.tcl"
    (script_dir / "diagnostic.log").write_text("original\n")
    source.write_text(TRUSS + "file delete -force diagnostic.log\nanalyze 1\n")
    proc = subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/run_strut_case.py",
            "--interactive-tcl",
            source,
            "--replay-mode",
            "domains",
            "--output",
            tmp_path / "out",
        ],
        cwd=ROOT,
        env={**os.environ, "STRUT_TCL_FRONTEND": "native"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "unsupported file delete of a source fixture" in proc.stderr
    assert "Strut Tcl frontend: Python" in proc.stderr
    assert (tmp_path / "out/__strut_domains/1/disp.out").is_file()


def test_topology_removal_after_analysis_falls_back(driver, tmp_path):
    source = tmp_path / "remove.tcl"
    source.write_text(REMOVE_TOPOLOGY)
    run = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            tmp_path / "out",
            "--replay-mode",
            "live",
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 78
    assert run.stderr == (
        "native Tcl fallback: remove: unsupported remove element requires a new domain after analyze\n"
    )


def test_native_interactive_cleans_its_working_directory(driver, tmp_path):
    source = tmp_path / "generated-motion.tcl"
    source.write_text(GENERATED_MOTION + TRANSIENT_LOOP)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    output = tmp_path / "out"
    subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            output,
            "--replay-mode",
            "live",
        ],
        env={**os.environ, "TMPDIR": str(scratch)},
        check=True,
    )
    assert not list(scratch.iterdir())
    assert not (output / ".strut-session").exists()
