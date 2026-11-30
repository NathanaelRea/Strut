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
        BEAM,
        NEWMARK + TRANSIENT_LOOP,
        DISPLACEMENT_CONTROL,
        TRUSS + FALLBACK,
        "wipe\n" + TRUSS + LOOP + "wipe\n" + TRUSS.replace("20.0", "10.0") + LOOP,
    ],
    ids=[
        "truss-loop",
        "beam-loop",
        "newmark-loop",
        "displacement-control",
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


def test_unported_replay_falls_back(driver, tmp_path):
    proc = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            tmp_path / "unused.tcl",
            "--output",
            tmp_path / "output",
            "--replay-mode",
            "domains",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 78
    assert proc.stderr == "native Tcl fallback: replay mode domains\n"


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
    source.write_text(TRUSS + "analyze 1\n")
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
    assert "native Tcl fallback: replay mode domains" in proc.stderr
    assert "Strut Tcl frontend: Python" in proc.stderr
    assert (tmp_path / "out/__strut_domains/1/disp.out").is_file()
