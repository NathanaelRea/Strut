import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_auto_reaction_recorder_sums_overlapping_groups(tmp_path, mode):
    script = tmp_path / "auto-reaction.tcl"
    script.write_text(
        """\
model basic -ndm 1 -ndf 1
foreach n {1 2 3 4} {node $n 0}
fix 1 1
uniaxialMaterial Elastic 1 100
foreach n {2 3 4} {element zeroLength $n 1 $n -mat 1 -dir 1}
equalDOF 2 3 1
equalDOF 2 4 1
recorder Node -file reactions.out -time -node 4 1 2 3 -dof 1 reaction
timeSeries Linear 1
pattern Plain 1 1 {load 3 10; load 4 20}
constraints Auto -userPenalty 300
numberer Plain
system FullGeneral
algorithm Newton
integrator LoadControl 0.5
analysis Static
if {[analyze 2] != 0} {error "Auto analysis failed"}
"""
    )
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", "."],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )
    # Each spring is 100, and each equalDOF contributes a penalty of 300.
    # Subtract both penalty reactions at node 2, which belongs to both groups.
    expected = [[0.5, -4.125, -15, 4.5, -0.375], [1, -8.25, -30, 9, -0.75]]
    np.testing.assert_allclose(np.loadtxt(tmp_path / "reactions.out"), expected)


@pytest.mark.parametrize(
    ("options", "weight", "u2", "u3"),
    [
        ("", 1e5, 0.022705599200762754, 0.02273738703964382),
        (
            "-verbose -autoPenalty 1.5",
            10**3.5,
            0.022061342764134934,
            0.02303804004340371,
        ),
        ("-userPenalty 733", 733, 0.0201086360144848, 0.023949303193240425),
        ("-UserPenalty -733", -733, 0.026130044203621843, 0.021139312704976473),
    ],
)
def test_loaded_auto_constraint_uses_local_initial_stiffness(
    tmp_path, options, weight, u2, u3
):
    script = tmp_path / "auto.tcl"
    script.write_text(
        """\
model basic -ndm 1 -ndf 1
foreach n {1 2 3 4} {node $n 0}
fix 1 1
uniaxialMaterial Elastic 1 140
uniaxialMaterial Elastic 2 300
uniaxialMaterial Elastic 3 140000
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 3 -mat 2 -dir 1
element zeroLength 3 1 4 -mat 3 -dir 1
equalDOF 2 3 1
timeSeries Linear 1
pattern Plain 1 1 {load 3 10}
constraints Auto %s
numberer Plain
system FullGeneral
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0 || [systemSize] != 3 || [lindex [nodeDOFs 2] 0] != 0
    || [lindex [nodeDOFs 3] 0] != 1 || abs([nodeDisp 1 1]) > 1e-14
    || abs([nodeDisp 2 1] - (%s)) > 1e-11 || abs([nodeDisp 3 1] - (%s)) > 1e-11} {
    error "incorrect Auto displacement or numbering"
}
set matrix [printA -ret]
if {[llength $matrix] != 9 || abs([lindex $matrix 1] + (%s)) > 1e-6
    || abs([lindex $matrix 8] - 140000) > 1e-8} {error "incorrect Auto penalty tangent"}
reactions
if {abs([nodeReaction 1 1] + 10) > 1e-10} {error "incorrect Auto support reaction"}
"""
        % (options, u2, u3, weight),
        encoding="utf-8",
    )
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "out",
        ],
        check=True,
    )


def test_auto_eliminates_load_pattern_support_displacement(tmp_path):
    script = tmp_path / "auto-sp.tcl"
    script.write_text(
        """\
model basic -ndm 1 -ndf 1
foreach n {1 2 3} {node $n 0}
fix 1 1
uniaxialMaterial Elastic 1 140
uniaxialMaterial Elastic 2 300
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 3 -mat 2 -dir 1
equalDOF 2 3 1
timeSeries Linear 1
pattern Plain 1 1 {sp 2 1 .02; load 3 10}
constraints Auto
numberer Plain
system FullGeneral
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0 || [systemSize] != 1
    || abs([nodeDisp 2 1] - .02) > 1e-12
    || abs([nodeDisp 3 1] - .02003988035892323) > 1e-12} {
    error "incorrect Auto prescribed displacement"
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "out",
        ],
        check=True,
    )


def test_auto_penalty_follows_analysis_lifetime(tmp_path):
    script = tmp_path / "auto-lifetime.tcl"
    script.write_text(
        """\
model basic -ndm 1 -ndf 1
foreach n {1 2 3} {node $n 0}
fix 1 1
uniaxialMaterial Elastic 1 140
uniaxialMaterial Elastic 2 300
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 3 -mat 2 -dir 1
equalDOF 2 3 1
timeSeries Linear 1
pattern Plain 1 1 {load 3 10}
proc startAnalysis {penalty} {
    constraints Auto -userPenalty $penalty
    numberer Plain
    system FullGeneral
    algorithm Newton
    integrator LoadControl 1
    analysis Static
}
proc checkStep {penalty load} {
    if {[analyze 1] != 0 || [systemSize] != 2} {error "incorrect Auto lifecycle solve"}
    set expected [expr {$load * (140 + $penalty) / (42000 + 440.0 * $penalty)}]
    if {abs([nodeDisp 3 1] - $expected) > 1e-12
        || abs([lindex [printA -ret] 1] + $penalty) > 1e-10} {
        error "incorrect Auto lifecycle coefficient"
    }
}
startAnalysis 733
checkStep 733 10
constraints Auto -userPenalty 1200
checkStep 733 20
wipeAnalysis
startAnalysis 3000
checkStep 3000 30
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "out",
        ],
        check=True,
    )
