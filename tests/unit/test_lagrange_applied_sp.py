import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def run_live(tmp_path, script_text):
    script = tmp_path / "lagrange-sp.tcl"
    script.write_text(script_text, encoding="utf-8")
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


@pytest.mark.parametrize("numberer", ["Plain", "RCM"])
@pytest.mark.parametrize("analysis", ["Static", "Transient"])
def test_lagrange_pattern_sp(tmp_path, analysis, numberer):
    tangent = 940 if analysis == "Transient" else 140
    matrix = [140, -140, 7, 0, -140, tangent, 0, 7, 7, 0, 0, 0, 0, 7, 0, 0]
    if numberer == "RCM":
        order = (3, 2, 1, 0)
        matrix = [matrix[i * 4 + j] for i in order for j in order]
    run_live(
        tmp_path,
        """\
model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
mass 2 2
uniaxialMaterial Elastic 1 140
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Path 1 -dt .1 -values {0 1 .25 -1 .75 0}
pattern Plain 1 1 {sp 2 1 .04}
constraints Lagrange 7 11
numberer %s
system FullGeneral
algorithm Newton
test NormDispIncr 1e-13 12
%s
analysis %s
foreach target {.04 .01 -.04 .03} {
    set status [%s]
    reactions
    if {$status != 0 || abs([nodeDisp 2 1] - $target) > 1e-12
        || abs([eleForce 1 2] - 140 * $target) > 1e-10
        || abs([nodeReaction 1 1] + 140 * $target) > 1e-10} {
        error "incorrect Lagrange prescribed response"
    }
}
if {[systemSize] != 4 || [lindex [nodeDOFs 1] 0] != %s
    || [lindex [nodeDOFs 2] 0] != %s} {error "incorrect prescription numbering"}
set values [printA -ret]
if {[llength $values] != 16} {error "incorrect prescription matrix size"}
foreach actual $values expected {%s} {
    if {abs($actual - $expected) > 1e-9} {error "incorrect prescription tangent"}
}
"""
        % (
            numberer,
            "integrator Newmark .5 .25"
            if analysis == "Transient"
            else "integrator LoadControl .1",
            analysis,
            "analyze 1 .1" if analysis == "Transient" else "analyze 1",
            3 if numberer == "RCM" else 0,
            2 if numberer == "RCM" else 1,
            " ".join(map(str, matrix)),
        ),
    )


def test_lagrange_coefficients_follow_analysis_lifetime(tmp_path):
    run_live(
        tmp_path,
        """\
model basic -ndm 1 -ndf 1
foreach n {1 2 3} {node $n 0}
fix 1 1
uniaxialMaterial Elastic 1 100
element zeroLength 1 1 2 -mat 1 -dir 1
element zeroLength 2 1 3 -mat 1 -dir 1
equalDOF 2 3 1
timeSeries Linear 1
pattern Plain 1 1 {load 3 10}
proc setAnalysis {sp mp} {
    constraints Lagrange $sp $mp
    numberer Plain
    system FullGeneral
    algorithm Newton
    integrator LoadControl 1
    analysis Static
}
proc checkStep {sp mp expected} {
    if {[analyze 1] != 0} {error "incorrect Lagrange solve"}
    set a [printA -ret]
    if {abs([lindex $a 3] - $sp) > 1e-10 || abs([lindex $a 9] - $mp) > 1e-10
        || abs([nodeDisp 3 1] - $expected) > 1e-12} {
        error "incorrect Lagrange coefficient or response"
    }
}
setAnalysis 10 20
checkStep 10 20 .05
constraints Lagrange -30 60
checkStep 10 20 .10
analysis Static
checkStep 10 20 .15
wipeAnalysis
setAnalysis -40 70
checkStep -40 70 .20
""",
    )
