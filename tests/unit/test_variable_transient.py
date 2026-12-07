import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]

MODEL = """\
model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
mass 2 1.25
uniaxialMaterial Steel01 1 .2 100 .08
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Linear 1 -factor 20
pattern Plain 1 1 {load 2 1}
constraints Plain
numberer Plain
system FullGeneral
integrator Newmark .5 .25
"""

OVERSHOOT = """\
test NormDispIncr 1e-12 20
algorithm Newton
analysis VariableTransient -noWarnings
set status [analyze 5 .023 .002 .041 4]
if {$status != 0 || abs([getTime] - .146) > 1e-12 || [testIter] != 2
    || abs([nodeDisp 2 1] - .008003656272254862) > 1e-10} {
    error "adaptive growth changed"
}
set status [analyze 2 .015 .002 .028 3]
if {$status != 0 || abs([getTime] - .1835) > 1e-12
    || abs([nodeDisp 2 1] - .01554018112094598) > 1e-10} {
    error "second adaptive call changed"
}
"""

CUTBACK = """\
test NormDispIncr 1e-4 1
algorithm Newton
analysis TransientWithVariableTimeStep
set status [analyze 5 .023 .002 .041 1]
if {$status != -3 || abs([getTime] - .080125) > 1e-12 || [testIter] != 2
    || abs([nodeDisp 2 1] - .0013512369398540544) > 1e-10} {
    error "minimum-step failure changed"
}
test NormDispIncr 1e-12 20
set status [analyze 2 .015 .002 .028 3]
if {$status != 0 || abs([getTime] - .110125) > 1e-12
    || abs([nodeDisp 2 1] - .003417691269972741) > 1e-10} {
    error "retry after terminal failure changed"
}
"""

LINEAR = """\
test NormDispIncr 1e-12 20
algorithm Linear
analysis VariableTimeStepTransient
set status [analyze 2 .023 .002 .1 1]
if {$status != 0 || abs([getTime] - .123) > 1e-12 || [testIter] != 0
    || abs([nodeDisp 2 1] - .005247746838449207) > 1e-10} {
    error "linear adaptive analysis changed"
}
"""


@pytest.mark.parametrize(
    "analysis", [OVERSHOOT, CUTBACK, LINEAR], ids=["grow", "cutback", "linear"]
)
def test_variable_transient_live(tmp_path, analysis):
    script = tmp_path / "adaptive.tcl"
    script.write_text(MODEL + analysis, encoding="utf-8")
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


def test_variable_transient_batch(tmp_path):
    script = tmp_path / "adaptive.tcl"
    script.write_text(
        MODEL
        + """\
test NormDispIncr 1e-12 20
algorithm Newton
analysis VariableTransient
recorder Node -file displacement.out -time -node 2 -dof 1 disp
analyze 5 .023 .002 .041 4
analyze 2 .015 .002 .028 3
""",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", script, "--output", out],
        check=True,
    )
    rows = [
        tuple(map(float, line.split()))
        for line in (out / "displacement.out").read_text().splitlines()
    ]
    assert rows[-1][0] == pytest.approx(0.1835)
    assert [value for _, value in rows] == pytest.approx(
        [
            0.00004815848324724415,
            0.0007770968605990459,
            0.003103300719222974,
            0.008003656272254862,
            0.01061077483858213,
            0.01554018112094598,
        ],
        abs=1e-10,
    )
