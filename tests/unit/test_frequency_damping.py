import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("definition", "displacement", "force"),
    [
        (
            "URDbeta 1 2 .5 .08 4 .12",
            (0.0005445154471224379, 0.0014434792029290704, 0.0019464539310840958),
            (0.015438517814123472, 0.029431893355954315, 0.0),
        ),
        (
            "Uniform 1 .06 .5 4",
            (0.0005445441067499924, 0.0014431640316438714, 0.0019454741485035116),
            (0.014862459300277572, 0.03001959382528284, 0.0),
        ),
        (
            "URD 1 3 .5 .08 4 .12 1.5 .09",
            (0.0005446884307880697, 0.0014584227476480706, 0.001966229411732705),
            (0.01196154613492322, 0.0225840419978324, 0.0),
        ),
        (
            "URD 1 3 .5 .08 4 .12 1.5 .09 -iter 1",
            (0.0005446790911363342, 0.0014583010365779722, 0.001966172048963433),
            (0.012149273134806602, 0.022681538978456057, 0.0),
        ),
    ],
)
def test_zero_length_frequency_damping(tmp_path, definition, displacement, force):
    source = tmp_path / "cyclic.tcl"
    source.write_text(
        """model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
mass 2 2
uniaxialMaterial Elastic 1 100
damping %s -activateTime .03 -deactivateTime .16
element zeroLength 1 1 2 -mat 1 -dir 1 -damp 1
timeSeries Path 1 -dt .02 -values {0 2 3 -4 -5 3 8 -4 -3 6 5 2 0}
pattern Plain 1 1 {load 2 1}
constraints Plain
numberer Plain
system FullGeneral
test NormDispIncr 1e-13 15
algorithm Newton
integrator Newmark .5 .25
analysis Transient
set displacement {%s}
set force {%s}
set sample 0
for {set step 1} {$step <= 8} {incr step} {
    if {[analyze 1 .02] != 0} {error "analysis failed"}
    if {$step ni {2 7 8}} {continue}
    set f [lindex $force $sample]
    set local [eleResponse 1 basicDampingForce]
    set global [eleResponse 1 globalDampingForces]
    if {abs([nodeDisp 2 1] - [lindex $displacement $sample]) > 1e-10
        || [llength $local] != 1 || abs([lindex $local 0] - $f) > 1e-8
        || [llength $global] != 2 || abs([lindex $global 0] + $f) > 1e-8
        || abs([lindex $global 1] - $f) > 1e-8} {
        error "incorrect frequency-dependent damping at step $step"
    }
    incr sample
}
"""
        % (definition, " ".join(map(str, displacement)), " ".join(map(str, force))),
        encoding="utf-8",
    )
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            source,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "output",
        ],
        check=True,
    )
