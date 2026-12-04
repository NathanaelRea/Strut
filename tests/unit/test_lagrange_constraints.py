import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("mode", "coefficients", "sp", "mp", "status", "displacement"),
    [
        ("static", "", 1.0, 1.0, 0, 0.05),
        ("static", "10", 1.0, 1.0, 0, 0.05),
        ("static", "10 20", 10.0, 20.0, 0, 0.05),
        ("static", "-10 20", -10.0, 20.0, 0, 0.05),
        ("static", "0 20", 0.0, 20.0, -3, 0.0),
        ("static", "10 0", 10.0, 0.0, -3, 0.0),
        ("dynamic", "10 20", 10.0, 20.0, 0, 0.0001244290145285251),
        ("damped", "10 20", 10.0, 20.0, 0, 0.0001189564633614179),
    ],
)
def test_lagrange_constraint_multipliers(
    tmp_path, mode, coefficients, sp, mp, status, displacement
):
    script = tmp_path / "lagrange.tcl"
    spring = 500 if mode == "damped" else 100
    spring2 = spring + (0 if mode == "static" else 11000)
    spring3 = spring + (0 if mode == "static" else 19000)
    matrix = [
        2 * spring,
        -spring,
        -spring,
        sp,
        0,
        -spring,
        spring2,
        0,
        0,
        mp,
        -spring,
        0,
        spring3,
        0,
        -mp,
        sp,
        0,
        0,
        0,
        0,
        0,
        mp,
        -mp,
        0,
        0,
    ]
    script.write_text(
        """\
model basic -ndm 1 -ndf 1
foreach n {1 2 3} {node $n 0}
fix 1 1
mass 2 1.1
mass 3 1.9
uniaxialMaterial Elastic 1 100
element zeroLength 1 1 2 -mat 1 -dir 1 -doRayleigh 1
element zeroLength 2 1 3 -mat 1 -dir 1 -doRayleigh 1
%s
equalDOF 2 3 1
timeSeries Linear 1
pattern Plain 1 1 {load 3 10}
constraints Lagrange %s
numberer Plain
system FullGeneral
algorithm Newton
%s
if {$status != %s || [systemSize] != 5 || [lindex [nodeDOFs 1] 0] != 0
    || [lindex [nodeDOFs 2] 0] != 1 || [lindex [nodeDOFs 3] 0] != 2
    || [string trim [getNodeTags]] ne "1 2 3" || [string trim [getEleTags]] ne "1 2"} {
    error "incorrect Lagrange equations"
}
set matrix [printA -ret]
if {[llength $matrix] != 25} {error "incomplete Lagrange tangent"}
foreach value $matrix expected {%s} {
    if {abs($value - $expected) > 1e-10} {error "incorrect Lagrange tangent"}
}
if {abs([nodeDisp 2 1] - %s) > 1e-12 || abs([nodeDisp 3 1] - %s) > 1e-12} {
    error "incorrect constrained displacement"
}
if {$status == 0} {
    reactions
    if {abs([nodeReaction 1 1] - (%s)) > 1e-9} {error "incorrect support reaction"}
}
"""
        % (
            "rayleigh 0 0 .04 0" if mode == "damped" else "",
            coefficients,
            "integrator Newmark .5 .25\nanalysis Transient\nset status [analyze 3 .02]"
            if mode != "static"
            else "integrator LoadControl 1\nanalysis Static\nset status [analyze 1]",
            status,
            " ".join(map(str, matrix)),
            displacement,
            displacement,
            -200 * displacement,
        ),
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
