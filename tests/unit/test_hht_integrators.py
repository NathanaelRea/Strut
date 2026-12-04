import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("integrator", "material", "expected_before", "expected_final"),
    [
        (
            "HHTGeneralized .67",
            "elastic",
            (
                0.002855542681132079,
                -0.01002496622225115,
                -6.797773152476631,
                0.2855542681132079,
            ),
            (
                0.005889004164598121,
                0.0734116346730124,
                -2.4822909243440425,
                0.5889004164598122,
            ),
        ),
        (
            "HHTGeneralized .9 .81 .3 .59",
            "steel",
            (
                0.0012596821576383482,
                -0.030470753394799422,
                -4.632683227509513,
                0.12596821576383482,
            ),
            (
                0.0030167563488339927,
                0.06377478794234284,
                -2.5490628747962,
                0.20813405079067196,
            ),
        ),
        (
            "HHTGeneralized_TP .67",
            "elastic",
            (
                6.26514526616749e-05,
                -0.05533102183725493,
                -3.9142092045998775,
                0.006265145266167491,
            ),
            (
                0.00037244151796177194,
                0.04800287199149553,
                -2.4125087523248285,
                0.0372441517961772,
            ),
        ),
        (
            "HHTGeneralized_TP .9 .81 .3 .59",
            "steel",
            (
                5.941083537671762e-05,
                -0.055691540123074514,
                -3.4308999288451405,
                0.005941083537671761,
            ),
            (
                0.0003868014392210656,
                0.04786231662172659,
                -2.5967632930850892,
                0.038680143922106544,
            ),
        ),
        (
            "HHT_TP .83",
            "elastic",
            (
                1.969574349242309e-05,
                -0.056135469708110036,
                -3.4064159475245495,
                0.0019695743492423095,
            ),
            (
                0.0003939354797335942,
                0.04719269667281359,
                -2.3550395956293375,
                0.03939354797335942,
            ),
        ),
        (
            "HHT_TP .83",
            "steel",
            (
                1.969574349242309e-05,
                -0.056135469708110036,
                -3.4064159475245495,
                0.0019695743492423104,
            ),
            (
                0.0003939354797335942,
                0.04719269667281359,
                -2.3550395956293375,
                0.03939354797335942,
            ),
        ),
    ],
)
def test_hht_loaded_variable_steps(
    tmp_path, integrator, material, expected_before, expected_final
):
    script = tmp_path / "hht.tcl"
    script.write_text(
        """\
model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
mass 2 1.25
uniaxialMaterial %s
element zeroLength 1 1 2 -mat 1 -dir 1 -doRayleigh 1
rayleigh .07 .018 0 0
timeSeries Path 1 -dt .01 -values {0 6 3 1 -5 -7 -3 2 5 7 3 1 -1 -4 -3 0 2 7 6 4 2 0}
pattern Plain 1 1 {load 2 1}
constraints Plain
numberer Plain
system FullGeneral
test NormDispIncr 1e-13 20
algorithm Newton
integrator %s
analysis Transient
set step 0
foreach dt {.02 .02 .017 .019 .009 .009 .021 .013} {
    if {[analyze 1 $dt] != 0} {error "HHT analysis failed"}
    incr step
    if {$step == 3} {set expected {%s}} elseif {$step == 8} {
        set expected {%s}
    } else {continue}
    set response [list [nodeDisp 2 1] [nodeVel 2 1] [nodeAccel 2 1] [eleForce 1 2]]
    foreach actual $response target $expected {
        if {abs($actual - $target) > 1e-8} {error "HHT response mismatch at step $step"}
    }
}
if {abs([getTime] - .128) > 1e-12} {error "HHT time mismatch"}
"""
        % (
            "Elastic 1 100" if material == "elastic" else "Steel01 1 .2 100 .08",
            integrator,
            " ".join(map(str, expected_before)),
            " ".join(map(str, expected_final)),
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
