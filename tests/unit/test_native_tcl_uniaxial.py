"""Compare each native uniaxial Tcl family with the Python converter."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from report_native_tcl import ROOT
from native_tcl_goldens import assert_case_input_matches
from solver_runner import find_solver

FORMS = [
    (
        "Bilin02",
        [
            "12000 .03 .04 120 -100 .7 .7 .9 .7 1 1 1 1 .02 .018 .035 .03 .25 .2 .12 .12 1 1"
        ],
    ),
    (
        "ModIMKPinching",
        [
            "12000 .03 .04 120 -100 .35 .45 .4 2.5 2.5 2.5 2.5 1 1 1 1 .02 .018 .035 .03 .25 .2 .12 .12 1 1",
            "12000 .03 .04 120 -100 .35 .45 .4 2.5 2.5 2.5 2.5 1 1 1 1 .02 .018 .035 .03 .25 .2 .12 .12 1 1 1",
        ],
    ),
    ("Concrete07", ["-35 -.002 30000 3.3 .00013 1.2 2.4 3.5"]),
    (
        "ConfinedConcrete01",
        [
            "S1 35 30000 -epscu .02 -varub 300 10 90 420 200000 .01 12 20",
            "S1 35 30000 -epscu .02 -nu .2 300 10 90 420 200000 .01 12 20 -tol 1e-6 -maxNumIter 500",
        ],
    ),
    (
        "CoulombDamper",
        [
            "30 .8 -tol .04",
            "30 .8 -reduceFc -numFlipped 3",
            "30 .8 -dampOutTangent .2",
        ],
    ),
    ("Damper", ["1"]),
    ("DamperMaterial", ["2"]),
    ("Hertzdamp", ["400 .04 -.003", "400 .04 .003 1.5"]),
    ("Maxwell", ["120 8 .55 1.2", "120 8 -.55 1.2 -returnD"]),
    ("MaxwellMaterial", ["120 8 .55 1.2 -D"]),
    ("QbSandCPT", ["9500 1 .04 .0357"]),
    (
        "TzSandCPT",
        ["10000 100 1 .04 1.6 .5 .0357 101", "10000 100 1 .04 1.6 .5 .0357 101 30"],
    ),
    (
        "Steel02Fatigue",
        [
            "45 18000 .04 .24 .16 .44 .55 -.15 .15",
            "45 18000 .04 15 .925 .15 .24 .16 .44 .55 -.15 .15",
            "45 18000 .04 15 .925 .15 0 1 0 1 .24 .16 .44 .55 -.15 .15",
            "45 18000 .04 15 .925 .15 0 1 0 1 .24 .16 .44 .55 -.15 .15 2",
        ],
    ),
    (
        "SteelBRB",
        [
            "18000 45 66 5 .02 .016 80 4 .03 .025",
            "18000 45 66 5 .02 .016 80 4 .03 .025 1e-12",
        ],
    ),
    (
        "SteelMP",
        ["45 18000 .04", "45 18000 .04 19 17", "45 18000 .04 20 18.5 .15 .012 1.4"],
    ),
    ("ViscoelasticGap", ["850 1.5 -.003", "850 1.5 .003"]),
    ("PySimple2", ["1 100 .01 .2", "2 100 .01 .2 .001"]),
    ("PySimple3", ["100 40 1000 .1", "100 40 1000 .1 .001"]),
    ("PyLiq1", ["1 100 .01 .2 .001 .1 10 11", "2 100 .01 .2 .001 .1 -timeSeries 1"]),
    ("TzLiq1", ["1 100 .01 .001 10 11", "2 100 .01 .001 -timeSeries 1"]),
    (
        "BilinearOilDamper",
        ["200 10", "200 10 5 .1", "200 10 5 .1 .02", "200 10 5 .1 .02 1 1e-6 1e-10 15"],
    ),
    (
        "BarSlip",
        [
            "30 400 200000 600 1000 20 400 4 300 500 strong beam",
            "30 400 200000 600 1000 20 400 4 300 500 weak beamBottom damage2 MPa",
        ],
    ),
    ("Elastic", ["200", "200 0.5", "200 0.5 190"]),
    ("ElasticPP", ["200 0.05", "200 0.05 -0.1", "200 0.05 -0.1 0.01"]),
    ("ENT", ["200", "200 0.1", "200 0.1 2"]),
    ("Steel01", ["40 200 0.01", "40 200 0.01 0.2 0.3 0.4 0.5"]),
    ("Steel01Thermal", ["40 200 0.01"]),
    (
        "Steel02",
        [
            "40 200 0.01" + tail
            for tail in (
                "",
                " 15 0.9 0.1",
                " 15 0.9 0.1 0.02 1 0.03 1",
                " 15 0.9 0.1 0.02 1 0.03 1 5",
            )
        ],
    ),
    ("Concrete01", ["-40 -0.002 -8 -0.005"]),
    ("Concrete02", ["-40 -0.002 -8 -0.005 0.1 3 100"]),
    (
        "Concrete04",
        ["-40 -0.002 -0.005 30000" + tail for tail in ("", " 3 0.005", " 3 0.005 0.2")],
    ),
    ("Concrete06", ["-40 -0.002 2 1 0.5 3 0.0002 0.1 0.3"]),
    (
        "ConcreteCM",
        [
            "-40 -0.002 30000 2 1.2 3 0.0002 2 1.2" + tail
            for tail in ("", " 1", " -GapClose 1")
        ],
    ),
    (
        "SteelMPF",
        [
            "40 40 200 0.02 0.03 20 0.9 0.1",
            "40 40 200 0.02 0.03 20 0.9 0.1 0.02 1 0.03 1",
        ],
    ),
    ("PySimple1", ["1 100 0.01 0.1", "2 100 0.01 0.1 0.2"]),
    ("TzSimple1", ["1 100 0.01", "2 100 0.01 0.2"]),
    ("QzSimple1", ["1 100 0.01", "2 100 0.01 0.1", "2 100 0.01 0.1 0.2"]),
    ("Viscous", ["12 0.3", "12 -2 0.1"]),
    (
        "ViscousDamper",
        ["100 12 0.3", "100 12 0.3 0.2", "100 12 0.3 0.2 2 1e-5 1e-8 10"],
    ),
    ("Hardening", ["200 40 10 15", "200 40 10 15 0.2"]),
    (
        "ElasticPPGap",
        [
            "200 40 0.01",
            "200 40 0.01 0.1",
            "0 40 0.01 2 Damage",
            "200 40 0.01 0.1 NoDamage",
        ],
    ),
    ("ElasticBilin", ["200 20 0.01", "200 20 0.01 190 18 -0.02"]),
    ("ElasticBilinear", ["200 20 0.01"]),
    ("Ratchet", ["200 0.2 0.1 1", "200 0.2 0.1 2"]),
    (
        "ElasticMultiLinear",
        ["-strain -0.1 0 0.1 -stress -20 0 15", "0.5 -strain -0.1 0.1 -stress -20 15"],
    ),
    ("MultiLinear", ["0.01 20 0.03 30 0.05 40"]),
    ("Parallel", ["1", "1 2 -factors 0.2 0.8"]),
    ("Series", ["1 2", "1 2 -iter 12 1e-9"]),
    ("TensionOnly", ["1"]),
    ("MinMax", ["1", "1 -min -0.1", "1 -max 0.2", "1 -max 0.2 -min -0.1"]),
    ("Fatigue", ["1", "1 -Dmax 0.5 -E0 0.1 -m -0.2 -min -0.1 -max 0.3"]),
    ("InitStrain", ["1 0.01"]),
    ("InitStrainMaterial", ["1 -0.02"]),
    ("InitStress", ["1 20"]),
    ("InitStressMaterial", ["1 -10"]),
    ("HystereticSmooth", ["200 10 20 1", "200 10 20 1 -alpha"]),
    ("HystereticAsym", ["200 10 20 1 2 0.1", "200 10 20 1 2 0.1 -alpha"]),
    (
        "Hysteretic",
        [
            p + tail
            for p in (
                "10 0.01 20 0.02 -10 -0.01 -20 -0.02 1 1 0 0",
                "10 0.01 20 0.02 30 0.03 -10 -0.01 -20 -0.02 -30 -0.03 1 1 0 0",
            )
            for tail in ("", " 0.2")
        ],
    ),
    (
        "HystereticSM",
        [
            "10 0.01 20 0.03 -10 -0.01 -20 -0.03 1 1 0 0",
            "10 0.01 20 0.03 -10 -0.01 -20 -0.03 1 1 0 0 0.1",
            "-posEnv 10 0.01 20 0.03 -pinch 0.5 -damage 0.1 0.2 -beta 0.1 -degEnv 0.1 0.3 -rotY -0.001 0.002",
            "-posEnvXY 0.01 10 0.03 20 -negEnvXY -0.01 -9 -0.03 -19",
            "-posEnv 10 0.01 20 0.03 -negEnvXY -9 -0.01 -19 -0.03",
            "-Env 0.01 10 0.03 20 -XYorder",
            *[
                "-posEnv " + " ".join(f"{10 * i} {i / 100}" for i in range(1, size + 1))
                for size in range(3, 8)
            ],
        ],
    ),
    (
        "SelfCentering",
        [
            "200 15 20 0.5" + tail
            for tail in ("", " 0.02", " 0.02 0.04", " 0.02 0.04 2")
        ],
    ),
    (
        "BoucWen",
        ["0.1 200 2 0.5 0.5 1 0 0 0" + tail for tail in ("", " 1e-9", " 1e-9 30")],
    ),
    (
        "Steel4",
        [
            "40 200",
            "40 200 -kin 0.01 20 0.1 0.2 -iso 0.1 1 0.2 20 0.1 -ult 100 10 -mem 5 -init 2",
            "40 200 -asym -kin 0.01 20 0.1 0.2 0.02 25 0.2 0.3 -iso 0.1 1 0.2 20 0.1 0.2 2 0.3 25 -ult 100 10 110 20",
        ],
    ),
    (
        "ReinforcingSteel",
        [
            "40 60 20000 200 0.01 0.1",
            "40 60 20000 200 0.01 0.1 -GABuck 4 0.5 0.8 0.2 -CMFatigue 0.2 -0.5 0.1 -MPCurveParams 0.33 18 4 -IsoHard 0.1 0.02",
            "40 60 20000 200 0.01 0.1 -DMBuck 4 0.8",
        ],
    ),
    (
        "Pinching4",
        [
            "10 0.01 20 0.02 25 0.03 30 0.04"
            + tail
            + " 0.5 0.5 0.5"
            + " 0" * 15
            + " 10 "
            + mode
            for tail, mode in (
                ("", "cycle"),
                (
                    " -10 -0.01 -20 -0.02 -25 -0.03 -30 -0.04 0.5 0.5 0.5",
                    "DamageEnergy",
                ),
            )
        ],
    ),
    *[
        (kind, [" ".join(["1"] * count) for count in counts])
        for kind, counts in (
            ("IMKBilin", [21]),
            ("IMKPinching", [25]),
            ("Bilin", [23, 24]),
            ("ModIMKPeakOriented", [23, 24]),
        )
    ],
]


@pytest.mark.parametrize(("kind", "forms"), FORMS, ids=[kind for kind, _ in FORMS])
def test_uniaxial_material_forms(tmp_path, kind, forms):
    entry = tmp_path / "materials.tcl"
    model = """
model BasicBuilder -ndm 2 -ndf 2
uniaxialMaterial Elastic 2 180
uniaxialMaterial Elastic 1 200
timeSeries Linear 1
{}
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
element truss 1 1 2 1 1
pattern Plain 1 1 {{load 2 1 0}}
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator LoadControl 1
analysis Static
analyze 1
"""
    commands = "\n".join(
        f"uniaxialMaterial {kind} {tag} {form}" for tag, form in enumerate(forms, 3)
    )
    entry.write_text(model.format(commands))
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert_case_input_matches(dump)


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        ("Steel4 3 40 200 -unknown", "Steel4 option -unknown"),
        ("Concrete02 3 -40 -0.002 -8 -0.005", "Concrete02 without rat, ft and Ets"),
    ],
)
def test_uniaxial_material_forms_request_fallback(tmp_path, command, reason):
    entry = tmp_path / "unsupported.tcl"
    entry.write_text(
        f"model BasicBuilder -ndm 2 -ndf 2\ncatch {{uniaxialMaterial {command}}}\n"
    )
    dump = tmp_path / "native.txt"
    proc = subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 78
    assert (
        proc.stderr == f"native Tcl fallback: uniaxialMaterial: unsupported {reason}\n"
    )
    assert not dump.exists()
