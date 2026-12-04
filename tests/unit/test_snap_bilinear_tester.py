import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
HISTORY = (
    "0 .002 .008 .012 .024 .032 .044 .039 .025 .020 .014 0 -.009 -.017 -.028 -.04 "
    "-.058 -.045 -.035 -.02 0 .015 .031 .05 .06 .075 .06 .03 .01 -.01 -.03 -.06 -.03 0 .02 .04"
)


def history_script(definitions, tags, commit_interval):
    return (
        f"model testUniaxial {commit_interval}\n"
        + definitions
        + f"\nforeach tag {{{tags}}} {{\n"
        + "    uniaxialTest $tag\n"
        + f"    foreach s {{{HISTORY}}} {{\n"
        + "        strainUniaxialTest $s\n"
        + '        puts "ROW $tag $s [stressUniaxialTest] [tangUniaxialTest]"\n'
        + "    }\n}\n"
    )


def read_rows(command):
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return np.asarray(
        [
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ],
        dtype=float,
    )


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_snap_bilinear_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    definitions = """damageModel NormalizedPeak 1 .12 -.14 deformation
damageModel ParkAng 2 .24 .06 80
damageModel HystereticEnergy 4 150 .8
uniaxialMaterial Bilinear 11 1000 10 -9 .04 -.12 .032 -.028 1 .2 0 0 0
uniaxialMaterial Bilinear 12 1200 12 -13 .05 -.18 .036 -.04 0 .18 1 2 1
uniaxialMaterial Bilinear 13 900 11 -10 .04 -.12 .034 -.029 1 .22 4 1 1
"""
    script = tmp_path / "snap_bilinear.tcl"
    script.write_text(history_script(definitions, "11 12 13", commit_interval))
    actual = read_rows(
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
    )
    expected = read_rows([reference, script])
    assert len(actual) == len(expected) == 108
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-8)


def test_snap_bilinear_defined_damage_histories(tmp_path):
    definitions = """damageModel NormalizedPeak 1 .12 -.14 deformation
damageModel ParkAng 2 .24 .06 80
damageModel Mehanny 3 1.1 1.2 1.3 .12 -.13 .0001 .01 .5 .6
damageModel HystereticEnergy 4 150 .8
damageModel Kratzig 5 1 1 1 .2 -.2
uniaxialMaterial Bilinear 12 1200 12 -13 .05 -.18 .036 -.04 0 .18 1 2 3
uniaxialMaterial Bilinear 13 900 11 -10 .04 -.12 .034 -.029 1 .22 4 5 5
"""
    script = tmp_path / "snap_bilinear_damage.tcl"
    script.write_text(history_script(definitions, "12 13", 1))
    actual = read_rows(
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
    )
    assert len(actual) == 72
    # Pinned Tcl with the undefined damage inputs replaced by committed values.
    expected = [
        (-7.0400495989, 919.43211421),
        (-8.5400495989, 60.0),
        (5.3070286354, 60.0),
        (2.16, 0.0),
        (-2.34, -0.0),
        (2.16, 0.0),
        (-1.252974336, 532.641024),
        (-9.2654772581, 153.81797558),
        (2.1282500269, 238.1393973),
        (2.42, 0.0),
        (-2.2, -0.0),
        (2.42, 0.0),
    ]
    indices = [8, 11, 18, 24, 31, 35]
    np.testing.assert_allclose(
        actual[indices + [36 + i for i in indices], 2:],
        expected,
        rtol=1e-9,
        atol=1e-8,
    )
