import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.setup_opensees import env_prefix
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
MODEL = """\
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
fix 1 1 1 1 1 1 1
uniaxialMaterial Elastic 1 2
uniaxialMaterial Elastic 2 3
uniaxialMaterial Elastic 3 -8
uniaxialMaterial Elastic 4 -5
node 2 0 0 0
fix 2 0 0 0 0 1 1
mass 2 1 1 1 0 0 0
element zeroLength 1 1 2 -mat 1 2 3 4 -dir 1 2 3 4
node 3 0 0 0
fix 3 0 0 0 0 1 1
mass 3 2 3 5 0 0 0
element zeroLength 2 1 3 -mat 3 3 3 4 -dir 1 2 3 4
constraints Plain
numberer Plain
system BandGeneral
set output [open modes.txt w]
puts $output [eigen OPTION 2]
close $output
"""


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        ("", [-1.6, 2.0]),
        ("-findLargest", [-8.0, -4.0]),
        ("-fullGenLapack", [-8.0, -4.0]),
    ],
)
def test_indefinite_stiffness_with_massless_equations(tmp_path, option, expected):
    script = tmp_path / "model.tcl"
    script.write_text(MODEL.replace("OPTION", option), encoding="utf-8")
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")

    commands = (
        [pinned, script],
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"],
    )
    for command in commands:
        output = tmp_path / "modes.txt"
        output.unlink(missing_ok=True)
        subprocess.run(
            command, cwd=tmp_path, capture_output=True, text=True, check=True
        )
        values = [float(value) for value in output.read_text().split()]
        assert values == pytest.approx(expected, rel=1e-10)


def test_full_gen_lapack_returns_infinite_mode_for_zero_mass(tmp_path):
    script = tmp_path / "model.tcl"
    script.write_text(
        """\
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 0 0
fix 1 1 1
mass 2 1 0
uniaxialMaterial Elastic 1 1
uniaxialMaterial Elastic 2 2
element zeroLength 1 1 2 -mat 1 2 -dir 1 2
constraints Plain
numberer Plain
system BandGeneral
set output [open modes.txt w]
puts $output [eigen -fullGenLapack 2]
close $output
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    blas = env_prefix() / "lib" / "libopenblas.so.0"
    if blas.is_file():
        env["STRUT_LAPACK_LIBRARY"] = str(blas)
    run = subprocess.run(
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert (
        "FullGenEigenSolver::solve() - the eigenvalue 2 is numerically undetermined or infinite"
        in run.stderr
    )
    eigenvalues = [
        float(value) for value in (tmp_path / "modes.txt").read_text().split()
    ]
    assert eigenvalues == [1.0, sys.float_info.max]
