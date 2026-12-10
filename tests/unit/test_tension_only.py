import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.mojo_target import mojo_include_args
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.self_compiling_mojo
def test_tension_only_nonlinear_material_history():
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            *mojo_include_args(),
            "tests/mojo/tension_only_path.mojo",
        ],
        cwd=ROOT,
        check=True,
    )


def test_tension_only_tcl_rejects_extra_options(tmp_path):
    entry = tmp_path / "model.tcl"
    entry.write_text(
        "model basic -ndm 2 -ndf 2\n"
        "uniaxialMaterial Steel01 5 10 1000 0.02\n"
        "uniaxialMaterial TensionOnly 4 5 -min -0.1\n"
        "integrator LoadControl 1.0\nanalysis Static\nanalyze 1\n"
    )
    proc = subprocess.run(
        [
            find_solver(ROOT),
            "--input-tcl",
            entry,
            "--dump-case-input",
            tmp_path / "typed.txt",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "TensionOnly" in proc.stderr


def test_tension_only_cyclic_truss(tmp_path):
    entry = tmp_path / "model.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial ElasticPP 8 1000 0.01
uniaxialMaterial TensionOnly 7 8
uniaxialMaterial Elastic 9 100
uniaxialMaterial Parallel 6 7 9
element truss 1 1 2 1.0 6
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file force.out -ele 1 force
timeSeries Linear 1
pattern Plain 1 1 {load 2 1.0 0.0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 40
algorithm Newton
integrator DisplacementControl 2 1 0.02
analysis Static
foreach du {0.02 -0.06 0.055 -0.011 0.004 0.022 -0.011 0.004} {
    integrator DisplacementControl 2 1 $du
    analyze 1
}
"""
    )
    out_dir = tmp_path / "output"
    subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/run_strut_case.py",
            "--input-tcl",
            str(entry),
            "--output",
            str(out_dir),
        ],
        cwd=ROOT,
        check=True,
    )
    strain = np.array([0.02, -0.04, 0.015, 0.004, 0.008, 0.03, 0.019, 0.023])
    stress = np.array([10.0, -0.001, 5.0, -0.0006, -0.0002, 10.0, -0.0001, 3.0])
    np.testing.assert_allclose(
        np.loadtxt(out_dir / "disp.out"), strain, rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(
        np.loadtxt(out_dir / "force.out")[:, 0],
        -(100.0 * strain + stress),
        rtol=1e-9,
        atol=1e-12,
    )
