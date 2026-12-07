import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
@pytest.mark.parametrize(
    "material",
    [
        "Steel01 1 1000 1e6 .01",
        "Hysteretic 1 1000 .001 1190 .02 -1000 -.001 -1190 -.02 1 1 0 0",
        "ElasticPP 1 1e6 .001",
    ],
    ids=["steel01", "hysteretic", "elastic-pp"],
)
@pytest.mark.parametrize(
    "beam",
    [
        "forceBeamColumn 1 1 2 1 Lobatto 1 5",
        "nonlinearBeamColumn 1 1 2 5 1 1",
        "dispBeamColumn 1 1 2 5 1 1",
    ],
    ids=["force", "nonlinear", "disp"],
)
@pytest.mark.parametrize(
    "responses",
    ["2 P 1 Mz", "1 Mz 2 P", "1 Mz -section 9"],
    ids=["p-mz", "mz-p", "base"],
)
def test_aggregator_cantilever(tmp_path, mode, material, beam, responses):
    _compare_cantilever(
        tmp_path, mode, material, beam, f"section Aggregator 1 {responses}"
    )


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_nested_aggregator_cantilever(tmp_path, mode):
    _compare_cantilever(
        tmp_path,
        mode,
        "Steel01 1 1000 1e6 .01",
        "forceBeamColumn 1 1 2 1 Lobatto 1 5",
        "section Aggregator 8 2 P 2 Mz\nsection Aggregator 1 1 Mz -section 8",
    )


def _compare_cantilever(tmp_path, mode, material, beam, section):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "cantilever.tcl"
    script.write_text(
        f"""\
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 0 100
fix 1 1 1 1
uniaxialMaterial {material}
uniaxialMaterial Elastic 2 1e6
section Elastic 9 1e3 1 1e3
{section}
geomTransf Linear 1
element {beam}
recorder Node -precision 16 -file base.out -node 1 -dof 3 reaction
recorder Element -precision 16 -file sec_force.out -ele 1 section 1 force
recorder Element -precision 16 -file sec_defo.out -ele 1 section 1 deformation
pattern Plain 1 Linear {{load 2 1 0 0}}
system BandGeneral
numberer Plain
constraints Plain
test NormDispIncr 1e-8 50
algorithm Newton
integrator DisplacementControl 2 1 .1
analysis Static
analyze 100
"""
    )
    result = subprocess.run(
        [reference, script], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    actual = tmp_path / "strut"
    result = subprocess.run(
        [find_solver(ROOT), mode, script, "--output", actual],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for stem in ["base", "sec_force", "sec_defo"]:
        expected = np.loadtxt(tmp_path / f"{stem}.out", ndmin=2)
        assert expected.shape[0] == 100
        (recording,) = actual.glob(f"{stem}*.out")
        observed = np.loadtxt(recording, ndmin=2)
        np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=1e-9)
