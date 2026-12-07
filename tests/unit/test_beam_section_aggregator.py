import os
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
    expected_steps = 100
    if material.startswith("ElasticPP ") and not beam.startswith("dispBeamColumn "):
        expected_steps = 66 if "-section" in responses else 33
    _compare_cantilever(
        tmp_path,
        mode,
        material,
        beam,
        f"section Aggregator 1 {responses}",
        expected_steps=expected_steps,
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


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_beam_with_hinges_preserves_independent_nonlinear_aggregator(tmp_path, mode):
    _compare_cantilever(
        tmp_path,
        mode,
        "Steel01 1 1000 1e6 .01",
        "beamWithHinges 1 1 2 1 10 1 10 1e6 1 1 1",
        "section Aggregator 1 2 P 1 Mz",
    )


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
@pytest.mark.parametrize(
    ("beam", "section", "element_name"),
    [
        (
            "forceBeamColumnCBDI 1 1 2 5 1 1",
            "section Aggregator 1 2 P 1 Mz",
            "forceBeamColumnCBDI",
        ),
        (
            "forceBeamColumnCSBDI 1 1 2 5 1 1",
            "section Aggregator 1 2 P 1 Mz",
            "forceBeamColumnCSBDI",
        ),
        (
            "timoshenkoBeamColumn 1 1 2 1 1",
            "section Aggregator 1 2 P 1 Mz 2 Vy\nbeamIntegration Lobatto 1 1 5",
            "timoshenkoBeamColumn2d",
        ),
        (
            "dispBeamColumnNL 1 1 2 1 1",
            (
                "section Aggregator 8 1 Mz\n"
                "section Aggregator 1 2 P -section 8\n"
                "beamIntegration Lobatto 1 1 5"
            ),
            "dispBeamColumnNL2d",
        ),
        (
            "beamWithHinges 1 1 2 1 10 1 10 1e6 1 1 1",
            "section Aggregator 1 1 Mz -section 9",
            "beamWithHinges",
        ),
    ],
    ids=["cbdi", "csbdi", "timoshenko", "disp-nl-nested", "hinges-elastic-base"],
)
def test_elastic_only_planar_beams_reject_nonelastic_aggregators(
    tmp_path, mode, beam, section, element_name
):
    script = _write_cantilever(tmp_path, "Steel01 1 1000 1e6 .01", beam, section)
    result, output = _run_strut(tmp_path, mode, script)
    assert result.returncode > 0, result.stdout + result.stderr
    assert (
        f"{element_name} does not support nonelastic Aggregator materials"
        in result.stderr
    )
    assert not any(path.stat().st_size for path in output.glob("base*.out"))


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
@pytest.mark.parametrize(
    ("additions", "error"),
    [
        ("2 P 1 Mz 2 My 2 T", "does not support nonelastic Aggregator materials"),
        ("1 Vy -section 9", "does not support nonelastic Aggregator materials"),
        ("1 Vy 2 Vy -section 8", "requires elastic additions"),
        ("3 T -section 9", "requires elastic additions"),
    ],
    ids=[
        "standalone",
        "elastic-base",
        "fiber-base-repeated-shear",
        "asymmetric-torsion",
    ],
)
def test_spatial_beams_reject_nonelastic_aggregators(tmp_path, mode, additions, error):
    script = tmp_path / "cantilever.tcl"
    script.write_text(
        f"""\
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 100 0 0
fix 1 1 1 1 1 1 1
uniaxialMaterial Steel01 1 1000 1e6 .01
uniaxialMaterial Elastic 2 1e6
uniaxialMaterial Elastic 3 1e6 0 2e6
section Elastic 9 1e6 1 1 1 1e6 1
section Fiber 8 -GJ 1e6 {{patch rect 2 2 2 -1 -1 1 1}}
section Aggregator 1 {additions}
geomTransf Linear 1 0 0 1
element forceBeamColumn 1 1 2 1 Lobatto 1 5
recorder Node -file base.out -node 1 -dof 6 reaction
pattern Plain 1 Linear {{load 2 0 1 0 0 0 0}}
system BandGeneral
numberer Plain
constraints Plain
test NormDispIncr 1e-8 50
algorithm Newton
integrator DisplacementControl 2 2 .1
analysis Static
analyze 100
"""
    )
    result, output = _run_strut(tmp_path, mode, script)
    assert result.returncode > 0, result.stdout + result.stderr
    assert error in result.stderr
    assert not any(path.stat().st_size for path in output.glob("base*.out"))


def _compare_cantilever(tmp_path, mode, material, beam, section, *, expected_steps=100):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = _write_cantilever(tmp_path, material, beam, section)
    result = subprocess.run(
        [reference, script],
        cwd=tmp_path,
        env={**os.environ, "OPENBLAS_CORETYPE": "Haswell"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    result, actual = _run_strut(tmp_path, mode, script)
    staged_plastic_step = (
        expected_steps < 100
        and mode == "--input-tcl"
        and result.returncode == 2
        and "static_nonlinear did not converge (DisplacementControl)" in result.stderr
    )
    assert result.returncode == 0 or staged_plastic_step, result.stdout + result.stderr
    for stem in ["base", "sec_force", "sec_defo"]:
        expected = np.loadtxt(tmp_path / f"{stem}.out", ndmin=2)
        assert expected.shape[0] == expected_steps
        (recording,) = actual.glob(f"{stem}*.out")
        observed = np.loadtxt(recording, ndmin=2)
        if staged_plastic_step:
            assert observed.shape[0] == expected_steps + 1
            if stem == "base":
                assert expected[-1, 0] == pytest.approx(990)
                assert observed[-1, 0] == pytest.approx(1000)
            observed = observed[:-1]
        np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=1e-9)
    if staged_plastic_step:
        pytest.xfail(
            f"Haswell OpenSees commits {expected_steps} steps to a base moment of 990. "
            f"Staged Strut commits {expected_steps + 1} steps to 1000 before nonconvergence."
        )


def _write_cantilever(tmp_path, material, beam, section):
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
    return script


def _run_strut(tmp_path, mode, script):
    output = tmp_path / "strut"
    result = subprocess.run(
        [find_solver(ROOT), mode, script, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, output
