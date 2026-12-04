import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_shear_panel.tcl"
STRAINS = "0 .0000001 .001 .004 .008 .014 .024 .018 .013 .010 .005 0 -.004 -.008 -.015 -.035 -.033 -.03 -.02 -.012 -.006 .001 .008 .012 .019 .029 .037 .052 .016 -.013 -.035 -.07 -.08 -.075 -.05 -.014 .005 .035 .068 .074 .036 0 -.051 .013 -.024"


def _material_commands():
    return [
        line
        for line in FIXTURE.read_text().splitlines()
        if line.startswith("uniaxialMaterial ShearPanel ")
    ]


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_shear_panel_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    definitions = _material_commands()
    script = tmp_path / "shear_panel.tcl"
    script.write_text(
        f"model testUniaxial {commit_interval}\n"
        + "\n".join(definitions)
        + f"""
foreach tag {{1 2 3}} {{
    uniaxialTest $tag
    foreach strain {{{STRAINS}}} {{
        strainUniaxialTest $strain
        puts "ROW $tag $strain [stressUniaxialTest] [tangUniaxialTest]"
    }}
}}
"""
    )

    def read_rows(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(rows) == len(definitions) * len(STRAINS.split())
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-8,
        atol=1e-8,
    )


def test_shear_panel_python_damage_wiring():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def history(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            rows = []
            for definition in _material_commands():
                _, kind, tag, *properties = definition.split()
                tag = int(tag)
                ops.uniaxialMaterial(kind, tag, *map(float, properties))
                ops.testUniaxialMaterial(tag)
                for strain in STRAINS.split():
                    ops.setStrain(float(strain))
                    rows.append((ops.getStress(), ops.getTangent()))
            return np.asarray(rows).reshape(3, -1, 2)
        finally:
            ops.wipe()

    observed = history(reference)
    np.testing.assert_array_equal(observed[0], observed[2])
    np.testing.assert_allclose(history(actual), observed, rtol=1e-8, atol=1e-8)
