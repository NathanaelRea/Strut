import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_snap_cyclic.tcl"
STRAINS = (
    "0 .002 .008 .012 .024 .032 .044 .039 .025 .020 .014 0 -.009 -.017 -.028 -.04 "
    "-.058 -.045 -.035 -.02 0 .015 .031 .05 .06 .075 .06 .03 .01 -.01 -.03 -.06 -.03 0 "
    ".02 .04 .015 -.015 -.05 -.07 .03 -.01 .021"
)
ALIASES = (
    ("Clough", "clough"),
    ("CloughDamage", "Clough_Damage"),
    ("Pinching", "pinching"),
    ("PinchingDamage", "Pinching_Damage", "pinchingDamage", "pinching_Damage"),
)


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_snap_cyclic_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    definitions = [
        line
        for line in FIXTURE.read_text().splitlines()
        if line.startswith(("uniaxialMaterial ", "damageModel "))
        and not line.startswith("uniaxialMaterial Elastic")
    ]
    if commit_interval == 3:
        definitions = [
            line.replace("125 .8", "125 1.0").replace("1 1 .9 1.15", "1 1 1 1")
            for line in definitions
        ]
    tags = [1, 2, 3, 4, 5]
    for name, *aliases in ALIASES:
        definition = next(
            line for line in definitions if line.startswith(f"uniaxialMaterial {name} ")
        )
        properties = definition.split(maxsplit=3)[3]
        for alias in aliases:
            tag = tags[-1] + 1
            definitions.append(f"uniaxialMaterial {alias} {tag} {properties}")
            tags.append(tag)
    script = tmp_path / "snap_cyclic.tcl"
    script.write_text(
        f"model testUniaxial {commit_interval}\n"
        + "\n".join(definitions)
        + "\nforeach tag {"
        + " ".join(map(str, tags))
        + "} {\n"
        + """    uniaxialTest $tag
    foreach s {STRAINS} {
        strainUniaxialTest $s
        puts "ROW $tag $s [stressUniaxialTest] [tangUniaxialTest]"
    }
}
""".replace("STRAINS", STRAINS)
    )

    def read_rows(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(rows) == len(tags) * len(STRAINS.split())
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-8,
        atol=1e-8,
    )
