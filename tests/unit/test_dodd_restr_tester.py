import random
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
PARAMETERS = (
    (29000, 60, 0.012, 0.045, 75, 0.15, 95, -1, 0.35),
    (29000, 60, 0.012, 0.045, 75, 0.15, 95, 0.28, 0.31),
    (29000, 60, 0.012, 0.045, 75, 0.15, 95, -0.5, 0.35, 0.20, 1.1, 0.002),
)
CYCLIC_STRAINS = (
    "0 .001 -.001 .0018 .0027 .005 .007 .010 .013 .02 .031 .045 .06 .05 .047 .048 "
    ".044 .04 .008 -.001 -.01 -.02 -.04 -.045 -.043 -.041 -.044 -.05 -.054 -.012 "
    ".02 .04 .065 .08 .09 .18 .08 .04 -.03 -.09 -.2 -.1"
)


def nested_reversals():
    rng = random.Random(2)
    strains = [0, 0.06, -0.061, 0.02]
    for _ in range(1122):
        strains.append(
            max(-0.075, min(0.076, strains[-1] + rng.uniform(-0.022, 0.022) * 0.4))
        )
    return strains


def compare_native_history(tmp_path, materials, strains, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "dodd_restr.tcl"
    definitions = "\n".join(
        f"uniaxialMaterial DoddRestr {tag} " + " ".join(map(str, values))
        for tag, values in enumerate(materials, 1)
    )
    tags = " ".join(str(tag) for tag in range(1, len(materials) + 1))
    script.write_text(
        f"model testUniaxial {commit_interval}\n{definitions}\n"
        + f"foreach tag {{{tags}}} {{\n"
        + """    uniaxialTest $tag
    foreach s {STRAINS} {
        strainUniaxialTest $s
        puts "ROW $tag $s [stressUniaxialTest] [tangUniaxialTest]"
    }
}
""".replace("STRAINS", " ".join(map(str, strains)))
    )
    count = len(materials) * len(strains)

    def read_rows(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(rows) == count
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-8,
        atol=2e-8,
    )


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_dodd_restr_axial_cycles(tmp_path, commit_interval):
    compare_native_history(
        tmp_path, PARAMETERS, CYCLIC_STRAINS.split(), commit_interval
    )


def test_dodd_restr_nested_reversals(tmp_path):
    compare_native_history(tmp_path, PARAMETERS[:1], nested_reversals(), 1)


def test_dodd_restr_python_cycles():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def history(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            rows = []
            for tag, options in enumerate(PARAMETERS, 1):
                ops.uniaxialMaterial("DoddRestr", tag, *options)
                ops.testUniaxialMaterial(tag)
                for strain in map(float, CYCLIC_STRAINS.split()):
                    ops.setStrain(strain)
                    rows.append((ops.getStress(), ops.getTangent()))
            return rows
        finally:
            ops.wipe()

    np.testing.assert_allclose(
        history(actual), history(reference), rtol=1e-8, atol=2e-8
    )
