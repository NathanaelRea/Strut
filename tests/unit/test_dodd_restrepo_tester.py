import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
PARAMETERS = (60, 95, 0.012, 0.15, 29000, 0.045, 75)
ALIASES = (
    ("Dodd_Restrepo", ()),
    ("DoddRestrepo", (0.2,)),
    ("Restrepo", (1.8, 1.3)),
)
STRAINS = (
    "0 .001 -.001 .0018 .0027 .005 .007 .010 .013 .02 .031 .045 .06 .05 .047 .048 "
    ".044 .04 .008 -.001 -.01 -.02 -.04 -.045 -.043 -.041 -.044 -.05 -.054 -.012 "
    ".02 .04 .065 .08 .09 .18 .08 .04 -.03 -.09 -.2 -.1"
)


def read_rows(command, count):
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    rows = [
        line.split()[1:]
        for line in (result.stdout + result.stderr).splitlines()
        if line.startswith("ROW ")
    ]
    assert len(rows) == count
    return np.asarray(rows, dtype=float)


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_dodd_restrepo_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "dodd_restrepo.tcl"
    materials = "\n".join(
        f"uniaxialMaterial {name} {tag} " + " ".join(map(str, (*PARAMETERS, *options)))
        for tag, (name, options) in enumerate(ALIASES, 1)
    )
    script.write_text(
        f"model testUniaxial {commit_interval}\n{materials}\n"
        + """foreach tag {1 2 3} {
    uniaxialTest $tag
    foreach s {STRAINS} {
        strainUniaxialTest $s
        puts "ROW $tag $s [stressUniaxialTest] [tangUniaxialTest]"
    }
}
""".replace("STRAINS", STRAINS)
    )
    count = len(ALIASES) * len(STRAINS.split())
    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"],
            count,
        ),
        read_rows([reference, script], count),
        rtol=1e-8,
        atol=2e-8,
    )


def test_dodd_restrepo_virgin_fracture(tmp_path):
    script = tmp_path / "dodd_virgin_fracture.tcl"
    script.write_text("""model testUniaxial
uniaxialMaterial Dodd_Restrepo 1 60 95 .012 .15 29000 .045 75
uniaxialTest 1
strainUniaxialTest .2
puts "ROW [stressUniaxialTest] [tangUniaxialTest]"
""")
    rows = read_rows(
        [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"],
        1,
    )
    np.testing.assert_array_equal(rows, [[0.0, 0.0]])


def test_dodd_restrepo_python_cycles():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def history(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            rows = []
            for tag, (name, options) in enumerate(ALIASES, 1):
                ops.uniaxialMaterial(name, tag, *PARAMETERS, *options)
                ops.testUniaxialMaterial(tag)
                for strain in map(float, STRAINS.split()):
                    ops.setStrain(strain)
                    rows.append((ops.getStress(), ops.getTangent()))
            return rows
        finally:
            ops.wipe()

    np.testing.assert_allclose(
        history(actual), history(reference), rtol=1e-8, atol=2e-8
    )
