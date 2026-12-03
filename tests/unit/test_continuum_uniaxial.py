import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_tcl_continuum_uniaxial(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "continuum.tcl"
    script.write_text(
        """model testUniaxial COMMIT_INTERVAL
nDMaterial ElasticIsotropic 31 200000 0.29
nDMaterial ElasticOrthotropic 32 10000 15000 17000 0.2 0.15 0.12 5000 6000 7000
nDMaterial J2Plasticity 33 160000 80000 250 320 12 1200
nDMaterial Simplified3DJ2 34 80000 160000 250 1700 1200
uniaxialMaterial Continuum 41 31
uniaxialMaterial Continuum 42 32
uniaxialMaterial Continuum 43 33
uniaxialMaterial Continuum 44 34
foreach tag {41 42 43 44} {
    uniaxialTest $tag
    foreach strain {0 .001 .004 -.002 .007 -.006 -.001 .012} {
        strainUniaxialTest $strain
        puts "ROW $tag $strain [stressUniaxialTest] [tangUniaxialTest]"
    }
}
""".replace("COMMIT_INTERVAL", str(commit_interval))
    )

    def rows(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        values = [
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(values) == 32
        return np.asarray(values, dtype=float)

    np.testing.assert_allclose(
        rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        rows([reference, script]),
        rtol=1e-8,
        atol=1e-8,
    )


def test_python_continuum_uses_independent_nd_copies():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def query(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.nDMaterial("J2Plasticity", 31, 160000, 80000, 250, 320, 12, 1200)
        ops.uniaxialMaterial("Continuum", 41, 31)
        ops.uniaxialMaterial("Continuum", 42, 31)
        responses = []
        for tag, strain in [(41, 0.004), (42, -0.002), (41, -0.002), (42, 0.004)]:
            ops.testUniaxialMaterial(tag)
            ops.setStrain(strain)
            responses.append((ops.getStress(), ops.getTangent()))
        ops.wipe()
        return responses

    np.testing.assert_allclose(query(actual), query(reference), rtol=1e-8, atol=1e-8)
