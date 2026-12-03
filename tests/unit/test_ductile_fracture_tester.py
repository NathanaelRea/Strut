import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
STRAINS = (
    0,
    0.001,
    0.004,
    0.008,
    0.015,
    -0.003,
    -0.008,
    -0.012,
    -0.019,
    -0.021,
    -0.023,
    -0.001,
    0.004,
    0.008,
    0.02,
    0.024,
    0.025,
    0.03,
    0.04,
    0.06,
    -0.005,
    0.002,
    0,
)
WRAPPERS = (
    (
        "-c_mono",
        25,
        "-c_cycl",
        45,
        "-c_symm",
        1.2,
        "-esu",
        0.012,
        "-k1",
        1.8,
        "-k2",
        3,
        "-db",
        0.625,
        "-b1",
        0.0003,
        "-b2",
        0.4,
        "-c_dete",
        0.7,
        "-FImax",
        0.7,
    ),
    (
        "-c_mono",
        10,
        "-c_cycl",
        10,
        "-c_symm",
        1,
        "-minStrain",
        -0.021,
        "-maxStrain",
        0.025,
    ),
)


@pytest.mark.parametrize("commit_interval", [1, 3])
def test_ductile_fracture_axial_cycles(tmp_path, commit_interval):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    script = tmp_path / "ductile_fracture.tcl"
    lines = [
        f"model testUniaxial {commit_interval}",
        "uniaxialMaterial Steel01 1 60 29000 0.01",
    ]
    for tag, options in enumerate(WRAPPERS, start=2):
        lines.append(
            f"uniaxialMaterial DuctileFracture {tag} 1 " + " ".join(map(str, options))
        )
        lines.append(f"uniaxialTest {tag}")
        lines.append("foreach s {" + " ".join(map(str, STRAINS)) + "} {")
        lines.append("    strainUniaxialTest $s")
        lines.append(f'    puts "ROW {tag} $s [stressUniaxialTest] [tangUniaxialTest]"')
        lines.append("}")
    script.write_text("\n".join(lines) + "\n")

    def read_rows(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            line.split()[1:]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(rows) == len(STRAINS) * len(WRAPPERS)
        return np.asarray(rows, dtype=float)

    np.testing.assert_allclose(
        read_rows(
            [find_solver(ROOT), "--input-tcl", script, "--output", tmp_path / "strut"]
        ),
        read_rows([reference, script]),
        rtol=1e-9,
        atol=1e-10,
    )


def test_ductile_fracture_python_cycles():
    import openseespy.opensees as reference
    import strut.opensees as actual

    def history(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.uniaxialMaterial("Steel01", 1, 60, 29000, 0.01)
            rows = []
            for tag, options in enumerate(WRAPPERS, start=2):
                ops.uniaxialMaterial("DuctileFracture", tag, 1, *options)
                ops.testUniaxialMaterial(tag)
                for strain in STRAINS:
                    ops.setStrain(strain)
                    rows.append((ops.getStress(), ops.getTangent()))
            return rows
        finally:
            ops.wipe()

    np.testing.assert_allclose(
        history(actual), history(reference), rtol=1e-9, atol=1e-10
    )
