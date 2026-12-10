import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.mojo_target import mojo_build_args, mojo_include_args, mojo_target_args

pytestmark = pytest.mark.self_compiling_mojo

ROOT = Path(__file__).resolve().parents[2]
EPSILON = np.finfo(float).eps


@pytest.fixture(scope="module")
def epsilon_engines(tmp_path_factory):
    opensees = opensees_executable()
    if not opensees.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    driver = tmp_path_factory.mktemp("uniaxial_epsilon") / "uniaxial_epsilon"
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "build",
            "--Werror",
            *mojo_target_args(),
            *mojo_build_args(),
            *mojo_include_args(),
            "tests/mojo/uniaxial_epsilon_path.mojo",
            "-o",
            str(driver),
        ],
        cwd=ROOT,
        check=True,
    )
    return opensees, driver


@pytest.mark.parametrize(
    ("material", "params", "strains"),
    [
        ("Steel01", "60 30000 0.025", (0.003, 0.003 - EPSILON / 2, 0.002, -0.004)),
        ("Concrete01", "-30 -0.002 -6 -0.006", (EPSILON / 2, 4 * EPSILON, 0.0, -0.001)),
    ],
)
def test_uniaxial_strain_increment_threshold(
    epsilon_engines, tmp_path, material, params, strains
):
    opensees, driver = epsilon_engines
    values = [str(float(strain)) for strain in strains]
    oracle = tmp_path / "epsilon.tcl"
    oracle.write_text(
        f"model UniaxialMaterialTest 1\nuniaxialMaterial {material} 1 {params}\n"
        "uniaxialTest 1\n"
        f"foreach strain {{{' '.join(values)}}} {{\n"
        "    strainUniaxialTest $strain\n"
        '    puts "ROW [stressUniaxialTest] [tangUniaxialTest]"\n'
        "}\n"
    )

    def response(command):
        result = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, check=True
        )
        rows = [
            [float(value) for value in row.split()[1:]]
            for row in (result.stdout + result.stderr).splitlines()
            if row.startswith("ROW ")
        ]
        assert len(rows) == len(strains)
        return rows

    expected = response([opensees, oracle])
    observed = response([driver, material, *values])
    # The driver emits the uniaxial result and the 2D and 3D unit-area
    # fiber-section results for each input strain.
    np.testing.assert_allclose(
        observed, np.tile(expected, (1, 3)), rtol=1e-12, atol=1e-12
    )
