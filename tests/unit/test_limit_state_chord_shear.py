import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/strut_parity"


@pytest.mark.parametrize(
    ("family", "indices", "tangents"),
    [
        ("chord_shear", [4, 5, 9], [10000.0, -2200.0, 0.00001]),
        ("rotation_shear", [4, 5, 10], [10000.0, -2200.0, 0.00001]),
        ("rotation_shear_calibrated", [0, 1, 2], [10000.0, -25 / 6, -25 / 6]),
    ],
)
@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_limit_state_column_and_rotation_response(
    tmp_path, mode, family, indices, tangents
):
    fixture = FIXTURES / f"material_limit_state_{family}.tcl"
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    reference_output = tmp_path / "reference"
    reference_output.mkdir()
    strut_output = tmp_path / "strut"
    subprocess.run(
        [reference, fixture], cwd=reference_output, capture_output=True, check=True
    )
    subprocess.run(
        [find_solver(ROOT), mode, fixture, "--output", strut_output],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )

    for response, target in [
        ("displacement", "node2"),
        ("stress", "ele2"),
        ("tangent", "ele2"),
    ]:
        reference_values = np.loadtxt(reference_output / f"{response}.out")
        suffix = f"_{target}" if mode == "--input-tcl" else ""
        strut_values = np.loadtxt(strut_output / f"{response}{suffix}.out")
        assert reference_values.shape == (25,)
        np.testing.assert_allclose(strut_values, reference_values, rtol=1e-6, atol=1e-6)
        if response == "tangent":
            np.testing.assert_allclose(strut_values[indices], tangents)
