import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/material_limit_state_axial.tcl"


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_axial_limit_state_accumulates_axial_force_loss(tmp_path, mode):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("OpenSees is unavailable. Run uv run scripts/setup_opensees.py.")
    reference_output = tmp_path / "reference"
    reference_output.mkdir()
    strut_output = tmp_path / "strut"
    subprocess.run(
        [reference, FIXTURE], cwd=reference_output, capture_output=True, check=True
    )
    subprocess.run(
        [find_solver(ROOT), mode, FIXTURE, "--output", strut_output],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )

    for response, target in [
        ("displacement", "node2"),
        ("stress", "ele2"),
        ("tangent", "ele2"),
        ("strain", "ele2"),
    ]:
        reference_values = np.loadtxt(reference_output / f"{response}.out")
        suffix = f"_{target}" if mode == "--input-tcl" else ""
        strut_values = np.loadtxt(strut_output / f"{response}{suffix}.out")
        assert reference_values.shape == (27,)
        np.testing.assert_allclose(strut_values, reference_values, rtol=1e-6, atol=1e-6)
        if response == "tangent":
            np.testing.assert_allclose(
                strut_values[[7, 8, 11]], [1000.0, -1800.0, 0.00001]
            )
