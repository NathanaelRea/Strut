"""Native Tcl uniaxial material forms that must report errors."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        ("Steel4 3 40 200 -unknown", "Steel4 option -unknown"),
        ("Concrete02 3 -40 -0.002 -8 -0.005", "Concrete02 without rat, ft and Ets"),
    ],
)
def test_uniaxial_material_forms_report_error(tmp_path, command, reason):
    entry = tmp_path / "unsupported.tcl"
    entry.write_text(
        f"model BasicBuilder -ndm 2 -ndf 2\ncatch {{uniaxialMaterial {command}}}\n"
    )
    dump = tmp_path / "native.txt"
    proc = subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert proc.stderr == f"native Tcl error: uniaxialMaterial: unsupported {reason}\n"
    assert not dump.exists()
