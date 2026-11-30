"""Native Tcl section forms that must report errors."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("nDMaterial Unknown 1 100", "nDMaterial: unsupported nDMaterial Unknown"),
        ("section Unknown 1 100", "section: unsupported section type Unknown"),
        (
            "section Fiber 1 -noCentroid {}",
            "section: unsupported Fiber section option -noCentroid",
        ),
        (
            "section Fiber 1 { patch Unknown }",
            "patch: unsupported patch type Unknown",
        ),
    ],
)
def test_section_family_error(tmp_path, command, message):
    entry = tmp_path / "unsupported.tcl"
    entry.write_text(f"model basic -ndm 2\ncatch {{ {command} }}\n")
    solver = find_solver(ROOT)
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", tmp_path / "native.txt"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert proc.stderr.strip() == f"native Tcl error: {message}"
