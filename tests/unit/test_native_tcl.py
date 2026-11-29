"""Compare the native Tcl batch builder against the Python conversion path."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from report_native_tcl import ROOT, assert_case_input_matches, staged_case
from solver_runner import find_solver


@pytest.mark.parametrize(
    "name",
    [
        "opensees_example_basic_truss",
        "opensees_source_legacy_example2",
        "opensees_source_verification_planar_truss_elastic",
    ],
)
def test_native_static_truss_case_input(tmp_path, name):
    manifest = ROOT / "tests" / "validation" / name / "direct_tcl_case.json"
    entry = staged_case(manifest, tmp_path / "bundle")
    solver = find_solver(ROOT)
    dump = tmp_path / "native-input.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


def test_unsupported_command_requests_fallback_even_if_caught(tmp_path):
    solver = find_solver(ROOT)
    entry = tmp_path / "unsupported.tcl"
    entry.write_text("catch {mass 1 2 3} message\n")
    dump = tmp_path / "native-input.txt"
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 78
    assert proc.stderr == "native Tcl fallback: mass: unsupported command\n"
    assert not dump.exists()
