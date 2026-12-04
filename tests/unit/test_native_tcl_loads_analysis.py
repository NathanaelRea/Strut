"""Native Tcl load and analysis forms that must report errors."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]

MODEL = """
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 10000 0.5 1
"""


@pytest.mark.parametrize(
    ("command", "diagnostic"),
    [
        (
            "pattern UniformExcitation 1 1 -vel 1",
            "pattern: unsupported unknown UniformExcitation series",
        ),
        (
            "pattern Plain 1 {Pulse 0 1 2 -invalid 1} {}",
            "pattern: unsupported Pulse timeSeries flag -invalid",
        ),
        (
            "pattern MultipleSupports 1 {}",
            "pattern: unsupported pattern MultipleSupports",
        ),
        (
            "timeSeries Linear invalid",
            "timeSeries: unsupported Linear timeSeries without an integer tag",
        ),
        (
            "timeSeries Rectangular 1 0 1 -invalid 2",
            "timeSeries: unsupported Rectangular timeSeries flag -invalid",
        ),
        (
            "algorithm KrylovNewton -initial",
            "algorithm: unsupported algorithm KrylovNewton option -initial",
        ),
        ("load 2 0 -1 0 -pattern 1", "load: unsupported load outside pattern Plain"),
        ("sp 2 2 1 -pattern 1", "sp: unsupported sp outside pattern Plain"),
    ],
)
def test_unsupported_batch_forms_report_error(tmp_path, command, diagnostic):
    entry = tmp_path / "entry.tcl"
    entry.write_text(MODEL + f"catch {{{command}}}\n")
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert proc.stderr == f"native Tcl error: {diagnostic}\n"
    assert not dump.exists()
