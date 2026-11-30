"""Native Tcl recorder forms that must report errors."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]

MODEL = """
model basic -ndm 2 -ndf 2
node 2 1 0
node 1 0 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 0}
integrator LoadControl 0.25
analysis Static
"""


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        (
            "recorder Node -binary disp.out -node 2 -dof 1 disp",
            "Node recorder flag -binary",
        ),
        (
            "recorder Node -file disp.out -node 2 -dof 1 incrDisp",
            "Node recorder response incrDisp",
        ),
        (
            "geomTransf Linear 1 -jntOffset 0 0 0 0",
            "geomTransf -jntOffset in positional orientation",
        ),
    ],
)
def test_tcl_recorder_unsupported_forms(tmp_path, command, reason):
    entry = tmp_path / "input.tcl"
    entry.write_text(MODEL + command + "\nanalyze 4\n")
    proc = subprocess.run(
        [
            find_solver(ROOT),
            "--input-tcl",
            entry,
            "--dump-case-input",
            tmp_path / "native.txt",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert reason in proc.stderr
