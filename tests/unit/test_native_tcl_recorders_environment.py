"""Native Tcl recorder forms: compute-only runs and unsupported forms."""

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


def test_compute_only_drops_explicit_record_samples(tmp_path):
    # `record` queues samples of the displacement recorders; compute-only runs
    # drop the recorders, so the samples must go too.
    entry = tmp_path / "input.tcl"
    entry.write_text(
        MODEL + "recorder Node -file disp.out -node 2 -dof 1 disp\nrecord\nanalyze 4\n"
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output, "--compute-only"],
        check=True,
        capture_output=True,
    )
    assert (output / "analysis_time_us.txt").exists()
