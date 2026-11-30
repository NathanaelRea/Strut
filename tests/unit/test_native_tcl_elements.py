"""Native Tcl element forms that must report errors."""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def test_unsupported_element_option_reports_error(tmp_path):
    entry = tmp_path / "unsupported.tcl"
    entry.write_text(
        """
model basic -ndm 2
node 1 0 0
node 2 1 0
element twoNodeLink 1 1 2 -mat 1 -dir 1 -unsupported
"""
    )
    result = subprocess.run(
        [
            find_solver(ROOT),
            "--input-tcl",
            entry,
            "--dump-case-input",
            tmp_path / "case",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert (
        result.stderr
        == "native Tcl error: element: unsupported twoNodeLink option -unsupported\n"
    )


def test_tagged_beam_integration_reports_error(tmp_path):
    entry = tmp_path / "unsupported.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
section Elastic 1 1000 1 1
geomTransf Linear 1
beamIntegration UserDefined 1 2 1 1 .1 .9 .5 .5
element forceBeamColumn 1 1 2 1 1
"""
    )
    result = subprocess.run(
        [
            find_solver(ROOT),
            "--input-tcl",
            entry,
            "--dump-case-input",
            tmp_path / "case",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert (
        result.stderr
        == "native Tcl error: element: unsupported forceBeamColumn custom integration\n"
    )
