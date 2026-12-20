"""Verify actual timer boundaries and recorder transparency in both drivers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from simulation.suites import Scenario
from simulation.timing import read_window
from solver_runner import find_solver


@pytest.mark.parametrize("domain", ["elastic-frame", "rc-frame"])
def test_window_preserves_output_and_rejects_empty_measurement(tmp_path, domain):
    case = tmp_path / "input.json"
    case.write_text(json.dumps(Scenario(12345, domain, warmup=3, steps=7).generate()))
    solver = find_solver(ROOT)

    def solve(name, warmup):
        out = tmp_path / name
        env = dict(os.environ, STRUT_TRANSIENT_WARMUP_STEPS=warmup, STRUT_THREADS="1")
        return subprocess.run(
            [solver, "--input", case, "--output", out], env=env, check=False
        ).returncode

    assert solve("control", "") == 0
    assert not (tmp_path / "control/transient_window.json").exists()
    assert solve("timed", "3") == 0
    assert read_window(tmp_path / "timed", 3, 7)["iterations"] >= 7
    files = list((tmp_path / "control").glob("*.out"))
    assert files
    for path in files:
        assert path.read_bytes() == (tmp_path / "timed" / path.name).read_bytes()
    assert solve("timed", "10") != 0
    assert not (tmp_path / "timed/transient_window.json").exists()
