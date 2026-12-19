import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from simulation.excitation import motion
from simulation.suites import DOMAINS, select
from simulation.timing import check_recorders, read_window


def test_pr_cases_are_stratified_and_repeatable():
    cases = select("pr", 42)
    assert cases == select("pr", 42)
    assert len({case.name for case in cases}) == len(cases)
    for group in ("reference", "rotating"):
        current = [case for case in cases if case.group == group]
        other = [case for case in select("pr", 43) if case.group == group]
        assert {case.domain for case in current} == set(DOMAINS)
        assert (current == other) == (group == "reference")
    assert motion(42, 50) == motion(42, 400)[:51]


def test_replay_is_stable_across_processes(tmp_path):
    case = select("boundary", 17)[0]
    for salt in ("12", "131"):
        subprocess.run(
            [
                sys.executable,
                *case.reproduce.split()[2:],
                "--generate-only",
                "--output",
                str(tmp_path / salt),
            ],
            cwd=ROOT,
            env=dict(os.environ, PYTHONHASHSEED=salt),
            check=True,
        )
    generated = [file.read_bytes() for file in tmp_path.glob("*/*/input.json")]
    assert len(generated) == 2
    assert generated[0] == generated[1]
    assert json.loads(generated[0]) == case.generate()


def test_missing_or_nonfinite_recorder_is_an_error(tmp_path):
    path = tmp_path / "disp.out"
    path.write_text("1 2")
    with pytest.raises(ValueError, match="missing recorder"):
        check_recorders(tmp_path, ["other.out"])
    path.write_text("1 nan")
    with pytest.raises(ValueError, match="non-finite"):
        check_recorders(tmp_path, ["disp.out"])


def test_invalid_window(tmp_path):
    for raw in ("{}", '{"steps": true}', "invalid"):
        (tmp_path / "transient_window.json").write_text(raw)
        with pytest.raises(ValueError):
            read_window(tmp_path, 2, 5)
