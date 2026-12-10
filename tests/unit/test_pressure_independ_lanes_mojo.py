import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_build_args, mojo_include_args, mojo_target_args

import pytest

pytestmark = pytest.mark.self_compiling_mojo


def test_pressure_independ_lanes_mojo_suite():
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "run",
            *mojo_target_args(),
            *mojo_build_args(),
            *mojo_include_args(),
            str(repo_root / "tests" / "mojo" / "test_pressure_independ_lanes.mojo"),
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stdout
