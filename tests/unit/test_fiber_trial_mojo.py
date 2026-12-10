import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_build_args, mojo_target_args

import pytest

pytestmark = pytest.mark.self_compiling_mojo


def test_fiber_trial_cache_tracks_instance_and_history():
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            *mojo_target_args(),
            *mojo_build_args(),
            "-I",
            str(root / "src/mojo"),
            str(root / "tests/mojo/test_fiber_trial.mojo"),
        ],
        cwd=root,
        check=True,
    )
