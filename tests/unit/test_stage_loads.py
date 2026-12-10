import os
import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_include_args

import pytest

pytestmark = pytest.mark.self_compiling_mojo


def test_stage_loads_evaluate_and_freeze():
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "--fp-mode",
            "contract=off",
            "-D",
            f"ASSERT={os.environ.get('STRUT_MOJO_ASSERT', 'none')}",
            *mojo_include_args(),
            str(root / "tests/mojo/test_stage_loads.mojo"),
        ],
        cwd=root,
        check=True,
    )
