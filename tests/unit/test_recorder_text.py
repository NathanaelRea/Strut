import os
import subprocess
from pathlib import Path

import pytest

from scripts.mojo_target import mojo_include_args

pytestmark = pytest.mark.self_compiling_mojo


def test_recorder_row_matches_string_formatting():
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
            str(root / "tests/mojo/test_recorder_text.mojo"),
        ],
        cwd=root,
        check=True,
    )
