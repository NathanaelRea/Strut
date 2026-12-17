import os
import subprocess
from pathlib import Path

import pytest

from scripts.mojo_target import mojo_include_args

pytestmark = pytest.mark.self_compiling_mojo


def test_recorder_format_matches_strfromd():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "-D",
            f"ASSERT={os.environ.get('STRUT_MOJO_ASSERT', 'none')}",
            *mojo_include_args(),
            "tests/mojo/test_recorder_format.mojo",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "recorder format: checked" in result.stdout
