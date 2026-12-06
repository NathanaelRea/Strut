import os
import subprocess
from pathlib import Path


def test_recorder_format_matches_strfromd():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "-D",
            f"ASSERT={os.environ.get('STRUT_MOJO_ASSERT', 'none')}",
            "-I",
            "src/mojo",
            "tests/mojo/test_recorder_format.mojo",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "recorder format: checked" in result.stdout
