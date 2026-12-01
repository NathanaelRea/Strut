import os
import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_include_args


def test_typed_case_session(tmp_path):
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "-D",
            f"ASSERT={os.environ.get('STRUT_MOJO_ASSERT', 'none')}",
            *mojo_include_args(),
            str(root / "tests/mojo/test_case_session.mojo"),
            str(tmp_path),
        ],
        cwd=root,
        check=True,
    )
