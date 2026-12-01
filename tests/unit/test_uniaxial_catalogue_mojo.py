import os
import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_include_args


def test_uniaxial_catalogue():
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "-D",
            f"ASSERT={os.environ.get('STRUT_MOJO_ASSERT', 'none')}",
            *mojo_include_args(),
            str(root / "tests/mojo/test_uniaxial_catalogue.mojo"),
        ],
        cwd=root,
        check=True,
    )
