import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_include_args, mojo_target_args

import pytest

pytestmark = pytest.mark.self_compiling_mojo


def test_ordered_pipeline_mojo_suite():
    # Always bounds-checked, so a slot outside the result buffers fails loudly.
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "run",
            "--Werror",
            *mojo_target_args(),
            "-D",
            "ASSERT=safe",
            *mojo_include_args(),
            str(repo_root / "tests" / "mojo" / "test_ordered_pipeline.mojo"),
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, f"exit {proc.returncode}\n{proc.stdout}"
