import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_include_args, mojo_target_args

import pytest

pytestmark = pytest.mark.self_compiling_mojo


def test_parallel_tasks_outlive_caller_chunk():
    # Always bounds-checked: the old crash only showed when index checks gave
    # the caller's chunk stack temporaries that reused a dead slot.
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
            str(repo_root / "tests" / "mojo" / "test_parallel_lifetime.mojo"),
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, f"exit {proc.returncode}\n{proc.stdout}"
