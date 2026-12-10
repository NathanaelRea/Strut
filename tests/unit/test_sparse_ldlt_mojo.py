import subprocess
from pathlib import Path

from scripts.mojo_target import (
    MOJO_FP_MODE_ARGS,
    mojo_include_args,
    mojo_target_args,
)

import pytest

pytestmark = pytest.mark.self_compiling_mojo


def test_sparse_ldlt_mojo_suite():
    # Bounds-checked, with the solver's floating-point mode: threaded
    # factorizations and solves must match the serial bits.
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "run",
            "--Werror",
            *mojo_target_args(),
            *MOJO_FP_MODE_ARGS,
            "-D",
            "ASSERT=safe",
            *mojo_include_args(),
            str(repo_root / "tests" / "mojo" / "test_sparse_ldlt.mojo"),
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stdout
