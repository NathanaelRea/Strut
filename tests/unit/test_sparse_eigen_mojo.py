import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_include_args, mojo_target_args

import pytest

pytestmark = pytest.mark.self_compiling_mojo


@pytest.mark.parametrize("suite", ["test_sparse_eigen.mojo", "test_modal_eigen.mojo"])
def test_sparse_eigen_mojo_suite(suite):
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "run",
            *mojo_target_args(),
            *mojo_include_args(),
            str(repo_root / "tests" / "mojo" / suite),
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stdout
