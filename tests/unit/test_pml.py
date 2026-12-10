import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_include_args

import pytest

pytestmark = pytest.mark.self_compiling_mojo

ROOT = Path(__file__).resolve().parents[2]


def test_pml2d_reference_matrices():
    subprocess.run(
        ["uv", "run", "mojo", *mojo_include_args(), "tests/mojo/pml_matrices.mojo"],
        cwd=ROOT,
        check=True,
    )
