import subprocess
from pathlib import Path
from scripts.mojo_target import mojo_include_args

import pytest

pytestmark = pytest.mark.self_compiling_mojo


def test_continuum_element_stiffness_force_and_mass():
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            *mojo_include_args(),
            str(root / "tests/mojo/test_continuum.mojo"),
        ],
        cwd=root,
        check=True,
    )
