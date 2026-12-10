import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_build_args, mojo_include_args

import pytest

pytestmark = pytest.mark.self_compiling_mojo

ROOT = Path(__file__).resolve().parents[2]


def test_kikuchi_bearing_reference_tangent():
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            *mojo_include_args(),
            *mojo_build_args(),
            "tests/mojo/kikuchi_bearing_tangent.mojo",
        ],
        cwd=ROOT,
        check=True,
    )
