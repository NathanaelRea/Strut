import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_include_args


def test_ramberg_osgood_steel_cyclic_material_history():
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            *mojo_include_args(),
            "tests/mojo/ramberg_osgood_steel_path.mojo",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )
