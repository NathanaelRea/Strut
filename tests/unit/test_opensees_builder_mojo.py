import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_build_args, mojo_include_args, mojo_target_args


def test_opensees_builder_mojo_suite(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    binary = tmp_path / "test_opensees_builder"
    build = subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "build",
            "-j",
            "2",
            "--Werror",
            *mojo_target_args(),
            *mojo_build_args(),
            *mojo_include_args(),
            str(repo_root / "tests" / "mojo" / "test_opensees_builder.mojo"),
            "-o",
            str(binary),
        ],
        cwd=repo_root,
        capture_output=True,
        check=False,
        text=True,
    )
    assert build.returncode == 0, build.stdout + build.stderr

    run = subprocess.run(
        [binary], cwd=repo_root, capture_output=True, text=True, check=False
    )
    assert run.returncode == 0, run.stdout + run.stderr
