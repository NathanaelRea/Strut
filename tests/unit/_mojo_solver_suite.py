"""Run a solver suite through the test CLI or as a standalone Mojo program."""

import os
import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_build_args, mojo_include_args, mojo_target_args

ROOT = Path(__file__).resolve().parents[2]


def run_solver_suite(suite: str, *args: Path) -> None:
    binary = os.getenv("STRUT_MOJO_TEST_BIN")
    env = None
    if binary:
        command = [binary]
        env = {**os.environ, "STRUT_MOJO_TEST_SUITE": suite}
    else:
        command = [
            "uv",
            "run",
            "mojo",
            "run",
            "--Werror",
            *mojo_target_args(),
            *mojo_build_args(),
            *mojo_include_args(),
            str(ROOT / "tests" / "mojo" / f"test_{suite}.mojo"),
        ]
    subprocess.run([*command, *args], cwd=ROOT, env=env, check=True)
