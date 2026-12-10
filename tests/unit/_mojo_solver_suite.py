"""Run a solver suite through the test CLI or as a standalone Mojo program."""

import os
import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_build_args, mojo_include_args, mojo_target_args

ROOT = Path(__file__).resolve().parents[2]


def run_solver_suite(
    suite: str, *args: Path, expected_tests: int | None = None
) -> None:
    """Run `suite`; with `expected_tests`, also check that many Mojo tests ran and passed."""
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
    if expected_tests is None:
        subprocess.run([*command, *args], cwd=ROOT, env=env, check=True)
        return
    proc = subprocess.run(
        [*command, *args],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout
    # A TestSuite that finds no tests still exits 0, so count them.
    summary = f"{expected_tests} tests run: {expected_tests} passed"
    assert summary in proc.stdout, proc.stdout
