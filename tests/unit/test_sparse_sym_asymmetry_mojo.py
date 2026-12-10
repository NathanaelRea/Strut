import os
import re
import subprocess
from pathlib import Path

from scripts.mojo_target import mojo_build_args, mojo_include_args, mojo_target_args

import pytest

pytestmark = pytest.mark.self_compiling_mojo

_ASYMMETRY = re.compile(
    r"SparseSYM matrix is not symmetric: entry \((\d+), (\d+)\)[^\n]*"
)


def test_sparse_sym_asymmetry_reports_the_first_entry_at_every_thread_count(
    tmp_path,
):
    # Each row block stops at its first asymmetric entry, and the lowest block
    # that found one is reported. The case puts asymmetric entries in several
    # blocks, none in block 0, so the report must name row 70,000 as a serial
    # pass does.
    root = Path(__file__).resolve().parents[2]
    binary = tmp_path / "sparse_sym_asymmetry"
    subprocess.run(
        [
            "uv",
            "run",
            "mojo",
            "build",
            "--Werror",
            *mojo_target_args(),
            *mojo_build_args(),
            *mojo_include_args(),
            str(root / "tests/mojo/sparse_sym_asymmetry_case.mojo"),
            "-o",
            str(binary),
        ],
        cwd=root,
        check=True,
    )
    reports = {}
    for threads in (1, 3, 8):
        proc = subprocess.run(
            [binary],
            env={**os.environ, "STRUT_THREADS": str(threads)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, proc.stdout
        assert f"load blocks: {threads}" in proc.stdout, proc.stdout
        match = _ASYMMETRY.search(proc.stdout)
        assert match, proc.stdout
        assert (int(match.group(1)), int(match.group(2))) == (70_000, 70_001)
        reports[threads] = match.group(0)
    assert reports[3] == reports[1]
    assert reports[8] == reports[1]
