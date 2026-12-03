import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("threads", ["1", "8"])
def test_concrete02_history_layout_recorder_bytes(tmp_path, threads):
    case = tmp_path / "rc.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/gen_synthetic_case.py"),
            "rc_frame3d",
            "--bays",
            "1",
            "--bays-z",
            "1",
            "--stories",
            "1",
            "--steps",
            "12",
            "--system",
            "SparseSYM",
            "--output",
            str(case),
        ],
        check=True,
    )
    recorders = []
    for layout in ("0", "1"):
        output = tmp_path / layout
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run_strut_case.py"),
                "--input",
                str(case),
                "--output",
                str(output),
                "--backend",
                "cpu",
            ],
            cwd=ROOT,
            env=dict(
                os.environ, STRUT_THREADS=threads, STRUT_FIBER_DEFER_HISTORY=layout
            ),
            check=True,
        )
        recorders.append({p.name: p.read_bytes() for p in output.glob("*.out")})
    assert recorders[0]
    assert recorders[0] == recorders[1]
