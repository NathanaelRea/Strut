"""Element sweeps longer than one batch give the same bytes at every thread count.

Shells, 3D beam-columns, quads and continuum elements are computed in parallel
batches and scattered in element order on the calling thread. From the second
batch on, the caller scatters one batch while the workers compute the next, and
any worker may compute any element. Each model below spans three batches of its
families, with material state in every batch, so its outputs must not depend on
`STRUT_THREADS`.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "multi_batch"
THREADS = ("1", "2", "4", "8")
# Timings and progress, which differ from run to run.
NOT_RESULTS = {"analysis_time_us.txt", "phase_times_us.json", "run_progress.json"}


def _run(
    solver: Path, script: Path, work: Path, threads: str, mode: str
) -> dict[str, bytes]:
    # Tcl opens files relative to the script, so each run gets its own copy.
    work.mkdir()
    shutil.copy(script, work)
    proc = subprocess.run(
        [str(solver), mode, script.name, "--output", "."],
        cwd=work,
        env={**os.environ, "STRUT_THREADS": threads},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{threads} threads:\n{proc.stdout}{proc.stderr}"
    return {
        path.name: path.read_bytes()
        for path in work.iterdir()
        if path.is_file() and path.suffix != ".tcl" and path.name not in NOT_RESULTS
    }


@pytest.mark.parametrize(
    ("model", "mode"),
    [
        ("shell_wall", "--input-tcl"),
        ("frame_grid", "--input-tcl"),
        ("plane_block", "--input-tcl"),
        ("plane_block", "--interactive-tcl"),
    ],
)
def test_multi_batch_sweeps_match_across_thread_counts(tmp_path, model, mode):
    solver = find_solver(ROOT)
    script = FIXTURES / f"{model}.tcl"
    outputs = {
        threads: _run(solver, script, tmp_path / f"threads_{threads}", threads, mode)
        for threads in THREADS
    }
    serial = outputs["1"]
    assert serial and all(serial.values()), sorted(serial)
    if model == "plane_block" and mode == "--interactive-tcl":
        # The pinned reversal fails before Tcl continues to five transient steps.
        for name in ("disp.out", "reaction.out", "quad_stress.out", "ssp_stress.out"):
            assert len(serial[name].splitlines()) == 9
    for threads in THREADS[1:]:
        assert sorted(outputs[threads]) == sorted(serial)
        changed = [name for name in serial if outputs[threads][name] != serial[name]]
        assert not changed, f"{threads} threads changed {changed}"
