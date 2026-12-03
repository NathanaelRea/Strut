import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "algorithm",
    ["Newton", "ModifiedNewton", "KrylovNewton", "NewtonLineSearch", "BFGS", "Broyden"],
)
def test_algorithm_recorder_transient_trials(tmp_path, algorithm):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "recorders.tcl"
    script.write_text(
        """
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0 -mass 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
timeSeries Constant 1
pattern Plain 1 1 {load 2 10 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 20
"""
        + f"algorithm {algorithm}\n"
        + """
algorithmRecorder Node -time -file disp.out -node 2 -dof 1 disp
algorithmRecorder Node -time -file vel.out -node 2 -dof 1 vel
algorithmRecorder Node -time -file acc.out -node 2 -dof 1 accel
algorithmRecorder Element -time -file force.out -ele 1 force
integrator Newmark 0.5 0.25
analysis Transient
if {[analyze 2 0.1] != 0} {error "transient solve failed"}
wipe
puts "RECORDER_COMPLETE"
"""
    )

    def run(command):
        result = subprocess.run(
            command, cwd=tmp_path, text=True, capture_output=True, check=True
        )
        assert "RECORDER_COMPLETE" in result.stdout + result.stderr

    run([pinned, script])
    names = ("disp.out", "vel.out", "acc.out", "force.out")
    reference = {name: np.loadtxt(tmp_path / name, ndmin=2) for name in names}
    rows = 2 if algorithm in {"BFGS", "Broyden"} else 4
    for data in reference.values():
        assert len(data) == rows
        assert not data[:, 0].any()
    np.testing.assert_allclose(reference["disp.out"][-1], [0, 0.084])
    np.testing.assert_allclose(reference["vel.out"][-1], [0, 0.88])
    np.testing.assert_allclose(reference["acc.out"][-1], [0, 1.6])
    np.testing.assert_allclose(reference["force.out"][-1], [0, -8.4, 0, 8.4, 0])
    output = tmp_path / "native"
    run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            output,
        ]
    )
    metadata = json.loads((output / ".direct_tcl_recorders.json").read_text())
    paths = {Path(name).name: output / name for name in metadata}
    for name in names:
        np.testing.assert_allclose(
            np.loadtxt(paths[name], ndmin=2), reference[name][:, 1:], atol=1e-12
        )
