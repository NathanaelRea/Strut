import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "removal",
    ["remove loadPattern 1", "remove recorders"],
)
def test_preanalysis_remove_keeps_live_recorders(tmp_path, removal):
    # A removal before the first analysis must not free the sinks that the
    # remaining recorders still write through.
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "removal.tcl"
    script.write_text(
        f"""
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100.0
element truss 1 1 2 1.0 1
recorder Node -file first.out -node 2 -dof 1 disp
timeSeries Linear 1
pattern Plain 1 1 {{ load 2 1.0 0.0 }}
{removal}
recorder Node -file second.out -node 2 -dof 1 disp
pattern Plain 2 1 {{ load 2 2.0 0.0 }}
system BandGeneral
numberer Plain
constraints Plain
integrator LoadControl 1.0
algorithm Linear
analysis Static
if {{[analyze 3] != 0}} {{error "analysis failed"}}
wipe
"""
    )
    subprocess.run([pinned, script], cwd=tmp_path, capture_output=True, check=True)
    output = tmp_path / "native"
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            output,
        ],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )
    metadata = json.loads((output / ".direct_tcl_recorders.json").read_text())
    paths = {Path(name).name: output / name for name in metadata}
    for name in ("first.out", "second.out"):
        reference = (tmp_path / name).read_text()
        if not reference.strip():
            assert name not in paths or not paths[name].read_text().strip()
            continue
        np.testing.assert_allclose(
            np.loadtxt(paths[name], ndmin=2),
            np.loadtxt(tmp_path / name, ndmin=2),
            atol=1e-12,
        )
