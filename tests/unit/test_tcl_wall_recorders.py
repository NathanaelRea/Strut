import json
import subprocess
from pathlib import Path

import numpy as np

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/elem_esfi_mvlem_3d_eave.tcl"


def test_interactive_wall_recorders_match_batch(tmp_path):
    solver = find_solver(ROOT)
    script = tmp_path / FIXTURE.name
    script.write_bytes(FIXTURE.read_bytes())
    for directory, flags in (
        ("batch", ["--input-tcl", script, "--dump-recorders", "recorders.json"]),
        ("interactive", ["--interactive-tcl", script]),
        ("replay", ["--interactive-tcl", script, "--replay-mode", "live"]),
    ):
        result = subprocess.run(
            [solver, *flags, "--output", directory],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, f"{directory}: {result.stderr}"

    batch_recorders = {
        recorder["raw_path"]: recorder
        for recorder in json.loads((tmp_path / "recorders.json").read_text())[
            "recorders"
        ]
        if recorder["type"] == "sfi_wall_response"
    }
    replay = tmp_path / "replay"
    replay_recorders = json.loads((replay / ".direct_tcl_recorders.json").read_text())

    # The fixture's opening wipe advances live replay to its second domain.
    responses = {
        "curvature.out": ("curvature", 1),
        "shear.out": ("sheardef", 1),
        "strain.out": ("panel_strain", 3),
        "stress.out": ("panel_stress", 3),
        "steelx.out": ("strain_stress_steelx", 2),
        "steely.out": ("strain_stress_steely", 2),
    }
    assert batch_recorders.keys() == responses.keys()
    for filename, (response, width) in responses.items():
        recorder = batch_recorders[filename]
        replay_path = f"__strut_domains/2/{filename}"
        assert recorder["response"] == response
        assert recorder["elements"] == [1]
        assert recorder["include_time"] is False
        assert replay_recorders[replay_path] == {
            "category": recorder["type"],
            "include_time": recorder["include_time"],
        }

        expected = np.loadtxt(tmp_path / "batch" / filename, ndmin=2)
        # Five preload, eighty cyclic, and six transient steps.
        assert expected.shape == (91, width)
        assert np.any(expected != 0), filename
        for path in (tmp_path / "interactive" / filename, replay / replay_path):
            actual = np.loadtxt(path, ndmin=2)
            assert actual.shape == expected.shape
            np.testing.assert_allclose(
                actual, expected, rtol=5e-6, atol=1e-10, err_msg=str(path)
            )


def test_live_sfi_wall_tangent_accumulates_after_initialization(tmp_path):
    # OpenSees 3.8.0 adds the current tangent into the same matrix on each
    # Newton iteration. An explicit initialize seeds it with initial stiffness.
    model = """
wipe
model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 0 36
fix 1 1 1 1
uniaxialMaterial SteelMPF 1 58.4 58.4 29000.0 0.01 0.01 20.0 0.925 0.15
uniaxialMaterial ConcreteCM 2 -8.0 -0.0024 5400.0 15.0 1.022 0.34 0.00008 1.2 10000.0 -GapClose 0
nDMaterial FSAM 3 0.0 1 1 2 0.0074 0.0074 0.2 0.012
element SFI_MVLEM 1 1 2 2 0.4 -thick 6 6 -width 8 8 -mat 3 3
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1.0e-5 100
algorithm Newton
timeSeries Linear 1
pattern Plain 1 1 {load 2 0.0 -100.0 0.0}
integrator LoadControl 0.1
analysis Static
"""
    steps = """
for {set i 0} {$i < 5} {incr i} {
    puts "STEP [analyze 1] [testIter] [nodeDisp 2 2]"
}
wipe
"""
    for initialization, counts, final in (
        ("", [2, 11, 20, 25, 28], -0.0025508908668932734),
        ("initialize", [8, 18, 24, 27, 30], -0.0023400067582888297),
    ):
        script = tmp_path / "wall.tcl"
        script.write_text(model + initialization + steps)
        result = subprocess.run(
            [
                find_solver(ROOT),
                "--interactive-tcl",
                script,
                "--replay-mode",
                "live",
                "--output",
                tmp_path / (initialization or "implicit"),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        rows = [
            line.split()
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("STEP ")
        ]
        assert [int(row[1]) for row in rows] == [0] * 5
        assert [int(row[2]) for row in rows] == counts
        np.testing.assert_allclose(float(rows[-1][3]), final, rtol=1e-12)
