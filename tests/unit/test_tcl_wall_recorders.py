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
