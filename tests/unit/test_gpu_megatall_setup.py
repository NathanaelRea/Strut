"""Calibration runs once before the first sample even when CPU runs first."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[2] / "benchmark/gpu/run_megatall.py"


def test_prepare_before_samples(tmp_path, monkeypatch):
    calls = []
    output = tmp_path / "bench"
    floors = {"STRUT_GPU_MIN_SHELL": "16384"}
    monkeypatch.setenv("STRUT_GPU_MIN_STEEL02", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [str(RUNNER), str(output), "--threads", "3", "--repeat", "2", "--timing-only"],
    )

    def check_output(cmd, **kwargs):
        if "--prepare" in cmd:
            assert "gpu_guard.py" in cmd[1]
            assert kwargs["env"]["STRUT_THREADS"] == "3"
            calls.append("prepare")
            return json.dumps(
                {"calibration": "measured", "thresholds": floors}
            ).encode()
        return b"1.0"

    def run(cmd, **kwargs):
        if "--backend" in cmd:
            backend = cmd[cmd.index("--backend") + 1]
            calls.append(backend)
            env = kwargs["env"]
            assert env["STRUT_THREADS"] == "3"
            if backend == "gpu":
                assert "gpu_guard.py" in cmd[1]
                assert not any("run_calibrated_gpu" in arg for arg in cmd)
                assert "STRUT_GPU_MIN_STEEL02" not in env
                assert env["STRUT_GPU_MIN_SHELL"] == "16384"
            target = Path(cmd[cmd.index("--output") + 1])
            (target / "analysis_time_us.txt").write_text("1000000")
            (target / "phase_times_us.json").write_text(
                json.dumps(
                    {
                        "linear_symbolic_us": 1,
                        "linear_solve_us": 1,
                        "gpu_factorizations": 40 if backend == "gpu" else 0,
                    }
                )
            )
            kwargs["stdout"].write(
                "sparse LDLT analysis: flops=123\n" + "LDLT numeric us: 1\n" * 40
            )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "check_output", check_output)
    runpy.run_path(str(RUNNER), run_name="__main__")
    assert calls == ["prepare", "cpu", "gpu", "gpu", "cpu"]
    report = json.loads((output / "summary.json").read_text())
    assert report["gpu_setup"]["calibration"] == "measured"
    assert report["gpu_setup"]["wall_s"] >= 0
    assert report["median_analysis_s"] == {"cpu": 1, "gpu": 1}
