"""Calibration runs once before the first sample even when CPU runs first."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "benchmark/gpu/run_megatall.py"


@pytest.mark.parametrize(
    ("cli_threads", "env_threads", "selected_threads", "tuning"),
    [
        ("3", "5", "3", {}),
        (None, "5", "5", {}),
        (
            None,
            None,
            "7",
            {
                "STRUT_GPU_WORKERS": "7",
                "STRUT_GPU_TUNED_PREFIX": "30",
                "STRUT_GPU_TREE_CACHE": "test-cache",
                "STRUT_GPU_TREE_WORKERS": "7,6,8",
            },
        ),
        (None, None, None, {}),
    ],
)
def test_prepare_before_samples(
    tmp_path, monkeypatch, cli_threads, env_threads, selected_threads, tuning
):
    calls = []
    output = tmp_path / "bench"
    baseline = tmp_path / "baseline-strut"
    baseline.touch()
    floors = {"STRUT_GPU_MIN_SHELL": "16384"}
    monkeypatch.setenv("STRUT_GPU_WORKERS", "99")
    monkeypatch.setenv("STRUT_GPU_TUNED_PREFIX", "99")
    monkeypatch.setenv("STRUT_GPU_MIN_STEEL02", "1")
    monkeypatch.delenv("STRUT_THREADS", raising=False)
    if env_threads is not None:
        monkeypatch.setenv("STRUT_THREADS", env_threads)
    argv = [
        str(RUNNER),
        str(output),
        "--baseline-cpu",
        str(baseline),
        "--repeat",
        "2",
        "--timing-only",
    ]
    if cli_threads is not None:
        argv.extend(("--threads", cli_threads))
    monkeypatch.setattr(sys, "argv", argv)

    def check_output(cmd, **kwargs):
        if "--prepare" in cmd:
            assert "gpu_guard.py" in cmd[1]
            env = kwargs["env"]
            assert env.get("STRUT_THREADS") == (cli_threads or env_threads)
            assert "STRUT_GPU_WORKERS" not in env
            assert "STRUT_GPU_TUNED_PREFIX" not in env
            calls.append("prepare")
            return json.dumps(
                {"calibration": "measured", "thresholds": floors, "tuning": tuning}
            ).encode()
        return b"1.0"

    def run(cmd, **kwargs):
        if "--backend" in cmd:
            backend = cmd[cmd.index("--backend") + 1]
            calls.append("baseline" if cmd[0] == str(baseline) else backend)
            env = kwargs["env"]
            assert env.get("STRUT_THREADS") == selected_threads
            expected = tuning if backend == "gpu" else {}
            for name in (
                "STRUT_GPU_WORKERS",
                "STRUT_GPU_TUNED_PREFIX",
                "STRUT_GPU_TREE_CACHE",
                "STRUT_GPU_TREE_WORKERS",
            ):
                assert env.get(name) == expected.get(name)
            if backend == "gpu":
                assert "gpu_guard.py" in cmd[1]
                assert not any("run_calibrated_gpu" in arg for arg in cmd)
                assert "STRUT_GPU_MIN_STEEL02" not in env
                assert env["STRUT_GPU_MIN_SHELL"] == "16384"
            target = Path(cmd[cmd.index("--output") + 1])
            warmup = target.name == "gpu-warmup"
            if warmup:
                calls[-1] = "warmup"
                kwargs["stdout"].write(
                    "Calibrating Strut GPU for this elimination tree...\nGPU LDLT trial panels: 0 median ns: 45000000 workers: 6\n"
                )
            if expected:
                kwargs["stdout"].write("GPU LDLT panels: 0 of 100 workers: 6\n")
            (target / "analysis_time_us.txt").write_text(
                "9000000" if warmup else "1000000"
            )
            (target / "phase_times_us.json").write_text(
                json.dumps(
                    {
                        "linear_symbolic_us": 1,
                        "linear_solve_us": 1,
                        "gpu_factorizations": 40
                        if backend == "gpu" and not expected
                        else 0,
                        "calibrated_cpu_factorizations": 40 if expected else 0,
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
    assert calls == [
        "prepare",
        *(["warmup"] if tuning else []),
        "baseline",
        "cpu",
        "gpu",
        "gpu",
        "cpu",
        "baseline",
    ]
    report = json.loads((output / "summary.json").read_text())
    assert report["gpu_setup"]["calibration"] == "measured"
    assert report["gpu_setup"]["wall_s"] >= 0
    assert report["gpu_setup"]["tuning"] == tuning
    if tuning:
        assert report["gpu_setup"]["tree_trials"] == [
            {"gpu_panels": 0, "median_factor_s": 0.045, "workers": 6}
        ]
        assert report["gpu_setup"]["gpu_panels"] == 0
        assert report["gpu_setup"]["factor_workers"] == 6
    assert report["threads"] == (int(selected_threads) if selected_threads else None)
    assert report["median_analysis_s"] == {"baseline": 1, "cpu": 1, "gpu": 1}
