import json
import os
from types import SimpleNamespace

import pytest
from strut import _cpu_calibration as cpu
from strut import _gpu_calibration as probes


def _samples():
    lines = ["dispatch 2 1250"] * probes.tuning.BANDWIDTH_CALIBRATION_STEPS
    for family in ("copy", "shell"):
        for size, timing in ((512, 70), (1024, 99), (2048, 80), (4096, 72)):
            lines.extend([f"{family} {size} 1 100", f"{family} {size} 2 {timing}"] * 3)
    return "\n".join(lines)


def test_crossover_requires_two_successive_wins():
    assert cpu._crossovers(_samples()) == {
        "STRUT_BULK_MIN_ELEMENTS": 2048,
        "STRUT_SHELL_MIN_WORK": 1024,
    }
    with pytest.raises(ValueError, match="Incomplete"):
        cpu._crossovers(_samples().replace("shell 1024 2 99", "", 1))


@pytest.fixture
def machine(tmp_path, monkeypatch):
    host = tmp_path / "strut"
    host.write_bytes(b"solver")
    profile = {
        "workers": 8,
        "l2_bytes": 512 << 10,
        "l3_bytes": None,
        "logical_cpus": list(range(8)),
    }
    for key in (
        *cpu._LIMITS,
        *cpu.hardware_env(profile),
        "STRUT_THREADS",
        "STRUT_CPU_CALIBRATE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STRUT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cpu, "solver_host", lambda: host)
    monkeypatch.setattr(cpu, "hardware_profile", lambda: profile)
    return host, profile


def test_cache_lifecycle_and_explicit_overrides(machine, monkeypatch, capsys):
    host, profile = machine
    hints = {"STRUT_BULK_WORKERS": 4}
    monkeypatch.setattr(cpu, "_measure", lambda *a: {"settings": hints})
    cpu.main(["--quick"])
    capsys.readouterr()
    cpu.main(["--show"])
    assert json.loads(capsys.readouterr().out)["calibration"]["settings"] == hints
    assert cpu.defaults(host)["STRUT_BULK_WORKERS"] == "4"
    assert "STRUT_BULK_WORKERS" not in cpu.defaults(host, gpu=True)
    with monkeypatch.context() as patch:
        patch.setenv("STRUT_CPU_CALIBRATE", "0")
        assert cpu.defaults(host) == cpu.hardware_env(profile)
    with monkeypatch.context() as patch:
        patch.setenv("STRUT_THREADS", "3")
        patch.setenv("STRUT_L2_BYTES", "1234")
        cpu.prepare()
        assert os.getenv("STRUT_THREADS") == "3"
        assert os.getenv("STRUT_L2_BYTES") == "1234"
        assert "STRUT_BULK_WORKERS" not in os.environ
    path = cpu._path(host, profile)
    assert cpu._path(host, {**profile, "logical_cpus": [1]}) != path
    cpu.main(["--reset"])
    assert not path.exists()
    cpu.main([])
    host.write_bytes(b"new solver")
    assert cpu._path(host, profile) != path


@pytest.mark.parametrize(
    "content",
    [
        "oops",
        "null",
        '{"settings":{"PATH":1}}',
        '{"settings":{"STRUT_BULK_WORKERS":true}}',
    ],
)
def test_untrusted_cache_cannot_override_environment(machine, content):
    host, profile = machine
    path = cpu._path(host, profile)
    path.parent.mkdir()
    path.write_text(content)
    assert cpu.defaults(host) == cpu.hardware_env(profile)


def test_full_cpu_calibration_selects_saturation_and_significant_gains(
    machine, monkeypatch
):
    host, profile = machine
    monkeypatch.setenv("STRUT_THREADS", "6")
    monkeypatch.setattr(
        cpu.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=_samples())
    )
    monkeypatch.setattr(
        probes,
        "_bandwidth",
        lambda host, env, n: {"median_bytes_per_ns": {1: 5, 2: 10, 4: 19.8, 6: 20}[n]},
    )

    def probe(host, env, workers, share, shape):
        assert share == 0 and env["STRUT_BACKEND"] == "cpu"
        time = 80 if env.get("STRUT_LDLT_CACHE_ROWS") == "128" else 100
        if env.get("STRUT_LDLT_WORK_PERCENT") == "50":
            time -= 1
        return {"median_ns": time}

    monkeypatch.setattr(probes, "_probe", probe)
    result = cpu._measure(host, profile, False)
    assert list(result["bandwidth_gb_s"]) == [1, 2, 4, 6]
    settings = result["settings"]
    assert settings["STRUT_BULK_WORKERS"] == 4
    assert settings["STRUT_LDLT_CACHE_ROWS"] == 128
    assert "STRUT_LDLT_WORK_PERCENT" not in settings
    assert "STRUT_LDLT_WAIT_PERCENT" not in settings


def test_single_worker_quick_does_not_launch_parallel_probes(machine, monkeypatch):
    monkeypatch.setenv("STRUT_THREADS", "1")
    assert cpu._measure(*machine, True)["settings"] == {}


def test_transient_ldlt_win_is_not_saved(machine, monkeypatch):
    monkeypatch.setenv("STRUT_THREADS", "1")
    attempts = []

    def probe(host, env, workers, share, shape):
        if env.get("STRUT_LDLT_CACHE_ROWS") == "64":
            attempts.append(shape)
            if len(attempts) <= 3:
                return {"median_ns": 50}
        return {"median_ns": 100}

    monkeypatch.setattr(probes, "_probe", probe)
    assert cpu._measure(*machine, False)["settings"] == {}
    assert len(attempts) == 6
