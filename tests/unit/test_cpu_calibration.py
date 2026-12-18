import json
import os
from types import SimpleNamespace

import pytest
from strut import _cpu_calibration as cpu
from strut import _gpu_calibration as probes


def _samples():
    lines = ["dispatch 2 25"] * probes.tuning.BANDWIDTH_CALIBRATION_STEPS
    for family in ("copy", "shell", *cpu._ASSEMBLY):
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
        "STRUT_L3_BYTES",
        "STRUT_FIBER_DEFER_HISTORY",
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

    def solve(host, env, workers, shape):
        assert workers == 6
        return 80 if env.get("STRUT_LDLT_SOLVE_PERCENT") == "200" else 100

    monkeypatch.setattr(cpu, "_solve_time", solve)

    def probe(host, env, workers, share, shape):
        assert share == 0 and env["STRUT_BACKEND"] == "cpu"
        time = 80 if env.get("STRUT_LDLT_CACHE_ROWS") == "128" else 100
        if env.get("STRUT_LDLT_WORK_PERCENT") == "50":
            time -= 1
        if env.get("STRUT_LDLT_DAG_PERCENT") == "50":
            time -= 10
        return {"median_ns": time}

    monkeypatch.setattr(probes, "_probe", probe)
    result = cpu._measure(host, profile, False)
    assert list(result["bandwidth_gb_s"]) == [1, 2, 4, 6]
    settings = result["settings"]
    assert settings["STRUT_BULK_WORKERS"] == 4
    assert settings["STRUT_BULK_ELEMENTS_PER_WORKER"] == 1024
    assert settings["STRUT_LDLT_DAG_PERCENT"] == 50
    assert settings["STRUT_LDLT_SOLVE_PERCENT"] == 200
    assert all(settings[key] == 1024 for key in cpu._ASSEMBLY.values())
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


def test_dispatch_filters_unrealistic_crossovers():
    assert not cpu._crossovers(_samples(), dispatch_ns=51)


def test_solve_requires_complete_positive_samples(monkeypatch):
    def samples(value):
        monkeypatch.setattr(cpu, "_timings", lambda *args: value)
        return cpu._solve_time("host", {}, 4, "wide")

    n = probes.tuning.HYBRID_CALIBRATION_STEPS
    assert samples("solve 4 100\n" * n) == 100
    with pytest.raises(ValueError, match="Incomplete"):
        samples("solve 4 100\n")
    for invalid in ("solve 4 0", "solve 2 100"):
        with pytest.raises(ValueError, match="Invalid"):
            samples(invalid)


def test_quick_respects_overrides_and_skips_full_trials(machine, monkeypatch):
    monkeypatch.setenv("STRUT_BULK_MIN_ELEMENTS", "8192")
    monkeypatch.setenv("STRUT_SHELL_MIN_WORK", "64")

    def timings(host, env, flag, workers):
        assert flag == "--calibrate-cpu-shells" and workers == 2
        return _samples()

    monkeypatch.setattr(cpu, "_timings", timings)
    monkeypatch.setattr(
        probes, "_bandwidth", lambda host, env, n: {"median_bytes_per_ns": n}
    )
    result = cpu._measure(*machine, True)
    assert result["settings"] == {"STRUT_BULK_WORKERS": 8}
    assert set(result["bandwidth_gb_s"]) == {1, 8}


def test_extended_calibration_survives_portable_and_native_selection(
    machine, monkeypatch
):
    from strut import _optimize

    host, profile = machine
    settings = {
        "STRUT_BULK_ELEMENTS_PER_WORKER": 32768,
        "STRUT_LDLT_DAG_PERCENT": 50,
        "STRUT_LDLT_SOLVE_PERCENT": 200,
        "STRUT_FIBER_HISTORY_MIN_BYTES": 32 << 20,
        "STRUT_FRAME2D_MIN_WORK": 512,
        "STRUT_FRAME3D_MIN_WORK": 256,
        "STRUT_CONTINUUM_MIN_WORK": 2048,
        "STRUT_SURFACE_MIN_WORK": 128,
    }
    data = {"settings": settings}
    path = cpu._path(host, profile)
    cpu.store(path, data)
    portable = cpu.defaults(host)
    native = _optimize._settings(profile, cpu._read(path))
    for key, value in settings.items():
        assert portable[key] == native[key] == str(value)
    monkeypatch.setenv("STRUT_LDLT_DAG_PERCENT", "100")
    assert cpu._path(host, profile) != path
    assert _optimize._settings(profile, data)["STRUT_LDLT_DAG_PERCENT"] == "100"


@pytest.mark.skipif(
    not os.getenv("STRUT_MOJO_TEST_BIN"), reason="requires compiled solver"
)
def test_cpu_calibration_probes_validate_results():
    from strut import _fiber_calibration

    host = os.environ["STRUT_MOJO_TEST_BIN"]
    env = {
        **os.environ,
        "STRUT_BACKEND": "cpu",
        "STRUT_FIBER_CALIBRATION_BYTES": str(1 << 20),
    }
    assembly = cpu._timings(host, env, "--calibrate-cpu-assembly", 2)
    cpu._crossovers(assembly, cpu._ASSEMBLY)
    assert cpu._solve_time(host, env, 2, "tall") > 0
    fiber = cpu._timings(host, env, "--calibrate-cpu-fiber", 2)
    assert _fiber_calibration._parse(fiber, 1 << 20)["state_bytes"] > 0


def test_unstable_crossover_keeps_default_per_family(monkeypatch):
    outputs = iter(
        _samples().replace("copy 2048 ", f"copy {size} ") for size in (1536, 2048, 3072)
    )
    monkeypatch.setattr(cpu, "_timings", lambda *args: next(outputs))
    settings, dispatch, trials = cpu._parallel_trials("host", {}, True)
    assert settings == {"STRUT_SHELL_MIN_WORK": 1024}
    assert dispatch == 25
    assert [t["STRUT_BULK_MIN_ELEMENTS"] for t in trials] == [1536, 2048, 3072]
