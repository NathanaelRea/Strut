import json
import subprocess
from types import SimpleNamespace

import pytest
from strut import _gpu_calibration as calibration

NO_WIN = calibration.NO_WIN
ENV = [calibration.env_name(family) for family in calibration.FLOORS]


def line(family, slots, ratio, valid=1):
    return (
        f"crossover family={family} fibers=48 stride=48 instances={slots // 48} "
        f"slots={slots} workers=8 steps=4 cpu_ms=2.0 gpu_ms=1.0 ratio={ratio} "
        f"max_rel_err=0.0 mismatches=0 valid={valid} extra=1"
    )


def output(*measurements):
    return "\n".join(["calibrating", *(line(*m) for m in measurements), ""])


@pytest.fixture
def machine(tmp_path, monkeypatch):
    for name in (*ENV, "STRUT_GPU_FIBERS", "STRUT_GPU_STEEL", "STRUT_GPU_CALIBRATE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STRUT_THREADS", "8")
    gpu = tmp_path / "drm" / "card0" / "device"
    gpu.mkdir(parents=True)
    (gpu / "device").write_text("0x744c\n")
    monkeypatch.setattr(calibration, "_DRM", tmp_path / "drm")
    host = tmp_path / "strut"
    host.write_bytes(b"host")
    plugin = tmp_path / "cache" / "strut_gpu.so"
    plugin.parent.mkdir()
    state = SimpleNamespace(
        host=host,
        plugin=plugin,
        calls=[],
        stdout=output(
            ("steel02", 4800, 0.8),
            ("steel02", 48000, 1.5),
            ("steel02", 480000, 3.0),
            ("concrete01", 48000, 1.2),
            ("concrete01", 480000, 1.05),
            ("concrete02", 480000, 2.0),
            ("shell", 65536, 1.6),
        ),
    )

    def run(command, *, env, **kwargs):
        state.calls.append((command, env))
        if state.stdout is None:
            raise subprocess.CalledProcessError(1, command, stderr="device lost")
        return subprocess.CompletedProcess(command, 0, stdout=state.stdout, stderr="")

    monkeypatch.setattr(calibration.subprocess, "run", run)
    state.apply = lambda: calibration.apply(plugin, host)
    state.floors = lambda: [calibration.os.environ.get(name) for name in ENV]
    state.caches = lambda: list(plugin.parent.glob("calibration-*.json"))
    return state


@pytest.mark.parametrize(
    "measurements,expected",
    [
        ([(100, 1.1), (200, 1.5), (400, 2.0)], 100),
        ([(100, 1.5), (200, 1.0), (400, 2.0)], 400),
        ([(100, 1.5), (200, 1.5), (400, 1.09)], NO_WIN),
        ([(100, 1.5, 0), (200, 1.5)], 200),
        ([(200, 1.5), (200, 1.0), (400, 2.0)], 400),
        ([], NO_WIN),
    ],
)
def test_floor_is_lowest_size_with_no_larger_loss(measurements, expected):
    rows = calibration.parse_rows(output(*(("steel02", *m) for m in measurements)))
    assert calibration.thresholds(rows) == {
        "steel02": expected,
        "concrete01": NO_WIN,
        "concrete02": NO_WIN,
        "shell": NO_WIN,
        "overlap": NO_WIN,
    }


def test_measures_once_and_replaces_inherited_floors(machine, monkeypatch, capsys):
    monkeypatch.setenv(ENV[0], "1")
    assert machine.apply() == "measured"
    assert "Calibrating Strut GPU" in capsys.readouterr().err
    assert machine.floors() == ["48000", str(NO_WIN), "480000", "65536", str(NO_WIN)]
    ((command, env),) = machine.calls
    assert command == [machine.host, "--calibrate-gpu"]
    assert env["STRUT_GPU_LIBRARY"] == str(machine.plugin)
    assert ENV[0] not in env

    monkeypatch.setenv(ENV[0], "1")
    assert machine.apply() == "cached"
    assert capsys.readouterr().err == ""
    assert machine.floors() == ["48000", str(NO_WIN), "480000", "65536", str(NO_WIN)]
    assert len(machine.calls) == 1
    (cache,) = machine.caches()
    assert len(json.loads(cache.read_text())["rows"]) == 7


@pytest.mark.parametrize(
    "change",
    [
        lambda m, patch: patch.setenv("STRUT_THREADS", "4"),
        lambda m, patch: patch.setenv("HIP_VISIBLE_DEVICES", "strut-test"),
        lambda m, patch: m.host.write_bytes(b"new host"),
        lambda m, patch: (
            m.plugin.parent.parent / "drm/card0/device/device"
        ).write_text("0x7550\n"),
        lambda m, patch: patch.setattr(
            calibration.os, "sched_getaffinity", lambda pid: {4095}
        ),
    ],
)
def test_machine_change_measures_again(machine, monkeypatch, change):
    machine.apply()
    change(machine, monkeypatch)
    machine.apply()
    assert len(machine.calls) == 2
    assert len(machine.caches()) == 2


@pytest.mark.parametrize(
    "content",
    [
        "{",
        "[]",
        '{"thresholds": ["steel02","concrete01","concrete02"]}',
        '{"thresholds": {"steel02": 1}}',
        '{"thresholds": {"steel02": 1, "concrete01": "2", "concrete02": 3, "shell": 65536}}',
        '{"thresholds": {"steel02": 0, "concrete01": 2, "concrete02": true, "shell": 65536}}',
    ],
)
def test_malformed_cache_is_measured_again(machine, content):
    machine.apply()
    (cache,) = machine.caches()
    cache.write_text(content)
    machine.apply()
    assert len(machine.calls) == 2
    assert machine.floors() == ["48000", str(NO_WIN), "480000", "65536", str(NO_WIN)]
    assert calibration._load(cache) is not None


@pytest.mark.parametrize(
    "stdout",
    [
        None,
        "no measurements",
        "crossover family=steel02 slots=many",
        line("steel02", 48, "inf"),
    ],
)
def test_failure_warns_and_keeps_fibers_on_cpu(machine, capsys, stdout):
    machine.stdout = stdout
    machine.apply()
    assert machine.floors() == [str(NO_WIN)] * len(ENV)
    assert "material sweeps stay on the CPU" in capsys.readouterr().err
    assert not machine.caches()


@pytest.mark.parametrize(
    "name,value",
    [
        ("STRUT_GPU_FIBERS", "all"),
        ("STRUT_GPU_FIBERS", "off"),
        ("STRUT_GPU_STEEL", "0"),
        ("STRUT_GPU_CALIBRATE", "0"),
    ],
)
def test_explicit_settings_skip_calibration(machine, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    monkeypatch.setenv(ENV[0], "7")
    machine.apply()
    assert not machine.calls
    assert machine.floors() == [None] * len(ENV)


def test_auto_mode_calibrates(machine, monkeypatch):
    monkeypatch.setenv("STRUT_GPU_FIBERS", "auto")
    machine.apply()
    assert len(machine.calls) == 1


def test_overlap_uses_measured_trial_and_shell_needs_headroom():
    rows = calibration.parse_rows(
        output(
            ("steel02", 249984, 0.8),
            ("steel02", 499968, 1.4),
            ("shell", 32768, 1.3),
            ("shell", 65536, 1.8),
        )
    )
    rows[0]["gpu_trial_ms"] = rows[1]["gpu_trial_ms"] = "1.4"
    assert calibration.thresholds(rows)["overlap"] == 249984
    assert calibration.thresholds(rows)["steel02"] == 499968
    assert calibration.thresholds(rows)["shell"] == 65536
    rows[0]["cpu_ms"] = "1.0"
    assert calibration.thresholds(rows)["overlap"] == 499968


def test_direct_solver_calibration_uses_solver_hash(machine, monkeypatch, tmp_path):
    monkeypatch.setenv("STRUT_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("STRUT_GPU_LIBRARY", raising=False)
    calibration.apply(None, machine.host)
    calibration.apply(None, machine.host)
    assert len(machine.calls) == 1
    assert "STRUT_GPU_LIBRARY" not in machine.calls[0][1]
    machine.host.write_bytes(b"changed compiled kernels")
    calibration.apply(None, machine.host)
    assert len(machine.calls) == 2
