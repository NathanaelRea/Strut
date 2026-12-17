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
    for name in (
        *ENV,
        "STRUT_GPU_WORKERS",
        "STRUT_GPU_TUNED_PREFIX",
        "STRUT_GPU_TREE_CACHE",
        "STRUT_GPU_TREE_WORKERS",
        "STRUT_GPU_FIBERS",
        "STRUT_GPU_STEEL",
        "STRUT_GPU_CALIBRATE",
        calibration.resources.GPU_POOL_ENV,
    ):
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
        probes=[],
        bandwidth=[],
        bandwidth_times={},
        times={},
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
        workers = int(env["STRUT_THREADS"])
        if command[1].startswith("--calibrate-hybrid"):
            share = int(env["STRUT_GPU_TUNED_PREFIX"])
            state.probes.append((workers, share))
            elapsed = state.times.get(
                (workers, share, command[1]), state.times.get((workers, share), 100)
            )
            line = f"hybrid {workers} {share * 10} {elapsed}\n"
            return subprocess.CompletedProcess(command, 0, stdout=line * 5, stderr="")
        if command[1] == "--calibrate-bandwidth":
            state.bandwidth.append(workers)
            ns = state.bandwidth_times.get(workers, 100)
            line = f"bandwidth {workers} 102400 {ns}\n"
            return subprocess.CompletedProcess(command, 0, stdout=line * 5, stderr="")
        state.calls.append((command, env))
        if state.stdout is None:
            raise subprocess.CalledProcessError(1, command, stderr="device lost")
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=state.stdout.replace("workers=8", f"workers={workers}"),
            stderr="",
        )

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
        lambda m, patch: patch.setattr(calibration.tuning, "HYBRID_WORKER_SLACK", 1.03),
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
    assert calibration._load(cache, calibration._machine(machine.host)) is not None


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


def test_automatic_workers_feed_materials_and_cache(machine, monkeypatch):
    monkeypatch.delenv("STRUT_THREADS")
    monkeypatch.setattr(calibration, "_candidates", lambda: [4, 6, 8])
    machine.bandwidth_times = {4: 150, 6: 105, 8: 100}
    machine.times = {(6, 30): 81}
    assert machine.apply() == "measured"
    assert machine.probes[:15] == [(n, 0) for n in (4, 6, 8) for _ in range(5)]
    assert len(machine.probes) == 35
    assert {n for n, _ in machine.probes[15:]} == {6}
    assert machine.bandwidth == [4, 6, 8]
    (cache,) = machine.caches()
    data = json.loads(cache.read_text())
    assert {row["shape"] for row in data["hybrid"]} == {
        "tall",
        "wide",
        "shell",
        "solid",
        "bridge",
    }
    assert [row["workers"] for row in data["bandwidth"]] == [4, 6, 8]
    tree = calibration.os.environ["STRUT_GPU_TREE_CACHE"]
    assert tree.startswith(str(machine.plugin.parent / "tree-"))
    assert machine.calls[0][1]["STRUT_THREADS"] == "6"
    assert "STRUT_THREADS" not in calibration.os.environ
    assert calibration.os.environ["STRUT_GPU_WORKERS"] == "6"
    assert calibration.os.environ["STRUT_GPU_TREE_WORKERS"] == "6,4,8"
    assert calibration.os.environ["STRUT_GPU_TUNED_PREFIX"] == "30"
    monkeypatch.setenv("STRUT_GPU_WORKERS", "99")
    assert machine.apply() == "cached"
    assert calibration.os.environ["STRUT_GPU_WORKERS"] == "6"
    assert calibration.os.environ["STRUT_GPU_TREE_WORKERS"] == "6,4,8"
    assert len(machine.probes) == 35
    assert machine.bandwidth == [4, 6, 8]
    assert calibration.os.environ["STRUT_GPU_TREE_CACHE"] == tree
    assert len(machine.calls) == 1


def test_cpu_shape_can_change_worker_selection(machine, monkeypatch):
    monkeypatch.delenv("STRUT_THREADS")
    monkeypatch.setattr(calibration, "_candidates", lambda: [4, 6, 8])
    machine.times = {(4, 0, "--calibrate-hybrid-bridge"): 200}
    assert machine.apply() == "measured"
    assert calibration.os.environ["STRUT_GPU_TREE_WORKERS"] == "6,4,8"


def test_explicit_workers_only_tune_split(machine, monkeypatch):
    monkeypatch.setenv("STRUT_THREADS", "3")
    machine.times = {(3, 45): 94}
    assert machine.apply() == "measured"
    assert {n for n, _ in machine.probes} == {3}
    assert calibration.os.environ["STRUT_GPU_TUNED_PREFIX"] == "45"
    assert calibration.os.environ["STRUT_THREADS"] == "3"
    assert calibration.os.environ["STRUT_GPU_TREE_WORKERS"] == "3"
    monkeypatch.setenv("STRUT_GPU_CALIBRATE", "0")
    assert machine.apply() == "skipped"
    assert "STRUT_GPU_WORKERS" not in calibration.os.environ
    assert "STRUT_GPU_TUNED_PREFIX" not in calibration.os.environ
    assert "STRUT_GPU_TREE_CACHE" not in calibration.os.environ
    assert "STRUT_GPU_TREE_WORKERS" not in calibration.os.environ


def test_one_cpu_avoids_gpu_split_probes(machine, monkeypatch):
    monkeypatch.delenv("STRUT_THREADS")
    monkeypatch.setattr(calibration.os, "sched_getaffinity", lambda _: {13})
    assert machine.apply() == "measured"
    assert machine.probes == [(1, 0)] * 5
    assert machine.bandwidth == [1]
    assert calibration.os.environ["STRUT_GPU_TREE_WORKERS"] == "1"
    assert machine.calls[0][1]["STRUT_THREADS"] == "1"


def test_affinity_and_cgroup_limit(machine, monkeypatch):
    monkeypatch.delenv("STRUT_THREADS")
    profile = {
        "logical_cpus": list(range(16)),
        "physical_cores": 8,
        "cpu_quota": 6.1,
    }
    monkeypatch.setattr(calibration, "hardware_profile", lambda: profile)
    assert calibration._candidates() == [6]

    profile["cpu_quota"] = None
    assert calibration._candidates() == [6, 8, 10, 12, 14, 16]


def test_failed_probe_keeps_no_tuning(machine, monkeypatch):
    monkeypatch.setattr(
        calibration.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout="hybrid 8 1 5\n"),
    )
    assert machine.apply() == "failed"
    assert "STRUT_GPU_WORKERS" not in calibration.os.environ
    assert machine.floors() == [str(NO_WIN)] * len(ENV)
    assert not machine.caches()


def test_budget_win_must_transfer_to_wide_lattice(machine):
    machine.times = {(8, 10): 80, (8, 10, "--calibrate-hybrid-wide"): 160, (8, 18): 85}
    assert machine.apply() == "measured"
    assert calibration.os.environ["STRUT_GPU_TUNED_PREFIX"] == "18"


@pytest.mark.parametrize("unavailable", [True, False])
def test_only_skip_infeasible_partition(machine, monkeypatch, unavailable):
    original = calibration.subprocess.run

    def run(command, *, env, **kwargs):
        if command[1] == "--calibrate-hybrid" and env["STRUT_GPU_TUNED_PREFIX"] == "45":
            reason = (
                "Calibration requires independent CPU and GPU subtrees"
                if unavailable
                else "GPU factorization failed"
            )
            raise subprocess.CalledProcessError(2, command, stderr=reason + "\n")
        return original(command, env=env, **kwargs)

    monkeypatch.setattr(calibration.subprocess, "run", run)
    # The unavailable tall split scores its CPU time (100), so the
    # small 45% win on the other shapes cannot outweigh it.
    machine.times = {(8, 45): 49, (8, 30): 50}
    if unavailable:
        assert machine.apply() == "measured"
        assert calibration.os.environ["STRUT_GPU_TUNED_PREFIX"] == "30"
    else:
        assert machine.apply() == "failed"
        assert not machine.caches()


def test_wheel_and_checkout_share_calibration_defaults(tmp_path):
    from scripts.release.bundle_cli import stage_gpu_sources

    stage_gpu_sources(tmp_path)
    assert calibration._calibration_defaults(tmp_path) == calibration.tuning


def test_build_uses_shared_defaults_and_refreshes_changes(tmp_path):
    from scripts.mojo_target import CALIBRATION_DEFAULTS, calibration_module

    policy = tmp_path / "calibration.json"
    data = json.loads(CALIBRATION_DEFAULTS.read_text())
    policy.write_text(json.dumps(data))
    target = calibration_module(policy, tmp_path / "out") / "calibration_defaults.mojo"
    assert (
        f"comptime GPU_FIBER_MAX_SLOTS = {calibration.tuning.GPU_FIBER_MAX_SLOTS}"
        in target.read_text()
    )
    data["HYBRID_PREFIX_PERCENTAGES"] = [12, 20]
    policy.write_text(json.dumps(data))
    calibration_module(policy, target.parent)
    assert "comptime HYBRID_PREFIX_PERCENTAGES = (12, 20)" in target.read_text()

    data["HYBRID_PREFIX_PERCENTAGES"] = [0, 100]
    policy.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="HYBRID_PREFIX_PERCENTAGES"):
        calibration_module(policy, target.parent)


def test_tree_workers_cover_distant_candidates_within_safe_bound():
    assert calibration._tree_workers(6, [2, 4, 6, 8, 10, 12, 14]) == "6,2,4,8,10,12"
    assert calibration._tree_workers(1, [1, 2, 3]) == "1"


def test_pool_changes_invalidate_calibration_by_budget_class(machine, monkeypatch):
    variable = calibration.resources.GPU_POOL_ENV
    monkeypatch.setenv(variable, str(512 << 20))
    assert machine.apply() == "measured"
    assert machine.calls[0][1][variable] == str(512 << 20)
    monkeypatch.setenv(variable, str(520 << 20))
    assert machine.apply() == "cached"
    monkeypatch.setenv(variable, str(640 << 20))
    assert machine.apply() == "measured"


def test_gpu_pool_override_cannot_bypass_guard(monkeypatch):
    variable = calibration.resources.GPU_POOL_ENV
    monkeypatch.setenv(variable, str(4 << 30))
    assert calibration.resources.capped_gpu_pool_bytes(2 << 30) == 2 << 30
    monkeypatch.setenv(variable, str(512 << 20))
    assert calibration.resources.capped_gpu_pool_bytes(2 << 30) == 512 << 20
    monkeypatch.setenv(variable, "0")
    with pytest.raises(ValueError, match="positive byte count"):
        calibration.resources.capped_gpu_pool_bytes(2 << 30)
