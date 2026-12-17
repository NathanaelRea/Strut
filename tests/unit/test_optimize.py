import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from strut import _native_build
from strut import _optimize as opt


@pytest.fixture
def wheel(monkeypatch, tmp_path):
    package = tmp_path / "strut"
    (package / "cpu_src").mkdir(parents=True)
    host = package / "strut"
    host.write_text("generic")
    profile = {
        "workers": 4,
        "l2_bytes": 1 << 20,
        "l3_bytes": 32 << 20,
        "logical_cpus": [0, 1, 2, 3],
    }
    monkeypatch.setattr(opt, "_PACKAGE", package)
    monkeypatch.setattr(opt, "hardware_profile", lambda: profile)
    monkeypatch.setattr(opt.cpu, "prepare", lambda **kw: None)
    monkeypatch.setenv("STRUT_CACHE_DIR", str(tmp_path / "cache"))
    for key in (
        "STRUT_NATIVE",
        "STRUT_CPU_CALIBRATE",
        "STRUT_THREADS",
        *opt.cpu._LIMITS,
        *opt.hardware_env(profile),
    ):
        monkeypatch.delenv(key, raising=False)
    builds = []
    probes = []

    def build(package, output, settings):
        builds.append(settings)
        (output / "strut").write_text("optimized")
        (output / "strut").chmod(0o700)
        (output / "_native.so").touch()

    def measure(*args):
        probes.append(args)
        return {"settings": {"STRUT_LDLT_CACHE_ROWS": 64}}

    monkeypatch.setattr(_native_build, "build", build)
    monkeypatch.setattr(opt.cpu, "_measure", measure)
    return SimpleNamespace(host=host, profile=profile, builds=builds, probes=probes)


def test_concurrent_launch_reuses_build(wheel):
    with ThreadPoolExecutor(max_workers=3) as pool:
        selected = list(pool.map(lambda _: opt.prepare(), range(3)))
    assert selected[0] and len(set(selected)) == 1
    assert len(wheel.builds) == 1
    assert wheel.builds[0]["STRUT_CPU_WORKERS"] == "4"
    assert wheel.builds[0]["STRUT_L3_BYTES"] == str(32 << 20)
    assert "STRUT_L2_BYTES" not in wheel.builds[0]
    assert (selected[0] / "_native.so").is_file()


def test_show_force_reset(wheel, capsys):
    opt.main(["--show"])
    assert json.loads(capsys.readouterr().out)["optimization"] is None
    assert not wheel.builds and not wheel.probes
    first = opt.prepare()
    opt.main([])
    second = opt.prepare()
    assert len(wheel.builds) == 2
    assert not wheel.probes
    assert first != second
    opt.main(["--reset"])
    assert not first.exists() and not second.exists()


def test_calibration_and_binary_changes_invalidate_build(wheel):
    first = opt.prepare()
    path = opt.cpu._path(wheel.host, wheel.profile)
    opt.cpu.store(path, {"settings": {"STRUT_LDLT_CACHE_ROWS": 192}})
    second = opt.prepare()
    assert second != first
    assert wheel.builds[-1]["STRUT_LDLT_CACHE_ROWS"] == "192"
    assert not wheel.probes
    wheel.host.write_text("new release")
    assert opt.prepare() != second


def test_calibrate_command_supplies_next_build(wheel, monkeypatch):
    monkeypatch.setattr(opt.cpu, "solver_host", lambda: wheel.host)
    monkeypatch.setattr(opt.cpu, "hardware_profile", lambda: wheel.profile)
    first = opt.prepare()
    opt.cpu.main([])
    calibrated = opt.prepare()
    assert calibrated != first
    assert opt.prepare() == calibrated
    assert wheel.builds[-1]["STRUT_LDLT_CACHE_ROWS"] == "64"
    assert len(wheel.probes) == 1


def test_failure_is_cached_and_explicit_retry_works(wheel, monkeypatch, capsys):
    def fail(*args):
        raise RuntimeError("compiler failed")

    with monkeypatch.context() as patch:
        patch.setattr(_native_build, "build", fail)
        assert opt.prepare() is None
        assert "compiler failed" in capsys.readouterr().err
    assert opt.prepare() is None
    assert not wheel.builds
    opt.main([])
    first = opt.prepare()
    assert first.is_dir()
    monkeypatch.setattr(_native_build, "build", fail)
    with pytest.raises(SystemExit, match="compiler failed"):
        opt.main([])
    assert opt.prepare() == first


def test_gpu_disabled_and_checkout_paths_use_generic(wheel, monkeypatch):
    assert opt.prepare(gpu=True) is None
    monkeypatch.setenv("STRUT_NATIVE", "0")
    assert opt.prepare() is None
    monkeypatch.delenv("STRUT_NATIVE")
    (wheel.host.parent / "cpu_src").rmdir()
    assert opt.prepare() is None
    assert not wheel.builds and not wheel.probes


def test_hardware_only_mode_is_separate(wheel, monkeypatch):
    monkeypatch.setenv("STRUT_CPU_CALIBRATE", "0")
    first = opt.prepare()
    assert wheel.builds[0]["STRUT_LDLT_CACHE_ROWS"] == "128"
    assert first == opt.prepare()
    assert not wheel.probes
    monkeypatch.setenv("STRUT_CPU_CALIBRATE", "1")
    assert first != opt.prepare()
    assert len(wheel.probes) == 1
    assert wheel.builds[1]["STRUT_LDLT_CACHE_ROWS"] == "64"
    monkeypatch.delenv("STRUT_CPU_CALIBRATE")
    assert opt.prepare() != first
    assert len(wheel.builds) == 2
    opt.main(["--reset"])
    assert opt.prepare() == first
    assert len(wheel.probes) == 1
    monkeypatch.setenv("STRUT_CPU_CALIBRATE", "0")
    opt.cpu.store(
        opt.cpu._path(wheel.host, wheel.profile),
        {"settings": {"STRUT_LDLT_CACHE_ROWS": 64}},
    )
    assert opt.prepare() == first
