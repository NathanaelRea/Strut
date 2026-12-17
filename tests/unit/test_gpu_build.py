import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
from strut import _gpu_build


@pytest.fixture
def wheel(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("STRUT_CACHE_DIR", str(cache))
    package = tmp_path / "site-packages" / "strut"
    monkeypatch.setattr(_gpu_build, "__file__", str(package / "_gpu_build.py"))
    sources = package / "gpu_src"
    (sources / "solver").mkdir(parents=True)
    (sources / "plugin.mojo").write_text("plugin source")
    (sources / "solver" / "panel_update.mojo").write_text("imported source")
    libraries = package.parent / "strut_fea.libs"
    libraries.mkdir()
    for name in (
        "libKGENCompilerRTShared",
        "libMSupportGlobals",
        "libAsyncRTRuntimeGlobals",
    ):
        (libraries / f"{name}-12345678.so").write_bytes(name.encode())

    distributions = {}
    for name, version, entry in (
        ("mojo-compiler", "1.2.0", "modular/bin/mojo"),
        ("max-core", "26.7.0", "modular/lib/libAsyncRTMojoBindings.so"),
        ("patchelf", "0.19.3.0", "../bin/patchelf"),
    ):
        dist_path = package.parent / f"{name}-{version}.dist-info"
        dist_path.mkdir()
        (dist_path / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
        (dist_path / "RECORD").write_text(f"{entry},,\n")
        distributions[name] = _gpu_build.metadata.PathDistribution(dist_path)
        path = (package.parent / entry).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())

    def distribution(name):
        if name not in distributions:
            raise _gpu_build.metadata.PackageNotFoundError(name)
        return distributions[name]

    monkeypatch.setattr(_gpu_build.metadata, "distribution", distribution)
    return SimpleNamespace(
        package=package,
        sources=sources,
        libraries=libraries,
        cache=cache / "gpu",
        distributions=distributions,
    )


@pytest.fixture
def commands(monkeypatch):
    state = SimpleNamespace(
        calls=[],
        target="CPU: x86-64-v3\n--target-accelerator amdgpu:gfx1100",
        fail_patch=False,
        barrier=None,
    )

    def run(command, *, env, **kwargs):
        state.calls.append((command, env))
        stdout = ""
        if "--print-effective-target" in command:
            if state.barrier is not None:
                state.barrier.wait(timeout=5)
            stdout = state.target
        elif command[0].name == "mojo":
            command[-1].write_bytes(b"compiled plugin")
        elif command[-1] == "--check-gpu" and getattr(state, "fail_check", False):
            raise subprocess.CalledProcessError(1, command, stderr="GPU check failed")
        elif state.fail_patch:
            raise subprocess.CalledProcessError(1, command, stderr="patchelf error")
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(_gpu_build.subprocess, "run", run)
    return state


def test_build_reuses_cache_and_patches_both_libraries(wheel, commands):
    plugin = _gpu_build.build_plugin()
    assert _gpu_build.build_plugin() == plugin
    assert plugin.is_absolute()
    assert plugin.read_bytes() == b"compiled plugin"
    assert (
        plugin.parent / "libStrutAsyncRTMojoBindings.so"
    ).read_bytes() == b"max-core"
    probe, build, patch_bindings, patch_plugin, check, second_probe = commands.calls
    assert check[0] == [wheel.package / "strut", "--check-gpu"]
    assert check[1]["STRUT_GPU_LIBRARY"] == str(build[0][-1])
    args, env = build
    assert args[:8] == [
        wheel.package.parent / "modular" / "bin" / "mojo",
        "build",
        "--emit",
        "shared-lib",
        "--fp-mode",
        "contract=off",
        "-I",
        wheel.sources,
    ]
    assert args[8:10] == [wheel.sources / "plugin.mojo", "-o"]
    assert env["MODULAR_MOJO_MAX_IMPORT_PATH"] == str(
        wheel.package.parent / "modular/lib/mojo"
    )
    assert probe[0] == [*args[:-2], "--print-effective-target"]
    assert second_probe == probe

    expected = [
        wheel.package.parent.parent / "bin" / "patchelf",
        "--set-rpath",
        f"$ORIGIN:{wheel.libraries}",
    ]
    for name in (
        "libKGENCompilerRTShared",
        "libMSupportGlobals",
        "libAsyncRTRuntimeGlobals",
    ):
        expected.extend(("--replace-needed", f"{name}.so", f"{name}-12345678.so"))
    assert patch_bindings[0][:-1] == [
        *expected,
        "--set-soname",
        "libStrutAsyncRTMojoBindings.so",
    ]
    assert patch_plugin[0][:-1] == [
        *expected,
        "--replace-needed",
        "libAsyncRTMojoBindings.so",
        "libStrutAsyncRTMojoBindings.so",
    ]
    assert patch_bindings[0][-1].parent == patch_plugin[0][-1].parent


def test_cache_key_changes_with_source_runtime_target_and_wheel_location(
    wheel, commands, monkeypatch
):
    entries = [_gpu_build.build_plugin()]
    (wheel.package.parent / "strut_fea-0.1.5.dist-info").mkdir()
    entries.append(_gpu_build.build_plugin())
    (wheel.sources / "solver" / "panel_update.mojo").write_text("new imported source")
    entries.append(_gpu_build.build_plugin())
    (wheel.libraries / "libKGENCompilerRTShared-12345678.so").write_bytes(
        b"new runtime content"
    )
    entries.append(_gpu_build.build_plugin())
    commands.target = "CPU: x86-64-v3\n--target-accelerator amdgpu:gfx942"
    entries.append(_gpu_build.build_plugin())
    commands.target = "CPU: x86-64-v2\n--target-accelerator amdgpu:gfx942"
    entries.append(_gpu_build.build_plugin())

    other_site = wheel.package.parent.with_name("other-site-packages")
    shutil.copytree(wheel.package.parent, other_site)
    monkeypatch.setattr(
        _gpu_build, "__file__", str(other_site / "strut" / "_gpu_build.py")
    )
    entries.append(_gpu_build.build_plugin())
    assert len(set(entries)) == len(entries)


def test_patch_failure_leaves_no_cache_entry_and_can_retry(wheel, commands):
    commands.fail_patch = True
    with pytest.raises(RuntimeError, match="patchelf error"):
        _gpu_build.build_plugin()
    assert all(path.suffix == ".lock" for path in wheel.cache.iterdir())

    commands.fail_patch = False
    assert _gpu_build.build_plugin().is_file()


def test_concurrent_callers_share_one_build(wheel, commands):
    commands.barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(_gpu_build.build_plugin)
        second = executor.submit(_gpu_build.build_plugin)
        assert first.result() == second.result()
    builds = [
        args for args, _ in commands.calls if args[0].name == "mojo" and "-o" in args
    ]
    assert len(builds) == 1


@pytest.mark.parametrize(
    "name,version",
    [("mojo-compiler", "1.2.0"), ("max-core", "26.7.0"), ("patchelf", "0.19.3.0")],
)
def test_mismatched_toolchain_raises_before_running_mojo(
    wheel, commands, name, version
):
    dist_path = wheel.package.parent / f"{name}-{version}.dist-info"
    (dist_path / "METADATA").write_text(f"Name: {name}\nVersion: 0.0.1\n")
    with pytest.raises(RuntimeError, match=rf"requires {name}=={version}"):
        _gpu_build.build_plugin()
    assert commands.calls == []


def test_missing_patchelf_reports_gpu_extra(wheel, commands):
    del wheel.distributions["patchelf"]
    with pytest.raises(
        RuntimeError, match=r"Missing GPU dependency patchelf.*strut-fea\[gpu\]"
    ):
        _gpu_build.build_plugin()
    assert commands.calls == []


def test_requires_packaged_runtime(wheel, commands):
    shutil.rmtree(wheel.libraries)
    with pytest.raises(
        RuntimeError, match="Expected one packaged libKGENCompilerRTShared"
    ):
        _gpu_build.build_plugin()
    assert commands.calls == []


def test_missing_accelerator_stops_before_compilation(wheel, commands):
    commands.target = "--target-cpu x86-64-v3"
    with pytest.raises(RuntimeError, match="no GPU target"):
        _gpu_build.build_plugin()
    assert len(commands.calls) == 1


@pytest.mark.parametrize(
    "arguments,env,expected",
    [
        ([], "", False),
        (["model.tcl"], "gpu", True),
        (["--backend", "auto"], "gpu", False),
        (["--backend=cpu"], "gpu", False),
        (["--backend=gpu"], "cpu", True),
        (["model.tcl", "--backend", "gpu"], "", True),
        (["--check-gpu"], "", True),
    ],
)
def test_gpu_launcher_precedence(monkeypatch, arguments, env, expected):
    from strut._gpu import requested

    monkeypatch.setenv("STRUT_BACKEND", env)
    assert requested(arguments) is expected


def test_gpu_wheel_source_closure(tmp_path):
    from scripts.release.bundle_cli import stage_gpu_sources

    stage_gpu_sources(tmp_path)
    sources = tmp_path / "gpu_src"
    assert (sources / "plugin.mojo").is_file()
    assert (sources / "strut_gpu/ldlt.mojo").is_file()
    assert (sources / "strut_fibers.mojo").is_file()
    assert (sources / "strut_shells.mojo").is_file()
    assert (sources / "sections/steel02_simd.mojo").is_file()
    assert (sources / "sections/concrete_simd.mojo").is_file()
    for name in ("__init__.mojo", "gpu.mojo", "memory.mojo", "calibration.json"):
        assert (sources / "tuning" / name).is_file()
    assert not (sources / "materials").exists()


def test_failed_self_check_does_not_publish_plugin(wheel, commands):
    commands.fail_check = True
    with pytest.raises(RuntimeError, match="GPU check failed"):
        _gpu_build.build_plugin()
    assert not list(wheel.cache.glob("*/strut_gpu.so"))
