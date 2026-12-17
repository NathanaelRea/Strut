import sys
from pathlib import Path
from types import SimpleNamespace

from strut import _native_build


def test_local_cpu_build_uses_wheel_runtime_and_pinned_compiler(tmp_path, monkeypatch):
    site = tmp_path / "site packages"
    package = site / "strut"
    libs = site / "strut_fea.libs"
    libs.mkdir(parents=True)
    package.mkdir()
    launcher = package / "strut"
    launcher.write_text("CLI launcher")
    launcher.chmod(0o755)
    for name in (
        "libKGENCompilerRTShared",
        "libMSupportGlobals",
        "libAsyncRTRuntimeGlobals",
    ):
        (libs / f"{name}-12345678.so").touch()
    (libs / "libtcl9-12345678.0.so").touch()

    compiler = site / "modular/bin/mojo"
    compiler.parent.mkdir(parents=True)
    compiler.touch()
    patchelf = tmp_path / "bin/patchelf"
    patchelf.parent.mkdir()
    patchelf.touch()
    distributions = {
        "mojo-compiler": SimpleNamespace(
            version="1.2.0",
            locate_file=lambda entry: site / entry,
        ),
        "patchelf": SimpleNamespace(
            version="0.19.3.0",
            files=[Path("../bin/patchelf")],
            locate_file=lambda entry: site / entry,
        ),
        "strut-fea": SimpleNamespace(version="0.12.3"),
    }
    monkeypatch.setattr(
        _native_build.metadata, "distribution", distributions.__getitem__
    )
    monkeypatch.setenv("MODULAR_MOJO_MAX_DRIVER_PATH", "/other/mojo")
    monkeypatch.setenv("STRUT_MOJO_BUILD_THREADS", "4")
    monkeypatch.delenv("MOJO_PYTHON", raising=False)
    monkeypatch.delenv("MOJO_PYTHON_LIBRARY", raising=False)
    commands = []
    monkeypatch.setattr(
        _native_build, "_run", lambda args, **kwargs: commands.append((args, kwargs))
    )

    output = tmp_path / "staging"
    output.mkdir()
    _native_build.build(package, output, {"STRUT_LDLT_CACHE_ROWS": "48"})

    (command, kwargs), *rest = commands
    assert command[:2] == [compiler, "build"]
    assert "contract=off" in command
    assert command[command.index("--num-threads") + 1] == "4"
    assert "STRUT_NATIVE=1" in command
    assert "STRUT_SHARED_SOLVER=1" in command
    assert "STRUT_LDLT_CACHE_ROWS=48" in command
    assert "STRUT_GPU_PLUGIN=1" not in command
    assert kwargs["env"]["MODULAR_MOJO_MAX_DRIVER_PATH"] == str(compiler)
    assert "STRUT_LINKED_TCL=1" in command
    assert "-l:libtcl9-12345678.0.so" in command
    assert f"STRUT_TCL_LIBRARY={package / 'lib/tcl9.0'}" in command
    assert "STRUT_VERSION=0.12.3" in command
    assert "--emit" in command
    assert "shared-lib" in command
    assert "STRUT_WITH_TCL=0" not in command
    assert command[-3:] == [
        package / "cpu_src/shared_solver.mojo",
        "-o",
        output / "_native.so",
    ]
    assert (output / "strut").read_text() == launcher.read_text()
    assert (output / "strut").stat().st_mode == launcher.stat().st_mode

    patch, version, check_tcl, check_extension = (args for args, kwargs in rest)
    assert patch[:3] == [patchelf, "--set-rpath", f"{package / 'lib'}:{libs}"]
    assert "libKGENCompilerRTShared-12345678.so" in patch
    assert patch[-3:] == [
        "--remove-needed",
        "libAsyncRTMojoBindings.so",
        output / "_native.so",
    ]
    assert version == [output / "strut", "--version"]
    assert check_tcl == [output / "strut", "--check-tcl"]
    assert check_extension[:3] == [sys.executable, "-I", "-c"]
    assert check_extension[-1] == output / "_native.so"
    assert rest[-1][1]["env"]["MOJO_PYTHON"] == sys.executable
