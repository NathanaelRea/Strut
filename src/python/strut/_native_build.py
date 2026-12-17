"""Compile the wheel's CPU solver for the current machine."""

import os
import shutil
import sys
from importlib import metadata
from pathlib import Path

from ._gpu_build import _run, _wheel_runtime

_MOJO_VERSION = "1.2.0"
_PATCHELF_VERSION = "0.19.3.0"
_EXTENSION_CHECK = """
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("_native", sys.argv[1])
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
native.call("wipe", ())
native.close()
"""


def _dependency(name: str, version: str) -> metadata.Distribution:
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"Strut's local CPU build requires {name}=={version}. "
            "Install it with `pip install mojo-compiler==1.2.0 patchelf==0.19.3.0`."
        ) from exc
    if dist.version != version:
        raise RuntimeError(
            f"Strut's local CPU build requires {name}=={version}, found {dist.version}. "
            "Install it with `pip install mojo-compiler==1.2.0 patchelf==0.19.3.0`."
        )
    return dist


def _patchelf() -> Path:
    dist = _dependency("patchelf", _PATCHELF_VERSION)
    for entry in dist.files or ():
        if entry.name == "patchelf":
            return Path(dist.locate_file(entry)).resolve(strict=True)
    raise RuntimeError("The patchelf installation has no executable.")


def build(package: Path, output: Path, settings: dict[str, str]) -> None:
    """Build one solver library and smoke-check both frontends in staging."""
    package = package.resolve()
    output = output.resolve()
    source = package / "cpu_src"
    library_dir = package.parent / "strut_fea.libs"
    runtime = _wheel_runtime(library_dir)
    tcl = sorted(path for path in library_dir.glob("libtcl9-*.0.so") if path.is_file())
    if len(tcl) != 1:
        raise RuntimeError(f"Expected one packaged Tcl library in {library_dir}.")

    compiler_dist = _dependency("mojo-compiler", _MOJO_VERSION)
    sdk = Path(compiler_dist.locate_file("modular")).resolve()
    compiler = (sdk / "bin/mojo").resolve(strict=True)
    patchelf = _patchelf()
    threads = int(os.environ.get("STRUT_MOJO_BUILD_THREADS", "").strip() or "2")
    if threads < 0:
        raise ValueError("STRUT_MOJO_BUILD_THREADS must be 0 or more")
    env = {
        **os.environ,
        "MODULAR_MAX_PACKAGE_ROOT": str(sdk),
        "MODULAR_MOJO_MAX_PACKAGE_ROOT": str(sdk),
        "MODULAR_MOJO_MAX_DRIVER_PATH": str(compiler),
        "MODULAR_MOJO_MAX_IMPORT_PATH": str(sdk / "lib/mojo"),
    }
    flags = [
        compiler,
        "build",
        "--fp-mode",
        "contract=off",
        "--num-threads",
        str(threads),
        "-D",
        "ASSERT=none",
        "-D",
        "STRUT_NATIVE=1",
        "-D",
        "STRUT_SHARED_SOLVER=1",
        "-I",
        source,
        "-I",
        source / "gpu_targets/host",
    ]
    for name, value in sorted(settings.items()):
        flags.extend(("-D", f"{name}={value}"))

    cli = output / "strut"
    extension = output / "_native.so"
    _run(
        [
            *flags,
            "-D",
            "STRUT_LINKED_TCL=1",
            "-D",
            f"STRUT_TCL_LIBRARY={package / 'lib/tcl9.0'}",
            "-D",
            f"STRUT_VERSION={metadata.version('strut-fea')}",
            "-Xlinker",
            f"-L{library_dir}",
            "-Xlinker",
            f"-l:{tcl[0].name}",
            "--emit",
            "shared-lib",
            source / "shared_solver.mojo",
            "-o",
            extension,
        ],
        env=env,
    )
    shutil.copy2(package / "strut", cli)
    patch = [patchelf, "--set-rpath", f"{package / 'lib'}:{library_dir}"]
    for original, bundled in runtime.items():
        patch.extend(("--replace-needed", original, bundled.name))
    # MAX may share the SDK installation and inject its GPU bindings.
    patch.extend(("--remove-needed", "libAsyncRTMojoBindings.so"))
    _run([*patch, extension])

    # Check eager relocation after removing the optional GPU dependency.
    smoke_env = {**os.environ, "LD_BIND_NOW": "1"}
    _run([cli, "--version"], env=smoke_env)
    _run([cli, "--check-tcl"], env=smoke_env)
    if "MOJO_PYTHON_LIBRARY" not in smoke_env:
        smoke_env.setdefault("MOJO_PYTHON", sys.executable)
    _run([sys.executable, "-I", "-c", _EXTENSION_CHECK, extension], env=smoke_env)
