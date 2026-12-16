"""Compile and cache the GPU plugin shipped as Mojo source in the Linux wheel."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

_MAX_VERSION = "26.7.0"
_MOJO_VERSION = "1.2.0"
_PATCHELF_VERSION = "0.19.3.0"
_INSTALL_GPU = "Install the GPU dependencies with `pip install 'strut-fea[gpu]'`."
_BUILD_FLAGS = ("--emit", "shared-lib", "--fp-mode", "contract=off")
_CACHE_FORMAT = 1
_PLUGIN = "strut_gpu.so"
_BINDINGS = "libAsyncRTMojoBindings.so"
_PRIVATE_BINDINGS = "libStrutAsyncRTMojoBindings.so"
_RUNTIME_LIBS = (
    "libKGENCompilerRTShared",
    "libMSupportGlobals",
    "libAsyncRTRuntimeGlobals",
)


def _cache_root() -> Path:
    if explicit := os.environ.get("STRUT_CACHE_DIR"):
        return Path(explicit).expanduser().resolve()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return (base / "strut").resolve()


def _dependency(name: str, version: str) -> metadata.Distribution:
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"Missing GPU dependency {name}. {_INSTALL_GPU}") from exc
    if dist.version != version:
        raise RuntimeError(
            f"Strut GPU requires {name}=={version}, found {dist.version}. {_INSTALL_GPU}"
        )
    return dist


def _installed_file(dist: metadata.Distribution, relative_path: str) -> Path:
    path = Path(dist.locate_file(relative_path)).resolve()
    if not path.is_file():
        raise RuntimeError(f"Missing GPU toolchain file {path}. {_INSTALL_GPU}")
    return path


def _patchelf_path(dist: metadata.Distribution) -> Path:
    # Use the executable installed by this distribution, even outside an active venv.
    for entry in dist.files or ():
        if entry.name == "patchelf":
            return _installed_file(dist, str(entry))
    raise RuntimeError(
        f"The patchelf dependency has no installed executable. {_INSTALL_GPU}"
    )


def _wheel_runtime(library_dir: Path) -> dict[str, Path]:
    runtime = {}
    for name in _RUNTIME_LIBS:
        candidates = [
            path for path in library_dir.glob(f"{name}-*.so") if path.is_file()
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected one packaged {name} library in {library_dir}, "
                f"found {len(candidates)}. Reinstall the Strut wheel."
            )
        runtime[f"{name}.so"] = candidates[0]
    return runtime


def _run(command: list[str | Path], *, env: dict[str, str] | None = None) -> str:
    try:
        result = subprocess.run(
            command,
            env=env,
            check=True,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.CalledProcessError as exc:
        error = (exc.stderr or exc.stdout or "").strip()
        args = " ".join(str(arg) for arg in command[1:])
        name = Path(command[0]).name
        raise RuntimeError(
            f"{name} {args} failed with exit code {exc.returncode}. {error}"
        ) from exc
    return result.stdout.strip()


def _cache_key(
    source_dir: Path,
    library_dir: Path,
    runtime: dict[str, Path],
    bindings: Path,
    target: str,
) -> str:
    # The wheel's absolute path is embedded in both libraries' runpaths.
    inputs = (
        _CACHE_FORMAT,
        # Resolve the installed wheel locally. Running python -m from a
        # checkout can put unrelated editable metadata ahead of the wheel.
        sorted(p.name for p in library_dir.parent.glob("strut_fea-*.dist-info")),
        _BUILD_FLAGS,
        _MAX_VERSION,
        _MOJO_VERSION,
        _PATCHELF_VERSION,
        str(library_dir),
        target,
    )
    key = hashlib.sha256(json.dumps(inputs).encode())
    files = [
        (path.relative_to(source_dir).as_posix(), path)
        for path in source_dir.rglob("*.mojo")
    ]
    files.extend((path.name, path) for path in (*runtime.values(), bindings))
    for name, path in sorted(files):
        with path.open("rb") as handle:
            key.update(os.fsencode(name) + b"\0")
            key.update(hashlib.file_digest(handle, "sha256").digest())
    return key.hexdigest()


def _patch_runtime(
    patchelf: Path,
    plugin: Path,
    bindings: Path,
    library_dir: Path,
    runtime: dict[str, Path],
) -> None:
    common: list[str | Path] = [patchelf, "--set-rpath", f"$ORIGIN:{library_dir}"]
    for original, wheel_library in runtime.items():
        common.extend(("--replace-needed", original, wheel_library.name))
    # Give the copy its own SONAME so the dynamic linker can distinguish it from
    # the unpatched bindings if the same Python process has already loaded them.
    _run([*common, "--set-soname", bindings.name, bindings])
    _run([*common, "--replace-needed", _BINDINGS, bindings.name, plugin])


def _build_plugin() -> Path:
    package = Path(__file__).resolve().parent
    source_dir = package / "gpu_src"
    source = source_dir / "plugin.mojo"
    if not source.is_file():
        raise RuntimeError(
            "Strut GPU plugin sources are missing. Install the packaged Strut wheel."
        )
    library_dir = (package.parent / "strut_fea.libs").resolve()
    runtime = _wheel_runtime(library_dir)

    compiler_dist = _dependency("mojo-compiler", _MOJO_VERSION)
    compiler = _installed_file(compiler_dist, "modular/bin/mojo")
    max_dist = _dependency("max-core", _MAX_VERSION)
    bindings = _installed_file(max_dist, f"modular/lib/{_BINDINGS}")
    patchelf = _patchelf_path(_dependency("patchelf", _PATCHELF_VERSION))

    sdk = compiler.parent.parent
    compiler_env = {
        **os.environ,
        "MODULAR_MAX_PACKAGE_ROOT": str(sdk),
        "MODULAR_MOJO_MAX_PACKAGE_ROOT": str(sdk),
        "MODULAR_MOJO_MAX_DRIVER_PATH": str(compiler),
        "MODULAR_MOJO_MAX_IMPORT_PATH": str(sdk / "lib" / "mojo"),
    }
    command = [compiler, "build", *_BUILD_FLAGS, "-I", source_dir, source]
    target = _run([*command, "--print-effective-target"], env=compiler_env)
    if "--target-accelerator " not in target:
        raise RuntimeError(
            "Mojo detected no GPU target. Check the device and GPU driver."
        )

    key = _cache_key(source_dir, library_dir, runtime, bindings, target)
    cache = _cache_root() / "gpu"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = cache / key
    plugin = destination / _PLUGIN
    with (cache / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if plugin.is_file() and (destination / _PRIVATE_BINDINGS).is_file():
            return plugin

        with tempfile.TemporaryDirectory(prefix=f"{key}.tmp-", dir=cache) as temp:
            staging = Path(temp)
            staged_plugin = staging / _PLUGIN
            staged_bindings = staging / _PRIVATE_BINDINGS
            print("Compiling Strut GPU backend for this machine...", file=sys.stderr)
            _run([*command, "-o", staged_plugin], env=compiler_env)
            shutil.copyfile(bindings, staged_bindings)
            _patch_runtime(
                patchelf, staged_plugin, staged_bindings, library_dir, runtime
            )
            # Exercise the actual installed host, including its private Mojo
            # runtime, before publishing this cache entry to other processes.
            _run(
                [package / "strut", "--check-gpu"],
                env={
                    **os.environ,
                    "STRUT_GPU_LIBRARY": str(staged_plugin),
                },
            )
            if destination.exists():
                shutil.rmtree(destination)
            staging.rename(destination)
    return plugin


def build_plugin() -> Path:
    """Return the absolute path to the GPU plugin compatible with this wheel."""
    try:
        return _build_plugin()
    except OSError as exc:
        raise RuntimeError(
            f"Could not build or cache the Strut GPU plugin. {exc}"
        ) from exc
