"""Build and cache a machine-specific CPU solver from wheel contents."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import _cpu_calibration as cpu
from ._hardware import hardware_env, hardware_profile

_PACKAGE = Path(__file__).resolve().parent
_ERRORS = (OSError, RuntimeError, ValueError, subprocess.SubprocessError)


def _directory(path: Path, *, calibrated: bool) -> Path:
    # The calibration key identifies the installed solver and visible topology.
    # Include ISA flags too, e.g. when a VM hides AVX-512 on the same CPU model.
    try:
        flags = sorted(
            {
                line
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("flags")
            }
        )
    except OSError:
        flags = []
    material = _PACKAGE / "cpu_src/materials.mojoc"
    stamp = material.stat().st_mtime_ns if material.exists() else None
    key = hashlib.sha256(
        json.dumps([1, path.stem, flags, stamp, calibrated]).encode()
    ).hexdigest()
    return path.parent.parent / "native" / key


def _settings(profile: dict, data: dict) -> dict[str, str]:
    settings = hardware_env(profile)
    settings.update({k: str(v) for k, v in data["settings"].items()})
    for key, limit in {
        **cpu._LIMITS,
        "STRUT_CPU_WORKERS": 65536,
        "STRUT_L3_BYTES": 1 << 40,
        "STRUT_L2_BYTES": 1 << 30,
    }.items():
        raw = os.environ.get(key, "")
        if raw.isdecimal() and len(raw) <= 16 and 0 < int(raw) <= limit:
            settings[key] = str(int(raw))
    # A fixed height cannot adapt to each panel's rank. For a square pair
    # of packed Float64 tiles, reserve half the L2 for other live data.
    l2 = int(settings.pop("STRUT_L2_BYTES", "0"))
    if l2:
        settings.setdefault(
            "STRUT_LDLT_CACHE_ROWS",
            str(next((r for r in (192, 128) if 2 * 8 * r * r <= l2 // 2), 64)),
        )
    return settings


def _status(root: Path) -> dict:
    try:
        data = json.loads((root / "status.json").read_text())
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {}


def _publish(root: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=root, mode="w", delete=False) as f:
        json.dump(data, f)
    Path(f.name).replace(root / "status.json")


def _cached(root: Path, status: dict, settings: dict) -> Path | None:
    if status.get("settings") != settings:
        return None
    name = status.get("build")
    if (
        not isinstance(name, str)
        or not name.startswith("build-")
        or Path(name).name != name
    ):
        return None
    path = root / name
    if os.access(path / "strut", os.X_OK) and (path / "_native.so").is_file():
        return path
    return None


def _select(*, force=False, show=False, reset=False) -> Path | None:
    from . import _native_build

    host = _PACKAGE / "strut"
    profile = hardware_profile()
    path = cpu._path(host, profile)
    mode = os.environ.get("STRUT_CPU_CALIBRATE")
    auto_measure = mode == "1"
    data = cpu._read(path) if mode != "0" else None
    calibrated = auto_measure or data is not None
    root = _directory(path, calibrated=calibrated)
    if show:
        print(
            json.dumps(
                {
                    "directory": str(root),
                    "optimization": _status(root) or None,
                    "hardware": profile,
                },
                indent=2,
            )
        )
        return None
    root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with root.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if reset:
            if root.exists():
                shutil.rmtree(root)
            if calibrated:
                path.unlink(missing_ok=True)
            return None
        root.mkdir(mode=0o700, exist_ok=True)
        status = _status(root)
        if auto_measure:
            # A concurrent first launch may have finished while we waited.
            data = cpu._read(path)
        elif not calibrated:
            data = {"settings": {}}
        if not force:
            if data is not None and (
                cached := _cached(root, status, _settings(profile, data))
            ):
                return cached
            if status.get("error"):
                return None
        try:
            measured = auto_measure and (force or data is None)
            if measured:
                print("Calibrating Strut CPU settings...", file=sys.stderr, flush=True)
                data = cpu._measure(host, profile, False)
            settings = _settings(profile, data)
            print(
                "Compiling the Strut CPU solver and Python extension. This may take several minutes...",
                file=sys.stderr,
                flush=True,
            )
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                staged = Path(tmp)
                _native_build.build(_PACKAGE, staged, settings)
                dest = root / ("build-" + staged.name)
                staged.rename(dest)
            if measured:
                cpu.store(path, data)
            _publish(root, {"build": dest.name, "settings": settings})
            return dest
        except _ERRORS as exc:
            # Suppress repeated expensive attempts after a failure. A forced
            # refresh never displaces an existing working build on failure.
            if not status.get("build"):
                _publish(root, {"error": str(exc)[-2000:]})
            raise


def prepare(*, gpu: bool = False) -> Path | None:
    if not gpu and os.getenv("STRUT_NATIVE") != "0" and (_PACKAGE / "cpu_src").is_dir():
        try:
            selected = _select()
            if selected:
                return selected
        except _ERRORS as exc:
            print(
                f"Using the bundled CPU solver. Native optimization failed: {str(exc)[-2000:]}\nRetry with strut optimize.",
                file=sys.stderr,
            )
    cpu.prepare(gpu=gpu)
    return None


def load_extension(directory: Path):
    name = "strut._native"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, directory / "_native.so")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    sys.modules[__package__]._native = module
    return module


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="strut optimize", description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--show",
        action="store_true",
        help="show this machine's cached build and settings",
    )
    modes.add_argument(
        "--reset",
        action="store_true",
        help="remove the matching build and CPU calibration",
    )
    args = parser.parse_args(argv)
    if not (_PACKAGE / "cpu_src").is_dir():
        raise SystemExit("Native optimization requires the installed Strut wheel.")
    try:
        result = _select(force=True, show=args.show, reset=args.reset)
        if result:
            print(f"Optimized Strut CPU solver cached in {result}")
    except _ERRORS as exc:
        raise SystemExit(f"Native optimization failed: {exc}") from None
