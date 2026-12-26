#!/usr/bin/env python3
import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

from mojo_target import mojo_build_args, mojo_include_args, mojo_target_args


def _run_capture_output(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        text=True,
    )
    return proc.returncode, proc.stdout


SCRIPTS_DIR = Path(__file__).resolve().parent
# Build logic that decides what a binary contains. Editing it invalidates cached builds.
_BUILD_SCRIPTS = ("build_mojo_solver.py", "mojo_target.py")
DEFAULT_BUILD_THREADS = 2
DEFAULT_CACHE_ENTRIES = 20
# Lock files of pruned entries are removed once this old and unheld.
_STALE_LOCK_SECONDS = 3600


def build_threads() -> int:
    """Return the Mojo compiler thread cap (`STRUT_MOJO_BUILD_THREADS`, default 2).

    Fewer threads keep peak RSS down when many worktrees build at once; 0 uses all cores.
    """
    raw = os.environ.get("STRUT_MOJO_BUILD_THREADS", "").strip()
    if not raw:
        return DEFAULT_BUILD_THREADS
    threads = int(raw)
    if threads < 0:
        raise ValueError("STRUT_MOJO_BUILD_THREADS must be 0 or more")
    return threads


def mojo_compiler_version() -> str:
    """Return the installed Mojo compiler version, so upgrades invalidate cached builds."""
    versions = []
    for package in ("mojo-compiler", "mojo"):
        try:
            versions.append(f"{package}={importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            pass
    if versions:
        return " ".join(versions)
    status, output = _run_capture_output(["uv", "run", "mojo", "--version"])
    if status != 0:
        raise RuntimeError(f"cannot read the Mojo version:\n{output}")
    return output.strip()


def build_scripts_digest(scripts_dir: Path = SCRIPTS_DIR) -> str:
    digest = hashlib.sha256()
    for name in _BUILD_SCRIPTS:
        digest.update(f"{name}\0".encode("utf-8"))
        digest.update((scripts_dir / name).read_bytes())
    return digest.hexdigest()


def build_cache_root() -> Path | None:
    """Return the shared build cache, or None when `STRUT_BUILD_CACHE=0` disables it."""
    raw = os.environ.get("STRUT_BUILD_CACHE")
    if raw == "0":
        return None
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cache" / "strut" / "builds"


def _cache_max_entries() -> int:
    raw = os.environ.get("STRUT_BUILD_CACHE_MAX_ENTRIES", "").strip()
    return int(raw) if raw else DEFAULT_CACHE_ENTRIES


def _install_file(src: Path, dest: Path) -> None:
    """Hardlink (or copy) `src` to `dest`, replacing it atomically.

    Builds always replace binaries by rename, never in place, so a hardlink cannot
    write through to the cache.
    """
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=dest.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.unlink()
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copy2(src, tmp)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def fetch_cached_build(
    cache_root: Path | None, fingerprint: str, out_name: str, out_bin: Path
) -> bool:
    """Install a shared cached build into `out_bin`. Return False on a miss."""
    if cache_root is None:
        return False
    entry = cache_root / fingerprint / out_name
    if not entry.is_file():
        return False
    try:
        _install_file(entry, out_bin)
        os.utime(entry.parent)
    except OSError:
        # Pruned by another worktree mid-copy: build instead.
        return False
    return True


def publish_build(
    cache_root: Path | None, fingerprint: str, out_name: str, out_bin: Path
) -> None:
    """Publish `out_bin` to the shared cache atomically, then prune old entries."""
    if cache_root is None:
        return
    entry_dir = cache_root / fingerprint
    try:
        entry_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out_name}.", dir=entry_dir)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            shutil.copy2(out_bin, tmp)
            tmp.chmod(0o755)
            tmp.replace(entry_dir / out_name)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        prune_build_cache(cache_root, _cache_max_entries(), keep=entry_dir)
    except OSError as error:
        print(f"Could not publish to the build cache: {error}", file=sys.stderr)


def prune_build_cache(
    cache_root: Path, max_entries: int, *, keep: Path | None = None
) -> None:
    """Delete all but the `max_entries` most recently used cache entries."""
    entries = []
    for path in cache_root.iterdir():
        try:
            if path.is_dir():
                entries.append((path.stat().st_mtime, path))
        except OSError:
            continue
    entries.sort(reverse=True)
    for _, path in entries[max(max_entries, 0) :]:
        if path != keep:
            shutil.rmtree(path, ignore_errors=True)
    _prune_stale_locks(cache_root)


def _prune_stale_locks(cache_root: Path) -> None:
    cutoff = time.time() - _STALE_LOCK_SECONDS
    for lock_path in cache_root.glob("*.lock"):
        try:
            if lock_path.with_suffix("").is_dir() or lock_path.stat().st_mtime > cutoff:
                continue
            with lock_path.open("a+b") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock_path.unlink()
        except OSError:
            continue


def _announce_wait(fingerprint: str) -> None:
    print(
        f"Waiting for another worktree's build of {fingerprint[:12]}\u2026",
        flush=True,
    )


@contextlib.contextmanager
def build_lock(cache_root: Path | None, fingerprint: str) -> Iterator[None]:
    """Hold an exclusive per-fingerprint lock so only one worktree compiles a build.

    Waiters block here before starting the compiler, so they hold no compiler slot
    or memory. The kernel drops the lock if the holder dies.
    """
    handle = None
    if cache_root is not None:
        try:
            cache_root.mkdir(parents=True, exist_ok=True)
            handle = (cache_root / f"{fingerprint}.lock").open("a+b")
        except OSError as error:
            print(f"Building without the cache lock: {error}", file=sys.stderr)
    if handle is None:
        yield
        return
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _announce_wait(fingerprint)
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def build_fingerprint(
    src_root: Path,
    out_name: str,
    target_args: list[str],
    *,
    test_root: Path | None = None,
    compiler_version: str | None = None,
    scripts_digest: str | None = None,
) -> str:
    """Hash everything that determines a build's output.

    Source files are keyed by path relative to their root, so identical source in two
    worktrees gives the same fingerprint.
    """
    fingerprint_args = [
        f"mojo={compiler_version or mojo_compiler_version()}",
        f"scripts={scripts_digest or build_scripts_digest()}",
        *target_args,
    ]
    fingerprint = _source_fingerprint(src_root, out_name, fingerprint_args)
    if test_root is not None:
        fingerprint = _source_fingerprint(test_root, out_name, [fingerprint])
    return fingerprint


def _source_fingerprint(src_root: Path, out_name: str, target_args: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(f"out_name={out_name}\n".encode("utf-8"))
    for arg in target_args:
        digest.update(f"{arg}\n".encode("utf-8"))
    sources = list(src_root.rglob("*.mojo"))
    calibration = src_root / "tuning/calibration.json"
    if calibration.is_file():
        sources.append(calibration)
    for src_path in sorted(sources):
        rel_path = src_path.relative_to(src_root).as_posix()
        digest.update(rel_path.encode("utf-8"))
        digest.update(b"\0")
        with src_path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()


def _normalized_diagnostics_json(text: str) -> str:
    decoder = json.JSONDecoder()
    pos = 0
    docs = []
    text_len = len(text)
    while pos < text_len:
        while pos < text_len and text[pos] not in "{[":
            pos += 1
        if pos >= text_len:
            break
        try:
            doc, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            pos += 1
            continue
        docs.append(doc)
        pos = end
    if not docs:
        return ""
    return "".join(f"{json.dumps(doc)}\n" for doc in docs)


def _max_installed() -> bool:
    try:
        importlib.metadata.version("max")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def tcl_link_args() -> list[str]:
    tcl_dir = Path(sys.base_prefix) / "lib"
    tcl = tcl_dir / "libtcl9.0.so"
    tcl_library = tcl_dir / "tcl9.0"
    if not tcl.is_file() or not (tcl_library / "init.tcl").is_file():
        raise FileNotFoundError(
            "Build Strut with a uv-managed Python that bundles Tcl 9."
        )
    return [
        "-D",
        "STRUT_LINKED_TCL=1",
        "-D",
        f"STRUT_TCL_LIBRARY={os.environ.get('STRUT_TCL_LIBRARY', tcl_library)}",
        "-Xlinker",
        f"-L{tcl_dir}",
        "-Xlinker",
        "-l:libtcl9.0.so",
        "-Xlinker",
        "-rpath",
        "-Xlinker",
        f"$ORIGIN/lib:{tcl_dir}",
    ]


def _build_mojo(
    repo_root: Path,
    *,
    gpu: bool,
    python: bool = False,
    with_tests: bool = False,
    shared: str | None = None,
) -> int:
    if gpu and not _max_installed():
        print(
            "GPU builds need the MAX GPU APIs. Install them with: uv sync --group gpu",
            file=sys.stderr,
        )
        return 1
    src_root = repo_root / "src" / "mojo"
    out_dir = repo_root / "build" / "strut"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_name = "strut_gpu" if gpu else "strut"
    source_path = src_root / "strut.mojo"
    target_args = [
        *([] if shared else mojo_target_args()),
        *mojo_build_args(),
        "--num-threads",
        str(build_threads()),
    ]
    if not gpu and os.getenv("STRUT_GPU_PLUGIN_BUILD") == "1":
        target_args.extend(["-D", "STRUT_GPU_PLUGIN=1"])
    if python:
        out_name = "_native.so"
        source_path = src_root / "python_module.mojo"
        target_args.extend(
            [
                "-D",
                "STRUT_WITH_TCL=0",
                "--emit",
                "shared-lib",
                "-Xlinker",
                "-rpath",
                "-Xlinker",
                "$ORIGIN/../modular/lib",
            ]
        )
    else:
        try:
            target_args.extend(tcl_link_args())
        except FileNotFoundError as error:
            print(error, file=sys.stderr)
            return 1
    if shared:
        out_name = f"solver-{shared}.so"
        source_path = src_root / "shared_solver.mojo"
        target_args.extend(
            [
                "--emit",
                "shared-lib",
                "-D",
                "STRUT_SHARED_SOLVER=1",
                f"--march=x86-64-{shared}",
            ]
        )
    if not python and (version := os.getenv("STRUT_VERSION")):
        target_args.extend(["-D", f"STRUT_VERSION={version}"])
    test_root = None
    include_args = mojo_include_args(gpu=gpu)
    if with_tests:
        test_root = repo_root / "tests" / "mojo"
        source_path = test_root / "ci_solver.mojo"
        out_name = "strut_tests"
        # Worktree paths stay out of `target_args` so the fingerprint is shareable.
        include_args.extend(["-I", str(test_root)])
    build_cmd = [
        "uv",
        "run",
        "mojo",
        "build",
        *target_args,
        "--diagnostic-format",
        "json",
        *include_args,
        str(source_path),
    ]
    if not python and os.getenv("STRUT_PROFILE", "0") == "1":
        out_name += "_profile"
        build_cmd.extend(["-D", "STRUT_PROFILE=1"])

    out_bin = (
        repo_root / "src" / "python" / "strut" / out_name
        if python
        else out_dir / out_name
    )
    stamp_file = out_dir / f"{out_name}.src-sha256"
    fingerprint_args = target_args
    if gpu:
        fingerprint_args = [
            *target_args,
            *(
                f"{name}={os.environ.get(name)}"
                for name in (
                    "CUDA_VISIBLE_DEVICES",
                    "HIP_VISIBLE_DEVICES",
                    "ROCR_VISIBLE_DEVICES",
                )
            ),
        ]
    source_fingerprint = build_fingerprint(
        src_root, out_name, fingerprint_args, test_root=test_root
    )

    if out_bin.exists() and stamp_file.exists():
        cached_fingerprint = stamp_file.read_text(encoding="utf-8").strip()
        if cached_fingerprint == source_fingerprint:
            print(f"Build cache hit {out_bin}")
            if gpu:
                return _check_gpu(out_bin)
            cache_root = build_cache_root()
            if (
                cache_root
                and not (cache_root / source_fingerprint / out_name).is_file()
            ):
                publish_build(cache_root, source_fingerprint, out_name, out_bin)
            return 0

    stamp_file.unlink(missing_ok=True)
    # GPU builds stay worktree-local: their self-check depends on the device.
    cache_root = None if gpu else build_cache_root()
    if _install_shared(cache_root, source_fingerprint, out_name, out_bin, stamp_file):
        return 0
    with build_lock(cache_root, source_fingerprint):
        # Another worktree may have published while this one waited.
        if _install_shared(
            cache_root, source_fingerprint, out_name, out_bin, stamp_file
        ):
            return 0
        return _compile(
            repo_root,
            build_cmd,
            out_name=out_name,
            out_bin=out_bin,
            stamp_file=stamp_file,
            fingerprint=source_fingerprint,
            cache_root=cache_root,
            gpu=gpu,
        )


def _install_shared(
    cache_root: Path | None,
    fingerprint: str,
    out_name: str,
    out_bin: Path,
    stamp_file: Path,
) -> bool:
    if not fetch_cached_build(cache_root, fingerprint, out_name, out_bin):
        return False
    stamp_file.write_text(f"{fingerprint}\n", encoding="utf-8")
    print(f"Build cache hit (shared) {cache_root / fingerprint} -> {out_bin}")
    return True


def _compile(
    repo_root: Path,
    build_cmd: list[str],
    *,
    out_name: str,
    out_bin: Path,
    stamp_file: Path,
    fingerprint: str,
    cache_root: Path | None,
    gpu: bool,
) -> int:
    tmp_handle = tempfile.NamedTemporaryFile(
        mode="w", suffix=".diag", delete=False, encoding="utf-8"
    )
    tmp_dir = tempfile.TemporaryDirectory(dir=out_bin.parent)
    try:
        tmp_handle.close()
        diag_path = Path(tmp_handle.name)

        tmp_bin = Path(tmp_dir.name) / out_name
        build_cmd.extend(["-o", str(tmp_bin)])
        build_status, diagnostics = _run_capture_output(build_cmd)
        diag_path.write_text(
            _normalized_diagnostics_json(diagnostics), encoding="utf-8"
        )
        if build_status != 0:
            sys.stderr.write(diagnostics)
            return build_status

        warning_cmd = [
            "uv",
            "run",
            "python",
            str(repo_root / "scripts" / "check_mojo_warnings.py"),
            "--quiet",
            str(diag_path),
        ]
        warning_status = subprocess.run(warning_cmd, check=False).returncode
        if warning_status != 0:
            sys.stderr.write(diagnostics)
            sys.stderr.write("Mojo compiler warnings detected.\n")
            return 1

        if diagnostics:
            sys.stdout.write(diagnostics)
        tmp_bin.replace(out_bin)
        if gpu:
            status = _check_gpu(out_bin)
            if status != 0:
                out_bin.unlink(missing_ok=True)
                return status
        stamp_file.write_text(f"{fingerprint}\n", encoding="utf-8")
        publish_build(cache_root, fingerprint, out_name, out_bin)
        print(f"Built {out_bin}")
        return 0
    finally:
        Path(tmp_handle.name).unlink(missing_ok=True)
        tmp_dir.cleanup()


def _check_gpu(out_bin: Path) -> int:
    """Run the binary's GPU self-check through gpu_guard.py (the GPU may drive the display)."""
    guard = Path(__file__).resolve().parent / "gpu_guard.py"
    return subprocess.call(
        [sys.executable, str(guard), "--wait", "--", str(out_bin), "--check-gpu"]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Strut solver.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--gpu", action="store_true", help="build for Mojo's detected GPU target"
    )
    target.add_argument(
        "--python", action="store_true", help="build the Tcl-free CPython extension"
    )
    target.add_argument(
        "--with-tests", action="store_true", help="build the CI solver with Mojo suites"
    )
    target.add_argument(
        "--shared",
        choices=("v3", "v4"),
        help="build a combined CLI and Python release library",
    )
    args = parser.parse_args()
    if os.getenv("STRUT_FORBID_SOLVER_BUILD") == "1":
        parser.error("this test job cannot build the Strut CLI or Python extension")
    repo_root = Path(__file__).resolve().parents[1]
    if not (args.gpu or args.python or args.shared):
        from build_ground_motion import build_ground_motion

        build_ground_motion()
    return _build_mojo(
        repo_root,
        gpu=args.gpu,
        python=args.python,
        with_tests=args.with_tests,
        shared=args.shared,
    )


if __name__ == "__main__":
    raise SystemExit(main())
