#!/usr/bin/env python3
import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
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


def _source_fingerprint(src_root: Path, out_name: str, target_args: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(f"out_name={out_name}\n".encode("utf-8"))
    for arg in target_args:
        digest.update(f"{arg}\n".encode("utf-8"))
    for src_path in sorted(src_root.rglob("*.mojo")):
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
    with_tcl: bool = True,
    python: bool = False,
    with_tests: bool = False,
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
    target_args = [*mojo_target_args(), *mojo_build_args()]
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
    elif with_tcl:
        try:
            target_args.extend(tcl_link_args())
        except FileNotFoundError as error:
            print(error, file=sys.stderr)
            return 1
    else:
        out_name += "_json"
        target_args.extend(["-D", "STRUT_WITH_TCL=0"])
    if not python and (version := os.getenv("STRUT_VERSION")):
        target_args.extend(["-D", f"STRUT_VERSION={version}"])
    if with_tests:
        test_root = repo_root / "tests" / "mojo"
        source_path = test_root / "ci_solver.mojo"
        out_name = "strut_tests"
        target_args.extend(["-I", str(test_root)])
    build_cmd = [
        "uv",
        "run",
        "mojo",
        "build",
        *target_args,
        "--diagnostic-format",
        "json",
        *mojo_include_args(gpu=gpu),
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
    source_fingerprint = _source_fingerprint(src_root, out_name, fingerprint_args)
    if with_tests:
        source_fingerprint = _source_fingerprint(
            test_root, out_name, [source_fingerprint]
        )

    if out_bin.exists() and stamp_file.exists():
        cached_fingerprint = stamp_file.read_text(encoding="utf-8").strip()
        if cached_fingerprint == source_fingerprint:
            print(f"Build cache hit {out_bin}")
            if not gpu:
                return 0
            return _check_gpu(out_bin)

    stamp_file.unlink(missing_ok=True)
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
        stamp_file.write_text(f"{source_fingerprint}\n", encoding="utf-8")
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
    parser.add_argument("--without-tcl", action="store_true")
    args = parser.parse_args()
    if args.with_tests and args.without_tcl:
        parser.error("--with-tests requires Tcl support")
    repo_root = Path(__file__).resolve().parents[1]
    return _build_mojo(
        repo_root,
        gpu=args.gpu,
        with_tcl=not args.without_tcl,
        python=args.python,
        with_tests=args.with_tests,
    )


if __name__ == "__main__":
    raise SystemExit(main())
