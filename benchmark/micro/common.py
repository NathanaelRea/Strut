#!/usr/bin/env python3
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import direct_tcl_support
from build_mojo_solver import tcl_link_args
from mojo_tool_build import ensure_built


DEFAULT_CASE = (
    "tests/validation/"
    "opensees_example_ex6_genericframe2d_analyze_dynamic_eq_uniform/"
    "direct_tcl_case.json"
)


def resolve_case_input(case_arg: str) -> Path:
    raw_path = Path(case_arg)
    path = (
        raw_path.resolve()
        if raw_path.is_absolute()
        else (REPO_ROOT / raw_path).resolve()
    )
    if not path.exists():
        raise SystemExit(f"case input not found: {case_arg}")
    return path


def stage_case_input(case_path: Path) -> tuple[Path, list[Path]]:
    if case_path.name != "direct_tcl_case.json":
        return case_path, []

    source = direct_tcl_support.resolve_entry_tcl_from_manifest(case_path, REPO_ROOT)
    temporary = Path(tempfile.mkdtemp(prefix="strut_microbench_case_"))
    try:
        entry, _ = direct_tcl_support.prepare_direct_tcl_entry(
            source,
            direct_tcl_support.resolve_direct_tcl_source_files(source, case_path),
            temporary,
            manifest_path=case_path,
        )
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return entry, [temporary]


def build_mojo_binary(source_name: str, binary_name: str) -> Path:
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv executable not found on PATH")

    bin_path = REPO_ROOT / "build" / "strut" / binary_name
    source_root = REPO_ROOT / "src/mojo"
    return ensure_built(
        uv,
        source_root / source_name,
        bin_path,
        [source_root, SCRIPTS_DIR / "build_mojo_solver.py"],
        extra_args=tuple(tcl_link_args()),
        cwd=REPO_ROOT,
    )
