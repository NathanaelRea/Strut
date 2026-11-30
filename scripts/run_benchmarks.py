#!/usr/bin/env python3
import argparse
import csv
import importlib
import json
import os
import re
import platform
import shutil
import subprocess
import time
import math
import sys
import tempfile
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Dict, Iterable, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import direct_tcl_support

ABS_TOL = 1e-8
REL_TOL = 1e-5
DEFAULT_RECORDER_CATEGORY_TOLERANCES = {
    "displacement": {"atol": 1e-9, "rtol": 1e-5},
    "velocity": {"atol": 1e-8, "rtol": 1e-5},
    "acceleration": {"atol": 1e-8, "rtol": 1e-5},
    "force": {"atol": 1e-8, "rtol": 1e-5},
    "deformation": {"atol": 1e-8, "rtol": 1e-5},
    "modal": {"atol": 1e-8, "rtol": 1e-5},
}
RECORDER_TOLERANCE_CATEGORIES = {
    "node_displacement": "displacement",
    "envelope_node_displacement": "displacement",
    "drift": "displacement",
    "node_velocity": "velocity",
    "envelope_node_velocity": "velocity",
    "node_acceleration": "acceleration",
    "envelope_node_acceleration": "acceleration",
    "node_reaction": "force",
    "element_force": "force",
    "element_local_force": "force",
    "element_basic_force": "force",
    "envelope_element_force": "force",
    "envelope_element_local_force": "force",
    "section_force": "force",
    "element_deformation": "deformation",
    "section_deformation": "deformation",
    "modal_eigen": "modal",
}
DEFAULT_RECORDER_TOLERANCES = {
    rec_type: dict(DEFAULT_RECORDER_CATEGORY_TOLERANCES[category])
    for rec_type, category in RECORDER_TOLERANCE_CATEGORIES.items()
}
DEFAULT_RECORDER_TOLERANCES["section_deformation"] = {"atol": 1e-9, "rtol": 1e-6}
ELEMENT_RESPONSE_RECORDER_TYPES = (
    "element_force",
    "element_local_force",
    "element_basic_force",
    "element_deformation",
)


@dataclass(frozen=True)
class CaseSpec:
    name: str
    json_path: Optional[Path] = None
    tcl_path: Optional[Path] = None
    metadata_path: Optional[Path] = None
    benchmark_size: Optional[str] = None
    interactive_tcl: bool = False
    opensees_only: bool = False
    benchmark_skip: Optional[str] = None


@dataclass(frozen=True)
class RuntimeFailure:
    case_name: str
    case_file: str
    engine: str
    phase: str
    detail: str
    error_file: Optional[str] = None


BENCHMARK_SUITES: Dict[str, List[str]] = {
    "root_cause_v1": [
        "opensees_example_ex5_frame2d_eq_uniform_rc_fiber",
        "opensees_example_ex2c_canti2d_inelastic_fiber",
        "opensees_example_rc_frame_earthquake",
        "steel01_truss_transient_modified_newton_benchmark",
        "opensees_example_2d_elastic_cantileaver_column",
        "elastic_transient_newmark_path",
    ],
    "regression_gate_v1": [
        "elastic_frame_18bay_17story",
        "force_beam_column2d_fiber_frame_18bay_17story",
        "opensees_example_rc_frame_earthquake",
        "opensees_example_ex5_frame2d_eq_uniform_rc_fiber",
    ],
    "scaling_v1": [
        "elastic_frame_18bay_17story",
        "force_beam_column2d_fiber_frame_18bay_17story",
    ],
    "opt_fast_v1": [
        "elastic_beam_cantilever",
        "elastic_frame_portal",
        "opensees_example_2d_elastic_cantileaver_column",
        "force_beam_column2d_fiber_cantilever",
        "opensees_example_rc_frame_earthquake",
    ],
    "opt_full_v1": [
        "elastic_beam_cantilever",
        "elastic_frame_portal",
        "elastic_frame_two_bay",
        "elastic_frame_two_story",
        "elastic_frame_18bay_17story",
        "elastic_frame_3d_portal",
        "force_beam_column3d_portal_benchmark",
        "disp_beam_column3d_portal_benchmark",
        "force_beam_column2d_fiber_cantilever",
        "force_beam_column2d_fiber_frame_18bay_17story",
        "opensees_example_2d_elastic_cantileaver_column",
        "opensees_example_rc_frame_earthquake",
        "opensees_example_ex5_frame2d_eq_uniform_rc_fiber",
        "opensees_example_ex9_moment_curvature_2d",
        "opensees_example_ex9_analyze_moment_curvature_2d",
        "elastic_transient_newmark_path",
        "steel01_truss_transient_modified_newton_benchmark",
    ],
}

STANDARD_OPT_COMMANDS = {
    "fast_profile_strut": (
        "uv run scripts/run_benchmarks.py "
        "--benchmark-suite opt_fast_v1 "
        "--engine strut "
        "--profile benchmark/speedscope "
        "--no-archive"
    ),
    "full_profile_both": (
        "uv run scripts/run_benchmarks.py "
        "--benchmark-suite opt_full_v1 "
        "--engine both "
        "--profile benchmark/speedscope "
        "--no-archive"
    ),
}

PHASE_COLUMNS = [
    "case_load_parse_us",
    "model_build_dof_map_us",
    "global_assembly_us",
    "element_state_update_us",
    "predictor_section_eval_us",
    "corrector_section_eval_us",
    "local_flexibility_accumulation_us",
    "local_3x3_solve_us",
    "local_commit_revert_us",
    "linear_solve_us",
    "nonlinear_solve_us",
    "time_series_eval_us",
    "constraints_us",
    "recorders_us",
    "output_write_us",
    "solve_total_us",
    "total_case_us",
]

PHASE_EXTRA_COLUMNS = [
    "global_nonlinear_iterations",
    "local_force_beam_column_iterations",
    "subdivision_fallback_iterations",
    "tangent_factorizations",
    "section_evaluations",
    "active_bandwidth",
    "active_nnz",
    "active_profile_size",
]

PHASE_FRAME_MAP = {
    "global_assembly_us": ("assemble_stiffness", "kff_extract"),
    "element_state_update_us": ("nonlinear_iter", "nonlinear_step"),
    "linear_solve_us": ("solve_linear",),
    "nonlinear_solve_us": ("solve_nonlinear",),
    "time_series_eval_us": ("time_series_eval",),
    "constraints_us": ("constraints",),
    "recorders_us": ("recorders",),
}

ENGINE_ORDER = ("opensees", "openseesmp", "strut")
# Strut's worker-thread knob, and where the extra STRUT_THREADS=1 pass is stored.
STRUT_THREADS_ENV = "STRUT_THREADS"
OPENSEES_THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
STRUT_SINGLE_THREAD_KEY = "strut_single_thread"
ENGINE_LABELS = {
    "opensees": "OpenSees",
    "openseesmp": "OpenSeesMP",
    "strut": "Strut",
}
INTERACTIVE_CASE_SENTINEL = "__interactive_case_selection__"


def _default_openseesmp_procs() -> int:
    preferred = 8
    try:
        proc = subprocess.run(
            ["lscpu", "-p=core"],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            core_ids = {
                line.split(",", 1)[0].strip()
                for line in proc.stdout.splitlines()
                if line and not line.startswith("#")
            }
            core_ids.discard("")
            if core_ids:
                return min(preferred, len(core_ids))
    except OSError:
        pass

    cpu_count = os.cpu_count() or preferred
    if cpu_count < 1:
        return preferred
    return min(preferred, cpu_count)


def _physical_core_count() -> int:
    try:
        proc = subprocess.run(
            ["lscpu", "-p=core"],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            core_ids = {
                line.split(",", 1)[0].strip()
                for line in proc.stdout.splitlines()
                if line and not line.startswith("#")
            }
            core_ids.discard("")
            if core_ids:
                return len(core_ids)
    except OSError:
        pass

    cpu_count = os.cpu_count() or 1
    return max(cpu_count, 1)


def _selected_engines(engine_arg: str) -> Tuple[str, ...]:
    if engine_arg == "both":
        return ("opensees", "strut")
    if engine_arg == "all":
        return ENGINE_ORDER
    return (engine_arg,)


def _resolve_engine_mode(
    engine_arg: Optional[str],
    mp_enabled: bool,
    env: Optional[dict] = None,
) -> str:
    resolved_env = os.environ if env is None else env
    if engine_arg:
        return engine_arg
    env_engine = resolved_env.get("STRUT_BENCH_ENGINE")
    if env_engine:
        return env_engine
    return "all" if mp_enabled else "both"


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run OpenSees vs Mojo benchmarks")
    parser.add_argument(
        "--cases",
        action="append",
        nargs="?",
        const=INTERACTIVE_CASE_SENTINEL,
        help="Case name, JSON path, or glob. Repeatable. Pass with no value to pick a case via fzf.",
    )
    parser.add_argument(
        "--benchmark-suite",
        choices=tuple(sorted(BENCHMARK_SUITES.keys())),
        default=None,
        help="Run a predefined benchmark suite.",
    )
    parser.add_argument(
        "--list-benchmark-suites",
        action="store_true",
        help="List available benchmark suites and exit.",
    )
    parser.add_argument(
        "--gen-frame-bays",
        type=int,
        default=None,
        help="Generate a synthetic frame with this number of bays.",
    )
    parser.add_argument(
        "--gen-frame-stories",
        type=int,
        default=None,
        help="Generate a synthetic frame with this number of stories.",
    )
    parser.add_argument(
        "--gen-frame-name",
        default=None,
        help="Optional name for generated frame case (default: elastic_frame_{bays}bay_{stories}story).",
    )
    parser.add_argument(
        "--gen-frame-element",
        choices=("elasticBeamColumn2d", "forceBeamColumn2d", "dispBeamColumn2d"),
        default="elasticBeamColumn2d",
        help="Element type for generated frame case.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=int(os.getenv("STRUT_BENCH_REPEAT", "1")),
        help="Number of timed repetitions per engine.",
    )
    parser.add_argument(
        "--engine",
        choices=("both", "all", "opensees", "openseesmp", "strut"),
        default=None,
        help="Which engine(s) to benchmark.",
    )
    parser.add_argument(
        "--mp",
        action="store_true",
        help="Enable OpenSeesMP in the default engine selection. Without this flag, the default is the normal OpenSees + Strut run.",
    )
    parser.add_argument(
        "--no-batch",
        action="store_true",
        help="Disable OpenSees batch mode and run OpenSees cases in separate processes. OpenSeesMP and Strut run per case.",
    )
    parser.add_argument(
        "--e2e",
        action="store_true",
        help="Time each engine from its input script/model through recorder output, including live Tcl replay.",
    )
    parser.add_argument(
        "--strut-single-thread",
        action="store_true",
        help=(
            "Also time Strut with STRUT_THREADS=1 and record it as "
            "strut_single_thread. The normal Strut pass keeps its default threads."
        ),
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=int(os.getenv("STRUT_BENCH_WARMUP", "0")),
        help="Warmup runs per engine (not timed).",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Results root (default: benchmark/results or benchmark/results-profile with --profile).",
    )
    parser.add_argument(
        "--archive-root",
        default=None,
        help="Archive root (default: benchmark/archive).",
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Skip writing summary archives.",
    )
    parser.add_argument(
        "--profile",
        default=None,
        metavar="DIR",
        help="Emit per-case speedscope profiles to DIR.",
    )
    parser.add_argument(
        "--include-disabled",
        action="store_true",
        help="Include JSON cases marked enabled=false.",
    )
    return parser


def run(
    cmd: List[str],
    env=None,
    verbose=False,
    capture_on_error: bool = False,
    cwd: Path | None = None,
) -> None:
    if verbose:
        print("+", " ".join(cmd))
    if not capture_on_error:
        subprocess.check_call(cmd, env=env, cwd=cwd)
        return
    proc = subprocess.run(
        cmd,
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(
            proc.returncode,
            cmd,
            output=proc.stdout,
            stderr=proc.stderr,
        )


def log(msg: str) -> None:
    print(msg, flush=True)


def _color(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m"


def log_ok(msg: str) -> None:
    log(_color(msg, "32"))


def log_err(msg: str) -> None:
    log(_color(msg, "31"))


def _write_case_error(output_dir: Path, message: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "case_error.txt").write_text(f"{message}\n", encoding="utf-8")


def _select_failure_line(text: str) -> str:
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if not lines:
        return ""
    for marker in ("[precheck-fail]", "[load-fail]", "ABORT:"):
        for line in lines:
            if marker in line:
                return line
    return lines[-1]


def _format_subprocess_failure(label: str, exc: subprocess.CalledProcessError) -> str:
    parts = [f"{label} (exit {exc.returncode})"]
    cmd = exc.cmd
    if isinstance(cmd, list):
        parts.append("cmd=" + " ".join(str(part) for part in cmd))
    elif cmd:
        parts.append(f"cmd={cmd}")
    stderr_line = _select_failure_line(exc.stderr or "")
    stdout_line = _select_failure_line(exc.output or "")
    if stderr_line:
        parts.append(f"stderr={stderr_line}")
    if stdout_line:
        parts.append(f"stdout={stdout_line}")
    return "; ".join(parts)


def _compact_error_text(text: str, max_lines: int = 4, max_chars: int = 400) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "empty case_error.txt"
    compact = " | ".join(lines[:max_lines])
    if len(lines) > max_lines:
        compact += " | ..."
    if len(compact) > max_chars:
        compact = compact[: max_chars - 3].rstrip() + "..."
    return compact


def _count_constrained_dofs(node: dict, ndf: int) -> int:
    constraints = node.get("constraints")
    if not constraints:
        return 0
    if isinstance(constraints, list):
        if all(isinstance(v, bool) for v in constraints):
            if len(constraints) != ndf:
                return 0
            return sum(1 for v in constraints if v)
        return len(constraints)
    return 0


def _case_json_path(case: CaseSpec) -> Path:
    if case.json_path is None:
        raise ValueError(f"case `{case.name}` has no JSON path")
    return case.json_path


def _case_metadata_path(case: CaseSpec) -> Path:
    if case.metadata_path is not None:
        return case.metadata_path
    return _case_json_path(case)


def _load_case_metadata(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"invalid case metadata: {path}")
    return data


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve_repo_relative_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path.resolve()
    return (_repo_root() / path).resolve()


def _write_benchmark_plots(
    *,
    results_path: Path,
    archive_dir: Path,
    output_path: Path,
) -> Path:
    plot_benchmarks = importlib.import_module("plot_benchmarks")
    return plot_benchmarks.write_plots_pdf(
        results_path=results_path,
        archive_dir=archive_dir,
        output_path=output_path,
    )


def _archive_benchmark_artifacts(
    archive_root: Path,
    stamp: str,
    artifacts: Iterable[Path],
) -> List[Path]:
    archive_root.mkdir(parents=True, exist_ok=True)
    archived_paths: List[Path] = []
    for path in artifacts:
        dest = archive_root / f"{stamp}-{path.name}"
        shutil.copy2(path, dest)
        archived_paths.append(dest)
    return archived_paths


def _finalize_benchmark_outputs(
    *,
    no_archive: bool,
    archive_root: Path,
    results_root: Path,
    summary_json: Path,
    summary_csv: Path,
    metadata_json: Path,
    phase_summary_csv: Path,
    phase_rollup_csv: Path,
) -> Path:
    plots_pdf = results_root / "plots.pdf"
    archive_stamp: Optional[str] = None
    if not no_archive:
        archive_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        _archive_benchmark_artifacts(
            archive_root,
            archive_stamp,
            [
                summary_json,
                summary_csv,
                metadata_json,
                phase_summary_csv,
                phase_rollup_csv,
            ],
        )

    _write_benchmark_plots(
        results_path=summary_json,
        archive_dir=archive_root,
        output_path=plots_pdf,
    )

    if archive_stamp is not None:
        _archive_benchmark_artifacts(archive_root, archive_stamp, [plots_pdf])
    return plots_pdf


def _is_direct_tcl_manifest(path: Path) -> bool:
    if path.name != "direct_tcl_case.json":
        return False
    try:
        data = _load_case_metadata(path)
    except Exception:
        return False
    entry_tcl = data.get("entry_tcl")
    return isinstance(entry_tcl, str) and bool(entry_tcl)


def _direct_tcl_case_spec(manifest_path: Path) -> CaseSpec:
    data = _load_case_metadata(manifest_path)
    name = str(data.get("name") or manifest_path.parent.name)
    entry_tcl = data.get("entry_tcl")
    if not isinstance(entry_tcl, str) or not entry_tcl:
        raise ValueError(f"direct Tcl case missing entry_tcl: {manifest_path}")
    benchmark_size = data.get("benchmark_size")
    if not isinstance(benchmark_size, str):
        benchmark_size = None
    benchmark_skip = data.get("benchmark_skip")
    if not isinstance(benchmark_skip, str) or not benchmark_skip.strip():
        benchmark_skip = None
    return CaseSpec(
        name=name,
        tcl_path=_resolve_repo_relative_path(entry_tcl),
        metadata_path=manifest_path,
        benchmark_size=benchmark_size,
        interactive_tcl=bool(data.get("interactive_tcl") or data.get("replay_tcl")),
        opensees_only=data.get("opensees_only") is True,
        benchmark_skip=benchmark_skip,
    )


def _direct_case_root(case: CaseSpec) -> Path:
    return _case_metadata_path(case).parent


def _reference_output_path(reference_dir: Path, raw_path: str) -> Optional[Path]:
    path = Path(raw_path)
    current = reference_dir
    for part in path.parts:
        candidate = current / part
        if candidate.exists():
            current = candidate
            continue
        if not current.exists() or not current.is_dir():
            return None
        matches = [
            child for child in current.iterdir() if child.name.lower() == part.lower()
        ]
        if len(matches) != 1:
            return None
        current = matches[0]
    return current


def _normalized_recorder_outputs(recorder: dict) -> List[str]:
    if recorder.get("parity", True) is False:
        return []
    rec_type = recorder["type"]
    output = recorder.get("output", rec_type)
    if rec_type in (
        "node_displacement",
        "node_reaction",
        "envelope_node_displacement",
        "envelope_node_acceleration",
    ):
        nodes = recorder.get("nodes", [])
        if len(nodes) != 1:
            raise SystemExit(
                f"direct Tcl benchmark normalization requires single-node recorder: {recorder}"
            )
        return [f"{output}_node{int(nodes[0])}.out"]
    if rec_type == "element_force":
        elements = recorder.get("elements", [])
        if len(elements) != 1:
            raise SystemExit(
                f"direct Tcl benchmark normalization requires single-element recorder: {recorder}"
            )
        return [f"{output}_ele{int(elements[0])}.out"]
    if rec_type in (
        "element_local_force",
        "element_basic_force",
        "element_deformation",
    ):
        elements = recorder.get("elements", [])
        if len(elements) != 1:
            raise SystemExit(
                f"direct Tcl benchmark normalization requires single-element recorder: {recorder}"
            )
        return [f"{output}_ele{int(elements[0])}.out"]
    if rec_type in ("envelope_element_force", "envelope_element_local_force"):
        elements = recorder.get("elements", [])
        if len(elements) != 1:
            raise SystemExit(
                f"direct Tcl benchmark normalization requires single-element recorder: {recorder}"
            )
        return [f"{output}_ele{int(elements[0])}.out"]
    if rec_type in ("section_force", "section_deformation"):
        elements = recorder.get("elements", [])
        if len(elements) != 1:
            raise SystemExit(
                f"direct Tcl benchmark normalization requires single-element recorder: {recorder}"
            )
        section = recorder.get("section")
        if section is None:
            sections = recorder.get("sections") or []
            if len(sections) != 1:
                raise SystemExit(
                    f"direct Tcl benchmark normalization requires single section: {recorder}"
                )
            section = sections[0]
        return [f"{output}_ele{int(elements[0])}_sec{int(section)}.out"]
    if rec_type == "drift":
        return [f"{output}_i{int(recorder['i_node'])}_j{int(recorder['j_node'])}.out"]
    raise SystemExit(
        f"unsupported direct Tcl benchmark recorder normalization: {rec_type}"
    )


def _normalize_reference_outputs(
    case_data: dict, reference_dir: Path, *, strict: bool = True
) -> None:
    data = case_data
    grouped_recorders: dict[str, list[dict]] = {}
    for recorder in data.get("recorders", []):
        raw_path = recorder.get("raw_path")
        if not raw_path or recorder.get("parity", True) is False:
            continue
        grouped_recorders.setdefault(raw_path, []).append(recorder)

    for raw_path, recorders in grouped_recorders.items():
        source = _reference_output_path(reference_dir, raw_path)
        if source is None or not source.exists():
            if strict:
                raise SystemExit(f"missing raw OpenSees recorder output: {raw_path}")
            continue
        targets: list[str] = []
        for recorder in recorders:
            targets.extend(_normalized_recorder_outputs(recorder))
        if not targets:
            continue
        strip_time = bool(recorders[0].get("include_time"))
        group_layout = recorders[0].get("group_layout")
        preserve_existing_targets = all(
            (reference_dir / rel_name).exists() for rel_name in targets
        )
        normalized_rows = []
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.replace(",", " ").split()
            if (
                group_layout
                and group_layout.get("type", "").startswith("envelope_")
                and strip_time
            ):
                normalized_rows.append(parts)
                continue
            if strip_time and parts:
                parts = parts[1:]
            normalized_rows.append(parts)

        payloads = [[] for _ in targets]
        if group_layout and group_layout.get("type", "").startswith("envelope_"):
            layout_items = group_layout.get("elements")
            layout_widths = group_layout.get("values_per_element")
            item_key = "elements"
            if layout_items is None:
                layout_items = group_layout.get("nodes") or []
                layout_widths = group_layout.get("values_per_node") or []
                item_key = "nodes"
            width_by_item = dict(zip(layout_items, layout_widths))
            widths = []
            for recorder in recorders:
                items = recorder.get(item_key) or []
                if len(items) != 1 or items[0] not in width_by_item:
                    widths = []
                    break
                widths.append(int(width_by_item[items[0]]))
            if widths:
                expected = sum(widths)
                columns_per_value = None
                for parts in normalized_rows:
                    if len(parts) == expected:
                        stride = 1
                    elif strip_time and len(parts) == 2 * expected:
                        stride = 2
                    elif preserve_existing_targets:
                        payloads = []
                        break
                    else:
                        raise SystemExit(
                            "cannot split grouped recorder output "
                            f"{raw_path}: expected {expected} values, got {len(parts)}"
                        )
                    if columns_per_value is not None and columns_per_value != stride:
                        raise SystemExit(
                            f"mixed grouped envelope layouts in {raw_path}"
                        )
                    columns_per_value = stride
                    offset = 0
                    for idx, width in enumerate(widths):
                        end = offset + stride * width
                        payloads[idx].append(
                            " ".join(parts[offset + stride - 1 : end : stride])
                        )
                        offset = end
            else:
                group_layout = None
        if not group_layout:
            if len(targets) == 1:
                for parts in normalized_rows:
                    payloads[0].append(" ".join(parts))
            else:
                for parts in normalized_rows:
                    if len(parts) % len(targets) != 0:
                        raise SystemExit(
                            "cannot evenly split grouped recorder output "
                            f"{raw_path}: {len(parts)} values across {len(targets)} targets"
                        )
                    width = len(parts) // len(targets)
                    for idx, _ in enumerate(targets):
                        start = idx * width
                        payloads[idx].append(" ".join(parts[start : start + width]))

        if not payloads:
            continue

        for rel_name, rows in zip(targets, payloads):
            payload = "\n".join(rows)
            if payload:
                payload += "\n"
            (reference_dir / rel_name).write_text(payload, encoding="utf-8")


def _normalize_opensees_benchmark_outputs(case_data: dict, output_dir: Path) -> None:
    if not output_dir.exists():
        return
    _normalize_reference_outputs(case_data, output_dir, strict=False)


def _normalize_opensees_output_root(entries: List[dict], output_root: Path) -> None:
    for entry in entries:
        _normalize_opensees_benchmark_outputs(
            entry["case_data"], output_root / entry["name"]
        )


def _canonical_reference_ready(case_data: dict, reference_dir: Path) -> bool:
    if not reference_dir.exists():
        return False
    data = case_data
    for recorder in data.get("recorders", []):
        for rel_name in _normalized_recorder_outputs(recorder):
            if not (reference_dir / rel_name).exists():
                return False
    return True


def _load_direct_tcl_case_data(case: CaseSpec, repo_root: Path) -> dict:
    return _load_direct_tcl_case(case, repo_root)[0]


def _load_direct_tcl_case(case: CaseSpec, repo_root: Path) -> tuple[dict, Path]:
    """Return the converted case and the mirrored entry Tcl it was read from.

    Converting can write files the case then depends on (ReadSMDFile turns a
    ground motion into a `.g3` next to the scripts), so callers must reuse this
    mirror rather than preparing a fresh one over it.
    """
    import tcl_to_strut

    if case.tcl_path is None:
        raise SystemExit(f"direct Tcl case `{case.name}` is missing tcl_path")
    source_files = _resolve_direct_tcl_source_files(case)
    parser_entry = _prepare_direct_tcl_entry(
        case.tcl_path,
        _direct_case_root(case) / "generated" / "_direct_tcl_context",
        source_files=source_files,
        manifest_path=case.metadata_path,
    )
    case_data = tcl_to_strut.convert_tcl_to_solver_input(parser_entry, repo_root)
    metadata = _load_case_metadata(_case_metadata_path(case))
    for key in (
        "parity_tolerance",
        "parity_tolerance_by_category",
        "parity_tolerance_by_recorder",
        "parity_tolerance_reason",
        "parity_mode",
        "comparison",
    ):
        if key in metadata:
            case_data[key] = metadata[key]
    return case_data, parser_entry


def _write_generated_direct_tcl_case(case_data: dict, case_root: Path) -> Path:
    generated_case_json = case_root / "generated" / "case.json"
    generated_case_json.parent.mkdir(parents=True, exist_ok=True)
    generated_case_json.write_text(
        json.dumps(case_data, indent=2) + "\n", encoding="utf-8"
    )
    return generated_case_json


def _write_parser_check(case_root: Path) -> None:
    (case_root / ".parser-check").write_text("ok\n", encoding="utf-8")


def _clear_parser_check(case_root: Path) -> None:
    (case_root / ".parser-check").unlink(missing_ok=True)


def _has_direct_tcl_parser_check(case: CaseSpec) -> bool:
    return (
        case.tcl_path is not None
        and (_direct_case_root(case) / ".parser-check").exists()
    )


def _require_direct_tcl_parser_check(case: CaseSpec) -> Path:
    if case.tcl_path is None:
        raise SystemExit(
            f"parser-check validation is only defined for direct Tcl cases: {case.name}"
        )
    parser_check = _direct_case_root(case) / ".parser-check"
    if not parser_check.exists():
        raise SystemExit(
            f"missing parser-check for direct Tcl benchmark `{case.name}`: {parser_check}"
        )
    return parser_check


def _validate_generated_tcl_matches_original(
    *,
    repo_root: Path,
    case_root: Path,
    case_data: dict,
    original_reference_tcl: Path,
    generated_tcl: Path,
    env,
    verbose: bool,
) -> None:
    import compare_case

    original_reference_dir = case_root / "reference-original"
    generated_reference_dir = case_root / "reference"
    generated_reference_tcl = _prepare_opensees_compat_entry(generated_tcl)
    parser_check_path = case_root / ".parser-check"
    needs_original = not _canonical_reference_ready(case_data, original_reference_dir)
    needs_generated = not _canonical_reference_ready(case_data, generated_reference_dir)
    needs_compare = not parser_check_path.exists()
    if not needs_original and not needs_generated and not needs_compare:
        return

    if needs_original:
        log(
            f"{case_root.name}: canonical OpenSees reference missing; running original Tcl."
        )
        ensure_clean_dir(original_reference_dir)
        run(
            [
                str(repo_root / "scripts" / "run_opensees.sh"),
                "--script",
                str(original_reference_tcl),
                "--output",
                str(original_reference_dir),
            ],
            env=env,
            verbose=verbose,
        )
        _normalize_reference_outputs(case_data, original_reference_dir)

    if needs_generated:
        ensure_clean_dir(generated_reference_dir)
        run(
            [
                str(repo_root / "scripts" / "run_opensees.sh"),
                "--script",
                str(generated_reference_tcl),
                "--output",
                str(generated_reference_dir),
            ],
            env=env,
            verbose=verbose,
        )
        _normalize_reference_outputs(case_data, generated_reference_dir)

    failures = compare_case._compare_output_dirs(
        case_data, original_reference_dir, generated_reference_dir
    )
    if failures:
        _clear_parser_check(case_root)
        raise SystemExit(
            "generated Tcl does not match original Tcl:\n" + "\n".join(failures)
        )
    _write_parser_check(case_root)


def _write_solver_input_json(case_data: dict, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(case_data, indent=2) + "\n", encoding="utf-8")
    return output_path


def _direct_tcl_raw_output_paths(case_data: dict) -> list[str]:
    raw_paths: set[str] = set()
    for recorder in case_data.get("recorders", []):
        if recorder.get("parity", True) is False:
            continue
        raw_path = recorder.get("raw_path")
        if isinstance(raw_path, str) and raw_path:
            raw_paths.add(raw_path)
    return sorted(raw_paths)


def _write_direct_tcl_wrapper(
    *,
    original_script_name: str,
    wrapper_path: Path,
    compute_only: bool,
    raw_output_paths: list[str],
) -> Path:
    lines = [
        "set __strut_out_dir [pwd]",
        "set __strut_wrapper_dir [file dirname [info script]]",
        "set __strut_analysis_us 0",
        "cd $__strut_wrapper_dir",
        "proc __strut_benchmark_exit {{status 0}} {",
        '  return -code error -errorcode [list STRUT BENCHMARK_EXIT $status] "script exited with status $status"',
        "}",
        "if {[llength [info commands exit]] > 0 && [llength [info commands __strut_orig_exit]] == 0} {",
        "  rename exit __strut_orig_exit",
        "  proc exit args { tailcall __strut_benchmark_exit {*}$args }",
        "}",
        "if {[llength [info commands quit]] > 0 && [llength [info commands __strut_orig_quit]] == 0} {",
        "  rename quit __strut_orig_quit",
        "  proc quit args { tailcall __strut_benchmark_exit {*}$args }",
        "}",
        "if {[llength [info commands analyze]] > 0 && [llength [info commands __strut_orig_analyze]] == 0} {",
        "  rename analyze __strut_orig_analyze",
        "  proc analyze args {",
        "    global __strut_analysis_us",
        "    set __strut_t0 [clock microseconds]",
        "    set __strut_rc [catch {uplevel 1 [linsert $args 0 __strut_orig_analyze]} __strut_result __strut_opts]",
        "    set __strut_t1 [clock microseconds]",
        "    incr __strut_analysis_us [expr {$__strut_t1 - $__strut_t0}]",
        "    return -options $__strut_opts $__strut_result",
        "  }",
        "}",
        "if {[llength [info commands eigen]] > 0 && [llength [info commands __strut_orig_eigen]] == 0} {",
        "  rename eigen __strut_orig_eigen",
        "  proc eigen args {",
        "    global __strut_analysis_us",
        "    set __strut_t0 [clock microseconds]",
        "    set __strut_rc [catch {uplevel 1 [linsert $args 0 __strut_orig_eigen]} __strut_result __strut_opts]",
        "    set __strut_t1 [clock microseconds]",
        "    incr __strut_analysis_us [expr {$__strut_t1 - $__strut_t0}]",
        "    return -options $__strut_opts $__strut_result",
        "  }",
        "}",
    ]
    if compute_only:
        lines.extend(
            [
                "if {[llength [info commands source]] > 0 && [llength [info commands __strut_orig_source]] == 0} {",
                "  rename source __strut_orig_source",
                "  proc source {args} {",
                "    set tail [file tail [lindex $args end]]",
                '    if {$tail == "DisplayModel2D.tcl"} {',
                "      proc DisplayModel2D args { return {} }",
                "      return {}",
                "    }",
                '    if {$tail == "DisplayModel3D.tcl"} {',
                "      proc DisplayModel3D args { return {} }",
                "      return {}",
                "    }",
                '    if {$tail == "DisplayPlane.tcl"} {',
                "      proc DisplayPlane args { return {} }",
                "      return {}",
                "    }",
                "    return [uplevel 1 [linsert $args 0 __strut_orig_source]]",
                "  }",
                "}",
                "if {[llength [info commands recorder]] > 0 && [llength [info commands __strut_orig_recorder]] == 0} {",
                "  rename recorder __strut_orig_recorder",
                "  proc recorder args { return {} }",
                "}",
                "if {[llength [info commands remove]] > 0 && [llength [info commands __strut_orig_remove]] == 0} {",
                "  rename remove __strut_orig_remove",
                "  proc remove args {",
                '    if {[lindex $args 0] eq "recorder"} { return {} }',
                "    return [uplevel 1 [linsert $args 0 __strut_orig_remove]]",
                "  }",
                "}",
                "foreach __strut_display_cmd {prp vup vpn viewWindow display} {",
                "  if {[llength [info commands $__strut_display_cmd]] == 0} {",
                "    proc $__strut_display_cmd args { return {} }",
                "  }",
                "}",
            ]
        )
    lines.extend(
        [
            f"set __strut_case_rc [catch {{source {{{original_script_name}}}}} __strut_case_msg __strut_case_opts]",
            "if {$__strut_case_rc == 1 && [dict get $__strut_case_opts -errorcode] eq {STRUT BENCHMARK_EXIT 0}} {",
            "  set __strut_case_rc 0",
            "}",
            "if {$__strut_case_rc != 0} {",
            "  set __strut_fp [open [file join $__strut_out_dir case_error.txt] w]",
            "  puts $__strut_fp $__strut_case_msg",
            "  if {[dict exists $__strut_case_opts -errorinfo]} {",
            "    puts $__strut_fp [dict get $__strut_case_opts -errorinfo]",
            "  }",
            "  close $__strut_fp",
            "  cd $__strut_out_dir",
            "  return -options $__strut_case_opts $__strut_case_msg",
            "}",
            "set __strut_fp [open [file join $__strut_out_dir analysis_time_us.txt] w]",
            "puts $__strut_fp $__strut_analysis_us",
            "close $__strut_fp",
            "if {$__strut_out_dir ne $__strut_wrapper_dir} {",
        ]
    )
    for raw_path in raw_output_paths:
        lines.extend(
            [
                f"  if {{[file exists {{{raw_path}}}]}} {{",
                f"    file mkdir [file dirname [file join $__strut_out_dir {{{raw_path}}}]]",
                f"    file copy -force {{{raw_path}}} [file join $__strut_out_dir {{{raw_path}}}]",
                "  }",
            ]
        )
    lines.extend(
        [
            "}",
            "cd $__strut_out_dir",
        ]
    )
    wrapper_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wrapper_path


def _prepare_opensees_compat_entry(entry_tcl: Path) -> Path:
    wrapper_path = entry_tcl.with_name(entry_tcl.stem + "__opensees_compat.tcl")
    wrapper_path.write_text(
        "\n".join(
            [
                "set __strut_ndm 0",
                "set __strut_ndf 0",
                "proc __strut_install_section_compat {} {",
                "    if {[llength [info commands section]] == 0 || [llength [info commands __strut_builtin_section]] > 0} {",
                "        return",
                "    }",
                "    rename section __strut_builtin_section",
                "    proc section {args} {",
                "        global __strut_ndm",
                '        if {$__strut_ndm == 3 && [llength $args] >= 3 && [lindex $args 0] eq "Fiber"} {',
                "            set has_gj 0",
                "            for {set idx 2} {$idx < [llength $args] - 1} {incr idx} {",
                '                if {[lindex $args $idx] eq "-GJ"} {',
                "                    set has_gj 1",
                "                    break",
                "                }",
                "            }",
                "            if {!$has_gj} {",
                "                set args [linsert $args 2 -GJ 1.0e-12]",
                "            }",
                "        }",
                "        return [uplevel 1 [linsert $args 0 __strut_builtin_section]]",
                "    }",
                "}",
                "if {[llength [info commands model]] > 0 && [llength [info commands __strut_builtin_model]] == 0} {",
                "    rename model __strut_builtin_model",
                "    proc model {args} {",
                "        global __strut_ndm __strut_ndf",
                "        set idx [lsearch -exact $args -ndm]",
                "        if {$idx >= 0 && ($idx + 1) < [llength $args]} {",
                "            set __strut_ndm [lindex $args [expr {$idx + 1}]]",
                "        }",
                "        set idx [lsearch -exact $args -ndf]",
                "        if {$idx >= 0 && ($idx + 1) < [llength $args]} {",
                "            set __strut_ndf [lindex $args [expr {$idx + 1}]]",
                "        }",
                "        set __strut_model_result [uplevel 1 [linsert $args 0 __strut_builtin_model]]",
                "        __strut_install_section_compat",
                "        return $__strut_model_result",
                "    }",
                "}",
                "__strut_install_section_compat",
                "if {[llength [info commands mass]] > 0 && [llength [info commands __strut_builtin_mass]] == 0} {",
                "    rename mass __strut_builtin_mass",
                "    proc mass {args} {",
                "        global __strut_ndf",
                "        if {[llength $args] < 2} {",
                "            return [uplevel 1 [linsert $args 0 __strut_builtin_mass]]",
                "        }",
                "        set nodeTag [lindex $args 0]",
                "        set values [lrange $args 1 end]",
                "        if {$__strut_ndf > 0 && [llength $values] > $__strut_ndf} {",
                "            set values [lrange $values 0 [expr {$__strut_ndf - 1}]]",
                "        }",
                "        set attempt_lengths [list [llength $values]]",
                "        foreach expected {6 3 1} {",
                "            if {$expected < [llength $values] && [lsearch -exact $attempt_lengths $expected] < 0} {",
                "                lappend attempt_lengths $expected",
                "            }",
                "        }",
                "        set result {}",
                "        set opts {}",
                "        foreach expected $attempt_lengths {",
                "            set trimmed [lrange $values 0 [expr {$expected - 1}]]",
                "            set call [linsert $trimmed 0 $nodeTag]",
                "            set rc [catch {uplevel 1 [linsert $call 0 __strut_builtin_mass]} result opts]",
                "            if {$rc == 0} {",
                "                return $result",
                "            }",
                "        }",
                "        return -options $opts $result",
                "    }",
                "}",
                # Batch runs source this from each case's output directory.
                f"source [file join [file dirname [info script]] {{{entry_tcl.name}}}]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return wrapper_path


def _prepare_original_opensees_entry(entry_tcl: Path) -> Path:
    # Share the headless setup and legacy Fiber/torsion translations with parity.
    from run_case import _prepare_opensees_compat_entry as prepare_parity_entry

    return prepare_parity_entry(entry_tcl)


def _resolve_direct_tcl_source_files(case: CaseSpec) -> list[Path]:
    if case.tcl_path is None:
        raise SystemExit(f"direct Tcl case `{case.name}` is missing tcl_path")
    return direct_tcl_support.resolve_direct_tcl_source_files(
        case.tcl_path, case.metadata_path
    )


def _prepare_direct_tcl_entry(
    entry_tcl: Path,
    mirror_root: Path,
    source_files: list[Path] | None = None,
    *,
    manifest_path: Path | None = None,
) -> Path:
    entry_wrapper, _ = direct_tcl_support.prepare_direct_tcl_entry(
        entry_tcl,
        source_files or [entry_tcl],
        mirror_root,
        manifest_path=manifest_path,
    )
    return entry_wrapper


def _prepare_direct_tcl_wrappers(
    case: CaseSpec, case_data: dict, tcl_root: Path
) -> tuple[Path, Path]:
    if case.tcl_path is None:
        raise SystemExit(f"direct Tcl case `{case.name}` is missing tcl_path")

    script_path = case.tcl_path.resolve()
    source_files = _resolve_direct_tcl_source_files(case)
    mirror_root = tcl_root / "_direct_tcl_mirror" / case.name
    entry_wrapper = _prepare_direct_tcl_entry(
        script_path,
        mirror_root,
        source_files=source_files,
        manifest_path=case.metadata_path,
    )
    opensees_entry = _prepare_original_opensees_entry(entry_wrapper)
    mirrored_script_dir = entry_wrapper.parent
    for name in ("Data", "data"):
        (mirrored_script_dir / name).mkdir(exist_ok=True)
    raw_output_paths = _direct_tcl_raw_output_paths(case_data)

    timed_wrapper = _write_direct_tcl_wrapper(
        original_script_name=opensees_entry.name,
        wrapper_path=mirrored_script_dir / f"__strut_{case.name}_timed.tcl",
        compute_only=False,
        raw_output_paths=raw_output_paths,
    )
    compute_wrapper = _write_direct_tcl_wrapper(
        original_script_name=opensees_entry.name,
        wrapper_path=mirrored_script_dir / f"__strut_{case.name}_compute.tcl",
        compute_only=True,
        raw_output_paths=raw_output_paths,
    )
    return timed_wrapper, compute_wrapper


def _emit_case_tcl(
    case_json: Path,
    tcl_out: Path,
    repo_root: Path,
    env,
    verbose: bool,
    *,
    capture_on_error: bool = False,
) -> Path:
    tcl_out.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "uv",
            "run",
            "python",
            str(repo_root / "scripts" / "json_to_tcl.py"),
            str(case_json),
            str(tcl_out),
        ],
        env=env,
        verbose=verbose,
        capture_on_error=capture_on_error,
    )
    return tcl_out


def _compute_only_solver_input(case_data: dict, source: Path, output: Path) -> Path:
    analysis = case_data.get("analysis") or {}
    stages = analysis.get("stages", [])
    if not any("sample_before" in stage for stage in stages):
        return source
    # Mojo drops recorder definitions in compute-only mode but still processes
    # explicit samples. Keep the stage boundaries and remove only those samples.
    case_data = json.loads(json.dumps(case_data))
    for stage in case_data["analysis"]["stages"]:
        stage.pop("sample_before", None)
    _absolutize_time_series_paths(case_data, source)
    return _write_solver_input_json(case_data, output)


def _prepare_case_json_for_solver(case_json: Path, output_path: Path) -> Path:
    case_data = _load_case_metadata(case_json)
    _absolutize_time_series_paths(case_data, case_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(case_data, indent=2) + "\n", encoding="utf-8")
    return output_path


def _ensure_direct_tcl_case_artifacts(
    case: CaseSpec,
    repo_root: Path,
    env,
    verbose: bool,
    *,
    require_parser_check: bool = True,
) -> dict:
    if case.tcl_path is None:
        return _load_case_metadata(_case_json_path(case))

    if case.opensees_only:
        if not case.tcl_path.is_file():
            raise ValueError(f"benchmark entry is missing: {case.tcl_path}")
        return {"metadata": _load_case_metadata(_case_metadata_path(case))}

    case_root = _direct_case_root(case)
    case_root.mkdir(parents=True, exist_ok=True)
    case_data, validation_entry = _load_direct_tcl_case(case, repo_root)
    _write_generated_direct_tcl_case(case_data, case_root)
    if not require_parser_check:
        return case_data
    try:
        generated_tcl = _emit_case_tcl(
            case_root / "generated" / "case.json",
            case_root / "generated" / "model.tcl",
            repo_root,
            env,
            verbose,
            capture_on_error=True,
        )
        original_reference_tcl = _prepare_original_opensees_entry(validation_entry)
        _validate_generated_tcl_matches_original(
            repo_root=repo_root,
            case_root=case_root,
            case_data=case_data,
            original_reference_tcl=original_reference_tcl,
            generated_tcl=generated_tcl,
            env=env,
            verbose=verbose,
        )
    except (OSError, ValueError, subprocess.CalledProcessError, SystemExit) as exc:
        _clear_parser_check(case_root)
        log(f"{case.name}: generated Tcl parser-check unavailable.")
        if verbose:
            log(f"{case.name}: fallback reason: {exc}")
    return case_data


def _case_free_dofs(case_data: dict) -> Optional[int]:
    data = case_data
    model = data.get("model", {})
    ndf = model.get("ndf")
    nodes = data.get("nodes")
    if not isinstance(ndf, int) or not isinstance(nodes, list):
        return None
    constrained = 0
    for node in nodes:
        if isinstance(node, dict):
            constrained += _count_constrained_dofs(node, ndf)
    total = len(nodes) * ndf
    return total - constrained


def _case_size_override(case_data: dict) -> Optional[str]:
    data = case_data
    label = data.get("benchmark_size")
    if not isinstance(label, str):
        return None
    normalized = label.strip().lower()
    if normalized in {"small", "medium", "large"}:
        return normalized
    return None


def _analysis_is_transient(analysis: dict) -> bool:
    analysis_type = str(analysis.get("type", "static_linear"))
    if analysis_type.startswith("transient"):
        return True
    if analysis_type != "staged":
        return False
    stages = analysis.get("stages", [])
    if not isinstance(stages, list):
        return False
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        stage_analysis = stage.get("analysis", stage)
        if not isinstance(stage_analysis, dict):
            continue
        stage_type = str(stage_analysis.get("type", ""))
        if stage_type.startswith("transient"):
            return True
    return False


def _load_case_flags(path: Path) -> Tuple[bool, bool]:
    data = _load_case_metadata(path)
    enabled = bool(data.get("enabled", True))
    disabled = not enabled
    runnable = enabled
    return disabled, runnable


def _is_case_json(path: Path) -> bool:
    if path.suffix != ".json":
        return False
    if path.parent.name != path.stem:
        return False
    try:
        data = json.loads(path.read_text())
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    required = ("model", "nodes", "elements", "recorders")
    return all(key in data for key in required)


def load_case_enabled(path: Path) -> bool:
    _, runnable = _load_case_flags(path)
    return runnable


def _absolutize_time_series_paths(case_data: dict, case_json_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]

    def _resolve_optional_repo_path(path_text):
        if not isinstance(path_text, str) or not path_text:
            return None
        path_obj = Path(path_text)
        if path_obj.is_absolute():
            return path_obj
        return (repo_root / path_obj).resolve()

    def _iter_relative_path_candidates(base_dir: Path, rel_path: Path):
        current = base_dir.resolve()
        seen = set()
        while True:
            candidate = (current / rel_path).resolve()
            if candidate not in seen:
                seen.add(candidate)
                yield candidate
            if current.parent == current or current == repo_root:
                break
            current = current.parent

    time_series = case_data.get("time_series")
    if isinstance(time_series, dict):
        entries = [time_series]
    elif isinstance(time_series, list):
        entries = time_series
    else:
        return
    for ts in entries:
        if not isinstance(ts, dict):
            continue
        key = None
        if "values_path" in ts:
            key = "values_path"
        elif "path" in ts:
            key = "path"
        if key is None:
            continue
        raw = ts.get(key)
        if not isinstance(raw, str):
            continue
        raw_path = Path(raw)
        if raw_path.is_absolute():
            continue
        from_case_dir = next(
            (
                candidate
                for candidate in _iter_relative_path_candidates(
                    case_json_path.parent, raw_path
                )
                if candidate.exists()
            ),
            None,
        )
        if from_case_dir is not None:
            ts[key] = str(from_case_dir)
            continue
        from_repo_root = repo_root / raw_path
        if from_repo_root.exists():
            ts[key] = str(from_repo_root.resolve())
            continue
        source_example = _resolve_optional_repo_path(case_data.get("source_example"))
        if source_example is not None:
            from_source_example = next(
                (
                    candidate
                    for candidate in _iter_relative_path_candidates(
                        source_example.parent, raw_path
                    )
                    if candidate.exists()
                ),
                None,
            )
            if from_source_example is not None:
                ts[key] = str(from_source_example)
                continue
        source_doc = _resolve_optional_repo_path(case_data.get("source_doc"))
        if source_doc is not None:
            from_source_doc = next(
                (
                    candidate
                    for candidate in _iter_relative_path_candidates(
                        source_doc.parent, raw_path
                    )
                    if candidate.exists()
                ),
                None,
            )
            if from_source_doc is not None:
                ts[key] = str(from_source_doc)
                continue
        ts[key] = str((case_json_path.parent / raw_path).resolve())


def filter_cases_by_enabled(
    case_specs: List[CaseSpec],
    include_disabled: bool,
) -> Tuple[List[CaseSpec], int, int]:
    filtered = []
    disabled_selected = 0
    skipped_disabled = 0
    for case in case_specs:
        disabled, runnable = _load_case_flags(_case_metadata_path(case))
        if disabled:
            disabled_selected += 1
        if include_disabled or runnable:
            filtered.append(case)
        else:
            skipped_disabled += 1
    return filtered, disabled_selected, skipped_disabled


def resolve_case_from_name(validation_root: Path, name: str) -> Optional[CaseSpec]:
    case_dir = validation_root / name
    case_json = case_dir / f"{name}.json"
    if case_json.exists():
        return CaseSpec(name=name, json_path=case_json, metadata_path=case_json)
    direct_manifest = case_dir / "direct_tcl_case.json"
    if _is_direct_tcl_manifest(direct_manifest):
        return _direct_tcl_case_spec(direct_manifest)
    return None


def resolve_case_from_path(path: Path) -> Optional[CaseSpec]:
    if not path.exists():
        return None
    if _is_direct_tcl_manifest(path):
        return _direct_tcl_case_spec(path)
    if not _is_case_json(path):
        return None
    return CaseSpec(name=path.stem, json_path=path, metadata_path=path)


def expand_case_patterns(
    validation_root: Path, patterns: Iterable[str]
) -> List[CaseSpec]:
    cases = []
    for pattern in patterns:
        if any(ch in pattern for ch in "*?["):
            for match in validation_root.glob(f"{pattern}/{pattern}.json"):
                cases.append(
                    CaseSpec(name=match.stem, json_path=match, metadata_path=match)
                )
            for match in validation_root.glob(f"{pattern}/direct_tcl_case.json"):
                if _is_direct_tcl_manifest(match):
                    cases.append(_direct_tcl_case_spec(match))
            for match in validation_root.glob(pattern):
                if match.is_dir():
                    candidate = match / f"{match.name}.json"
                    if candidate.exists():
                        cases.append(
                            CaseSpec(
                                name=candidate.stem,
                                json_path=candidate,
                                metadata_path=candidate,
                            )
                        )
                    else:
                        direct_manifest = match / "direct_tcl_case.json"
                        if _is_direct_tcl_manifest(direct_manifest):
                            cases.append(_direct_tcl_case_spec(direct_manifest))
                elif match.suffix == ".json":
                    cases.append(
                        CaseSpec(name=match.stem, json_path=match, metadata_path=match)
                    )
        else:
            case = resolve_case_from_name(validation_root, pattern)
            if case:
                cases.append(case)
    unique = {_case_metadata_path(case).resolve(): case for case in cases}
    return sorted(unique.values(), key=lambda c: c.name)


def discover_default_cases(validation_root: Path) -> List[CaseSpec]:
    return discover_all_cases(validation_root)


def discover_all_cases(validation_root: Path) -> List[CaseSpec]:
    cases = [
        CaseSpec(name=match.stem, json_path=match, metadata_path=match)
        for match in validation_root.glob("*/*.json")
        if _is_case_json(match)
    ]
    cases.extend(
        _direct_tcl_case_spec(match)
        for match in validation_root.glob("*/direct_tcl_case.json")
        if _is_direct_tcl_manifest(match)
    )
    return sorted(cases, key=lambda c: c.name)


def _interactive_case_options(
    validation_root: Path, include_disabled: bool
) -> List[Tuple[str, CaseSpec]]:
    cases = discover_all_cases(validation_root)
    if not include_disabled:
        cases, _, _ = filter_cases_by_enabled(cases, include_disabled=False)
    options = []
    for case in cases:
        disabled, runnable = _load_case_flags(_case_metadata_path(case))
        label = case.name
        if disabled and runnable:
            label = f"{case.name} [disabled]"
        elif disabled:
            label = f"{case.name} [disabled, skipped]"
        options.append((label, case))
    return options


def _select_case_with_fzf(validation_root: Path, include_disabled: bool) -> str:
    if shutil.which("fzf") is None:
        raise SystemExit(
            "fzf is required for bare --cases selection. Install fzf or pass a case name."
        )
    options = _interactive_case_options(validation_root, include_disabled)
    if not options:
        raise SystemExit("No benchmark cases are available for interactive selection.")
    tty_path = Path("/dev/tty")
    try:
        tty_out = tty_path.open("w", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SystemExit(
            f"Interactive case selection requires a terminal: {exc}"
        ) from exc
    try:
        proc = subprocess.Popen(
            ["fzf", "--prompt", "benchmark case> "],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=tty_out,
            text=True,
        )
        stdout, _ = proc.communicate("\n".join(label for label, _ in options) + "\n")
    finally:
        tty_out.close()
    if proc.returncode != 0:
        raise SystemExit("No benchmark case selected.")
    selected = stdout.strip()
    for label, case in options:
        if label == selected:
            return case.name
    raise SystemExit(f"Selected benchmark case was not recognized: {selected}")


def _resolve_case_args(
    raw_case_args: Optional[List[str]],
    validation_root: Path,
    include_disabled: bool,
) -> Optional[List[str]]:
    if raw_case_args is None:
        return None
    resolved: List[str] = []
    for raw in raw_case_args:
        if raw == INTERACTIVE_CASE_SENTINEL:
            resolved.append(_select_case_with_fzf(validation_root, include_disabled))
        elif raw is not None:
            resolved.append(raw)
    return resolved


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def git_rev(repo_root: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return out.decode("utf-8").strip()


def _git_branch(repo_root: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    branch = out.decode("utf-8").strip()
    return branch or None


def _read_cpu_model() -> Optional[str]:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                _, _, value = line.partition(":")
                model = value.strip()
                if model:
                    return model
    proc = platform.processor().strip()
    return proc or None


def _safe_check_output(cmd: List[str], cwd: Optional[Path] = None) -> Optional[str]:
    try:
        out = subprocess.check_output(cmd, cwd=cwd, stderr=subprocess.STDOUT)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    text = out.decode("utf-8", errors="replace").strip()
    return text or None


def _opensees_binary(repo_root: Path) -> Path:
    binary = subprocess.check_output(
        [
            "bash",
            "-c",
            'source "$1" && strut_resolve_opensees_binary OpenSees "${OPENSEES_BIN:-}"',
            "bash",
            str(repo_root / "scripts" / "opensees_env.sh"),
        ],
        text=True,
    ).strip()
    return Path(binary).resolve()


def _opensees_version(repo_root: Path) -> Optional[str]:
    """Version from the banner of the binary scripts/run_opensees.sh would use."""
    try:
        binary = _opensees_binary(repo_root)
        result = subprocess.run(
            [binary],
            input='puts "ok"\n',
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"Version\s+(\d+(?:\.\d+)+)", result.stdout + result.stderr)
    return match.group(1) if match else None


def collect_run_metadata(
    repo_root: Path,
    args: argparse.Namespace,
    results_root: Path,
    profile_root: Optional[Path],
    strut_solver: Optional[Path],
    active_engines: Optional[Tuple[str, ...]] = None,
) -> dict:
    requested_batch_mode = not args.no_batch
    selected_engines = active_engines or _selected_engines(args.engine)
    opensees_batch_mode = requested_batch_mode and "opensees" in selected_engines
    openseesmp_batch_mode = False
    strut_batch_mode = False
    metadata = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_model": _read_cpu_model(),
            "physical_cores": _physical_core_count(),
        },
        "git": {
            "rev": git_rev(repo_root),
            "branch": _git_branch(repo_root),
        },
        "runner": {
            "benchmark_suite": args.benchmark_suite,
            "e2e": getattr(args, "e2e", False),
            "opensees_thread_env": OPENSEES_THREAD_ENV.copy()
            if {"opensees", "openseesmp"}.intersection(selected_engines)
            else {},
            "engine": args.engine,
            "engines": list(selected_engines),
            "batch_mode": opensees_batch_mode
            or openseesmp_batch_mode
            or strut_batch_mode,
            "opensees_batch_mode": opensees_batch_mode,
            "openseesmp_batch_mode": openseesmp_batch_mode,
            "strut_batch_mode": strut_batch_mode,
            "repeat": args.repeat,
            "warmup": args.warmup,
            "strut_threads": os.getenv(STRUT_THREADS_ENV) or "performance cores",
            "strut_single_thread_pass": bool(
                getattr(args, "strut_single_thread", False)
            ),
            "profile_enabled": bool(args.profile),
            "results_root": str(results_root),
            "profile_root": str(profile_root) if profile_root is not None else None,
            "standard_optimization_commands": STANDARD_OPT_COMMANDS,
        },
        "build": {
            "strut_solver": str(strut_solver) if strut_solver is not None else None,
            "opensees_runner": str(repo_root / "scripts" / "run_opensees.sh"),
            "opensees_version": (
                _opensees_version(repo_root) if "opensees" in selected_engines else None
            ),
            "openseesmp_runner": str(repo_root / "scripts" / "run_openseesmp.sh"),
            "openseesmp_procs": int(
                os.getenv("OPENSEESMP_PROCS", str(_default_openseesmp_procs()))
            ),
            "profile_instrumented": bool(args.profile),
            "mojo_version": _safe_check_output(
                ["uv", "run", "mojo", "--version"], cwd=repo_root
            ),
        },
    }
    return metadata


def _check_openseesmp_available(
    repo_root: Path,
    results_root: Path,
    env: dict,
    verbose: bool,
) -> Tuple[bool, Optional[str]]:
    smoke_root = results_root / ".tmp" / "openseesmp_smoke"
    ensure_clean_dir(smoke_root)
    smoke_tcl = smoke_root / "smoke.tcl"
    smoke_out = smoke_root / "out"
    smoke_tcl.write_text("wipe\n", encoding="utf-8")
    try:
        run(
            [
                str(repo_root / "scripts" / "run_openseesmp.sh"),
                "--script",
                str(smoke_tcl),
                "--output",
                str(smoke_out),
            ],
            env=env,
            verbose=verbose,
            capture_on_error=True,
        )
    except subprocess.CalledProcessError as exc:
        return False, _format_subprocess_failure("openseesmp preflight failed", exc)
    return True, None


def _load_phase_times(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: Dict[str, int] = {}
    for key, value in data.items():
        if isinstance(value, (int, float)):
            out[str(key)] = int(value)
    return out


def _load_profile_frame_totals(profile_path: Path) -> Dict[str, int]:
    if not profile_path.exists():
        return {}
    try:
        data = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    shared = data.get("shared", {})
    frames = shared.get("frames", [])
    profiles = data.get("profiles", [])
    if not isinstance(frames, list) or not profiles:
        return {}
    profile = profiles[0]
    events = profile.get("events", [])
    if not isinstance(events, list):
        return {}

    frame_names: Dict[int, str] = {}
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            continue
        name = frame.get("name")
        if isinstance(name, str) and name:
            frame_names[index] = name

    open_stack: Dict[int, List[int]] = {}
    totals: Dict[int, int] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        frame = event.get("frame")
        event_type = event.get("type")
        at = event.get("at")
        if not isinstance(frame, int) or not isinstance(at, (int, float)):
            continue
        at_us = int(at)
        if event_type == "O":
            open_stack.setdefault(frame, []).append(at_us)
            continue
        if event_type != "C":
            continue
        stack = open_stack.get(frame)
        if not stack:
            continue
        start = stack.pop()
        if at_us < start:
            continue
        totals[frame] = totals.get(frame, 0) + (at_us - start)

    named_totals: Dict[str, int] = {}
    for frame, total in totals.items():
        name = frame_names.get(frame)
        if name is None:
            continue
        named_totals[name] = named_totals.get(name, 0) + total
    return named_totals


def _build_phase_row(
    case_name: str,
    dofs: Optional[int],
    phase_times: Dict[str, object],
    frame_totals: Dict[str, int],
) -> dict:
    row: Dict[str, object] = {"case": case_name, "dofs": dofs or ""}
    row["case_load_parse_us"] = phase_times.get("case_load_parse_us")
    row["model_build_dof_map_us"] = phase_times.get("model_build_dof_map_us")
    row["output_write_us"] = phase_times.get("output_write_us")
    row["solve_total_us"] = phase_times.get(
        "solve_total_us", phase_times.get("analysis_us")
    )
    row["total_case_us"] = phase_times.get("total_case_us")

    for key, frame_names in PHASE_FRAME_MAP.items():
        phase_value = phase_times.get(key)
        if isinstance(phase_value, (int, float)):
            row[key] = int(phase_value)
            continue
        total = sum(frame_totals.get(name, 0) for name in frame_names)
        row[key] = total if total > 0 else None
    for key in (
        "predictor_section_eval_us",
        "corrector_section_eval_us",
        "local_flexibility_accumulation_us",
        "local_3x3_solve_us",
        "local_commit_revert_us",
    ):
        value = phase_times.get(key)
        row[key] = int(value) if isinstance(value, (int, float)) else None
    for key in PHASE_EXTRA_COLUMNS:
        value = phase_times.get(key)
        if isinstance(value, (int, float)):
            row[key] = int(value)
    for key in ("element_type_timing_us", "element_type_call_counts"):
        value = phase_times.get(key)
        if isinstance(value, dict):
            row[key] = value
    return row


def write_phase_summary_csv(path: Path, rows: List[dict]) -> None:
    headers = ["case", "dofs"] + PHASE_COLUMNS
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            out = {"case": row.get("case", ""), "dofs": row.get("dofs", "")}
            for key in PHASE_COLUMNS:
                value = row.get(key)
                out[key] = "" if value is None else value
            writer.writerow(out)


def write_phase_rollup_csv(path: Path, rows: List[dict]) -> None:
    headers = ["phase", "count", "mean_us", "median_us", "min_us", "max_us"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for phase in PHASE_COLUMNS:
            values = [
                int(row[phase])
                for row in rows
                if isinstance(row.get(phase), (int, float))
            ]
            if not values:
                continue
            writer.writerow(
                {
                    "phase": phase,
                    "count": len(values),
                    "mean_us": int(mean(values)),
                    "median_us": int(median(values)),
                    "min_us": int(min(values)),
                    "max_us": int(max(values)),
                }
            )


def log_phase_table(rows: List[dict]) -> None:
    if not rows:
        return
    log("Phase timing summary (mean, ms):")
    for phase in PHASE_COLUMNS:
        values = [
            int(row[phase]) for row in rows if isinstance(row.get(phase), (int, float))
        ]
        if not values:
            continue
        avg_ms = mean(values) / 1000.0
        med_ms = median(values) / 1000.0
        log(f"  {phase:<24} mean={avg_ms:>8.3f}  median={med_ms:>8.3f}")


def write_summary_csv(path: Path, rows: List[dict]) -> None:
    headers = [
        "case",
        "dofs",
        "engine",
        "mode",
        "repeat",
        "warmup",
        "mean_s",
        "median_s",
        "min_s",
        "analysis_us",
        "e2e_median_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_engine(
    cmd_builder,
    output_root: Path,
    repeat: int,
    warmup: int,
) -> List[float]:
    if warmup > 0:
        for _ in range(warmup):
            cmd_builder(output_root, last_run=False)
    times = []
    for idx in range(repeat):
        is_last = idx == repeat - 1
        start = time.perf_counter()
        cmd_builder(output_root, last_run=is_last)
        end = time.perf_counter()
        times.append(end - start)
    return times


def default_strut_solver_path(repo_root: Path, profile: bool) -> Path:
    solver_name = "strut_profile" if profile else "strut"
    return repo_root / "build" / "strut" / solver_name


def ensure_strut_solver(repo_root: Path, verbose: bool, profile: bool) -> Path:
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit(
            "uv executable not found on PATH; required to build the Mojo solver."
        )
    solver_path = os.getenv("STRUT_MOJO_BIN")
    if solver_path:
        return Path(solver_path)
    solver_path = default_strut_solver_path(repo_root, profile)
    solver_path.parent.mkdir(parents=True, exist_ok=True)
    log("Building Mojo solver...")
    build_cmd = [
        uv,
        "run",
        "python",
        str(repo_root / "scripts" / "build_mojo_solver.py"),
    ]
    build_env = None
    if profile:
        build_env = os.environ.copy()
        build_env["STRUT_PROFILE"] = "1"
    run(
        build_cmd,
        env=build_env,
        verbose=verbose,
    )
    return solver_path


def _parse_line(line: str) -> List[float]:
    line = line.strip()
    if not line:
        return []
    if "," in line:
        parts = [p.strip() for p in line.split(",")]
    else:
        parts = line.split()
    return [float(p) for p in parts]


def _load_last_values(path: Path) -> List[float]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"empty output file: {path}")
    return _parse_line(lines[-1])


def _load_all_values(path: Path) -> List[List[float]]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"empty output file: {path}")
    return [_parse_line(ln) for ln in lines]


def _load_last_comparable_values(
    ref_path: Path,
    got_path: Path,
    use_last_common_row: bool,
) -> Tuple[List[float], List[float]]:
    ref_rows = _load_all_values(ref_path)
    got_rows = _load_all_values(got_path)
    if not use_last_common_row:
        return ref_rows[-1], got_rows[-1]
    shared = min(len(ref_rows), len(got_rows))
    if shared == 0:
        raise ValueError(f"empty comparable output rows: {ref_path} vs {got_path}")
    return ref_rows[shared - 1], got_rows[shared - 1]


def _isclose(a: float, b: float, rtol: float = REL_TOL, atol: float = ABS_TOL) -> bool:
    return abs(a - b) <= (atol + rtol * abs(b))


def _compare_vectors(
    ref: List[float],
    got: List[float],
    rtol: float = REL_TOL,
    atol: float = ABS_TOL,
):
    if len(ref) != len(got):
        return False, [f"length mismatch: {len(ref)} != {len(got)}"]
    errors = []
    for i, (r, g) in enumerate(zip(ref, got), start=1):
        if not _isclose(g, r, rtol=rtol, atol=atol):
            abs_err = abs(r - g)
            rel_err = abs_err / max(abs(r), 1e-30)
            errors.append(
                f"dof {i}: ref={r:.6e} got={g:.6e} abs={abs_err:.3e} rel={rel_err:.3e}"
            )
    return len(errors) == 0, errors


def _compare_mode_shape_vectors(
    ref: List[float],
    got: List[float],
    rtol: float = REL_TOL,
    atol: float = ABS_TOL,
):
    if len(ref) != len(got):
        return False, [f"length mismatch: {len(ref)} != {len(got)}"]
    ref_norm = math.sqrt(sum(v * v for v in ref))
    got_norm = math.sqrt(sum(v * v for v in got))
    eps = 1.0e-20
    if ref_norm <= eps and got_norm <= eps:
        return True, []
    if ref_norm <= eps or got_norm <= eps:
        return False, ["mode shape norm mismatch (one is near zero)"]
    ref_unit = [v / ref_norm for v in ref]
    got_unit = [v / got_norm for v in got]
    dot = sum(r * g for r, g in zip(ref_unit, got_unit))
    if dot < 0.0:
        got_unit = [-v for v in got_unit]
    return _compare_vectors(ref_unit, got_unit, rtol=rtol, atol=atol)


def _max_abs_vector(rows: List[List[float]]) -> List[float]:
    if not rows:
        raise ValueError("empty transient series")
    width = len(rows[0])
    peaks = [0.0] * width
    for row in rows:
        if len(row) != width:
            raise ValueError("transient series row width mismatch")
        for i, value in enumerate(row):
            mag = abs(value)
            if mag > peaks[i]:
                peaks[i] = mag
    return peaks


def _compare_transient_rows(
    ref_vals: List[List[float]],
    strut_vals: List[List[float]],
    label: str,
    failures: List[str],
    rtol: float,
    atol: float,
    parity_mode: str,
) -> None:
    if parity_mode == "max_abs":
        ref_peak = _max_abs_vector(ref_vals)
        strut_peak = _max_abs_vector(strut_vals)
        ok, errors = _compare_vectors(ref_peak, strut_peak, rtol=rtol, atol=atol)
        if not ok:
            failures.append(f"{label} max-abs mismatch")
            failures.extend([f"  {err}" for err in errors])
        return
    if len(ref_vals) != len(strut_vals):
        failures.append(
            f"{label} step count mismatch: {len(ref_vals)} != {len(strut_vals)}"
        )
        return
    for step, (rvec, gvec) in enumerate(zip(ref_vals, strut_vals), start=1):
        ok, errors = _compare_vectors(rvec, gvec, rtol=rtol, atol=atol)
        if not ok:
            failures.append(f"{label} mismatch at step {step}")
            failures.extend([f"  {err}" for err in errors])
            break


def _resolve_recorder_tolerance(
    rec_type: str,
    global_rtol: float,
    global_atol: float,
    has_global_override: bool,
    per_category_overrides: dict,
    per_recorder_overrides: dict,
) -> Tuple[float, float]:
    category = RECORDER_TOLERANCE_CATEGORIES.get(rec_type)
    default_entry = DEFAULT_RECORDER_TOLERANCES.get(rec_type)
    if default_entry is None and category is not None:
        default_entry = DEFAULT_RECORDER_CATEGORY_TOLERANCES.get(category, {})
    if default_entry is None:
        default_entry = {}
    rtol = float(default_entry.get("rtol", REL_TOL))
    atol = float(default_entry.get("atol", ABS_TOL))
    if has_global_override:
        rtol = float(global_rtol)
        atol = float(global_atol)
    if category is not None:
        category_override = per_category_overrides.get(category, {})
        if isinstance(category_override, dict):
            if "rtol" in category_override:
                rtol = float(category_override["rtol"])
            if "atol" in category_override:
                atol = float(category_override["atol"])
    override = per_recorder_overrides.get(rec_type, {})
    if isinstance(override, dict):
        if "rtol" in override:
            rtol = float(override["rtol"])
        if "atol" in override:
            atol = float(override["atol"])
    return rtol, atol


def _inject_opensees_timing(tcl_lines: List[str], timing_file: str) -> List[str]:
    out = ["set __strut_analysis_us 0"]
    injected = False
    for line in tcl_lines:
        stripped = line.lstrip()
        has_analyze = stripped.startswith("analyze ") or "[analyze " in stripped
        has_eigen = stripped.startswith("eigen ") or "[eigen " in stripped
        if has_analyze or has_eigen:
            out.append("set __strut_t0 [clock microseconds]")
            out.append(line)
            out.append("set __strut_t1 [clock microseconds]")
            out.append("incr __strut_analysis_us [expr {$__strut_t1 - $__strut_t0}]")
            injected = True
            continue
        out.append(line)
    if not injected:
        raise ValueError(
            "failed to inject timing: analyze/eigen command not found in Tcl"
        )
    out.append(f'set __strut_fp [open "{timing_file}" w]')
    out.append("puts $__strut_fp $__strut_analysis_us")
    out.append("close $__strut_fp")
    return out


def _tcl_uses_eigen(path: Path) -> bool:
    try:
        lines = direct_tcl_support.read_tcl_text(path).splitlines()
    except OSError:
        return False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("eigen ") or "[eigen " in stripped:
            return True
    return False


def _load_case_metric(output_root: Path, entries: List[dict], filename: str) -> dict:
    times = {}
    for entry in entries:
        case_name = entry["name"]
        metric_file = output_root / case_name / filename
        if metric_file.exists():
            try:
                times[case_name] = int(metric_file.read_text().strip())
            except ValueError:
                times[case_name] = None
        else:
            times[case_name] = None
    return times


def _read_analysis_us(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    try:
        value = float(path.read_text().strip())
        return value if math.isfinite(value) and value > 0 else None
    except ValueError:
        return None


def _strut_slower_than_opensees_lines(case_entries: List[dict]) -> List[str]:
    slower: List[Tuple[str, int, int]] = []
    for case_entry in case_entries:
        opensees = case_entry.get("opensees")
        if not isinstance(opensees, dict):
            opensees = case_entry.get("opensees_batch")
        strut = case_entry.get("strut")
        if not isinstance(opensees, dict) or not isinstance(strut, dict):
            continue
        opensees_us = opensees.get("analysis_us")
        strut_us = strut.get("analysis_us")
        if not isinstance(opensees_us, (int, float)) or not isinstance(
            strut_us, (int, float)
        ):
            continue
        opensees_us_int = int(opensees_us)
        strut_us_int = int(strut_us)
        if strut_us_int <= opensees_us_int:
            continue
        slower.append((str(case_entry.get("name", "")), opensees_us_int, strut_us_int))

    if not slower:
        return []

    slower.sort(key=lambda row: (row[2] - row[1], row[0]), reverse=True)
    lines = ["Strut slower than OpenSees (analysis_us):"]
    for case_name, opensees_us, strut_us in slower:
        slowdown = strut_us / opensees_us if opensees_us > 0 else math.inf
        lines.append(
            f"- {case_name}: strut={strut_us} us opensees={opensees_us} us "
            f"(x{slowdown:.1f} slower)"
        )
    return lines


def _read_runtime_failures(
    case_entries: List[dict],
    results_root: Path,
    engines: Optional[Iterable[str]] = None,
    run_opensees: Optional[bool] = None,
    run_strut: Optional[bool] = None,
    phase: str = "compute-only",
) -> List[RuntimeFailure]:
    failures: List[RuntimeFailure] = []
    seen = set()
    locations = []

    selected_engines: List[str] = []
    if engines is not None:
        selected_engines.extend(list(engines))
    else:
        if run_opensees:
            selected_engines.append("opensees")
        if run_strut:
            selected_engines.append("strut")

    for engine in selected_engines:
        locations.append((engine, phase, results_root / engine))

    for case_entry in case_entries:
        case_name = case_entry["name"]
        case_file = str(case_entry.get("case_file", ""))
        for engine, phase, output_root in locations:
            error_file = output_root / case_name / "case_error.txt"
            if not error_file.exists():
                continue
            detail = _compact_error_text(error_file.read_text(encoding="utf-8"))
            if detail == "empty case_error.txt":
                continue
            key = (case_name, engine, phase, str(error_file), detail)
            if key in seen:
                continue
            seen.add(key)
            failures.append(
                RuntimeFailure(
                    case_name=case_name,
                    case_file=case_file,
                    engine=engine,
                    phase=phase,
                    detail=detail,
                    error_file=str(error_file),
                )
            )
    return failures


def _summarize_benchmark_failures(
    runtime_failures: List[RuntimeFailure],
    parity_failures: List[str],
    case_file_map: Optional[Dict[str, str]] = None,
) -> List[str]:
    grouped: Dict[str, Dict[str, List[str]]] = {}
    case_order: List[str] = []
    case_files: Dict[str, str] = {}
    case_last_category: Dict[str, str] = {}
    last_case: Optional[str] = None
    category_order = [
        "runtime failures",
        "node mismatch",
        "reaction mismatch",
        "element mismatch",
        "drift mismatch",
        "envelope mismatch",
        "modal mismatch",
        "unsupported recorder",
        "parse/read errors",
        "details",
        "other",
    ]
    label_by_category = {
        "runtime failures": "Runtime Failures",
        "node mismatch": "Node Mismatch",
        "reaction mismatch": "Reaction Mismatch",
        "element mismatch": "Element Mismatch",
        "drift mismatch": "Drift Mismatch",
        "envelope mismatch": "Envelope Mismatch",
        "modal mismatch": "Modal Mismatch",
        "unsupported recorder": "Unsupported Recorder",
        "parse/read errors": "Parse/Read Errors",
        "details": "Details",
        "other": "Other",
    }

    def ensure_case(case: str) -> None:
        if case not in grouped:
            grouped[case] = {}
            case_order.append(case)

    def add(case: str, category: str, detail: str) -> None:
        ensure_case(case)
        bucket = grouped[case].setdefault(category, [])
        if detail not in bucket:
            bucket.append(detail)
        case_last_category[case] = category

    if case_file_map:
        case_files.update({case: path for case, path in case_file_map.items() if path})

    for failure in runtime_failures:
        ensure_case(failure.case_name)
        if failure.case_file:
            case_files[failure.case_name] = failure.case_file
        detail = f"{failure.engine} {failure.phase}: {failure.detail}"
        if failure.error_file:
            detail += f" [error_file={failure.error_file}]"
        add(failure.case_name, "runtime failures", detail)

    for failure in parity_failures:
        if failure.startswith("  "):
            if last_case is None:
                continue
            detail = failure.strip()
            last_category = case_last_category.get(last_case)
            category = "details"
            if last_category in {
                "node mismatch",
                "reaction mismatch",
                "element mismatch",
                "drift mismatch",
                "envelope mismatch",
                "modal mismatch",
            }:
                category = last_category
            add(last_case, category, detail)
            continue

        if ":" not in failure:
            add("unknown", "other", failure)
            last_case = "unknown"
            continue

        case_name, raw_detail = failure.split(":", 1)
        case_name = case_name.strip()
        detail = raw_detail.strip()
        last_case = case_name

        if detail.startswith("missing OpenSees output:"):
            path = detail.split(":", 1)[1].strip()
            add(case_name, "missing opensees files", Path(path).name)
            continue
        if detail.startswith("missing Mojo output:"):
            path = detail.split(":", 1)[1].strip()
            add(case_name, "missing strut files", Path(path).name)
            continue
        if detail.startswith("node "):
            add(case_name, "node mismatch", detail)
            continue
        if detail.startswith("reaction node "):
            add(case_name, "reaction mismatch", detail)
            continue
        if detail.startswith("element "):
            add(case_name, "element mismatch", detail)
            continue
        if detail.startswith("drift "):
            add(case_name, "drift mismatch", detail)
            continue
        if detail.startswith("envelope element ") or detail.startswith(
            "envelope node "
        ):
            add(case_name, "envelope mismatch", detail)
            continue
        if detail.startswith("modal "):
            add(case_name, "modal mismatch", detail)
            continue
        if detail.startswith("unsupported recorder type:"):
            add(case_name, "unsupported recorder", detail)
            continue
        if detail.startswith("empty output file:"):
            path = detail.split(":", 1)[1].strip()
            add(case_name, "parse/read errors", f"empty output file: {Path(path).name}")
            continue
        add(case_name, "other", detail)

    lines = []
    for case_name in case_order:
        lines.append(f"FAILED {case_name}")
        case_file = case_files.get(case_name)
        if case_file:
            lines.append(f"  Case File: {case_file}")
        case_categories = grouped[case_name]
        missing_opensees = case_categories.get("missing opensees files", [])
        missing_strut = case_categories.get("missing strut files", [])
        if missing_opensees and not missing_strut:
            lines.append("  Missing all Opensees Outputs")
        elif missing_strut and not missing_opensees:
            lines.append("  Missing all Mojo Outputs")
        else:
            if missing_opensees:
                lines.append(
                    f"  Missing Opensees outputs: {json.dumps(missing_opensees)}"
                )
            if missing_strut:
                lines.append(f"  Missing Mojo outputs: {json.dumps(missing_strut)}")
        for category in category_order:
            details = case_categories.get(category)
            if details:
                lines.append(f"  {label_by_category[category]}: {json.dumps(details)}")
    return lines


def _summarize_parity_failures(parity_failures: List[str]) -> List[str]:
    lines = _summarize_benchmark_failures([], parity_failures)
    out: List[str] = []
    for line in lines:
        if line.startswith("FAILED "):
            out.append("Error: " + line[len("FAILED ") :])
            continue
        if line.startswith("  "):
            out.append(line[2:])
            continue
        out.append(line)
    return out


def _run_reference_trials(run_trial, target: Path, repeat: int, warmup: int) -> dict:
    analysis = []

    def sample(output_root: Path, last_run: bool) -> None:
        analysis.append(run_trial())

    times = run_engine(sample, target.parent, repeat, warmup)
    timed = analysis[-repeat:]
    return {
        "times_s": times,
        "mean_s": mean(times),
        "median_s": median(times),
        "min_s": min(times),
        "analysis_us": median(timed),
        "analysis_min_us": min(timed),
        "repeats": len(timed),
    }


def _prepare_e2e_case(
    case: CaseSpec,
    repo_root: Path,
    results_root: Path,
    env: dict,
    verbose: bool,
    *,
    reference: bool,
    strut: bool,
) -> dict:
    source = _case_metadata_path(case)
    data = _load_case_metadata(source)
    entry = {"name": case.name, "case_file": str(source)}
    if case.tcl_path is None:
        entry.update(json=str(_case_json_path(case)), dofs=_case_free_dofs(data))
        if not reference:
            return entry
        runtime = _emit_case_tcl(
            _case_json_path(case),
            results_root / "tcl" / case.name / "model.tcl",
            repo_root,
            env,
            verbose,
        )
        compat = _prepare_opensees_compat_entry(runtime)
    else:
        source_files = _resolve_direct_tcl_source_files(case)

        def stage(engine: str) -> Path:
            return _prepare_direct_tcl_entry(
                case.tcl_path,
                results_root / "tcl" / engine / case.name,
                source_files=source_files,
                manifest_path=case.metadata_path,
            )

        if strut:
            # Parity launches the staged entry, which includes the source
            # order, manifest setup, and legacy recorder syntax upgrades.
            strut_entry = str(stage("strut"))
            replay_mode = data.get("replay_tcl")
            if replay_mode or case.interactive_tcl:
                entry.update(interactive_tcl=strut_entry, replay_tcl=replay_mode)
            else:
                entry["input_tcl"] = strut_entry
        if not reference:
            return entry
        runtime = stage("opensees")
        compat = _prepare_original_opensees_entry(runtime)
    entry["tcl"] = str(
        _write_direct_tcl_wrapper(
            original_script_name=compat.name,
            wrapper_path=runtime.with_name(f"__strut_{case.name}_e2e.tcl"),
            compute_only=False,
            raw_output_paths=[],
        )
    )
    # Match the native parity runner's Linux handling of wiki output directories.
    for name in ("Data", "data"):
        (runtime.parent / name).mkdir(exist_ok=True)
    return entry


def _strut_e2e_command(repo_root: Path, entry: dict, target: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "run_strut_case.py"),
        "--output",
        str(target),
    ]
    if "interactive_tcl" in entry:
        cmd += ["--interactive-tcl", entry["interactive_tcl"]]
        if entry.get("replay_tcl"):
            cmd += ["--replay-mode", entry["replay_tcl"]]
    elif "input_tcl" in entry:
        cmd += ["--input-tcl", entry["input_tcl"]]
    else:
        cmd += ["--input", entry["json"]]
    return cmd


def _run_e2e_pass(
    *,
    repo_root: Path,
    entry: dict,
    engine: str,
    target: Path,
    binary: Path,
    env: dict,
    verbose: bool,
    repeat: int,
    warmup: int,
) -> dict:
    times = []
    analysis = []
    native_tcl = False
    if (
        engine in ("strut", STRUT_SINGLE_THREAD_KEY)
        and "input_tcl" in entry
        and env.get("STRUT_TCL_FRONTEND") != "python"
    ):
        ensure_clean_dir(target)
        probe = subprocess.run(
            [
                str(binary),
                "--input-tcl",
                entry["input_tcl"],
                "--dump-case-input",
                str(target / "case-input.txt"),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        if probe.returncode == 78:
            if verbose:
                log_err(probe.stderr.strip())
            # Probe the frontend outside the timed runs.
            env = {**env, "STRUT_TCL_FRONTEND": "python"}
        else:
            probe.check_returncode()
            native_tcl = True
    native_interactive: list[str] | None = None
    if (
        engine in ("strut", STRUT_SINGLE_THREAD_KEY)
        and "interactive_tcl" in entry
        and env.get("STRUT_TCL_FRONTEND") != "python"
    ):
        ensure_clean_dir(target)
        command = [
            str(binary),
            "--interactive-tcl",
            entry["interactive_tcl"],
            "--output",
            str(target),
        ]
        if entry.get("replay_tcl"):
            command.extend(("--replay-mode", entry["replay_tcl"]))
        probe = subprocess.run(command, env=env, capture_output=True, text=True)
        if probe.returncode == 78:
            if verbose:
                log_err(probe.stderr.strip())
            env = {**env, "STRUT_TCL_FRONTEND": "python"}
        else:
            probe.check_returncode()
            native_interactive = command
    for index in range(warmup + repeat):
        ensure_clean_dir(target)
        if engine == "opensees":
            cmd = [str(binary), entry["tcl"]]
            cwd = target
        elif native_interactive is not None:
            cmd = native_interactive
            cwd = None
        elif native_tcl:
            cmd = [
                str(binary),
                "--input-tcl",
                entry["input_tcl"],
                "--output",
                str(target),
            ]
            cwd = None
        else:
            cmd = _strut_e2e_command(repo_root, entry, target)
            env = {**env, "STRUT_MOJO_BIN": str(binary)}
            cwd = None
        start = time.perf_counter()
        run(cmd, env=env, verbose=verbose, capture_on_error=True, cwd=cwd)
        wall_time = time.perf_counter() - start
        error_file = target / "case_error.txt"
        if error_file.exists():
            raise ValueError(error_file.read_text())
        timing_file = target / "analysis_time_us.txt"
        if engine == "opensees" and not timing_file.is_file():
            raise ValueError(
                "OpenSees did not reach the Tcl wrapper's completion marker."
            )
        if engine != "opensees" and entry.get("replay_tcl"):
            recorder_index = target / ".direct_tcl_recorders.json"
            if not recorder_index.is_file():
                raise ValueError("Strut did not write its replay recorder index.")
            outputs = json.loads(recorder_index.read_text())
            if not outputs or any(not (target / name).is_file() for name in outputs):
                raise ValueError("Strut replay recorder output is missing.")
        if index >= warmup:
            times.append(wall_time)
            analysis.append(_read_analysis_us(timing_file))
    return {
        "times_s": times,
        "mean_s": mean(times),
        "median_s": median(times),
        "min_s": min(times),
        "e2e_median_s": median(times),
        "analysis_us": median(analysis)
        if all(value is not None for value in analysis)
        else None,
        "repeats": repeat,
    }


def _prepare_benchmark_cases(cases, prepare) -> tuple[list[dict], list[RuntimeFailure]]:
    setup_failures = []
    case_entries = []
    for case in cases:
        try:
            entry = prepare(case)
            if case.tcl_path is not None:
                entry["tcl_source"] = str(case.tcl_path)
            case_entries.append(entry)
        except (Exception, SystemExit) as exc:
            log_err(f"[{case.name}] Preparation failed: {exc}")
            if not isinstance(
                exc, (OSError, ValueError, subprocess.CalledProcessError, SystemExit)
            ):
                traceback.print_exc()
            setup_failures.append(
                RuntimeFailure(
                    case.name,
                    str(_case_metadata_path(case)),
                    "setup",
                    "prepare",
                    str(exc),
                )
            )
    return case_entries, setup_failures


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.list_benchmark_suites:
        print("Available benchmark suites:")
        for name in sorted(BENCHMARK_SUITES):
            print(f"- {name}: {', '.join(BENCHMARK_SUITES[name])}")
        print("")
        print("Standard optimization commands:")
        for key, value in STANDARD_OPT_COMMANDS.items():
            print(f"- {key}: {value}")
        return

    validation_root = repo_root / "tests" / "validation"
    args.cases = _resolve_case_args(
        args.cases,
        validation_root,
        include_disabled=args.include_disabled,
    )
    generated_cases: List[CaseSpec] = []
    generate_suite_force_pair = False

    if args.benchmark_suite:
        if args.cases:
            raise SystemExit("--benchmark-suite cannot be combined with --cases.")
        args.cases = [",".join(BENCHMARK_SUITES[args.benchmark_suite])]
        if args.benchmark_suite in {"regression_gate_v1", "scaling_v1"}:
            if args.gen_frame_bays is None and args.gen_frame_stories is None:
                args.gen_frame_bays = 18
                args.gen_frame_stories = 17
                generate_suite_force_pair = True

    args.engine = _resolve_engine_mode(args.engine, args.mp)
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup must be nonnegative")
    if args.e2e:
        if args.engine in {"all", "openseesmp"} or args.profile:
            parser.error("--e2e supports OpenSees and Strut without --profile")
        args.no_batch = True
    requested_batch_mode = not args.no_batch
    selected_engines = _selected_engines(args.engine)
    run_opensees = "opensees" in selected_engines
    run_openseesmp = "openseesmp" in selected_engines
    run_strut = "strut" in selected_engines
    opensees_batch_mode = requested_batch_mode and run_opensees
    openseesmp_batch_mode = False
    auto_batch_default_gen = (
        opensees_batch_mode
        and args.cases is None
        and args.gen_frame_bays is None
        and args.gen_frame_stories is None
    )
    if auto_batch_default_gen:
        args.gen_frame_bays = 18
        args.gen_frame_stories = 17

    if (args.gen_frame_bays is None) != (args.gen_frame_stories is None):
        raise SystemExit(
            "--gen-frame-bays and --gen-frame-stories must be provided together."
        )
    if args.gen_frame_bays is not None and args.gen_frame_stories is not None:
        if args.gen_frame_bays <= 0 or args.gen_frame_stories <= 0:
            raise SystemExit("--gen-frame-bays and --gen-frame-stories must be > 0.")
        default_prefix = "elastic_frame"
        if args.gen_frame_element == "forceBeamColumn2d":
            default_prefix = "force_beam_column2d_fiber_frame"
        if args.gen_frame_element == "dispBeamColumn2d":
            default_prefix = "disp_beam_column2d_fiber_frame"
        name = (
            args.gen_frame_name
            or f"{default_prefix}_{args.gen_frame_bays}bay_{args.gen_frame_stories}story"
        )
        gen_dir = repo_root / "benchmark" / ".tmp"
        gen_dir.mkdir(parents=True, exist_ok=True)
        gen_path = gen_dir / f"{name}.json"
        run(
            [
                "uv",
                "run",
                "python",
                str(repo_root / "scripts" / "gen_frame_case.py"),
                "--bays",
                str(args.gen_frame_bays),
                "--stories",
                str(args.gen_frame_stories),
                "--element-type",
                args.gen_frame_element,
                "--name",
                name,
                "--output",
                str(gen_path),
            ],
            verbose=os.getenv("STRUT_VERBOSE") == "1",
        )
        generated_cases.append(CaseSpec(name=name, json_path=gen_path))
        if (
            auto_batch_default_gen or generate_suite_force_pair
        ) and args.gen_frame_element != "forceBeamColumn2d":
            fiber_name = (
                f"force_beam_column2d_fiber_frame_{args.gen_frame_bays}bay_"
                f"{args.gen_frame_stories}story"
            )
            fiber_path = gen_dir / f"{fiber_name}.json"
            run(
                [
                    "uv",
                    "run",
                    "python",
                    str(repo_root / "scripts" / "gen_frame_case.py"),
                    "--bays",
                    str(args.gen_frame_bays),
                    "--stories",
                    str(args.gen_frame_stories),
                    "--element-type",
                    "forceBeamColumn2d",
                    "--name",
                    fiber_name,
                    "--output",
                    str(fiber_path),
                ],
                verbose=os.getenv("STRUT_VERBOSE") == "1",
            )
            generated_cases.append(CaseSpec(name=fiber_name, json_path=fiber_path))

    if args.cases:
        case_specs = []
        for raw in args.cases:
            if raw is None:
                continue
            for part in str(raw).split(","):
                part = part.strip()
                if not part:
                    continue
                path = Path(part)
                case = resolve_case_from_path(path)
                if case:
                    case_specs.append(case)
                else:
                    case_specs.extend(expand_case_patterns(validation_root, [part]))
    else:
        case_specs = discover_default_cases(validation_root)

    if generated_cases:
        case_specs.extend(generated_cases)

    if not case_specs:
        raise SystemExit(
            "No benchmark cases found. Provide --cases or add validation cases."
        )

    interactive_cases = [case.name for case in case_specs if case.interactive_tcl]
    if interactive_cases and not args.e2e:
        log(
            "Skipping interactive Tcl parity cases in solver benchmarks: "
            + ", ".join(interactive_cases)
        )
        case_specs = [case for case in case_specs if not case.interactive_tcl]
        if not case_specs:
            raise SystemExit(
                "No selected cases support single-model solver benchmarking."
            )

    not_comparable = [case for case in case_specs if case.benchmark_skip]
    if not_comparable:
        for case in not_comparable:
            log(f"Skipping {case.name}: {case.benchmark_skip}")
        case_specs = [case for case in case_specs if not case.benchmark_skip]
        if not case_specs:
            raise SystemExit("Every selected case is marked benchmark_skip.")

    include_disabled_effective = args.include_disabled or (
        args.cases is None and os.getenv("STRUT_RUN_ALL_CASES") == "1"
    )
    case_specs, disabled_selected_count, skipped_disabled_count = (
        filter_cases_by_enabled(case_specs, include_disabled=include_disabled_effective)
    )

    if not case_specs:
        raise SystemExit(
            "All selected cases are disabled. Use --include-disabled to run."
        )

    if any(case.opensees_only for case in case_specs) and args.engine != "opensees":
        raise SystemExit("OpenSees-only Tcl entries require --engine opensees.")

    if args.profile and not args.no_archive:
        args.no_archive = True

    if args.output_root:
        # Batch Tcl sources case scripts by path after changing directory.
        results_root = Path(args.output_root).resolve()
    elif args.e2e:
        results_root = repo_root / "benchmark" / "results-e2e"
    elif args.profile:
        results_root = repo_root / "benchmark" / "results-profile"
    else:
        results_root = repo_root / "benchmark" / "results"
    archive_root = (
        Path(args.archive_root)
        if args.archive_root
        else repo_root / "benchmark" / "archive"
    )
    profile_root = None
    if args.profile:
        profile_root = Path(args.profile)
        ensure_clean_dir(profile_root)

    for sub in (
        "opensees",
        "openseesmp",
        "strut",
        STRUT_SINGLE_THREAD_KEY,
        "tcl",
        ".tmp",
    ):
        ensure_clean_dir(results_root / sub)

    env = os.environ.copy()
    opensees_env = {**env, **OPENSEES_THREAD_ENV}
    verbose = env.get("STRUT_VERBOSE") == "1"

    if run_openseesmp:
        log(
            "OpenSeesMP core usage: "
            f"physical_cores={_physical_core_count()} "
            f"mpi_ranks={int(env.get('OPENSEESMP_PROCS', str(_default_openseesmp_procs())))}"
        )

    if run_openseesmp:
        openseesmp_ok, openseesmp_reason = _check_openseesmp_available(
            repo_root=repo_root,
            results_root=results_root,
            env=opensees_env,
            verbose=verbose,
        )
        if not openseesmp_ok:
            log_err(
                "OpenSeesMP preflight failed; skipping OpenSeesMP benchmarks. "
                + (openseesmp_reason or "")
            )
            run_openseesmp = False
            openseesmp_batch_mode = False
            selected_engines = tuple(
                engine for engine in selected_engines if engine != "openseesmp"
            )

    summary_cases = []
    csv_rows = []

    log(f"Running {len(case_specs)} benchmark case(s).")
    log(
        "Disabled selected: "
        f"{disabled_selected_count}; "
        f"skipped as disabled: {skipped_disabled_count}."
    )

    strut_solver = None
    if run_strut:
        strut_solver = ensure_strut_solver(repo_root, verbose, args.profile)
    run_metadata = collect_run_metadata(
        repo_root=repo_root,
        args=args,
        results_root=results_root,
        profile_root=profile_root,
        strut_solver=strut_solver,
        active_engines=selected_engines,
    )

    if run_openseesmp and not (repo_root / "scripts" / "run_openseesmp.sh").exists():
        raise SystemExit("OpenSeesMP runner missing: scripts/run_openseesmp.sh")
    if not selected_engines:
        raise SystemExit(
            "No engines selected. Use --engine opensees|openseesmp|strut|both|all."
        )

    def prepare_case(case: CaseSpec) -> dict:
        if args.e2e:
            return _prepare_e2e_case(
                case,
                repo_root,
                results_root,
                env,
                verbose,
                reference=run_opensees,
                strut=run_strut,
            )
        case_data = _ensure_direct_tcl_case_artifacts(
            case,
            repo_root,
            env,
            verbose,
            require_parser_check=False,
        )
        case_name = case.name
        case_entry = {
            "name": case_name,
            "case_data": case_data,
            "dofs": _case_free_dofs(case_data),
            "case_file": str(_case_metadata_path(case)),
        }
        # Caveats a generated case carries, shown next to its results.
        notes = (case_data.get("metadata") or {}).get("notes")
        if isinstance(notes, str) and notes:
            case_entry["notes"] = notes
        size_override = case.benchmark_size or _case_size_override(case_data)
        if size_override is not None:
            case_entry["size"] = size_override
        if case.opensees_only:
            _, compute = _prepare_direct_tcl_wrappers(
                case, case_data, results_root / "tcl"
            )
            case_entry.update(
                tcl=str(compute),
                tcl_compute=str(compute),
                uses_eigen=_tcl_uses_eigen(case.tcl_path),
                opensees_input="original",
            )
            return case_entry
        if case.json_path is not None:
            case_entry["json"] = str(_case_json_path(case))
        elif case.tcl_path is not None:
            case_entry["json"] = str(
                _direct_case_root(case) / "generated" / "case.json"
            )
        elif run_strut:
            case_entry["json"] = str(
                _write_solver_input_json(
                    case_data,
                    results_root / ".tmp" / "strut_inputs" / f"{case_name}.json",
                )
            )

        if run_strut:
            case_entry["json"] = str(
                _compute_only_solver_input(
                    case_data,
                    Path(case_entry["json"]),
                    results_root
                    / ".tmp"
                    / "strut_inputs"
                    / f"{case_name}_compute.json",
                )
            )

        if case.tcl_path is not None:
            if not (run_opensees or run_openseesmp):
                return case_entry
            # Use the parity workload directly. Round-tripping through JSON
            # can change the native analysis path even when recorder data match.
            _, tcl_compute = _prepare_direct_tcl_wrappers(
                case, case_data, results_root / "tcl"
            )
            case_entry["tcl"] = str(tcl_compute)
            case_entry["uses_eigen"] = _tcl_uses_eigen(case.tcl_path)
            case_entry["opensees_input"] = "original"
        else:
            case_json = _case_json_path(case)
            tcl_out = _emit_case_tcl(
                case_json,
                results_root / "tcl" / f"{case_name}.tcl",
                repo_root,
                env,
                verbose,
            )
            tcl_compute = tcl_out.parent / f"{tcl_out.stem}_compute.tcl"
            tcl_lines = tcl_out.read_text().splitlines()
            compute_lines = [
                line for line in tcl_lines if not line.lstrip().startswith("recorder ")
            ]
            tcl_compute.write_text(
                "\n".join(
                    _inject_opensees_timing(compute_lines, "analysis_time_us.txt")
                )
                + "\n",
                encoding="utf-8",
            )
            case_entry["tcl"] = str(tcl_out)
            case_entry["uses_eigen"] = _tcl_uses_eigen(tcl_compute)
        case_entry["tcl_compute"] = str(tcl_compute)
        return case_entry

    case_entries, setup_failures = _prepare_benchmark_cases(case_specs, prepare_case)
    if setup_failures:
        log_err(
            f"Setup failed for {len(setup_failures)} benchmark case(s); continuing with remaining cases."
        )
    if not case_entries:
        if setup_failures:
            log_err("BENCHMARK FAILED")
            for failure in _summarize_benchmark_failures(setup_failures, []):
                log_err(failure)
            raise SystemExit(1)
        raise SystemExit("No runnable benchmark cases remain after preparation.")
    # Direct Tcl and modal cases need fresh process state.
    batch_entries = [
        entry
        for entry in case_entries
        if not entry.get("tcl_source") and not entry.get("uses_eigen")
    ]
    batch_names = {entry["name"] for entry in batch_entries}
    case_entries_by_name = {entry["name"]: entry for entry in case_entries}

    def _write_batch_tcl(entries: List[dict], output_root: Path) -> Path:
        lines = ["# Auto-generated by run_benchmarks.py", "set __strut_repo [pwd]"]
        eigen_warmup_tcl: Optional[Path] = None
        for entry in entries:
            tcl_path = Path(entry["tcl_compute"])
            if _tcl_uses_eigen(tcl_path):
                eigen_warmup_tcl = tcl_path
                break
        if eigen_warmup_tcl is not None:
            # Eigen has a heavy first-call initialization cost in OpenSees.
            # Warm it once outside per-case timers using a real eigen case script.
            lines.extend(
                [
                    "set __strut_eigen_warmup_dir [file join $__strut_repo __strut_eigen_warmup]",
                    "file mkdir $__strut_eigen_warmup_dir",
                    "cd $__strut_eigen_warmup_dir",
                    "wipe",
                    f"source {{{eigen_warmup_tcl}}}",
                    "cd $__strut_repo",
                    "wipe",
                ]
            )
        for entry in entries:
            case_name = entry["name"]
            case_out = (output_root / case_name).resolve()
            tcl_path = Path(entry["tcl_compute"])
            lines.append(f"file mkdir {{{case_out}}}")
            lines.append(f"cd {{{case_out}}}")
            lines.append("wipe")
            lines.append("set __strut_case_t0 [clock microseconds]")
            lines.append(
                f"set __strut_case_err [catch {{source {{{tcl_path}}}}} __strut_case_msg]"
            )
            lines.append("set __strut_case_t1 [clock microseconds]")
            lines.append('set __strut_fp [open "case_time_us.txt" w]')
            lines.append(
                "puts $__strut_fp [expr {$__strut_case_t1 - $__strut_case_t0}]"
            )
            lines.append("close $__strut_fp")
            lines.append("if {$__strut_case_err != 0} {")
            lines.append('  set __strut_err_fp [open "case_error.txt" w]')
            lines.append("  puts $__strut_err_fp $__strut_case_msg")
            lines.append("  close $__strut_err_fp")
            lines.append("}")
            lines.append("cd $__strut_repo")
            lines.append("wipe")
        batch_path = results_root / "tcl" / "batch_opensees_compute.tcl"
        batch_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return batch_path

    def run_reference_batch(
        entries: List[dict], output_root: Path, runner_path: Path, label: str
    ) -> bool:
        ensure_clean_dir(output_root)
        batch_script = _write_batch_tcl(entries, output_root)
        try:
            run(
                [
                    str(runner_path),
                    "--script",
                    str(batch_script),
                    "--output",
                    str(output_root),
                ],
                env=opensees_env,
                verbose=verbose,
                capture_on_error=True,
            )
        except subprocess.CalledProcessError as exc:
            message = _format_subprocess_failure(f"{label} batch aborted", exc)
            for entry in entries:
                _write_case_error(output_root / entry["name"], message)
            return False
        return True

    def run_reference_batch_repeated(
        entries: List[dict],
        output_root: Path,
        repeat: int,
        warmup: int,
        runner_path: Path,
        label: str,
    ):
        if not entries:
            return [], {}, {}, False

        pass_label = "compute-only"
        n = len(entries)
        names = [entry["name"] for entry in entries]
        analysis_by_case = {name: [] for name in names}
        total_by_case = {name: [] for name in names}
        had_abort = False
        case_errors = {}

        def collect_errors():
            for name in names:
                error_file = output_root / name / "case_error.txt"
                if error_file.exists():
                    case_errors[name] = error_file.read_text()
                elif (
                    _read_analysis_us(output_root / name / "analysis_time_us.txt")
                    is None
                ):
                    case_errors[name] = f"{label} wrote no positive analysis time."

        for i in range(warmup):
            log(f"{label} batch {pass_label} warmup {i + 1}/{warmup}...")
            offset = i % n
            rotated = entries[offset:] + entries[:offset]
            ok = run_reference_batch(rotated, output_root, runner_path, label)
            if not ok:
                had_abort = True
            collect_errors()

        times = []
        for i in range(repeat):
            log(f"{label} batch {pass_label} repeat {i + 1}/{repeat}...")
            offset = i % n
            rotated = entries[offset:] + entries[:offset]
            start = time.perf_counter()
            ok = run_reference_batch(rotated, output_root, runner_path, label)
            end = time.perf_counter()
            if not ok:
                had_abort = True
            collect_errors()
            times.append(end - start)

            analysis_map = _load_case_metric(
                output_root, entries, "analysis_time_us.txt"
            )
            total_map = _load_case_metric(output_root, entries, "case_time_us.txt")
            for name in names:
                analysis_us = analysis_map.get(name)
                total_us = total_map.get(name)
                if analysis_us is not None:
                    analysis_by_case[name].append(analysis_us)
                if total_us is not None:
                    total_by_case[name].append(total_us)

        for name, error in case_errors.items():
            _write_case_error(output_root / name, error)
            analysis_by_case[name].clear()

        return times, analysis_by_case, total_by_case, had_abort or bool(case_errors)

    run_opensees_per_case = run_opensees and not opensees_batch_mode
    run_openseesmp_per_case = run_openseesmp and not openseesmp_batch_mode
    run_strut_per_case = run_strut
    if run_opensees and opensees_batch_mode and batch_entries:
        log("Running OpenSees in batch mode.")
        (
            opensees_times,
            batch_analysis_hist,
            batch_total_hist,
            opensees_batch_had_abort,
        ) = run_reference_batch_repeated(
            batch_entries,
            results_root / "opensees",
            repeat=args.repeat,
            warmup=args.warmup,
            runner_path=repo_root / "scripts" / "run_opensees.sh",
            label="OpenSees",
        )
        if opensees_batch_had_abort:
            log_err("OpenSees batch compute-only aborted for one or more cases.")
        else:
            log_ok("OpenSees batch compute-only pass OK.")
        batch_stats = {
            "times_s": opensees_times,
            "mean_s": mean(opensees_times),
            "median_s": median(opensees_times),
            "min_s": min(opensees_times),
        }
        csv_rows.append(
            {
                "case": "opensees_batch",
                "dofs": "",
                "engine": "opensees",
                "mode": "compute_only_batch",
                "repeat": args.repeat,
                "warmup": args.warmup,
                "mean_s": f"{batch_stats['mean_s']:.6f}",
                "median_s": f"{batch_stats['median_s']:.6f}",
                "min_s": f"{batch_stats['min_s']:.6f}",
                "analysis_us": "",
            }
        )
        for case_entry in batch_entries:
            case_name = case_entry["name"]
            analysis_hist = batch_analysis_hist.get(case_name, [])
            total_hist = batch_total_hist.get(case_name, [])
            analysis_mean = int(mean(analysis_hist)) if analysis_hist else None
            total_mean = int(mean(total_hist)) if total_hist else None
            analysis_median = int(median(analysis_hist)) if analysis_hist else None
            total_median = int(median(total_hist)) if total_hist else None
            analysis_us = analysis_median
            total_us = total_median
            entry = case_entries_by_name.get(case_name)
            if entry is None:
                continue
            batch_entry = {
                "times_s": [],
                "analysis_us": analysis_us,
                "total_us": total_us,
                "analysis_mean_us": analysis_mean,
                "total_mean_us": total_mean,
                "analysis_median_us": analysis_median,
                "total_median_us": total_median,
                "repeats": len(analysis_hist),
            }
            entry["opensees"] = dict(batch_entry)
            entry["opensees_batch"] = dict(batch_entry)
            csv_rows.append(
                {
                    "case": case_name,
                    "dofs": entry.get("dofs", ""),
                    "engine": "opensees",
                    "mode": "compute_only_batch_case",
                    "repeat": "",
                    "warmup": "",
                    "mean_s": (
                        f"{(total_us or 0) / 1e6:.6f}" if total_us is not None else ""
                    ),
                    "median_s": (
                        f"{(total_median or 0) / 1e6:.6f}"
                        if total_median is not None
                        else ""
                    ),
                    "min_s": (
                        f"{(min(total_hist) if total_hist else 0) / 1e6:.6f}"
                        if total_hist
                        else ""
                    ),
                    "analysis_us": analysis_us,
                }
            )

    if run_openseesmp and openseesmp_batch_mode and batch_entries:
        log("Running OpenSeesMP in batch mode.")
        (
            openseesmp_times,
            batch_analysis_hist,
            batch_total_hist,
            openseesmp_batch_had_abort,
        ) = run_reference_batch_repeated(
            batch_entries,
            results_root / "openseesmp",
            repeat=args.repeat,
            warmup=args.warmup,
            runner_path=repo_root / "scripts" / "run_openseesmp.sh",
            label="OpenSeesMP",
        )
        if openseesmp_batch_had_abort:
            log_err("OpenSeesMP batch compute-only aborted for one or more cases.")
        else:
            log_ok("OpenSeesMP batch compute-only pass OK.")
        batch_stats = {
            "times_s": openseesmp_times,
            "mean_s": mean(openseesmp_times),
            "median_s": median(openseesmp_times),
            "min_s": min(openseesmp_times),
        }
        csv_rows.append(
            {
                "case": "openseesmp_batch",
                "dofs": "",
                "engine": "openseesmp",
                "mode": "compute_only_batch",
                "repeat": args.repeat,
                "warmup": args.warmup,
                "mean_s": f"{batch_stats['mean_s']:.6f}",
                "median_s": f"{batch_stats['median_s']:.6f}",
                "min_s": f"{batch_stats['min_s']:.6f}",
                "analysis_us": "",
            }
        )
        for case_entry in batch_entries:
            case_name = case_entry["name"]
            analysis_hist = batch_analysis_hist.get(case_name, [])
            total_hist = batch_total_hist.get(case_name, [])
            analysis_mean = int(mean(analysis_hist)) if analysis_hist else None
            total_mean = int(mean(total_hist)) if total_hist else None
            analysis_median = int(median(analysis_hist)) if analysis_hist else None
            total_median = int(median(total_hist)) if total_hist else None
            analysis_us = analysis_median
            total_us = total_median
            entry = case_entries_by_name.get(case_name)
            if entry is None:
                continue
            batch_entry = {
                "times_s": [],
                "analysis_us": analysis_us,
                "total_us": total_us,
                "analysis_mean_us": analysis_mean,
                "total_mean_us": total_mean,
                "analysis_median_us": analysis_median,
                "total_median_us": total_median,
                "repeats": len(analysis_hist),
            }
            entry["openseesmp"] = dict(batch_entry)
            entry["openseesmp_batch"] = dict(batch_entry)
            csv_rows.append(
                {
                    "case": case_name,
                    "dofs": entry.get("dofs", ""),
                    "engine": "openseesmp",
                    "mode": "compute_only_batch_case",
                    "repeat": "",
                    "warmup": "",
                    "mean_s": (
                        f"{(total_us or 0) / 1e6:.6f}" if total_us is not None else ""
                    ),
                    "median_s": (
                        f"{(total_median or 0) / 1e6:.6f}"
                        if total_median is not None
                        else ""
                    ),
                    "min_s": (
                        f"{(min(total_hist) if total_hist else 0) / 1e6:.6f}"
                        if total_hist
                        else ""
                    ),
                    "analysis_us": analysis_us,
                }
            )

    opensees_binary = _opensees_binary(repo_root) if run_opensees else None
    if args.e2e:
        e2e_engines = []
        if opensees_binary is not None:
            e2e_engines.append(("opensees", opensees_binary, opensees_env))
        if run_strut:
            e2e_engines.append(("strut", strut_solver, env))
            if args.strut_single_thread:
                e2e_engines.append(
                    (
                        STRUT_SINGLE_THREAD_KEY,
                        strut_solver,
                        {**env, STRUT_THREADS_ENV: "1"},
                    )
                )
        for entry in case_entries:
            name = entry["name"]
            for engine, binary, run_env in e2e_engines:
                log(f"[{name}] {engine} end-to-end pass...")
                target = results_root / engine / name
                try:
                    stats = _run_e2e_pass(
                        repo_root=repo_root,
                        entry=entry,
                        engine=engine,
                        target=target,
                        binary=binary,
                        env=run_env,
                        verbose=verbose,
                        repeat=args.repeat,
                        warmup=args.warmup,
                    )
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    message = (
                        _format_subprocess_failure(
                            f"{engine} end-to-end pass aborted", exc
                        )
                        if isinstance(exc, subprocess.CalledProcessError)
                        else str(exc)
                    )
                    _write_case_error(target, message)
                    log_err(
                        f"[{name}] {engine} end-to-end pass failed: {_compact_error_text(message)}"
                    )
                    continue
                entry[engine] = stats
                csv_rows.append(
                    {
                        "case": name,
                        "dofs": entry.get("dofs", ""),
                        "engine": engine,
                        "mode": "e2e",
                        "repeat": args.repeat,
                        "warmup": args.warmup,
                        "mean_s": f"{stats['mean_s']:.6f}",
                        "median_s": f"{stats['median_s']:.6f}",
                        "min_s": f"{stats['min_s']:.6f}",
                        "analysis_us": stats["analysis_us"],
                        "e2e_median_s": f"{stats['e2e_median_s']:.6f}",
                    }
                )
                log_ok(f"[{name}] {engine} end-to-end pass OK.")
        summary_cases = case_entries

    for case_entry in [] if args.e2e else case_entries:
        case_name = case_entry["name"]

        def run_reference_pass(engine_key: str, label: str, runner: str) -> None:
            log(f"[{case_name}] {label} compute-only pass...")
            target = results_root / engine_key / case_name

            def run_trial(script: str) -> float:
                ensure_clean_dir(target)
                if engine_key == "opensees":
                    # The original Tcl wrapper switches to its staged assets.
                    # Emitted JSON cases already embed time series values.
                    run(
                        [str(opensees_binary), script],
                        env=opensees_env,
                        verbose=verbose,
                        capture_on_error=True,
                        cwd=target,
                    )
                else:
                    run(
                        [
                            str(repo_root / "scripts" / runner),
                            "--script",
                            script,
                            "--output",
                            str(target),
                        ],
                        env=opensees_env,
                        verbose=verbose,
                        capture_on_error=True,
                    )
                error_file = target / "case_error.txt"
                if error_file.exists():
                    raise ValueError(error_file.read_text())
                analysis_us = _read_analysis_us(target / "analysis_time_us.txt")
                if analysis_us is None:
                    raise ValueError(f"{label} wrote no positive analysis time.")
                return analysis_us

            try:
                stats = _run_reference_trials(
                    lambda: run_trial(case_entry["tcl_compute"]),
                    target,
                    args.repeat,
                    args.warmup,
                )
            except subprocess.CalledProcessError as exc:
                _write_case_error(
                    target, _format_subprocess_failure(f"{label} pass aborted", exc)
                )
                log_err(f"[{case_name}] {label} pass aborted (exit {exc.returncode}).")
                return
            except (OSError, ValueError, SystemExit) as exc:
                _write_case_error(target, str(exc))
                log_err(
                    f"[{case_name}] {label} pass failed: {_compact_error_text(str(exc))}"
                )
                return
            case_entry[engine_key] = stats
            csv_rows.append(
                {
                    "case": case_name,
                    "dofs": case_entry.get("dofs", ""),
                    "engine": engine_key,
                    "mode": "compute_only",
                    "repeat": args.repeat,
                    "warmup": args.warmup,
                    "mean_s": f"{stats['mean_s']:.6f}",
                    "median_s": f"{stats['median_s']:.6f}",
                    "min_s": f"{stats['min_s']:.6f}",
                    "analysis_us": stats["analysis_us"],
                }
            )
            log_ok(f"[{case_name}] {label} compute-only pass OK.")

        def strut_cmd(
            output_dir: Path,
            last_run: bool,
            run_env: dict,
            analysis_hist: List[float],
        ) -> None:
            if last_run:
                ensure_clean_dir(output_dir)
                target_dir = output_dir
            else:
                tmp_dir = results_root / ".tmp" / output_dir.parent.name / case_name
                ensure_clean_dir(tmp_dir)
                target_dir = tmp_dir
            if strut_solver is None:
                raise SystemExit("Mojo solver not initialized.")
            cmd = [str(strut_solver)]
            cmd += ["--input", str(case_entry["json"])]
            cmd += ["--compute-only", "--output", str(target_dir)]
            if args.profile and last_run and profile_root is not None:
                profile_path = profile_root / f"{case_name}.speedscope.json"
                cmd += ["--profile", str(profile_path)]
            run(
                cmd,
                env=run_env,
                verbose=verbose,
                capture_on_error=True,
            )
            analysis_us = _read_analysis_us(target_dir / "analysis_time_us.txt")
            if analysis_us is None:
                raise ValueError("Strut wrote no positive analysis time.")
            analysis_hist.append(analysis_us)
            if not last_run:
                shutil.rmtree(target_dir, ignore_errors=True)

        def run_strut_pass(engine_key: str, label: str, run_env: dict) -> None:
            log(f"[{case_name}] {label} compute-only pass...")
            analysis_hist: List[float] = []
            try:
                strut_times = run_engine(
                    lambda out, last_run: strut_cmd(
                        out / case_name, last_run, run_env, analysis_hist
                    ),
                    results_root / engine_key,
                    args.repeat,
                    args.warmup,
                )
            except subprocess.CalledProcessError as exc:
                _write_case_error(
                    results_root / engine_key / case_name,
                    _format_subprocess_failure(
                        f"{label.lower()} compute-only pass aborted", exc
                    ),
                )
                log_err(
                    f"[{case_name}] {label} compute-only pass aborted (exit {exc.returncode})."
                )
                return
            except ValueError as exc:
                _write_case_error(results_root / engine_key / case_name, str(exc))
                log_err(f"[{case_name}] {label} compute-only pass failed: {exc}")
                return
            log_ok(f"[{case_name}] {label} compute-only pass OK.")
            # Warmup runs are timed by the solver too; keep only the repeats.
            timed_hist = analysis_hist[-args.repeat :]
            stats = {
                "times_s": strut_times,
                "mean_s": mean(strut_times),
                "median_s": median(strut_times),
                "min_s": min(strut_times),
                "analysis_us": median(timed_hist) if timed_hist else None,
                "analysis_min_us": min(timed_hist) if timed_hist else None,
                "repeats": len(timed_hist),
            }
            case_entry[engine_key] = stats
            csv_rows.append(
                {
                    "case": case_name,
                    "dofs": case_entry.get("dofs", ""),
                    "engine": engine_key,
                    "mode": "compute_only",
                    "repeat": args.repeat,
                    "warmup": args.warmup,
                    "mean_s": f"{stats['mean_s']:.6f}",
                    "median_s": f"{stats['median_s']:.6f}",
                    "min_s": f"{stats['min_s']:.6f}",
                    "analysis_us": stats["analysis_us"],
                }
            )

        if run_opensees and (run_opensees_per_case or case_name not in batch_names):
            run_reference_pass("opensees", "OpenSees", "run_opensees.sh")

        if run_strut_per_case:
            run_strut_pass("strut", "Strut", env)
            if args.strut_single_thread:
                run_strut_pass(
                    STRUT_SINGLE_THREAD_KEY,
                    "Strut single-thread",
                    {**env, STRUT_THREADS_ENV: "1"},
                )

        if run_openseesmp_per_case:
            run_reference_pass("openseesmp", "OpenSeesMP", "run_openseesmp.sh")
        summary_cases.append(case_entry)

    phase_rows: List[dict] = []
    if run_strut:
        for case_entry in summary_cases:
            case_name = case_entry["name"]
            phase_path = results_root / "strut" / case_name / "phase_times_us.json"
            phase_times = _load_phase_times(phase_path)
            frame_totals: Dict[str, int] = {}
            if profile_root is not None:
                profile_path = profile_root / f"{case_name}.speedscope.json"
                frame_totals = _load_profile_frame_totals(profile_path)
            if not phase_times and not frame_totals:
                continue
            phase_rows.append(
                _build_phase_row(
                    case_name=case_name,
                    dofs=case_entry.get("dofs"),
                    phase_times=phase_times,
                    frame_totals=frame_totals,
                )
            )

    failure_engines = list(selected_engines)
    if run_strut and args.strut_single_thread:
        failure_engines.append(STRUT_SINGLE_THREAD_KEY)
    runtime_failures = setup_failures + _read_runtime_failures(
        case_entries,
        results_root,
        engines=failure_engines,
        phase="end-to-end" if args.e2e else "compute-only",
    )
    case_file_map = {
        entry["name"]: str(entry.get("case_file", "")) for entry in case_entries
    }
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {
        "generated_at": generated_at,
        "mode": "e2e" if args.e2e else "compute_only",
        "git_rev": run_metadata.get("git", {}).get("rev"),
        "repeat": args.repeat,
        "warmup": args.warmup,
        "metadata": run_metadata,
        "phase_columns": PHASE_COLUMNS,
        "phase_extra_columns": PHASE_EXTRA_COLUMNS,
        "phase_summary": phase_rows,
        "cases": summary_cases,
        "failures": [vars(failure) for failure in runtime_failures],
    }

    summary_json = results_root / "summary.json"
    summary_csv = results_root / "summary.csv"
    metadata_json = results_root / "metadata.json"
    phase_summary_csv = results_root / "phase_summary.csv"
    phase_rollup_csv = results_root / "phase_rollup.csv"
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_summary_csv(summary_csv, csv_rows)
    metadata_json.write_text(
        json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_phase_summary_csv(phase_summary_csv, phase_rows)
    write_phase_rollup_csv(phase_rollup_csv, phase_rows)
    log_phase_table(phase_rows)

    plots_pdf = _finalize_benchmark_outputs(
        no_archive=args.no_archive,
        archive_root=archive_root,
        results_root=results_root,
        summary_json=summary_json,
        summary_csv=summary_csv,
        metadata_json=metadata_json,
        phase_summary_csv=phase_summary_csv,
        phase_rollup_csv=phase_rollup_csv,
    )

    print(f"Wrote {summary_json}")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {metadata_json}")
    print(f"Wrote {phase_summary_csv}")
    print(f"Wrote {phase_rollup_csv}")
    print(f"Wrote {plots_pdf}")
    for line in _strut_slower_than_opensees_lines(case_entries):
        print(line)
    if runtime_failures:
        log_err("BENCHMARK FAILED")
        for failure in _summarize_benchmark_failures(
            runtime_failures, [], case_file_map=case_file_map
        ):
            log_err(failure)
        raise SystemExit(1)
    log_ok("BENCHMARK OK")


if __name__ == "__main__":
    from heavy_lock import heavy_job

    try:
        with heavy_job("run_benchmarks"):
            main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
