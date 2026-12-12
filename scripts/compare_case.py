#!/usr/bin/env python3
import argparse
from dataclasses import dataclass
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

import direct_tcl_support
import response_parity

ABS_TOL = 1e-8
REL_TOL = 1e-5
ZERO_SCALE_FRACTION = 1e-8

DEFAULT_RECORDER_CATEGORY_TOLERANCES = {
    "displacement": {"atol": 1e-9, "rtol": 1e-6},
    "reaction": {"atol": 1e-9, "rtol": 1e-6},
    "velocity": {"atol": 1e-8, "rtol": 1e-5},
    "acceleration": {"atol": 1e-8, "rtol": 1e-5},
    "force": {"atol": 1e-8, "rtol": 1e-5},
    "deformation": {"atol": 1e-8, "rtol": 1e-5},
    "envelope": {"atol": 1e-8, "rtol": 1e-5},
    "modal": {"atol": 1e-8, "rtol": 1e-5},
}

RECORDER_TOLERANCE_CATEGORIES = {
    "node_displacement": "displacement",
    "envelope_node_displacement": "envelope",
    "drift": "displacement",
    "node_velocity": "velocity",
    "envelope_node_velocity": "velocity",
    "node_acceleration": "acceleration",
    "envelope_node_acceleration": "acceleration",
    "node_reaction": "reaction",
    "envelope_node_reaction": "reaction",
    "element_force": "force",
    "element_local_force": "force",
    "element_basic_force": "force",
    "envelope_element_force": "force",
    "envelope_element_local_force": "force",
    "section_force": "force",
    "section_fiber_stress_strain": "force",
    "element_deformation": "deformation",
    "section_deformation": "deformation",
    "modal_eigen": "modal",
}

DEFAULT_RECORDER_TOLERANCES = {
    rec_type: dict(DEFAULT_RECORDER_CATEGORY_TOLERANCES[category])
    for rec_type, category in RECORDER_TOLERANCE_CATEGORIES.items()
}
# Preserve legacy per-recorder defaults that were intentionally tighter.
DEFAULT_RECORDER_TOLERANCES["section_deformation"] = {"atol": 1e-9, "rtol": 1e-6}

REPLAY_QUERY_RECORDER_TYPES = {
    "__strut_query_nodeDisp.out": "node_displacement",
    "__strut_query_nodeReaction.out": "node_reaction",
    "__strut_query_nodeVel.out": "node_velocity",
    "__strut_query_nodeAccel.out": "node_acceleration",
    "__strut_query_eleForce.out": "element_force",
    "__strut_query_eigen.out": "modal_eigen",
}


def _isclose(a, b, rtol=REL_TOL, atol=ABS_TOL):
    return abs(a - b) <= (atol + rtol * abs(b))


def _parse_line(line: str):
    line = line.strip()
    if not line:
        return []
    if "," in line:
        parts = [p.strip() for p in line.split(",")]
    else:
        parts = line.split()
    return [float(p) for p in parts]


def _read_rows(stream, path, *, time_layout=None, allow_infinity=False):
    for line_number, line in enumerate(stream, start=1):
        try:
            row = _parse_line(line)
        except ValueError as exc:
            raise ValueError(
                f"invalid numeric recorder row in {path}, line {line_number}"
            ) from exc
        if not row:
            continue
        valid = (
            all(not math.isnan(value) for value in row)
            if allow_infinity
            else all(math.isfinite(value) for value in row)
        )
        if not valid:
            raise ValueError(f"non-finite recorder value in {path}, line {line_number}")
        if time_layout == "first":
            if len(row) == 1:
                raise ValueError(
                    f"no response columns after dropping time in {path}, line {line_number}"
                )
            row = row[1:]
        elif time_layout == "pairs":
            if len(row) % 2:
                raise ValueError(
                    f"expected time/response pairs in {path}, line {line_number}"
                )
            row = row[1::2]
        yield row


def _compare_vectors(
    ref, got, rtol=REL_TOL, atol=ABS_TOL, zero_floors=(), *, allow_infinity=False
):
    if len(ref) != len(got):
        return False, [f"length mismatch: {len(ref)} != {len(got)}"]
    errors = []
    for i, (r, g) in enumerate(zip(ref, got), start=1):
        if allow_infinity and (math.isinf(r) or math.isinf(g)):
            if r != g:
                errors.append(f"dof {i}: ref={r:.6e} got={g:.6e}")
            continue
        if zero_floors and max(abs(r), abs(g)) <= zero_floors[i - 1]:
            if abs(r - g) <= zero_floors[i - 1]:
                continue
        if not _isclose(g, r, rtol=rtol, atol=atol):
            abs_err = abs(r - g)
            rel_err = abs_err / max(abs(r), 1e-30)
            errors.append(
                f"dof {i}: ref={r:.6e} got={g:.6e} abs={abs_err:.3e} rel={rel_err:.3e}"
            )
    return len(errors) == 0, errors


def _compare_mode_shape_vectors(ref, got, rtol=REL_TOL, atol=ABS_TOL):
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


@dataclass(frozen=True)
class OutputCoverage:
    output: str
    rows: int
    values: int
    atol_only: bool
    near_zero_history: bool
    mode: str


def _compare_output_file(
    ref_file,
    strut_file,
    label,
    failures,
    rtol,
    atol,
    mode,
    *,
    time_layout=None,
    variable_width=False,
    expected_width=None,
    scale_zero=False,
    mode_shape_rows=False,
    scale_groups=(),
    strict_until_step=0,
    response_tolerance=response_parity.RESPONSE_TOLERANCE,
    response_load=None,
    response_metrics=None,
    response_scale_floor=0,
    allow_empty=False,
    allow_infinity=False,
    expected_empty_rows=None,
):
    for path, engine in ((ref_file, "reference"), (strut_file, "strut")):
        if not path.is_file():
            failures.append(f"missing {engine} output: {path}")
            return None
    if expected_empty_rows is not None:
        for path in (ref_file, strut_file):
            rows = path.read_text().splitlines()
            if len(rows) != expected_empty_rows or any(row.strip() for row in rows):
                failures.append(
                    f"{label}: expected {expected_empty_rows} blank rows in {path}"
                )
        return None
    if allow_empty and ref_file.stat().st_size == strut_file.stat().st_size == 0:
        return None

    compare = (
        _compare_mode_shape_vectors
        if mode == "mode shape" or mode_shape_rows
        else _compare_vectors
    )
    count = 0
    values = 0
    peak_ref = 0.0
    peak_history = 0.0
    ref_width = expected_width
    numerical_failure = []
    response_ref, response_got = [], []
    component_peaks = []
    zero_floors = ()

    def check(ref, got, where):
        nonlocal values, peak_ref
        peak_ref = max(peak_ref, max(map(abs, ref)))
        if not numerical_failure:
            values += len(ref)
            if allow_infinity:
                ok, errors = _compare_vectors(
                    ref, got, rtol=rtol, atol=atol, allow_infinity=True
                )
            elif zero_floors:
                ok, errors = compare(
                    ref, got, rtol=rtol, atol=atol, zero_floors=zero_floors
                )
            else:
                ok, errors = compare(ref, got, rtol=rtol, atol=atol)
            if not ok:
                numerical_failure.extend([where, *(f"  {err}" for err in errors)])

    try:
        with ref_file.open() as ref_stream, strut_file.open() as got_stream:
            ref_rows = _read_rows(
                ref_stream,
                ref_file,
                time_layout=time_layout,
                allow_infinity=allow_infinity,
            )
            got_rows = _read_rows(got_stream, strut_file, allow_infinity=allow_infinity)
            for step, (ref, got) in enumerate(zip_longest(ref_rows, got_rows), start=1):
                if ref is None or got is None:
                    if count == 0:
                        path = ref_file if ref is None else strut_file
                        raise ValueError(f"empty output file: {path}")
                    ref_count = (
                        count if ref is None else step + sum(1 for _ in ref_rows)
                    )
                    got_count = (
                        count if got is None else step + sum(1 for _ in got_rows)
                    )
                    raise ValueError(f"step count mismatch: {ref_count} != {got_count}")

                if ref_width is None:
                    ref_width = len(ref)
                width = len(ref) if variable_width else ref_width
                if len(ref) != width or len(got) != width:
                    raise ValueError(
                        f"column count mismatch at row {step}: reference {len(ref)}, "
                        f"strut {len(got)}, expected {width}"
                    )
                count = step
                peak_history = max(peak_history, max(map(abs, ref)))
                if scale_zero:
                    if step == 1:
                        component_peaks = list(map(abs, ref))
                    else:
                        for i, value in enumerate(ref):
                            component_peaks[i] = max(component_peaks[i], abs(value))

                if mode == "response":
                    response_ref.append(ref)
                    response_got.append(got)
                    if step <= strict_until_step:
                        check(ref, got, f"{label} mismatch at step {step}")
                elif mode == "step":
                    check(ref, got, f"{label} mismatch at step {step}")
                elif mode in {"max_abs", "envelope"}:
                    if step == 1:
                        ref_min, ref_max = ref.copy(), ref.copy()
                        got_min, got_max = got.copy(), got.copy()
                    else:
                        for i, (r, g) in enumerate(zip(ref, got)):
                            ref_min[i], ref_max[i] = (
                                min(ref_min[i], r),
                                max(ref_max[i], r),
                            )
                            got_min[i], got_max[i] = (
                                min(got_min[i], g),
                                max(got_max[i], g),
                            )
                else:
                    ref_last, got_last = ref, got

        if count == 0:
            raise ValueError(f"empty output files: {ref_file}, {strut_file}")
        if component_peaks and len(scale_groups) == len(component_peaks):
            group_peaks = {}
            for group, peak in zip(scale_groups, component_peaks):
                group_peaks[group] = max(group_peaks.get(group, 0.0), peak)
            component_peaks = [group_peaks[group] for group in scale_groups]
        floors = [ZERO_SCALE_FRACTION * peak for peak in component_peaks]
        if any(floor > atol for floor in floors):
            zero_floors = floors
            if mode in {"step", "response"} and numerical_failure:
                numerical_failure.clear()
                values = 0
                with ref_file.open() as ref_stream, strut_file.open() as got_stream:
                    ref_rows = _read_rows(
                        ref_stream,
                        ref_file,
                        time_layout=time_layout,
                        allow_infinity=allow_infinity,
                    )
                    got_rows = _read_rows(
                        got_stream, strut_file, allow_infinity=allow_infinity
                    )
                    for step, (ref, got) in enumerate(zip(ref_rows, got_rows), start=1):
                        if mode == "response" and step > strict_until_step:
                            break
                        check(ref, got, f"{label} mismatch at step {step}")
                        if numerical_failure:
                            break
        if mode in {"max_abs", "envelope"}:
            ref_peak = [max(abs(lo), abs(hi)) for lo, hi in zip(ref_min, ref_max)]
            got_peak = [max(abs(lo), abs(hi)) for lo, hi in zip(got_min, got_max)]
            if mode == "envelope":
                check(ref_min, got_min, f"{label} envelope minimum mismatch")
                check(ref_max, got_max, f"{label} envelope maximum mismatch")
                check(ref_peak, got_peak, f"{label} envelope peak absolute mismatch")
            else:
                check(ref_peak, got_peak, f"{label} max-abs mismatch")
        elif mode == "response":
            if strict_until_step >= count:
                raise ValueError(
                    f"strict prefix must leave a response suffix ({count} rows)"
                )
            if response_load is not None and (
                len(response_load[0]) != count or len(response_load[1]) != count
            ):
                raise ValueError(
                    "load driver and response histories must have equal row counts"
                )
            for metric, error in response_parity.response_errors(
                response_ref,
                response_got,
                strict_until_step,
                None if response_load is None else response_load[0],
                scale_floor=np.maximum(atol, response_scale_floor),
                scale_groups=scale_groups,
            ).items():
                worst = float(error.max())
                column = error.argmax() % error.shape[-1] + 1
                if response_metrics is not None:
                    response_metrics.append((ref_file.name, metric, worst))
                if worst > response_tolerance:
                    location = ""
                    if metric == "pointwise":
                        step = strict_until_step + error.argmax() // error.shape[-1] + 1
                        location = f" at step {step}"
                    failures.append(
                        f"{label} {metric} column {column}{location}: "
                        f"normalized error {worst:.6g} > {response_tolerance:.6g}"
                    )
            values = count * ref_width
            peak_ref = peak_history
        elif mode != "step":
            if mode == "mode shape" and count != 1:
                raise ValueError(f"expected one mode shape row, got {count}")
            check(ref_last, got_last, f"{label} mismatch")
    except ValueError as exc:
        failures.append(f"{label} {exc}")
        return None

    failures.extend(numerical_failure)
    zero_threshold = 1e-20 if mode == "mode shape" or mode_shape_rows else atol
    return count, values, peak_ref <= zero_threshold, peak_history <= zero_threshold


def _resolve_recorder_tolerance(
    rec_type: str,
    global_override: dict,
    per_category_overrides: dict,
    per_recorder_overrides: dict,
):
    category = RECORDER_TOLERANCE_CATEGORIES.get(rec_type)
    defaults = DEFAULT_RECORDER_TOLERANCES.get(rec_type, {})
    rtol = defaults.get("rtol", REL_TOL)
    atol = defaults.get("atol", ABS_TOL)
    for override in (
        global_override,
        per_category_overrides.get(category, {}),
        per_recorder_overrides.get(rec_type, {}),
    ):
        if isinstance(override, dict):
            rtol = float(override.get("rtol", rtol))
            atol = float(override.get("atol", atol))
    return rtol, atol


def _analysis_is_transient(analysis: dict) -> bool:
    analysis_type = str(analysis.get("type", "static_linear"))
    if analysis_type.startswith("transient"):
        return True
    if analysis_type != "staged":
        return False
    for stage in analysis.get("stages", []):
        if not isinstance(stage, dict):
            continue
        stage_analysis = stage.get("analysis", {})
        if not isinstance(stage_analysis, dict):
            continue
        if str(stage_analysis.get("type", "")).startswith("transient"):
            return True
    return False


def _resolve_direct_manifest(case_root: Path) -> Path:
    return case_root / "direct_tcl_case.json"


def _resolve_entry_tcl_from_manifest(manifest_path: Path, repo_root: Path) -> Path:
    return direct_tcl_support.resolve_entry_tcl_from_manifest(manifest_path, repo_root)


def _load_direct_tcl_case_data(
    entry_tcl: Path,
    repo_root: Path,
    case_root: Path,
    manifest_path: Path | None = None,
) -> dict:

    manifest = (
        direct_tcl_support.load_direct_tcl_manifest(manifest_path)
        if manifest_path is not None and manifest_path.exists()
        else {}
    )
    if manifest.get("replay_tcl"):
        outputs = json.loads(
            (case_root / "strut" / ".direct_tcl_recorders.json").read_text()
        )
        reference_dir = case_root / "reference"
        if not (reference_dir / "__strut_replay_complete.out").is_file():
            raise SystemExit("OpenSees did not complete the direct Tcl replay")
        recorder_root = reference_dir / "__strut_domains"
        reference_files = {
            str(path.relative_to(reference_dir))
            for path in recorder_root.rglob("*")
            if path.is_file()
        }
        reference_files.update(
            path.name for path in reference_dir.glob("__strut_query_*.out")
        )
        missing = reference_files - outputs.keys()
        if missing:
            raise SystemExit(f"Missing Strut Tcl outputs: {', '.join(sorted(missing))}")
        for path in manifest.get("compare_files", []):
            outputs.setdefault(path, {})
        for path in manifest.get("parity_empty_query_rows", {}):
            outputs.setdefault(path, {})
        if not outputs:
            raise SystemExit(
                "direct Tcl replay produced no recorders or solver queries"
            )
        return {
            **manifest,
            "recorders": [
                {
                    **recorder,
                    "type": "raw_table",
                    "file": path,
                    "category": REPLAY_QUERY_RECORDER_TYPES.get(
                        path, recorder.get("category", "raw_table")
                    ),
                    "replay": True,
                }
                for path, recorder in outputs.items()
            ],
        }
    if manifest.get("interactive_tcl"):
        data = {
            "analysis": {"type": "static_linear"},
            "compare_text_reports": manifest.get("compare_text_reports", []),
            "recorders": [
                {"type": "raw_table", "file": str(path)}
                for path in manifest["compare_files"]
            ],
        }
        for key in direct_tcl_support.PARITY_METADATA_KEYS:
            if key in manifest:
                data[key] = manifest[key]
        return data

    metadata = case_root / "generated" / "recorders.json"
    if metadata.is_file():
        data = json.loads(metadata.read_text())
        for key in direct_tcl_support.PARITY_METADATA_KEYS:
            if key in manifest:
                data[key] = manifest[key]
        return data

    mirror_root = case_root / direct_tcl_support.CASE_MIRROR_PATH
    parser_source = entry_tcl.resolve()
    if manifest_path is not None and manifest_path.exists():
        parser_source = direct_tcl_support.resolve_entry_tcl_from_manifest(
            manifest_path, repo_root
        )

    from subprocess import run
    from tempfile import TemporaryDirectory

    from solver_runner import find_solver

    with TemporaryDirectory(prefix="strut-recorders-") as temporary:
        scratch = Path(temporary)
        dump = scratch / "recorders.json"
        if parser_source.is_relative_to(mirror_root.resolve()):
            parser_entry = parser_source
        else:
            parser_entry, _ = direct_tcl_support.prepare_direct_tcl_entry(
                parser_source,
                direct_tcl_support.resolve_direct_tcl_source_files(
                    parser_source, manifest_path
                ),
                scratch / "context",
                manifest_path=manifest_path,
                excluded_roots=[case_root],
            )
        run(
            [
                find_solver(repo_root),
                "--input-tcl",
                parser_entry,
                "--dump-recorders",
                dump,
            ],
            check=True,
        )
        data = json.loads(dump.read_text())
    if manifest_path is None or not manifest_path.exists():
        return data

    manifest = direct_tcl_support.load_direct_tcl_manifest(manifest_path)
    for key in direct_tcl_support.PARITY_METADATA_KEYS:
        if key in manifest:
            data[key] = manifest[key]
    return data


def undefined_form_endpoint(path):
    lines = path.read_text().splitlines(keepends=True)
    if sum(line.startswith("#  FORM ANALYSIS RESULTS") for line in lines) != 1:
        return None
    if not any(line.startswith("#  No convergence!") for line in lines):
        return None
    for label in ("Number of steps:", "Number of g-function evaluations:"):
        counts = [line.split()[-2] for line in lines if line.startswith(f"#  {label}")]
        if counts != ["0"]:
            return None
    reports = []
    for line in lines:
        if line.startswith("#  Limit-state function value at end point:"):
            # No completed search iteration initialized this field.
            reports.append("#  Limit-state function value at end point: <undefined>\n")
        else:
            reports.append(line)
    return reports


def _compare_output_dirs(
    data: dict,
    ref_dir: Path,
    strut_dir: Path,
    *,
    coverage: list[OutputCoverage] | None = None,
    response_metrics=None,
) -> list[str]:
    skipped_paths = set(data.get("parity_skip_raw_paths", ()))
    recorders = [
        rec
        for rec in data.get("recorders", [])
        if rec.get("raw_path") not in skipped_paths
    ]
    comparison = data.get("comparison")
    parity_mode = str(data.get("parity_mode", "step")).strip().lower()
    if parity_mode not in ("step", "max_abs", "response"):
        raise ValueError(
            f"unsupported parity_mode: {parity_mode} (expected step|max_abs|response)"
        )
    response_options = {}
    if parity_mode == "response":
        mode_reason = data.get("parity_mode_reason")
        if not isinstance(mode_reason, str) or not mode_reason.strip():
            raise ValueError("response mode requires parity_mode_reason")
        if comparison is not None:
            raise ValueError("response mode cannot be combined with comparison")
        prefix = data.get("strict_until_step")
        if type(prefix) is not int or prefix < 0:
            raise ValueError(
                "response mode requires a nonnegative integer strict_until_step"
            )
        tolerance = data.get("response_tolerance", response_parity.RESPONSE_TOLERANCE)
        if (
            type(tolerance) not in (int, float)
            or not math.isfinite(tolerance)
            or tolerance <= 0
        ):
            raise ValueError("response_tolerance must be finite and positive")
        tolerance_reason = data.get("parity_tolerance_reason")
        if "response_tolerance" in data and (
            not isinstance(tolerance_reason, str) or not tolerance_reason.strip()
        ):
            raise ValueError("response_tolerance requires parity_tolerance_reason")
        response_options = dict(
            strict_until_step=prefix,
            response_tolerance=tolerance,
            response_metrics=response_metrics,
        )
    if comparison is not None:
        if comparison != "envelope":
            raise ValueError(
                f"unsupported comparison: {comparison!r} (expected envelope)"
            )
        parity_mode = comparison
    tol = {} if comparison == "envelope" else data.get("parity_tolerance", {})
    tol_by_recorder = (
        {} if comparison == "envelope" else data.get("parity_tolerance_by_recorder", {})
    )
    if not isinstance(tol_by_recorder, dict):
        tol_by_recorder = {}
    tol_by_category = (
        {} if comparison == "envelope" else data.get("parity_tolerance_by_category", {})
    )
    if not isinstance(tol_by_category, dict):
        tol_by_category = {}
    analysis = data.get("analysis", {})
    is_transient = _analysis_is_transient(analysis)
    compare_history = (
        is_transient or parity_mode != "step" or data.get("parity_history", True)
    )

    failures = []
    for report in data.get("compare_text_reports", []):
        reference = ref_dir / report
        native = strut_dir / report
        if not reference.is_file() or not native.is_file():
            failures.append(f"missing text report {report}")
        elif reference.read_text().split() != native.read_text().split():
            ref_report = undefined_form_endpoint(reference)
            if ref_report is None or ref_report != undefined_form_endpoint(native):
                failures.append(f"text report {report} differs from OpenSees")

    compared_outputs = 0
    response_outputs = 0
    mode = parity_mode if compare_history else "final"
    reason = data.get("parity_tolerance_reason")
    ndm = data.get("model", {}).get("ndm")
    beam_tags = {
        element["id"]
        for element in data.get("elements", [])
        if "BeamColumn" in element.get("type", "")
    }
    if response_options:

        def read_channel(channel):
            filename, column = channel["file"], channel["column"]
            if type(column) is not int or column < 1:
                raise ValueError("response channel columns are one-based")
            values = []
            for directory, layout in (
                (ref_dir, channel.get("reference_time_layout")),
                (strut_dir, None),
            ):
                path = directory / filename
                with path.open() as stream:
                    values.append(
                        np.array(
                            [
                                row[column - 1]
                                for row in _read_rows(stream, path, time_layout=layout)
                            ]
                        )
                    )
            if not len(values[0]) or len(values[0]) != len(values[1]):
                raise ValueError(f"{filename} has empty or unequal channel histories")
            return values

        try:
            if "response_load" in data:
                response_options["response_load"] = read_channel(data["response_load"])
            for pair in data.get("response_energy", []):
                ref_u, got_u = read_channel(pair["displacement"])
                ref_f, got_f = read_channel(pair["force"])
                if len(ref_u) != len(ref_f) or len(ref_u) < 2:
                    raise ValueError(
                        "energy requires aligned force and displacement histories"
                    )
                start = max(0, prefix - 1)
                error = response_parity.hysteretic_energy_error(
                    ref_u[start:], got_u[start:], ref_f[start:], got_f[start:]
                )
                label = pair["force"]["file"]
                if response_metrics is not None:
                    response_metrics.append((label, "hysteretic energy", error))
                if error > tolerance:
                    failures.append(
                        f"{label} hysteretic energy: normalized error {error:.6g} > {tolerance:.6g}"
                    )
        except (OSError, KeyError, IndexError, ValueError) as exc:
            failures.append(f"invalid response channel: {exc}")

    section_scales = (
        _section_response_scales(recorders, ndm, beam_tags, ref_dir)
        if mode == "response"
        else {}
    )
    for rec in recorders:
        if rec.get("parity", True) is False:
            continue
        rec_type = rec["type"]
        if rec_type == "recorder_time" and not rec.get("include_time"):
            continue
        tolerance_type = rec.get("category", rec_type)
        rec_rtol, rec_atol = _resolve_recorder_tolerance(
            tolerance_type,
            tol,
            tol_by_category,
            tol_by_recorder,
        )
        if not all(math.isfinite(tol) and tol >= 0 for tol in (rec_rtol, rec_atol)):
            raise ValueError(f"{rec_type} tolerances must be finite and nonnegative")
        defaults = DEFAULT_RECORDER_TOLERANCES.get(tolerance_type, {})
        if (
            rec_rtol > defaults.get("rtol", REL_TOL)
            or rec_atol > defaults.get("atol", ABS_TOL)
        ) and (not isinstance(reason, str) or not reason.strip()):
            raise ValueError(
                f"{tolerance_type} relaxed tolerance requires parity_tolerance_reason"
            )

        outputs = list(_recorder_outputs(rec, mode))
        scale_groups = _recorder_scale_groups(rec, ndm, beam_tags)
        if not outputs:
            failures.append(f"{rec_type} recorder has no output targets")
        for filename, label, file_mode, options in outputs:
            scale_zero = (
                tolerance_type in RECORDER_TOLERANCE_CATEGORIES
                and tolerance_type != "modal_eigen"
                and not filename.startswith("__strut_query_")
            )
            file_options = response_options if file_mode == "response" else {}
            if file_mode == "response":
                rec_rtol, rec_atol = (
                    defaults.get("rtol", REL_TOL),
                    defaults.get("atol", ABS_TOL),
                )
            result = _compare_output_file(
                ref_dir / filename,
                strut_dir / filename,
                label,
                failures,
                rec_rtol,
                rec_atol,
                file_mode,
                scale_zero=scale_zero,
                scale_groups=scale_groups,
                response_scale_floor=section_scales.get(filename, 0),
                allow_empty=rec.get("replay")
                and data.get("parity_allow_empty_replay_recorders", False),
                allow_infinity=(
                    rec.get("replay")
                    and filename in data.get("parity_signed_infinity_recorders", ())
                ),
                expected_empty_rows=data.get("parity_empty_query_rows", {}).get(
                    filename
                ),
                **file_options,
                **options,
            )
            if result is not None:
                compared_outputs += 1
                response_outputs += file_mode == "response"
                if coverage is not None:
                    rows, values, atol_only, near_zero_history = result
                    coverage.append(
                        OutputCoverage(
                            filename,
                            rows,
                            values,
                            atol_only,
                            near_zero_history,
                            file_mode,
                        )
                    )

    if parity_mode == "response" and response_outputs == 0:
        failures.append("case compared no response history")
    if compared_outputs == 0:
        failures.append("case compared no nonempty output")
    return failures


def _recorder_scale_groups(recorder, ndm, beam_tags):
    if ndm not in {1, 2, 3}:
        return ()
    kind = recorder["type"]
    if kind in {
        "node_displacement",
        "node_velocity",
        "node_acceleration",
        "node_reaction",
    }:
        return tuple(dof > ndm for dof in recorder.get("dofs", []))
    elements = recorder.get("elements", [])
    if not elements or not beam_tags.issuperset(elements):
        return ()
    if kind in {"element_force", "element_local_force"}:
        return {2: (0, 0, 1) * 2, 3: (0, 0, 0, 1, 1, 1) * 2}.get(ndm, ())
    if kind == "section_force":
        return {2: (0, 1), 3: (0, 1, 1, 1)}.get(ndm, ())
    return ()


def _section_response_scales(recorders, ndm, beam_tags, ref_dir):
    """Scale compatible section channels by the recorded peaks along each beam."""
    files = {}
    peaks = {}
    for recorder in recorders:
        kind = recorder["type"]
        if kind not in {"section_force", "section_deformation"} or not recorder.get(
            "parity", True
        ):
            continue
        # The section-deformation layout pairs axial strain with curvature
        # and twist in the same positions as axial force and moments.
        groups = _recorder_scale_groups(
            {**recorder, "type": "section_force"}, ndm, beam_tags
        )
        if not groups:
            continue
        for element in recorder["elements"]:
            beam_recorder = {**recorder, "elements": [element]}
            scope = (kind, element)
            for filename, _, _, options in _recorder_outputs(beam_recorder, "response"):
                path = ref_dir / filename
                try:
                    with path.open() as stream:
                        column_peaks = np.max(
                            np.abs(
                                list(
                                    _read_rows(
                                        stream,
                                        path,
                                        time_layout=options.get("time_layout"),
                                    )
                                )
                            ),
                            axis=0,
                        )
                except (OSError, ValueError):
                    # The ordinary comparison reports missing or malformed histories.
                    continue
                if column_peaks.shape != (len(groups),):
                    continue
                files[filename] = (scope, groups)
                for group, peak in zip(groups, column_peaks):
                    key = (*scope, group)
                    peaks[key] = max(peaks.get(key, 0.0), peak)
    return {
        filename: [peaks[(*scope, group)] for group in groups]
        for filename, (scope, groups) in files.items()
    }


_NODE_OUTPUTS = {
    "node_displacement": "node_disp",
    "node_velocity": "node_velocity",
    "node_acceleration": "node_accel",
    "node_reaction": "node_reaction",
    "envelope_node_displacement": "envelope_node_displacement",
    "envelope_node_velocity": "envelope_node_velocity",
    "envelope_node_acceleration": "envelope_node_acceleration",
    "envelope_node_reaction": "envelope_node_reaction",
}
_ELEMENT_OUTPUTS = {
    "element_force",
    "element_local_force",
    "element_basic_force",
    "element_deformation",
    "envelope_element_force",
    "envelope_element_local_force",
    "quad_stress",
    "quad_strain",
    "quad_state",
    "quad_pressure",
    "sfi_wall_response",
    "continuum_response",
    "mvlem_wall_response",
    "asd_response",
    "contact_secondary_force",
    "contact_friction_force",
    "contact_scalar_force",
    "contact_primary_force",
}


def _recorder_outputs(rec, mode):
    rec_type = rec["type"]
    output = rec.get("output", _NODE_OUTPUTS.get(rec_type, rec_type))
    if rec_type.startswith("envelope_"):
        mode = "step"
    if rec_type == "recorder_time":
        yield rec["raw_path"], rec["raw_path"], "step", {"expected_width": 1}
    elif rec_type == "raw_table":
        filename = rec["file"]
        mode_shapes = rec.get("category") == "modal_eigen" and not filename.startswith(
            "__strut_query_"
        )
        file_mode = (
            "step"
            if mode == "final"
            or mode_shapes
            # Queries and envelope tables keep their strict comparison in response
            # mode: an envelope's few rows are extrema, not a step history.
            or (
                mode == "response"
                and (
                    filename.startswith("__strut_query_")
                    or rec.get("category", "").startswith("envelope_")
                )
            )
            else mode
        )
        time_layout = None
        # A recorder with only its timestamp has no response columns to strip.
        if (
            rec.get("replay")
            and rec.get("include_time")
            and rec.get("category") != "recorder_time"
        ):
            time_layout = (
                "pairs" if rec.get("category", "").startswith("envelope_") else "first"
            )
        options = {
            "time_layout": time_layout,
            "mode_shape_rows": mode_shapes,
            # Queries of the same Tcl command can request different responses.
            "variable_width": bool(
                rec.get("replay")
                and filename.startswith("__strut_query_")
                and file_mode == "step"
            ),
        }
        yield filename, filename, file_mode, options
    elif rec_type in _NODE_OUTPUTS:
        width = len(rec["dofs"]) if "dofs" in rec else None
        for node_id in rec["nodes"]:
            yield (
                f"{output}_node{node_id}.out",
                f"node {node_id}",
                mode,
                {"expected_width": width},
            )
    elif rec_type in _ELEMENT_OUTPUTS:
        for elem_id in rec["elements"]:
            yield (
                f"{output}_ele{elem_id}.out",
                f"{rec_type} element {elem_id}",
                mode,
                {},
            )
    elif rec_type == "drift":
        i_node, j_node = rec["i_node"], rec["j_node"]
        yield (
            f"{output}_i{i_node}_j{j_node}.out",
            f"drift i{i_node}-j{j_node}",
            mode,
            {"expected_width": 1},
        )
    elif rec_type in {
        "section_force",
        "section_deformation",
        "section_fiber_stress_strain",
    }:
        sections = rec.get("sections", [rec["section"]] if "section" in rec else [])
        for elem_id in rec["elements"]:
            for sec_no in sections:
                yield (
                    f"{output}_ele{elem_id}_sec{sec_no}.out",
                    f"{rec_type} element {elem_id} section {sec_no}",
                    mode,
                    {},
                )
    elif rec_type == "modal_eigen":
        output = rec.get("output", "modal")
        if not rec.get("modes") or not rec.get("nodes"):
            return
        yield (
            f"{output}_eigenvalues.out",
            "modal eigenvalue",
            "step",
            {"expected_width": 1},
        )
        width = len(rec["dofs"]) if "dofs" in rec else None
        for mode_no in rec["modes"]:
            for node_id in rec["nodes"]:
                yield (
                    f"{output}_mode{int(mode_no)}_node{node_id}.out",
                    f"modal mode shape mode={mode_no} node={node_id}",
                    "mode shape",
                    {"expected_width": width},
                )
    else:
        raise ValueError(f"unsupported recorder type: {rec_type}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case")
    parser.add_argument("--case-root")
    parser.add_argument("--case-json")
    parser.add_argument("--input-tcl")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if args.case_json:
        case_json = Path(args.case_json).resolve()
        if args.case_root:
            case_root = Path(args.case_root).resolve()
        else:
            case_root = case_json.parent
        if not case_json.exists():
            raise SystemExit(f"missing case JSON: {case_json}")
        data = json.loads(case_json.read_text())
    elif args.input_tcl:
        entry_tcl = Path(args.input_tcl).resolve()
        if args.case_root:
            case_root = Path(args.case_root).resolve()
            manifest_path = _resolve_direct_manifest(case_root)
            if not manifest_path.exists():
                manifest_path = None
        else:
            case_root = repo_root / "tests" / "validation" / entry_tcl.stem
            manifest_path = None
        data = _load_direct_tcl_case_data(
            entry_tcl, repo_root, case_root, manifest_path
        )
    elif args.case:
        case_root = repo_root / "tests" / "validation" / args.case
        case_json = case_root / f"{args.case}.json"
        if case_json.exists():
            data = json.loads(case_json.read_text())
        else:
            manifest_path = _resolve_direct_manifest(case_root)
            if not manifest_path.exists():
                raise SystemExit(
                    f"missing case JSON or direct Tcl manifest in: {case_root}"
                )
            entry_tcl = _resolve_entry_tcl_from_manifest(manifest_path, repo_root)
            data = _load_direct_tcl_case_data(
                entry_tcl, repo_root, case_root, manifest_path
            )
    else:
        raise SystemExit("either --case, --case-json, or --input-tcl is required")

    ref_dir = case_root / "reference"
    strut_dir = case_root / "strut"
    metrics = []
    failures = _compare_output_dirs(data, ref_dir, strut_dir, response_metrics=metrics)
    if metrics and os.getenv("STRUT_VERBOSE") == "1":
        filename, metric, error = max(metrics, key=lambda result: result[2])
        print(f"Maximum normalized response error: {error:.6g} ({filename}, {metric})")

    if failures:
        print("PARITY FAILED")
        for fail in failures:
            print(fail)
        raise SystemExit(1)

    if os.getenv("STRUT_VERBOSE") == "1":
        print("PARITY OK")


if __name__ == "__main__":
    main()
