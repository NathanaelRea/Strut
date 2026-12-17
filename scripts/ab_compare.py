#!/usr/bin/env python3
"""A/B two Strut solver binaries on the same inputs: output equivalence plus timing.

This needs no OpenSees binary. It answers "did this refactor change results, and
how much faster is it?" by running a baseline and a candidate solver on identical
resolved inputs and comparing every recorder output numerically.

Examples:
  uv run scripts/ab_compare.py --baseline build/baseline/strut --candidate build/strut/strut
  uv run scripts/ab_compare.py --baseline build/baseline/strut --candidate build/strut/strut \
      --cases opensees_example_ex5_frame2d_eq_uniform_rc_fiber --repeat 3
  uv run scripts/ab_compare.py --baseline build/baseline/strut --candidate build/strut/strut \
      --no-validation-cases --extra-json .tmp/synthetic/*.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench_metrics
import benchmark_policy
import direct_tcl_support
import run_case
import run_strut_case

VALIDATION_ROOT = REPO_ROOT / "tests" / "validation"


def _validation_case_paths(include_disabled: bool) -> list[Path]:
    paths = []
    for path in sorted(VALIDATION_ROOT.glob("*/*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if path.name == "direct_tcl_case.json":
            status = str(data.get("status", "")).strip().lower()
            if include_disabled or (data.get("enabled", True) and status != "todo"):
                paths.append(path)
            continue
        if "model" not in data or "nodes" not in data:
            continue
        if include_disabled or data.get("enabled", True):
            paths.append(path)
    return paths


def _resolve_named_case(name: str) -> Path:
    candidate = Path(name)
    if candidate.exists():
        return candidate.resolve()
    case_dir = VALIDATION_ROOT / name
    for path in (case_dir / f"{name}.json", case_dir / "direct_tcl_case.json"):
        if path.exists():
            return path
    raise SystemExit(f"case not found: {name}")


def _resolved_input(case_path: Path, work_dir: Path) -> tuple[str, list[str]]:
    """Stage source files and return the native solver arguments."""
    data = json.loads(case_path.read_text(encoding="utf-8"))
    if case_path.name == "direct_tcl_case.json":
        name = str(data.get("name") or case_path.parent.name)
        entry_tcl = (REPO_ROOT / data["entry_tcl"]).resolve()
        source_files = direct_tcl_support.resolve_direct_tcl_source_files(
            entry_tcl, case_path
        )
        runtime_entry, _ = direct_tcl_support.prepare_direct_tcl_entry(
            entry_tcl,
            source_files or [entry_tcl],
            work_dir / name / "_direct_tcl_context",
            manifest_path=case_path,
            excluded_roots=[case_path.parent],
        )
        replay = data.get("replay_tcl")
        if replay or data.get("interactive_tcl"):
            args = ["--interactive-tcl", str(runtime_entry)]
            if replay:
                args += ["--replay-mode", replay]
        else:
            args = ["--input-tcl", str(runtime_entry)]
        return name, args
    name = case_path.stem
    run_strut_case._normalize_time_series_paths(data, case_path, REPO_ROOT)
    run_strut_case.lower_one_dimensional_case(data)
    out_json = work_dir / name / "input.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data), encoding="utf-8")
    return name, ["--input", str(out_json)]


def _try_resolve_input(case_path: Path, work_dir: Path) -> tuple[str, list[str]] | str:
    try:
        return _resolved_input(case_path, work_dir)
    except (ValueError, OSError) as error:
        return str(error)


def _run_solver(
    binary: Path, input_args: list[str], out_dir: Path, repeat: int, timeout: float
) -> dict:
    best_analysis_us = None
    best_wall_s = None
    error = None
    phase_runs: list[dict] = []
    usage_runs: list[dict] = []
    for _ in range(max(1, repeat)):
        if out_dir.exists():
            shutil.rmtree(out_dir)
        proc = bench_metrics.run_child(
            [str(binary), *input_args, "--output", str(out_dir)], timeout=timeout
        )
        if proc.timed_out:
            return {"error": f"timeout after {timeout:.0f}s"}
        wall_s = proc.wall_s
        if proc.returncode != 0:
            first_line = (proc.stdout + proc.stderr).strip().splitlines()[:1]
            error = first_line[0] if first_line else f"exit {proc.returncode}"
            return {"error": error}
        analysis_path = out_dir / "analysis_time_us.txt"
        analysis_us = (
            int(analysis_path.read_text().strip()) if analysis_path.exists() else None
        )
        if analysis_us is not None and (
            best_analysis_us is None or analysis_us < best_analysis_us
        ):
            best_analysis_us = analysis_us
        if best_wall_s is None or wall_s < best_wall_s:
            best_wall_s = wall_s
        phases = bench_metrics.load_phase_times(out_dir)
        if phases is not None:
            phase_runs.append(phases)
        if proc.usage is not None:
            usage_runs.append(proc.usage)
    return {
        "analysis_us": best_analysis_us,
        "wall_s": best_wall_s,
        "error": error,
        "phases": bench_metrics.aggregate_phases(phase_runs),
        "resource_usage": bench_metrics.aggregate_usage(usage_runs),
    }


def _phase_report(entry: dict, min_pct: float) -> dict:
    """Phase, count and resource deltas for a case both binaries ran."""
    base, cand = entry["baseline"]["phases"], entry["candidate"]["phases"]
    rows = bench_metrics.diff_phases(base, cand)
    material = bench_metrics.material_phases(
        rows, bench_metrics.phase_total_us(base), min_pct
    )
    usage = bench_metrics.diff_usage(
        entry["baseline"]["resource_usage"], entry["candidate"]["resource_usage"]
    )
    return {
        "material": material,
        "label_changes": bench_metrics.label_changes(base, cand),
        "resource_usage": usage,
        "material_usage": bench_metrics.material_usage(usage),
    }


def _print_phase_report(name: str, report: dict, full: bool) -> None:
    rows = (
        report["material"]
        if full
        else [row for row in report["material"] if row.kind == "count"]
    )
    usage = report["material_usage"] if full else {}
    labels = report["label_changes"]
    if not (rows or usage or labels):
        return
    print(f"  {name}")
    for row in rows:
        change = (
            f"{row.delta_pct:+7.1f}%" if row.delta_pct is not None else f"{'new':>8s}"
        )
        print(
            f"    {bench_metrics.phase_label(row):58s} {bench_metrics.fmt_phase(row.kind, row.base):>12s} "
            f"{bench_metrics.fmt_phase(row.kind, row.cand):>12s} {change}"
        )
    for key, (base, cand) in labels.items():
        print(f"    {key:58s} {base:>12s} {cand:>12s}  changed")
    for key, row in usage.items():
        change = (
            f"{row['delta_pct']:+7.1f}%"
            if row["delta_pct"] is not None
            else f"{'new':>8s}"
        )
        print(
            f"    {bench_metrics.USAGE_LABELS[key]:58s} {bench_metrics.fmt_usage(key, row['baseline']):>12s} "
            f"{bench_metrics.fmt_usage(key, row['candidate']):>12s} {change}"
        )


def _has_phase_output(report: dict, full: bool) -> bool:
    if report["label_changes"]:
        return True
    if full:
        return bool(report["material"] or report["material_usage"])
    return any(row.kind == "count" for row in report["material"])


def _json_ready(entry: dict) -> dict:
    out = dict(entry)
    for side in ("baseline", "candidate"):
        if isinstance(out.get(side), dict) and "phases" in out[side]:
            out[side] = dict(out[side], phases=out[side]["phases"].to_json())
    report = out.get("phase_changes")
    if report is not None:
        out["phase_changes"] = {
            "material": [row.to_json() for row in report["material"]],
            "label_changes": report["label_changes"],
            "resource_usage": report["resource_usage"],
            "material_usage": sorted(report["material_usage"]),
        }
    return out


def _load_rows(path: Path) -> list[list[float]]:
    rows = []
    for row_index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        try:
            row = [float(p) for p in parts]
        except ValueError as error:
            raise ValueError(f"{path.name}: invalid numeric row {row_index}") from error
        if not all(map(math.isfinite, row)):
            raise ValueError(f"{path.name}: non-finite value in row {row_index}")
        rows.append(row)
    return rows


def _split_recorder_groups(
    base_dir: Path,
    cand_dir: Path,
    base_files: set[str],
    cand_files: set[str],
    base_recorders: list[dict],
    cand_recorders: list[dict],
) -> dict[str, tuple[list[str], bool, bool]]:
    """Match a Tcl recorder stream to the old per-target files in declaration order."""

    def by_path(recorders: list[dict]) -> dict[str, list[dict]]:
        groups: dict[str, list[dict]] = {}
        for recorder in recorders:
            if raw := recorder.get("raw_path"):
                path = Path(raw)
                if not path.is_absolute() and ".." not in path.parts:
                    groups.setdefault(path.as_posix(), []).append(recorder)
        return groups

    legacy = by_path(base_recorders)
    current = by_path(cand_recorders)
    for raw in legacy.keys() | current.keys():
        if (base_dir / raw).is_file():
            base_files.add(raw)
        if (cand_dir / raw).is_file():
            cand_files.add(raw)

    mappings = {}
    # The old recorder names lost their directory. A shared target therefore
    # cannot identify which of multiple declarations produced its data.
    owners: Counter[str] = Counter()
    for raw, group in legacy.items():
        try:
            targets = [
                name
                for recorder in group
                for name in run_case._normalized_recorder_outputs(recorder)
            ]
        except SystemExit:
            continue
        owners.update(targets)
        # The legacy solver names its own channels (some section responses
        # changed category). The current solver defines the stream layout.
        stream = current.get(raw, [])
        layouts = {
            (rec["include_time"], rec["type"].startswith("envelope_")) for rec in stream
        }
        if (
            len(targets) == len(group) == len(stream)
            and len(layouts) == 1
            and all(
                old.get(key) == new.get(key)
                for old, new in zip(group, stream)
                for key in ("nodes", "elements", "i_node", "j_node", "dofs")
            )
            and not any(rec.get("xml") for rec in stream)
        ):
            mappings[raw] = (targets, *layouts.pop())

    return {
        raw: mapping
        for raw, mapping in mappings.items()
        if raw in cand_files - base_files
        and all(
            target in base_files - cand_files and owners[target] == 1
            for target in mapping[0]
        )
    }


def _split_combined_rows(
    raw: str,
    combined_rows: list[list[float]],
    split_rows: list[list[list[float]]],
    include_time: bool,
    envelope: bool,
) -> list[list[list[float]]]:
    widths = []
    for rows in split_rows:
        if len(rows) != len(combined_rows):
            raise ValueError(f"{raw}: row count {len(rows)} != {len(combined_rows)}")
        width = len(rows[0]) if rows else 0
        if any(len(row) != width for row in rows):
            raise ValueError(f"{raw}: variable width in legacy recorder rows")
        widths.append(width)

    # The old solver wrote response values without timestamps. Current Tcl
    # streams prefix a time column, or pair each envelope value with its time.
    offset = int(include_time and not envelope)
    stride = 2 if include_time and envelope else 1
    expected_width = offset + stride * sum(widths)
    columns = []
    for width in widths:
        end = offset + stride * width
        columns.append(slice(offset + stride - 1, end, stride))
        offset = end
    for row_index, row in enumerate(combined_rows):
        if len(row) != expected_width:
            raise ValueError(
                f"{raw}: row {row_index} width {len(row)} != {expected_width}"
            )
    return [[row[column] for row in combined_rows] for column in columns]


def _output_files(directory: Path) -> set[str]:
    return {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*.out")
        if path.is_file()
    }


def _compare_outputs(
    base_dir: Path,
    cand_dir: Path,
    rtol: float,
    atol: float,
    *,
    base_recorders: list[dict] | None = None,
    candidate_recorders: list[dict] | None = None,
) -> tuple[bool, float, str]:
    base_files = _output_files(base_dir)
    cand_files = _output_files(cand_dir)
    groups = _split_recorder_groups(
        base_dir,
        cand_dir,
        base_files,
        cand_files,
        base_recorders or [],
        candidate_recorders or [],
    )
    shared = base_files & cand_files
    mapped = {target for targets, *_ in groups.values() for target in targets}
    unmatched = (base_files - shared - mapped) | (cand_files - shared - groups.keys())

    def pairs() -> Iterator[tuple[str, list[list[float]], list[list[float]]]]:
        for name in sorted(shared):
            yield name, _load_rows(base_dir / name), _load_rows(cand_dir / name)
        for raw, (targets, include_time, envelope) in groups.items():
            base_rows = [_load_rows(base_dir / name) for name in targets]
            cand_rows = _split_combined_rows(
                raw, _load_rows(cand_dir / raw), base_rows, include_time, envelope
            )
            yield from zip(targets, base_rows, cand_rows, strict=True)

    try:
        ok, worst, detail = _compare_rows(pairs(), rtol, atol)
    except (OSError, ValueError) as error:
        ok, worst, detail = False, math.inf, str(error)
    if unmatched:
        message = f"output file sets differ: {sorted(unmatched)[:3]}"
        if not ok:
            message += f"; {detail}"
        return False, math.inf, message
    return ok, worst, detail


def _compare_rows(
    pairs: Iterator[tuple[str, list[list[float]], list[list[float]]]],
    rtol: float,
    atol: float,
) -> tuple[bool, float, str]:
    worst = 0.0
    detail = ""
    first_failure = ""
    ok = True
    for name, base_rows, cand_rows in pairs:
        if len(base_rows) != len(cand_rows):
            return (
                False,
                math.inf,
                f"{name}: row count {len(base_rows)} != {len(cand_rows)}",
            )
        scale = max((abs(v) for row in base_rows for v in row), default=0.0)
        for row_index, (base_row, cand_row) in enumerate(zip(base_rows, cand_rows)):
            if len(base_row) != len(cand_row):
                return False, math.inf, f"{name}: row {row_index} width differs"
            for base_value, cand_value in zip(base_row, cand_row):
                diff = abs(base_value - cand_value)
                # Normalize by the file's peak so near-zero crossings do not dominate.
                rel = diff / scale if scale > 0.0 else diff
                # A file that is numerically zero everywhere has no meaningful relative error.
                if diff <= atol:
                    rel = min(rel, diff)
                if rel > worst:
                    worst = rel
                    detail = (
                        f"{name} row {row_index}: {base_value:.9e} vs {cand_value:.9e}"
                    )
                if diff > atol + rtol * max(abs(base_value), scale * 1.0e-3):
                    if ok:
                        first_failure = f"{name} row {row_index}: {base_value:.9e} vs {cand_value:.9e}"
                    ok = False
    return ok, worst, detail if ok else f"first failure {first_failure}; worst {detail}"


def _compare_solver_outputs(
    base_dir: Path,
    cand_dir: Path,
    rtol: float,
    atol: float,
    *,
    baseline: Path,
    candidate: Path,
    input_args: list[str],
    timeout: float,
    env: dict[str, str] | None = None,
) -> tuple[bool, float, str]:
    def recorders(binary: Path) -> list[dict]:
        # Parse only on a layout mismatch, outside the timed runs.
        with tempfile.TemporaryDirectory(prefix="recorders_") as directory:
            metadata = Path(directory) / "recorders.json"
            process = bench_metrics.run_child(
                [str(binary), *input_args, "--dump-recorders", str(metadata)],
                timeout=timeout,
                env=env,
            )
            if process.timed_out or process.returncode:
                return []
            try:
                return json.loads(metadata.read_text(encoding="utf-8"))["recorders"]
            except (OSError, ValueError, TypeError, KeyError):
                return []

    if input_args[:1] == ["--input-tcl"] and _output_files(base_dir) != _output_files(
        cand_dir
    ):
        return _compare_outputs(
            base_dir,
            cand_dir,
            rtol,
            atol,
            base_recorders=recorders(baseline),
            candidate_recorders=recorders(candidate),
        )
    return _compare_outputs(base_dir, cand_dir, rtol, atol)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--baseline", required=True, help="Baseline solver binary.")
    parser.add_argument("--candidate", required=True, help="Candidate solver binary.")
    parser.add_argument(
        "--cases",
        default="",
        help="Comma-separated validation case names or JSON paths.",
    )
    parser.add_argument(
        "--extra-json", nargs="*", default=[], help="Extra solver-ready JSON inputs."
    )
    parser.add_argument("--no-validation-cases", action="store_true")
    parser.add_argument("--include-disabled", action="store_true")
    parser.add_argument(
        "--repeat",
        type=int,
        default=benchmark_policy.AB_REPEAT,
        help="Timed runs per binary; the minimum is reported.",
    )
    parser.add_argument(
        "--rtol", type=float, default=benchmark_policy.SOLVER_OUTPUT_RTOL
    )
    parser.add_argument(
        "--atol", type=float, default=benchmark_policy.SOLVER_OUTPUT_ATOL
    )
    parser.add_argument(
        "--timeout", type=float, default=benchmark_policy.SOLVER_TIMEOUT_SECONDS
    )
    parser.add_argument(
        "--min-ms",
        type=float,
        default=benchmark_policy.AB_MIN_MS,
        help="Hide cases whose baseline is faster than this.",
    )
    parser.add_argument(
        "--json-out", default="", help="Write machine-readable results here."
    )
    parser.add_argument(
        "--phases",
        action="store_true",
        help=(
            "Also print each case's material phase-time and resource changes. "
            "Count changes (iterations, factorizations, ...) always print."
        ),
    )
    parser.add_argument(
        "--min-effect-pct",
        type=float,
        default=benchmark_policy.AB_MIN_EFFECT_PCT,
        help="Smallest phase-time change --phases lists.",
    )
    args = parser.parse_args()

    baseline = Path(args.baseline).resolve()
    candidate = Path(args.candidate).resolve()
    for binary in (baseline, candidate):
        if not binary.exists():
            raise SystemExit(f"solver binary not found: {binary}")

    case_paths: list[Path] = []
    if args.cases:
        case_paths = [
            _resolve_named_case(item.strip())
            for item in args.cases.split(",")
            if item.strip()
        ]
    elif not args.no_validation_cases:
        case_paths = _validation_case_paths(args.include_disabled)

    results = []
    scratch_root = REPO_ROOT / ".tmp" / "ab_compare"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="run_", dir=scratch_root) as tmp:
        work_dir = Path(tmp)
        inputs: list[tuple[str, list[str]]] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            outcomes = list(
                pool.map(lambda path: _try_resolve_input(path, work_dir), case_paths)
            )
        for case_path, outcome in zip(case_paths, outcomes):
            if isinstance(outcome, str):
                results.append(
                    {
                        "case": case_path.parent.name,
                        "status": "SETUP",
                        "detail": outcome[:160],
                    }
                )
            else:
                inputs.append(outcome)
        for extra in args.extra_json:
            extra_path = Path(extra).resolve()
            inputs.append((extra_path.stem, ["--input", str(extra_path)]))

        for name, input_args in inputs:
            base_out = work_dir / name / "baseline"
            cand_out = work_dir / name / "candidate"
            base = _run_solver(
                baseline, input_args, base_out, args.repeat, args.timeout
            )
            cand = _run_solver(
                candidate, input_args, cand_out, args.repeat, args.timeout
            )
            entry = {"case": name, "baseline": base, "candidate": cand}
            if base.get("error") and cand.get("error"):
                entry.update(status="BOTH-FAIL", detail=str(base["error"])[:120])
            elif base.get("error"):
                entry.update(status="BASE-FAIL", detail=str(base["error"])[:120])
            elif cand.get("error"):
                entry.update(status="CAND-FAIL", detail=str(cand["error"])[:120])
            else:
                ok, worst, detail = _compare_solver_outputs(
                    base_out,
                    cand_out,
                    args.rtol,
                    args.atol,
                    baseline=baseline,
                    candidate=candidate,
                    input_args=input_args,
                    timeout=args.timeout,
                )
                entry.update(
                    status="OK" if ok else "DIFF", max_rel_diff=worst, detail=detail
                )
                entry["phase_changes"] = _phase_report(entry, args.min_effect_pct)
            results.append(entry)
            sys.stderr.write(f"  {entry['status']:9s} {name}\n")

    print(
        f"{'case':66s} {'base ms':>10s} {'cand ms':>10s} {'speedup':>8s} {'max rel diff':>12s}  status"
    )
    total_base = 0.0
    total_cand = 0.0
    for entry in results:
        base_us = (entry.get("baseline") or {}).get("analysis_us")
        cand_us = (entry.get("candidate") or {}).get("analysis_us")
        if (
            base_us is not None
            and base_us / 1000.0 < args.min_ms
            and entry["status"] == "OK"
        ):
            continue
        base_text = (
            f"{base_us / 1000.0:10.3f}" if base_us is not None else f"{'-':>10s}"
        )
        cand_text = (
            f"{cand_us / 1000.0:10.3f}" if cand_us is not None else f"{'-':>10s}"
        )
        speed_text = (
            f"{base_us / cand_us:7.2f}x" if base_us and cand_us else f"{'-':>8s}"
        )
        diff = entry.get("max_rel_diff")
        diff_text = f"{diff:12.2e}" if diff is not None else f"{'-':>12s}"
        tail = "" if entry["status"] == "OK" else f"  {entry.get('detail', '')}"
        print(
            f"{entry['case'][:66]:66s} {base_text} {cand_text} {speed_text} {diff_text}  {entry['status']}{tail}"
        )
        if base_us and cand_us:
            total_base += base_us
            total_cand += cand_us
    if total_cand > 0.0:
        print(
            f"{'TOTAL (cases that ran on both)':66s} {total_base / 1000.0:10.3f} {total_cand / 1000.0:10.3f} "
            f"{total_base / total_cand:7.2f}x"
        )
    reports = [
        (entry["case"], entry["phase_changes"])
        for entry in results
        if "phase_changes" in entry
    ]
    heading = "Phase, count and resource changes" if args.phases else "Count changes"
    printed = False
    for name, report in reports:
        if not printed and _has_phase_output(report, args.phases):
            print(f"\n{heading} (baseline, candidate):")
            printed = True
        _print_phase_report(name, report, args.phases)
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps([_json_ready(entry) for entry in results], indent=2),
            encoding="utf-8",
        )
    bad = [e for e in results if e["status"] in ("DIFF", "CAND-FAIL")]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
