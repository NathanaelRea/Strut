#!/usr/bin/env python3
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from solver_runner import find_solver, lower_one_dimensional_case, run_solver


def _resolve_optional_repo_path(path_text, repo_root: Path):
    if not isinstance(path_text, str) or not path_text:
        return None
    path_obj = Path(path_text)
    if path_obj.is_absolute():
        return path_obj
    return (repo_root / path_obj).resolve()


def _iter_relative_path_candidates(
    base_dir: Path, rel_path: Path, stop_dir: Path | None = None
):
    current = base_dir.resolve()
    stop = stop_dir.resolve() if stop_dir is not None else None
    seen = set()
    while True:
        candidate = (current / rel_path).resolve()
        if candidate not in seen:
            seen.add(candidate)
            yield candidate
        if current.parent == current or (stop is not None and current == stop):
            break
        current = current.parent


def _resolve_values_path(
    values_path: str, case_json_path: Path, case_data: dict, repo_root: Path
):
    src = Path(values_path)
    candidates = []
    if src.is_absolute():
        candidates.append(src)
    else:
        case_dir = case_json_path.parent
        candidates.extend(_iter_relative_path_candidates(case_dir, src, repo_root))
        candidates.append((repo_root / src).resolve())

        source_example = _resolve_optional_repo_path(
            case_data.get("source_example"), repo_root
        )
        if source_example is not None:
            candidates.extend(
                _iter_relative_path_candidates(source_example.parent, src, repo_root)
            )

        source_doc = _resolve_optional_repo_path(case_data.get("source_doc"), repo_root)
        if source_doc is not None:
            candidates.extend(
                _iter_relative_path_candidates(source_doc.parent, src, repo_root)
            )

        migration = case_data.get("migration", {})
        ground_motion = (
            migration.get("ground_motion", {}) if isinstance(migration, dict) else {}
        )
        source_file = _resolve_optional_repo_path(
            ground_motion.get("source_file"), repo_root
        )
        if source_file is not None:
            candidates.extend(
                _iter_relative_path_candidates(source_file.parent, src, repo_root)
            )

        candidates.append(src)

    resolved = next((p for p in candidates if p.exists()), None)
    if resolved is None:
        checked = ", ".join(str(p) for p in candidates)
        raise SystemExit(
            f"Path time_series values_path not found for Mojo solver: {values_path}; checked: {checked}"
        )
    return resolved


def _normalize_time_series_paths(
    case_data: dict, case_json_path: Path, repo_root: Path
):
    changed = False

    def _normalize_list(ts_list):
        nonlocal changed
        if not isinstance(ts_list, list):
            return
        for ts in ts_list:
            if not isinstance(ts, dict):
                continue
            ts_type = ts.get("type")
            if ts_type not in ("Path", "PathFile"):
                continue
            if "values" in ts:
                continue
            values_path = ts.get("values_path", ts.get("path"))
            if not isinstance(values_path, str) or not values_path:
                continue
            resolved = _resolve_values_path(
                values_path, case_json_path, case_data, repo_root
            )
            resolved_text = str(resolved)
            if ts.get("values_path") != resolved_text:
                ts["values_path"] = resolved_text
                changed = True
            if "path" in ts:
                del ts["path"]
                changed = True

    _normalize_list(case_data.get("time_series"))

    analysis = case_data.get("analysis", {})
    if isinstance(analysis, dict):
        stages = analysis.get("stages", [])
        if isinstance(stages, list):
            for stage in stages:
                if isinstance(stage, dict):
                    _normalize_list(stage.get("time_series"))

    return changed


def _warn_zero_length_node_separation(case_data: dict) -> None:
    model = case_data.get("model", {})
    ndm = int(model.get("ndm", 0))
    if ndm not in (2, 3):
        return

    node_by_id = {}
    for node in case_data.get("nodes", []):
        if not isinstance(node, dict) or "id" not in node:
            continue
        node_by_id[int(node["id"])] = node

    for elem in case_data.get("elements", []):
        if not isinstance(elem, dict) or elem.get("type") != "zeroLength":
            continue
        nodes = elem.get("nodes", [])
        if not isinstance(nodes, list) or len(nodes) != 2:
            continue
        node_i = node_by_id.get(int(nodes[0]))
        node_j = node_by_id.get(int(nodes[1]))
        if node_i is None or node_j is None:
            continue
        x1 = float(node_i.get("x", 0.0))
        y1 = float(node_i.get("y", 0.0))
        z1 = float(node_i.get("z", 0.0))
        x2 = float(node_j.get("x", 0.0))
        y2 = float(node_j.get("y", 0.0))
        z2 = float(node_j.get("z", 0.0))
        dx = x1 - x2
        dy = y1 - y2
        dz = z1 - z2 if ndm == 3 else 0.0
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        v1 = math.sqrt(x1 * x1 + y1 * y1 + z1 * z1)
        v2 = math.sqrt(x2 * x2 + y2 * y2 + z2 * z2)
        if length > 1.0e-6 * max(v1, v2):
            print(
                f"WARNING ZeroLength::setDomain(): Element {elem['id']} has L= {length}, which is greater than the tolerance",
                file=sys.stderr,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input")
    parser.add_argument("--input-tcl")
    parser.add_argument("--interactive-tcl")
    parser.add_argument("--replay-mode", choices=("domains", "live"))
    parser.add_argument(
        "--output",
        help="output directory (defaults to the Tcl filename stem for --input-tcl)",
    )
    parser.add_argument("--compute-only", action="store_true")
    parser.add_argument("--backend", choices=("cpu", "gpu", "auto"))
    parser.add_argument("--explain-backend", action="store_true")
    args = parser.parse_args()
    provided_inputs = sum(
        bool(v) for v in (args.input, args.input_tcl, args.interactive_tcl)
    )
    if provided_inputs != 1:
        raise SystemExit(
            "exactly one of --input, --input-tcl, or --interactive-tcl is required"
        )
    if args.interactive_tcl and args.output is None:
        parser.error("--output is required with --interactive-tcl")
    if args.replay_mode and not args.interactive_tcl:
        parser.error("--replay-mode requires --interactive-tcl")
    if args.input_tcl or args.interactive_tcl:
        from run_tcl import run_tcl_case

        run_tcl_case(
            Path(args.input_tcl or args.interactive_tcl),
            args.output,
            compute_only=args.compute_only,
            interactive=bool(args.interactive_tcl),
            replay_mode=args.replay_mode,
            backend=args.backend,
        )
        return

    if args.output is None:
        parser.error("--output is required with --input")

    repo_root = SCRIPT_DIR.parent
    verbose = os.getenv("STRUT_VERBOSE") == "1"
    solver_path = find_solver(repo_root, verbose=verbose, gpu=args.backend == "gpu")

    input_path = Path(args.input).resolve()
    case_data = json.loads(input_path.read_text(encoding="utf-8"))
    _warn_zero_length_node_separation(case_data)
    normalized_input = input_path
    tmp_path = None
    paths_changed = _normalize_time_series_paths(case_data, input_path, repo_root)
    if lower_one_dimensional_case(case_data) or paths_changed:
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix="strut_case_resolved_",
            delete=False,
            encoding="utf-8",
        )
        try:
            tmp.write(json.dumps(case_data))
            tmp.flush()
        finally:
            tmp.close()
        tmp_path = Path(tmp.name)
        normalized_input = tmp_path
        if verbose:
            print(f"+ normalized time_series values_path(s) in {tmp_path}")

    try:
        run_solver(
            solver_path,
            str(normalized_input),
            args.output,
            compute_only=args.compute_only,
            verbose=verbose,
            backend=args.backend,
            explain_backend=args.explain_backend,
        )
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
