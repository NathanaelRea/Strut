#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import direct_tcl_support
from solver_runner import find_solver

_PARITY_BLAS_DEFAULTS = {
    "OPENBLAS_CORETYPE": "Haswell",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
}


def run(cmd, env=None, verbose=False, cwd=None):
    if verbose:
        print("+", " ".join(cmd))
    subprocess.check_call(cmd, env=env, cwd=cwd)


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _strut_parity_env(repo_root, case_root, env, cleanup):
    if sys.platform != "linux":
        return env

    from run_benchmarks import _opensees_binary
    from setup_superlu import library_dir

    openblas = _opensees_binary(repo_root).parent.parent / "lib" / "libopenblas.so.0"
    if not openblas.is_file():
        return env

    # Select the reference frame arithmetic and share the same LAPACK build
    # for dynamic dependencies such as ARPACK.
    env = {"STRUT_LAPACK_LIBRARY": str(openblas), **env}
    generated = case_root / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    shim = cleanup.enter_context(TemporaryDirectory(prefix="openblas-", dir=generated))
    for soname in ("libopenblas.so.0", "libblas.so.3", "liblapack.so.3"):
        (Path(shim) / soname).symlink_to(openblas)
    # Match the generalized eigenvalue iteration even on hosts without ARPACK.
    arpack = openblas.with_name("libarpack.so.2")
    if arpack.is_file():
        (Path(shim) / arpack.name).symlink_to(arpack)
    # The pinned engine builds SuperLU with its internal BLAS kernels.
    superlu = library_dir()
    if (superlu / "libsuperlu.so.6").is_file():
        shim = os.pathsep.join((shim, str(superlu)))
        env = {**env, "STRUT_SUPERLU_REUSE_TREE": "1"}
    library_path = env.get("LD_LIBRARY_PATH")
    if library_path:
        shim = os.pathsep.join((shim, library_path))
    return {**env, "LD_LIBRARY_PATH": shim}


def _case_enabled(case_path: Path) -> bool:
    data = json.loads(case_path.read_text())
    return bool(data.get("enabled", True))


def _compute_combined_hash(paths: list[Path], env: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        resolved = path.resolve()
        digest.update(str(resolved).encode("utf-8"))
        digest.update(b"\0")
        digest.update(resolved.read_bytes())
        digest.update(b"\0")
    for name in _PARITY_BLAS_DEFAULTS:
        digest.update(f"{name}={env[name]}".encode())
        digest.update(b"\0")
    return digest.hexdigest()


def _slugify_tcl_path(path: Path, repo_root: Path) -> str:
    try:
        rel = path.resolve().relative_to(repo_root.resolve())
    except ValueError:
        rel = path.resolve()
    stem = "".join(ch.lower() if ch.isalnum() else "_" for ch in path.stem).strip("_")
    while "__" in stem:
        stem = stem.replace("__", "_")
    digest = hashlib.sha256(str(rel).encode("utf-8")).hexdigest()[:10]
    return f"tcl_{stem or 'case'}_{digest}"


def _load_direct_tcl_manifest(manifest_path: Path) -> dict:
    return direct_tcl_support.load_direct_tcl_manifest(manifest_path)


def _resolve_entry_tcl_from_manifest(manifest_path: Path, repo_root: Path) -> Path:
    return direct_tcl_support.resolve_entry_tcl_from_manifest(manifest_path, repo_root)


def _resolve_canonical_tcl_case(entry_tcl: Path, repo_root: Path):
    manifest_path = direct_tcl_support.find_direct_tcl_manifest_for_entry(
        entry_tcl, repo_root
    )
    if manifest_path is None:
        return None
    return manifest_path.parent.name, manifest_path.parent, manifest_path


def _is_direct_tcl_manifest(path: Path) -> bool:
    if path.name != "direct_tcl_case.json":
        return False
    data = _load_direct_tcl_manifest(path)
    raw_path = data.get("entry_tcl")
    return isinstance(raw_path, str) and bool(raw_path)


def _resolve_json_case_root(
    repo_root: Path, case_input: Path
) -> tuple[str, Path, Path]:
    validation_root = (repo_root / "tests" / "validation").resolve()
    resolved_input = case_input.resolve()
    try:
        rel = resolved_input.relative_to(validation_root)
    except ValueError:
        rel = None

    if rel is not None:
        parts = rel.parts
        if len(parts) == 2 and parts[1] == f"{parts[0]}.json":
            case_name = parts[0]
            case_root = validation_root / case_name
            return case_name, case_root, resolved_input
        if len(parts) == 3 and parts[1] == "generated" and parts[2] == "case.json":
            case_name = parts[0]
            case_root = validation_root / case_name
            return case_name, case_root, resolved_input

    case_name = case_input.stem
    case_root = repo_root / "tests" / "validation" / case_name
    return case_name, case_root, case_root / f"{case_name}.json"


def _resolve_direct_tcl_source_files(
    entry_tcl: Path, manifest_path: Path | None = None
) -> list[Path]:
    return direct_tcl_support.resolve_direct_tcl_source_files(entry_tcl, manifest_path)


def _prepare_direct_tcl_entry(
    entry_tcl: Path,
    case_root: Path,
    source_files: list[Path] | None = None,
    *,
    manifest_path: Path | None = None,
) -> tuple[Path, list[Path]]:
    return direct_tcl_support.prepare_direct_tcl_entry(
        entry_tcl,
        source_files or [entry_tcl],
        case_root / direct_tcl_support.CASE_MIRROR_PATH,
        manifest_path=manifest_path,
        excluded_roots=[case_root],
    )


def _prepare_opensees_compat_entry(
    entry_tcl: Path, replay_mode: str | None = None
) -> Path:
    wrapper_path = entry_tcl.parent / f"__strut_opensees_{entry_tcl.stem}_entry.tcl"
    replay_setup = []
    replay_finish = []
    if replay_mode:
        setup = Path(__file__).with_name("direct_tcl_replay.tcl").read_text()
        replay_setup.append(setup)
        for name in (
            "analyze",
            "nodeDisp",
            "nodeVel",
            "nodeAccel",
            "nodeReaction",
            "eleResponse",
            "eleForce",
            "getTime",
            "eigen",
        ):
            if name != "analyze" or replay_mode == "live":
                replay_setup.append(
                    f"trace add execution {name} leave [list ::strut_replay::query {name}]"
                )
        replay_finish = ["::strut_replay::finish"]
    wrapper_path.write_text(
        "\n".join(
            [
                "set __strut_ndm 0",
                "set __strut_ndf 0",
                "proc __strut_collect_fiber {command op} {",
                "    lappend ::__strut_fiber_commands $command",
                "}",
                "proc __strut_install_section_compat {} {",
                "    if {![llength [info commands section]] || [llength [info commands __strut_builtin_section]]} {",
                "        return",
                "    }",
                "    rename section __strut_builtin_section",
                "    proc section {args} {",
                "        global __strut_ndm __strut_legacy_fibers __strut_fiber_commands",
                "        # Recreate historical Fiber + T sections with the supplied",
                "        # torsion material. Adding a compatibility torsion to",
                "        # the base and then aggregating T would duplicate torsion.",
                "        if {$__strut_ndm == 3 && [llength $args] == 6 &&",
                '            [lindex $args 0] eq "Aggregator" && [lrange $args 3 4] eq {T -section}} {',
                "            set base [lindex $args 5]",
                "            if {[info exists __strut_legacy_fibers($base)]} {",
                "                set args [list Fiber [lindex $args 1] -torsion [lindex $args 2] $__strut_legacy_fibers($base)]",
                "            }",
                "        }",
                "        if {$__strut_ndm == 3 && [llength $args] >= 3 && [lindex $args 0] in {Fiber fiberSec}} {",
                "            set has_gj 0",
                "            for {set idx 2} {$idx < [llength $args] - 1} {incr idx} {",
                "                if {[lindex $args $idx] in {-GJ -torsion}} {",
                "                    set has_gj 1",
                "                    break",
                "                }",
                "            }",
                "            if {!$has_gj} {",
                "                set __strut_fiber_commands {}",
                "                foreach command {patch layer fiber} {",
                "                    trace add execution $command enter __strut_collect_fiber",
                "                }",
                "                try {",
                "                    set args [linsert $args 2 -GJ 1.0e-12]",
                "                    set result [uplevel 1 [linsert $args 0 __strut_builtin_section]]",
                r'                    set __strut_legacy_fibers([lindex $args 1]) [join $__strut_fiber_commands "\n"]',
                "                    return $result",
                "                } finally {",
                "                    foreach command {patch layer fiber} {",
                "                        trace remove execution $command enter __strut_collect_fiber",
                "                    }",
                "                }",
                "            }",
                "        }",
                "        return [uplevel 1 [linsert $args 0 __strut_builtin_section]]",
                "    }",
                "}",
                "if {[llength [info commands model]] > 0 && ![llength [info commands __strut_builtin_model]]} {",
                "    rename model __strut_builtin_model",
                "    proc model {args} {",
                "        global __strut_ndm __strut_ndf __strut_legacy_fibers",
                "        array unset __strut_legacy_fibers",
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
                "if {[llength [info commands mass]] > 0 && ![llength [info commands __strut_builtin_mass]]} {",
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
                "namespace eval ::strut {}",
                "rename recorder ::strut::_native_recorder",
                (SCRIPT_DIR / "parity_recorders.tcl").read_text(),
                "foreach command {prp vrp vpn vup plane projection fill port display viewWindow} {",
                "    proc $command {args} {}",
                "}",
                *replay_setup,
                f"source {{{entry_tcl.name}}}",
                *replay_finish,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return wrapper_path


def _reference_output_path(reference_dir: Path, raw_path: str):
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


def _normalized_recorder_outputs(recorder: dict):
    if recorder.get("parity", True) is False:
        return []
    rec_type = recorder["type"]
    if rec_type == "recorder_time":
        return []
    output = recorder.get("output", rec_type)
    if rec_type in (
        "node_displacement",
        "node_reaction",
        "node_velocity",
        "node_acceleration",
        "envelope_node_displacement",
        "envelope_node_acceleration",
        "envelope_node_reaction",
    ):
        nodes = recorder.get("nodes", [])
        if len(nodes) != 1:
            raise SystemExit(
                f"direct Tcl parity requires single-node recorder: {recorder}"
            )
        return [f"{output}_node{int(nodes[0])}.out"]
    if rec_type == "element_force":
        elements = recorder.get("elements", [])
        if len(elements) != 1:
            raise SystemExit(
                f"direct Tcl parity requires single-element recorder: {recorder}"
            )
        return [f"{output}_ele{int(elements[0])}.out"]
    if rec_type in (
        "element_local_force",
        "element_basic_force",
        "element_deformation",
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
    ):
        elements = recorder.get("elements", [])
        if len(elements) != 1:
            raise SystemExit(
                f"direct Tcl parity requires single-element recorder: {recorder}"
            )
        return [f"{output}_ele{int(elements[0])}.out"]
    if rec_type in ("envelope_element_force", "envelope_element_local_force"):
        elements = recorder.get("elements", [])
        if len(elements) != 1:
            raise SystemExit(
                f"direct Tcl parity requires single-element recorder: {recorder}"
            )
        return [f"{output}_ele{int(elements[0])}.out"]
    if rec_type in (
        "section_force",
        "section_deformation",
        "section_fiber_stress_strain",
    ):
        elements = recorder.get("elements", [])
        if len(elements) != 1:
            raise SystemExit(
                f"direct Tcl parity requires single-element recorder: {recorder}"
            )
        section = recorder.get("section")
        if section is None:
            sections = recorder.get("sections") or []
            if len(sections) != 1:
                raise SystemExit(
                    f"direct Tcl parity requires single section: {recorder}"
                )
            section = sections[0]
        return [f"{output}_ele{int(elements[0])}_sec{int(section)}.out"]
    if rec_type == "drift":
        return [f"{output}_i{int(recorder['i_node'])}_j{int(recorder['j_node'])}.out"]
    raise SystemExit(f"unsupported direct Tcl recorder normalization: {rec_type}")


def _normalize_reference_outputs(
    case_data: dict | Path,
    reference_dir: Path,
    *,
    strut_dir: Path | None = None,
    native: bool = False,
    discard_grouped: bool = False,
):
    if isinstance(case_data, Path):
        data = json.loads(case_data.read_text(encoding="utf-8"))
    else:
        data = case_data
    grouped_recorders: dict[str, list[dict]] = {}
    for recorder in data.get("recorders", []):
        raw_path = recorder.get("raw_path")
        if (
            not raw_path
            or recorder.get("parity", True) is False
            or raw_path in data.get("parity_skip_raw_paths", ())
        ):
            continue
        grouped_recorders.setdefault(raw_path, []).append(recorder)

    for raw_path, recorders in grouped_recorders.items():
        targets = []
        for recorder in recorders:
            targets.extend(_normalized_recorder_outputs(recorder))
        if not targets:
            continue

        payloads = [[] for _ in targets]
        group_layout = recorders[0].get("group_layout")
        envelope = recorders[0]["type"].startswith("envelope_")
        native_widths = None
        if strut_dir is not None and envelope:
            native_widths = []
            for target in targets:
                output = strut_dir / target
                if not output.is_file():
                    break
                with output.open() as stream:
                    native_widths.append(len(stream.readline().split()))
            if len(native_widths) != len(targets) or not all(native_widths):
                native_widths = None
        strip_time = bool(recorders[0].get("include_time"))
        preserve_existing_targets = all(
            (reference_dir / rel_name).exists() for rel_name in targets
        )
        source = (
            reference_dir / raw_path
            if native
            else _reference_output_path(reference_dir, raw_path)
        )
        if source is None or not source.exists():
            if preserve_existing_targets and not native:
                continue
            engine = "Strut" if native else "OpenSees"
            raise SystemExit(f"missing raw {engine} recorder output: {raw_path}")
        normalized_rows = []
        for line_number, line in enumerate(
            source.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            parts = (
                [part.strip() for part in line.split(",")]
                if "," in line
                else line.split()
            )
            if not all(parts):
                raise SystemExit(
                    f"empty recorder column in {source}, line {line_number}"
                )
            if native and envelope and strip_time:
                if len(parts) % 2 or not all(
                    math.isfinite(float(time)) for time in parts[::2]
                ):
                    raise SystemExit(
                        f"invalid recorder time/value pairs in {source}, line {line_number}"
                    )
                normalized_rows.append(parts[1::2])
                continue
            if envelope and (group_layout or native_widths) and strip_time:
                normalized_rows.append(parts)
                continue
            if strip_time:
                if len(parts) < 2:
                    raise SystemExit(
                        f"no response columns after dropping time in {source}, line {line_number}"
                    )
                if not math.isfinite(float(parts[0])):
                    raise SystemExit(
                        f"non-finite recorder time in {source}, line {line_number}"
                    )
                parts = parts[1:]
            normalized_rows.append(parts)

        if envelope and (group_layout or native_widths):
            if native_widths:
                widths = native_widths
            else:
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
                        if not all(math.isfinite(float(time)) for time in parts[::2]):
                            raise SystemExit(f"non-finite recorder time in {source}")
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
        if not (group_layout or native_widths):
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

        # Keep the normalized histories used for comparison and cache reuse.
        # The two large soil cases otherwise retain a second 4 GiB copy.
        if (
            discard_grouped
            and len(targets) > 1
            and source.resolve().parent == reference_dir.resolve()
            and source.name not in targets
        ):
            source.unlink()


def _merge_direct_tcl_manifest_metadata(
    case_data: dict, manifest_path: Path | None
) -> dict:
    if manifest_path is None or not manifest_path.exists():
        return case_data
    manifest = _load_direct_tcl_manifest(manifest_path)
    merged = dict(case_data)
    for key in (
        "enabled",
        "source_url",
        "reference",
        "status",
        "benchmark_size",
        *direct_tcl_support.PARITY_METADATA_KEYS,
    ):
        if key in manifest:
            merged[key] = manifest[key]
    return merged


def _emit_case_tcl(
    repo_root: Path, uv: str, case_json: Path, tcl_out: Path, env: dict, verbose: bool
) -> Path:
    tcl_out.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            uv,
            "run",
            "python",
            str(repo_root / "scripts" / "json_to_tcl.py"),
            str(case_json),
            str(tcl_out),
        ],
        env=env,
        verbose=verbose,
    )
    return tcl_out


def _run_element_replay(case_data, config, case_root, uv, env, verbose):
    from element_replay import build_replay, check_replay

    model, targets = build_replay(case_data, config, case_root / "reference")
    replay_root = case_root / "generated" / "element_replay"
    ensure_clean_dir(replay_root)
    replay_input = replay_root / "case.json"
    replay_input.write_text(json.dumps(model), encoding="utf-8")
    run(
        [
            uv,
            "run",
            "python",
            str(SCRIPT_DIR / "run_strut_case.py"),
            "--input",
            str(replay_input),
            "--output",
            str(replay_root / "strut"),
        ],
        env=env,
        verbose=verbose,
    )
    metrics = check_replay(targets, replay_root / "strut")
    failures = []
    for name, (error, tolerance) in metrics.items():
        message = f"element replay {name}: normalized error {error:.6g} (limit {tolerance:.6g})"
        if verbose:
            print(message, flush=True)
        if error > tolerance:
            failures.append(message)
    if failures:
        raise SystemExit("\n".join(failures))


def main():
    with ExitStack() as cleanup:
        _run_case(cleanup)


def _remove_direct_tcl_mirror(case_root: Path) -> None:
    mirror_root = case_root / direct_tcl_support.CASE_MIRROR_PATH
    if mirror_root.exists():
        shutil.rmtree(mirror_root)


def _run_case(cleanup: ExitStack) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_input")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv executable not found on PATH; required to run harness.")

    case_input = Path(args.case_input).resolve()
    entry_tcl = None
    manifest_path = None
    hash_inputs = [
        case_input,
        SCRIPT_DIR / "opensees" / "opensees-linux-64.lock",
        Path(__file__),
        Path(direct_tcl_support.__file__),
        SCRIPT_DIR / "compare_case.py",
        SCRIPT_DIR / "json_to_tcl.py",
        SCRIPT_DIR / "run_opensees.sh",
    ]
    override = os.getenv("OPENSEES_BIN")
    local_opensees = repo_root / ".build" / "opensees-linux" / "OpenSees"
    if override:
        hash_inputs.append(Path(override))
    elif os.access(local_opensees, os.X_OK):
        hash_inputs.append(local_opensees)
    if case_input.suffix == ".json":
        if _is_direct_tcl_manifest(case_input):
            data = _load_direct_tcl_manifest(case_input)
            case_name = str(data.get("name") or case_input.parent.name)
            case_root = case_input.parent
            manifest_path = case_input
            entry_tcl = _resolve_entry_tcl_from_manifest(case_input, repo_root)
            hash_inputs.append(entry_tcl)
            is_tcl = True
        else:
            case_name, case_root, case_json = _resolve_json_case_root(
                repo_root, case_input
            )
            is_tcl = False
    elif case_input.suffix == ".tcl":
        canonical_case = _resolve_canonical_tcl_case(case_input, repo_root)
        if canonical_case is None:
            case_name = _slugify_tcl_path(case_input, repo_root)
            case_root = repo_root / "tests" / "validation" / case_name
        else:
            case_name, case_root, manifest_path = canonical_case
        entry_tcl = case_input
        is_tcl = True
    else:
        raise SystemExit(f"unsupported case input: {case_input}")

    if manifest_path is not None and manifest_path != case_input:
        hash_inputs.append(manifest_path)

    case_root.mkdir(parents=True, exist_ok=True)
    (case_root / "reference").mkdir(parents=True, exist_ok=True)
    (case_root / "strut").mkdir(parents=True, exist_ok=True)
    manifest_data = _load_direct_tcl_manifest(manifest_path) if manifest_path else {}
    runtime_entry_tcl = entry_tcl
    opensees_entry_tcl = entry_tcl
    replay_mode = None
    if is_tcl:
        assert entry_tcl is not None
        source_files = _resolve_direct_tcl_source_files(entry_tcl, manifest_path)
        cleanup.callback(_remove_direct_tcl_mirror, case_root)
        runtime_entry_tcl, runtime_hash_inputs = _prepare_direct_tcl_entry(
            entry_tcl, case_root, source_files, manifest_path=manifest_path
        )
        replay_mode = manifest_data.get("replay_tcl")
        if replay_mode not in {None, "domains", "live"}:
            raise SystemExit("replay_tcl must be domains or live")
        opensees_entry_tcl = _prepare_opensees_compat_entry(
            runtime_entry_tcl, replay_mode
        )
        hash_inputs.extend([*runtime_hash_inputs, opensees_entry_tcl])

    verbose = os.getenv("STRUT_VERBOSE") == "1"
    env = os.environ.copy()
    # Keep the BLAS kernel and reduction order consistent across parity runs.
    for name, value in _PARITY_BLAS_DEFAULTS.items():
        env.setdefault(name, value)
    case_data = None
    is_interactive_tcl = bool(replay_mode or manifest_data.get("interactive_tcl"))
    if is_tcl:
        tcl_out = opensees_entry_tcl
    else:
        tgt_json = case_root / f"{case_name}.json"
        if case_input != tgt_json:
            shutil.copy2(case_input, tgt_json)
        case_json = tgt_json
        if not _case_enabled(case_json) and os.getenv("STRUT_FORCE_CASE") != "1":
            return

        tcl_out = _emit_case_tcl(
            repo_root,
            uv,
            case_json,
            case_root / "generated" / "model.tcl",
            env,
            verbose,
        )
        case_data = json.loads(case_json.read_text(encoding="utf-8"))
        tcl_out = _prepare_opensees_compat_entry(tcl_out)
        hash_inputs.append(tcl_out)

    refresh_reference = os.getenv("STRUT_REFRESH_REFERENCE") == "1"
    ref_hash_file = case_root / "reference" / ".ref_hash"
    current_hash = _compute_combined_hash(hash_inputs, env)
    if not refresh_reference:
        stored_hash = (
            ref_hash_file.read_text().strip() if ref_hash_file.exists() else None
        )
        if stored_hash != current_hash:
            refresh_reference = True

    if refresh_reference:
        ensure_clean_dir(case_root / "reference")
        reference_env = env
        if manifest_data.get("reference_zero_fill"):
            # The bearing and concrete references read unwritten state. glibc
            # fills fresh allocations with the complement of perturb, except
            # for blocks served from the thread cache.
            reference_env = {
                **env,
                "MALLOC_PERTURB_": "255",
                "GLIBC_TUNABLES": "glibc.malloc.tcache_count=0:glibc.malloc.perturb=255",
            }
        run(
            [
                str(repo_root / "scripts" / "run_opensees.sh"),
                "--script",
                str(tcl_out),
                "--output",
                str(case_root / "reference"),
            ],
            env=reference_env,
            verbose=verbose,
        )

    ensure_clean_dir(case_root / "strut")
    if is_tcl:
        strut_cmd = [
            str(find_solver(repo_root, verbose=verbose).resolve()),
            "--interactive-tcl" if is_interactive_tcl else "--input-tcl",
            str(runtime_entry_tcl.resolve()),
            "--output",
            str((case_root / "strut").resolve()),
        ]
        if replay_mode:
            strut_cmd += ["--replay-mode", replay_mode]
        if not is_interactive_tcl:
            recorder_metadata = case_root / "generated" / "recorders.json"
            strut_cmd += ["--dump-recorders", str(recorder_metadata.resolve())]
    else:
        strut_cmd = [
            uv,
            "run",
            "python",
            str(repo_root / "scripts" / "run_strut_case.py"),
            "--input",
            str(case_json),
            "--output",
            str(case_root / "strut"),
        ]
    # Like OpenSees, Strut writes cwd-relative files (for example `print -file`)
    # into the working directory. Keep them in the case output, not the repo root.
    strut_env = _strut_parity_env(repo_root, case_root, env, cleanup)
    run(strut_cmd, env=strut_env, verbose=verbose, cwd=case_root / "strut")

    if is_tcl and is_interactive_tcl:
        # Tcl channels write beside the script. Keep declared comparison files
        # together with the solver's recorders before removing the script mirror.
        for name in (
            *manifest_data.get("compare_files", []),
            *manifest_data.get("compare_text_reports", []),
        ):
            source = runtime_entry_tcl.parent / name
            destination = case_root / "strut" / name
            if not destination.exists() and source.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
    elif is_tcl:
        case_data = _merge_direct_tcl_manifest_metadata(
            json.loads(recorder_metadata.read_text()), manifest_path
        )
        discard_grouped = os.getenv("STRUT_DISCARD_GROUPED_RAW") == "1"
        _normalize_reference_outputs(
            case_data, case_root / "strut", native=True, discard_grouped=discard_grouped
        )
        _normalize_reference_outputs(
            case_data,
            case_root / "reference",
            strut_dir=case_root / "strut",
            discard_grouped=discard_grouped,
        )
    ref_hash_file.write_text(current_hash + "\n", encoding="utf-8")

    replay_config = (
        manifest_data.get("element_replay")
        if is_tcl
        else case_data.get("element_replay")
    )
    if replay_config is not None:
        replay_model = {**case_data, **replay_config.get("model", {})}
        _run_element_replay(
            replay_model, replay_config, case_root, uv, strut_env, verbose
        )

    run(
        [
            uv,
            "run",
            "python",
            str(repo_root / "scripts" / "compare_case.py"),
            "--case-root",
            str(case_root),
            *(
                ["--input-tcl", str(runtime_entry_tcl)]
                if is_tcl
                else ["--case-json", str(case_json)]
            ),
        ],
        env=env,
        verbose=verbose,
    )


if __name__ == "__main__":
    main()
