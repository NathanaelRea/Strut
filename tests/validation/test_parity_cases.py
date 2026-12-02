import json
import os
import subprocess
from pathlib import Path

import pytest


# Each entry names the upstream direct-Tcl variant to defer and the case
# that must remain enabled. New cases run unless explicitly added here.
_PR_REPRESENTATIVES = {
    # Both run the Chopra SDOF forced-vibration and earthquake histories.
    "gallery_validation_basic_test_sdof": "opensees_source_verification_sdof_transient",
    # Both use staged PIMY quad columns, a Viscous base dashpot and sampled
    # transient recorders. Keep the layered column with distinct material tags.
    "opensees_example_total_stress_single": "opensees_example_total_stress_independ",
    # Keep each excitation type, with both RC fiber frame builders represented.
    "opensees_example_ex7_frame3d_analyze_dynamic_eq_uniform": (
        "opensees_example_ex8_genericframe3d_analyze_dynamic_eq_uniform"
    ),
    "opensees_example_ex7_frame3d_analyze_dynamic_eq_multiplesupport": (
        "opensees_example_ex8_genericframe3d_analyze_dynamic_eq_multiplesupport"
    ),
    "opensees_example_ex8_genericframe3d_analyze_dynamic_eq_bidirect": (
        "opensees_example_ex7_frame3d_analyze_dynamic_eq_bidirect"
    ),
    "opensees_example_ex8_genericframe3d_analyze_dynamic_sine_multiplesupport": (
        "opensees_example_ex7_frame3d_analyze_dynamic_sine_multiplesupport"
    ),
    # Both use displacement control after gravity on rigid-diaphragm RC fiber
    # frames with response comparison; Ex7 takes fewer pushover steps.
    "opensees_example_ex8_genericframe3d_analyze_static_push": (
        "opensees_example_ex7_frame3d_analyze_static_push"
    ),
    # Gallery copies of the same source examples, or duplicate manifests.
    "gallery_corotational02_05_test05_force_linear02": (
        "gallery_corotational02_05_test05_force_linear"
    ),
    "gallery_newmarkfamily_test_mdof": "gallery_validation_basic_test_mdof",
    "gallery_newmarkfamily_test_newmark": "gallery_validation_basic_test_newmark",
    "gallery_en_benchmarks_frame_0004_test_3d": "gallery_validation_frame_legacy_aisc25_3d",
    "gallery_validation_elements_quad3d": "opensees_source_quad_3d",
    "opensees_source_patchtri31p": "gallery_validation_elements_tri31_patch",
    "opensees_source_rc_frame_3": "gallery_concrete2x2x2d_rcframe3",
    "gallery_validation_frame_legacy_test_eigenframe": "opensees_source_verification_eigen_frame",
    # The source example also sweeps eigensolvers after the element sweep.
    "gallery_validation_frame_legacy_eigenframe_extra": (
        "opensees_source_verification_eigen_frame_extra"
    ),
    "opensees_example_ex9_moment_curvature_2d": "opensees_example_ex9_analyze_moment_curvature_2d",
    "opensees_example_ex9a_build_uniaxialsection2d": "opensees_example_ex9_analyze_moment_curvature_2d",
    "opensees_example_ex9a_build_uniaxialsection3d": "opensees_example_ex9_analyze_momentcurvature3d",
    # The ShellDKGT roof variants differ in mesh refinement and load weights.
    "gallery_validation_shell_roof_4x4": "gallery_validation_shell_roof2x2",
    # One mesh per shell formulation in the PinchedCylinder.tcl sweep. The
    # 16x16 cases retain the same sparse static analysis and boundary sets.
    "opensees_source_verification_pinched_cylinder": (
        "opensees_source_verification_pinched_cylinder_mitc4_16"
    ),
    **{
        f"opensees_source_verification_pinched_cylinder_{element}_{mesh}": (
            f"opensees_source_verification_pinched_cylinder_{element}_16"
        )
        for element, meshes in (
            ("dkgq", (4, 32)),
            ("mitc4", (32,)),
            ("nldkgq", (4, 32)),
        )
        for mesh in meshes
    },
}

# Rounded pytest call times from CI run 46929439026. These weights affect
# shard placement only. Every unmeasured case is assigned a default weight.
_SLOW_CASE_SECONDS = {
    "gallery_validation_basic_test_sdof": 76,
    "opensees_source_verification_sdof_transient": 75,
    "opensees_example_total_stress_single": 74,
    "opensees_example_total_stress_independ": 72,
    "opensees_source_dynamic_shell": 60,
    "opensees_example_ex8_genericframe3d_analyze_static_push": 57,
    "opensees_example_ex8_genericframe3d_analyze_dynamic_sine_uniform": 45,
    "opensees_example_mrf_dynamic_concentrated": 31,
    "opensees_source_arc_length_02": 23,
    "opensees_example_ex7_frame3d_analyze_dynamic_eq_bidirect": 19,
    "opensees_example_ex7_frame3d_analyze_dynamic_eq_uniform": 18,
    "opensees_example_ex8_genericframe3d_analyze_dynamic_eq_bidirect": 17,
    "opensees_example_ex8_genericframe3d_analyze_dynamic_eq_uniform": 16,
    "opensees_example_ex7_frame3d_analyze_dynamic_eq_multiplesupport": 14,
    "opensees_example_ex7_frame3d_analyze_dynamic_sine_multiplesupport": 14,
}


def _repo_root():
    return Path(__file__).resolve().parents[2]


def _validation_root():
    return Path(__file__).resolve().parent


def _load_case_data(path: Path):
    return json.loads(path.read_text())


def _case_paths():
    base = _validation_root()
    paths = []
    for path in sorted(base.glob("*/*.json")):
        data = _load_case_data(path)
        if not isinstance(data, dict):
            continue
        if "model" not in data or "nodes" not in data:
            continue
        paths.append(path)
    return paths


def _direct_tcl_manifest_paths():
    return sorted(_validation_root().glob("*/direct_tcl_case.json"))


def _include_direct_tcl_manifest_by_default(data: dict) -> bool:
    if not data.get("enabled", True):
        return False
    status = str(data.get("status", "")).strip().lower()
    return status not in {"todo", "benchmark"}


def _resolve_named_case_path(name: str):
    case_dir = _validation_root() / name
    case_json = case_dir / f"{name}.json"
    if case_json.exists():
        return case_json
    direct_manifest = case_dir / "direct_tcl_case.json"
    if direct_manifest.exists():
        return direct_manifest
    return case_json


def _enabled_case_paths():
    paths = []
    include_disabled = os.getenv("STRUT_RUN_ALL_CASES") == "1"
    for path in _case_paths():
        data = _load_case_data(path)
        if include_disabled:
            paths.append(path)
            continue
        if data.get("enabled", True):
            paths.append(path)
    for manifest in _direct_tcl_manifest_paths():
        data = _load_case_data(manifest)
        if include_disabled or _include_direct_tcl_manifest_by_default(data):
            paths.append(manifest)
    return paths


def _pr_case_paths(paths: list[Path]) -> list[Path]:
    direct_ids = {
        path.parent.name for path in paths if path.name == "direct_tcl_case.json"
    }
    deferred = {
        case_id
        for case_id, representative in _PR_REPRESENTATIVES.items()
        if representative in direct_ids
    }
    return [
        path
        for path in paths
        if path.name != "direct_tcl_case.json" or path.parent.name not in deferred
    ]


def _case_weight(path: Path) -> int:
    return _SLOW_CASE_SECONDS.get(path.parent.name, 1)


def _shard_case_paths(paths: list[Path], shard: str) -> list[Path]:
    try:
        index, count = map(int, shard.split("/"))
    except ValueError as exc:
        raise ValueError("STRUT_PARITY_SHARD must be a one-based index/count") from exc
    if not 1 <= index <= count <= len(paths):
        raise ValueError("STRUT_PARITY_SHARD must satisfy 1 <= index <= count <= cases")

    # Assign the longest cases first. Break equal totals by shard number and
    # equal weights by original collection order.
    totals = [0] * count
    selected = []
    for path in sorted(paths, key=_case_weight, reverse=True):
        lightest = min(range(count), key=totals.__getitem__)
        totals[lightest] += _case_weight(path)
        if lightest == index - 1:
            selected.append(path)
    return selected


def _selected_case_paths():
    raw = os.getenv("STRUT_PARITY_CASES")
    if not raw:
        paths = _enabled_case_paths()
        profile = os.getenv("STRUT_PARITY_PROFILE", "full")
        if profile not in {"full", "pr"}:
            raise ValueError("STRUT_PARITY_PROFILE must be 'full' or 'pr'")
        if profile == "pr" and os.getenv("STRUT_RUN_ALL_CASES") != "1":
            paths = _pr_case_paths(paths)
        shard = os.getenv("STRUT_PARITY_SHARD")
        return _shard_case_paths(paths, shard) if shard else paths
    repo_root = _repo_root()
    items = [item.strip() for item in raw.split(",") if item.strip()]
    selected = []
    for item in items:
        path = Path(item)
        if path.exists():
            selected.append(path)
        elif item.endswith(".tcl"):
            selected.append((repo_root / item).resolve())
        else:
            selected.append(_resolve_named_case_path(item))
    if not selected:
        raise ValueError("STRUT_PARITY_CASES selected no parity cases")
    return list(dict.fromkeys(path.resolve() for path in selected))


def _fixture_bundle(case_path: Path):
    """The fixture bundle a direct-Tcl case mirrors, relative to the fixture root.

    The harness copies the entry script's parent directory, so every pinned
    download under it (ground motions, the mega-tall model) is an input.
    """
    if case_path.name != "direct_tcl_case.json" or not case_path.exists():
        return None
    raw_entry = _load_case_data(case_path).get("entry_tcl")
    if not isinstance(raw_entry, str) or not raw_entry:
        return None
    entry = Path(raw_entry)
    if not entry.is_absolute():
        entry = _repo_root() / entry
    fixture_root = (_repo_root() / "tests" / "fixtures" / "opensees").resolve()
    try:
        return entry.resolve().parent.parent.relative_to(fixture_root).as_posix()
    except ValueError:
        return None


def _case_params():
    params = []
    for case_path in _selected_case_paths():
        bundle = _fixture_bundle(case_path)
        marks = [] if bundle is None else [pytest.mark.requires_pinned_fixtures(bundle)]
        case_id = (
            case_path.parent.name if case_path.suffix == ".json" else case_path.stem
        )
        params.append(pytest.param(case_path, id=case_id, marks=marks))
    if not params:
        raise ValueError("no parity cases were collected")
    return params


@pytest.mark.parametrize("case_path", _case_params())
def test_parity_case(case_path: Path):
    if not case_path.exists():
        pytest.fail(f"missing parity case: {case_path}")

    try:
        # Collection has already applied the enabled filter. Explicitly selected
        # and --all cases must run even when their manifest is disabled.
        subprocess.check_call(
            ["scripts/run_case.py", str(case_path)],
            env={**os.environ, "STRUT_FORCE_CASE": "1"},
        )
    except subprocess.CalledProcessError as exc:
        pytest.fail(f"parity failed for {case_path.name} (exit {exc.returncode})")
