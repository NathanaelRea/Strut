import json
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

# Each entry names the upstream direct-Tcl variant to defer and the case
# that must remain enabled. New cases run unless explicitly added here.
_PR_REPRESENTATIVES = {
    # The full free-vibration history adds over a million adaptive steps.
    "opensees_source_rocking_bc_full": "opensees_source_rocking_bc",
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
    status = str(data.get("status", "")).strip().lower()
    if data.get("expected_parity_error") or data.get("expected_reference_error"):
        return status != "benchmark"
    return data.get("enabled", True) and status not in {"todo", "benchmark"}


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
    include_source = os.getenv("STRUT_RUN_SOURCE_EXAMPLES", "1") == "1"
    for path in _case_paths():
        data = _load_case_data(path)
        if include_disabled:
            paths.append(path)
            continue
        if data.get("enabled", True):
            paths.append(path)
    for manifest in _direct_tcl_manifest_paths():
        data = _load_case_data(manifest)
        if data.get("source_example_opt_in") and not include_source:
            continue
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


def _selected_case_paths():
    raw = os.getenv("STRUT_PARITY_CASES")
    if not raw:
        paths = _enabled_case_paths()
        profile = os.getenv("STRUT_PARITY_PROFILE", "full")
        if profile not in {"full", "pr"}:
            raise ValueError("STRUT_PARITY_PROFILE must be 'full' or 'pr'")
        if profile == "pr" and os.getenv("STRUT_RUN_ALL_CASES") != "1":
            paths = _pr_case_paths(paths)
        return paths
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
    manifest = _load_case_data(case_path)
    raw_entry = manifest.get("entry_tcl")
    if not isinstance(raw_entry, str) or not raw_entry:
        return None
    entry = Path(raw_entry)
    if not entry.is_absolute():
        entry = _repo_root() / entry
    fixture_root = (_repo_root() / "tests" / "fixtures" / "opensees").resolve()
    examples_roots = (
        fixture_root / "OpenSeesSource/EXAMPLES",
        fixture_root / "upstream/OpenSeesSource/EXAMPLES",
    )
    if any(entry.is_relative_to(root) for root in examples_roots) and not manifest.get(
        "file_aliases"
    ):
        return entry.parent.relative_to(fixture_root).as_posix()
    try:
        return entry.resolve().parent.parent.relative_to(fixture_root).as_posix()
    except ValueError:
        return None


def _case_params():
    params = []
    for case_path in _selected_case_paths():
        bundle = _fixture_bundle(case_path)
        marks = [] if bundle is None else [pytest.mark.requires_pinned_fixtures(bundle)]
        if case_path.name == "direct_tcl_case.json" and case_path.exists():
            manifest = _load_case_data(case_path)
            if diagnostic := manifest.get("expected_parity_error") or manifest.get(
                "expected_reference_error"
            ):
                marks.append(
                    pytest.mark.xfail(
                        raises=ExpectedParityError,
                        strict=True,
                        reason=manifest.get("disabled_reason", diagnostic),
                    )
                )
        case_id = (
            case_path.parent.name if case_path.suffix == ".json" else case_path.stem
        )
        params.append(pytest.param(case_path, id=case_id, marks=marks))
    if not params:
        raise ValueError("no parity cases were collected")
    return params


class ExpectedParityError(AssertionError):
    pass


def _check_reference_rejection(case_path, manifest, work):
    from scripts.run_benchmarks import _opensees_binary
    from scripts.run_case import (
        _prepare_direct_tcl_entry,
        _prepare_opensees_compat_entry,
        _resolve_direct_tcl_source_files,
    )

    entry = _repo_root() / manifest["entry_tcl"]
    sources = _resolve_direct_tcl_source_files(entry, case_path)
    staged, _ = _prepare_direct_tcl_entry(entry, work, sources, manifest_path=case_path)
    compat = _prepare_opensees_compat_entry(staged)
    driver = compat.parent / "__strut_check_reference.tcl"
    driver.write_text(
        f"if {{[catch {{source {{{compat.name}}}}} message options]}} {{\n"
        "    puts stderr [dict get $options -errorinfo]\n    exit 1\n}\n"
        'puts "__STRUT_REFERENCE_COMPLETED__"\n'
    )
    # A source command using ~/ must not pick up a developer's local Tcl helpers.
    home = work / "home"
    home.mkdir()
    result = subprocess.run(
        [_opensees_binary(_repo_root()), driver.name],
        check=False,
        env={"OPENBLAS_CORETYPE": "Haswell", **os.environ, "HOME": str(home)},
        cwd=driver.parent,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=60,
    )
    completed = "__STRUT_REFERENCE_COMPLETED__" in result.stdout
    if result.returncode == 0 and completed:
        return  # Strict XPASS makes a newly accepted driver visible.
    diagnostic = manifest["expected_reference_error"]
    assert diagnostic in result.stdout, result.stdout
    raise ExpectedParityError(diagnostic)


@pytest.mark.parametrize("case_path", _case_params())
def test_parity_case(case_path: Path, tmp_path: Path):
    if not case_path.exists():
        pytest.fail(f"missing parity case: {case_path}")

    command = ["scripts/run_case.py", str(case_path)]
    env = {**os.environ, "STRUT_FORCE_CASE": "1"}
    if os.getenv("GITHUB_ACTIONS") == "true" and case_path.parent.name in {
        "opensees_example_total_stress_depend",
        "opensees_example_total_stress_depend_envelope",
    }:
        env["STRUT_DISCARD_GROUPED_RAW"] = "1"
    if case_path.name == "direct_tcl_case.json":
        manifest = _load_case_data(case_path)
        if manifest.get("expected_reference_error"):
            _check_reference_rejection(case_path, manifest, tmp_path)
            return
        diagnostic = manifest.get("expected_parity_error")
        if diagnostic:
            result = subprocess.run(
                command,
                check=False,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            # A later known mismatch must not hide a new first failure.
            failures = result.stdout.partition("PARITY FAILED\n")[2].splitlines()
            if (
                result.returncode == 1
                and failures[:1] == [diagnostic]
                and all(
                    line in failures
                    for line in manifest.get("additional_parity_errors", [])
                )
            ):
                raise ExpectedParityError(diagnostic)
            assert result.returncode == 0, result.stdout
            return

    try:
        # Collection has already applied the enabled filter. Explicitly selected
        # and --all cases must run even when their manifest is disabled.
        subprocess.check_call(command, env=env)
    except subprocess.CalledProcessError as exc:
        pytest.fail(f"parity failed for {case_path.name} (exit {exc.returncode})")

    case_name = case_path.parent.name
    if case_name == "opensees_example_ex3_canti2d_analyze_dynamic_eq_uniform":
        # Seed 1 exposes a one-ulp damping change when ARPACK is missing.
        with TemporaryDirectory(dir=case_path.parent / "generated") as work:
            subprocess.run(
                [
                    "uv",
                    "run",
                    str(_repo_root() / "scripts/sweep_synthetic_parity.py"),
                    case_name,
                    "--model",
                    "continuous",
                    "--seeds",
                    "1",
                    "--work-dir",
                    work,
                ],
                env=env,
                check=True,
            )
    if (
        case_path.name == "direct_tcl_case.json"
        and case_name.startswith(("opensees_example_ex7_", "opensees_example_ex8_"))
        and "_analyze_" in case_name
    ):
        manifest = _load_case_data(case_path)
        if not (manifest.get("replay_tcl") or manifest.get("interactive_tcl")):
            _check_live_frame_example(case_path, tmp_path)


def _check_live_frame_example(case_path: Path, work: Path):
    from scripts.ab_compare import _resolved_input
    from scripts.compare_case import _compare_output_dirs
    from scripts.run_case import (
        _PARITY_BLAS_DEFAULTS,
        _merge_direct_tcl_manifest_metadata,
        _normalize_reference_outputs,
        _strut_parity_env,
    )
    from scripts.solver_runner import find_solver

    # Reuse the batch comparison's typed recorder metadata and normalized
    # reference histories, including its grouping of related response columns.
    case_dir = case_path.parent
    data = _merge_direct_tcl_manifest_metadata(
        _load_case_data(case_dir / "generated/recorders.json"), case_path
    )
    _, (_, entry) = _resolved_input(case_path, work)
    repo_root = _repo_root()
    solver = find_solver(repo_root)
    modes = [("live", ["--interactive-tcl"])]
    if (
        case_dir.name
        == "opensees_example_ex8_genericframe3d_analyze_dynamic_sine_uniform"
    ):
        modes.append(("positional", []))
    with ExitStack() as cleanup:
        env = _strut_parity_env(
            repo_root, work, {**_PARITY_BLAS_DEFAULTS, **os.environ}, cleanup
        )
        for mode, flags in modes:
            output = work / mode
            output.mkdir()
            subprocess.run(
                [solver, *flags, entry, "--output", output],
                cwd=output,
                env=env,
                check=True,
            )
            _normalize_reference_outputs(data, output, native=True)
            failures = _compare_output_dirs(data, case_dir / "reference", output)
            assert not failures, "\n".join([f"{case_dir.name} ({mode})", *failures])


@pytest.mark.requires_pinned_fixtures(
    "OpenSeesExamplesAdvanced/opensees_example_8_generic_3d_frame_nstory_nbayx_nbayz_reinforced_concrete_section_steel_w_section"
)
def test_ex8_pushover_node_history_is_independent_of_element_recorders(tmp_path):
    from scripts.ab_compare import _resolved_input
    from scripts.solver_runner import find_solver

    repo = _repo_root()
    case = (
        repo
        / "tests/validation/opensees_example_ex8_genericframe3d_analyze_static_push"
        / "direct_tcl_case.json"
    )
    _, args = _resolved_input(case, tmp_path)
    build_script = Path(args[1]).with_name("Ex8.genericFrame3D.build.RCsec.tcl")
    solver = find_solver(repo)
    with_recorders = tmp_path / "with"
    without_recorders = tmp_path / "without"
    subprocess.run([solver, *args, "--output", with_recorders], check=True)

    lines = build_script.read_text().splitlines(keepends=True)
    build_script.write_text(
        "".join(
            line for line in lines if not line.lstrip().startswith("recorder Element ")
        )
    )
    subprocess.run([solver, *args, "--output", without_recorders], check=True)

    for name in ("DFree.out", "DBase.out", "RBase.out"):
        recorded = next(with_recorders.rglob(name)).read_bytes()
        unrecorded = next(without_recorders.rglob(name)).read_bytes()
        assert recorded == unrecorded, name
    assert list(with_recorders.rglob("Fel1.out"))
    assert not list(without_recorders.rglob("Fel1.out"))
