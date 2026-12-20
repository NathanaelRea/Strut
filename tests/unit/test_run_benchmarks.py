import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_BENCHMARKS_PATH = REPO_ROOT / "scripts" / "run_benchmarks.py"
COMPARE_CASE_PATH = REPO_ROOT / "scripts" / "compare_case.py"


def _load_run_benchmarks_module():
    module_name = "strut_run_benchmarks_test_module"
    spec = importlib.util.spec_from_file_location(module_name, RUN_BENCHMARKS_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


run_benchmarks = _load_run_benchmarks_module()
import run_case


def _load_compare_case_module():
    module_name = "strut_compare_case_test_module"
    spec = importlib.util.spec_from_file_location(module_name, COMPARE_CASE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


compare_case = _load_compare_case_module()


def test_upstream_examples_inventory_and_benchmark_suite():
    inventory = json.loads(
        (REPO_ROOT / "tests/fixtures/opensees/source_examples.json").read_text()
    )
    # git ls-tree -r --name-only e091a6a224:EXAMPLES | LC_ALL=C sort | sha256sum
    paths = "".join(f"{path}\n" for path in sorted(inventory))
    assert hashlib.sha256(paths.encode()).hexdigest() == (
        "30d34c0374b81319dfc2c89a9c17a1ff5f2eca2b8fb753725a44fe74240153cc"
    ), "The catalog must account for every file in the pinned upstream EXAMPLES tree"
    mapped = set()
    for path, value in inventory.items():
        if isinstance(value, str):
            assert value.strip(), path
        else:
            assert isinstance(value, list) and value, path
            mapped.update(name for name in value if not name.startswith("source_"))
    suite = run_benchmarks.expand_case_patterns(
        REPO_ROOT / "tests/validation",
        run_benchmarks.BENCHMARK_SUITES["opensees_source"],
    )
    assert {case.name for case in suite} == mapped
    default_cases = {
        case.name
        for case in run_benchmarks.discover_default_cases(
            REPO_ROOT / "tests/validation"
        )
    }
    assert "opensees_source_truss1" in default_cases
    assert "opensees_source_native_example1_truss" not in default_cases
    for case in suite:
        data = json.loads(case.metadata_path.read_text())
        if data.get("entry_tcl", "").startswith(
            "tests/fixtures/opensees/upstream/OpenSeesSource/EXAMPLES/"
        ):
            assert data.get("source_example_opt_in"), case.name
            assert case.name not in default_cases
        if not data.get("enabled", True):
            assert data.get("disabled_reason"), case.name
        assert not (
            data.get("reference_runnable") and data.get("expected_reference_error")
        ), case.name


def _write_case(path: Path, enabled=True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "enabled": enabled,
                "model": {"ndm": 2, "ndf": 3},
                "nodes": [],
                "elements": [],
                "recorders": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _write_direct_tcl_case(
    path: Path,
    entry_tcl: Path,
    enabled=True,
    benchmark_size=None,
    source_files=None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": path.parent.name,
        "entry_tcl": str(entry_tcl.resolve()),
        "enabled": enabled,
    }
    if benchmark_size is not None:
        payload["benchmark_size"] = benchmark_size
    if source_files is not None:
        payload["source_files"] = list(source_files)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def test_load_case_enabled_uses_enabled_flag_only(tmp_path: Path):
    bench_case = tmp_path / "bench.json"
    normal_disabled_case = tmp_path / "disabled.json"
    enabled_bench_case = tmp_path / "enabled_bench.json"
    _write_case(bench_case, enabled=False)
    _write_case(normal_disabled_case, enabled=False)
    _write_case(enabled_bench_case, enabled=True)

    assert run_benchmarks.load_case_enabled(bench_case) is False
    assert run_benchmarks.load_case_enabled(normal_disabled_case) is False
    assert run_benchmarks.load_case_enabled(enabled_bench_case) is True


def test_discover_default_cases_includes_all_cases_before_enabled_filter(
    monkeypatch, tmp_path: Path
):
    validation_root = tmp_path / "validation"
    _write_case(
        validation_root / "elastic_enabled_case" / "elastic_enabled_case.json",
        enabled=True,
    )
    _write_case(
        validation_root / "bench_case" / "bench_case.json",
        enabled=False,
    )
    _write_case(
        validation_root / "disabled_case" / "disabled_case.json",
        enabled=False,
    )

    monkeypatch.delenv("STRUT_RUN_ALL_CASES", raising=False)
    case_names = [
        case.name for case in run_benchmarks.discover_default_cases(validation_root)
    ]
    assert case_names == ["bench_case", "disabled_case", "elastic_enabled_case"]


def test_discover_default_cases_includes_enabled_direct_tcl_case(tmp_path: Path):
    validation_root = tmp_path / "validation"
    entry_tcl = tmp_path / "examples" / "ElasticExample.tcl"
    entry_tcl.parent.mkdir(parents=True, exist_ok=True)
    entry_tcl.write_text("puts ok\n", encoding="utf-8")
    _write_direct_tcl_case(
        validation_root
        / "opensees_example_2d_elastic_cantileaver_column"
        / "direct_tcl_case.json",
        entry_tcl=entry_tcl,
        enabled=True,
    )

    cases = run_benchmarks.discover_default_cases(validation_root)

    assert [case.name for case in cases] == [
        "opensees_example_2d_elastic_cantileaver_column"
    ]
    assert cases[0].tcl_path == entry_tcl.resolve()
    assert cases[0].json_path is None


def test_discover_default_cases_skips_opt_in_cases(tmp_path: Path, capsys):
    slow_tcl = tmp_path / "slow_tcl" / "direct_tcl_case.json"
    _write_direct_tcl_case(slow_tcl, entry_tcl=tmp_path / "model.tcl")
    data = json.loads(slow_tcl.read_text())
    data["benchmark_opt_in"] = "too slow"
    slow_tcl.write_text(json.dumps(data))
    slow_json = tmp_path / "slow_json" / "slow_json.json"
    _write_case(slow_json)
    data = json.loads(slow_json.read_text())
    data["benchmark_opt_in"] = "too slow"
    slow_json.write_text(json.dumps(data))
    # A large size alone does not leave the default run.
    _write_direct_tcl_case(
        tmp_path / "large" / "direct_tcl_case.json",
        entry_tcl=tmp_path / "model.tcl",
        benchmark_size="large",
    )

    cases = run_benchmarks.discover_default_cases(tmp_path)
    assert [case.name for case in cases] == ["large"]
    assert capsys.readouterr().out.splitlines() == [
        f"Skipping {name}: too slow (use --include-opt-in or --cases)"
        for name in ("slow_json", "slow_tcl")
    ]

    args = run_benchmarks.build_argument_parser().parse_args(["--include-opt-in"])
    cases = run_benchmarks.discover_default_cases(
        tmp_path, include_opt_in=args.include_opt_in
    )
    assert [case.name for case in cases] == ["large", "slow_json", "slow_tcl"]
    assert capsys.readouterr().out == ""
    assert run_benchmarks.resolve_case_from_path(slow_json).name == "slow_json"
    assert (
        run_benchmarks.resolve_case_from_name(tmp_path, "slow_tcl").name == "slow_tcl"
    )


def test_discover_default_cases_ignores_non_case_json(tmp_path: Path):
    validation_root = tmp_path / "validation"
    case_dir = validation_root / "elastic_real_case"
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "elastic_real_case.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "enabled": True,
                "model": {"ndm": 2, "ndf": 3},
                "nodes": [],
                "elements": [],
                "recorders": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    artifact_dir = validation_root / "phase_times_us"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "phase_times_us.json").write_text(
        json.dumps({"analysis_us": 123.0}) + "\n",
        encoding="utf-8",
    )

    case_names = [
        case.name for case in run_benchmarks.discover_default_cases(validation_root)
    ]
    assert case_names == ["elastic_real_case"]


def test_discover_all_cases_includes_disabled_cases(tmp_path: Path):
    validation_root = tmp_path / "validation"
    _write_case(
        validation_root / "enabled_case" / "enabled_case.json",
        enabled=True,
    )
    _write_case(
        validation_root / "disabled_case" / "disabled_case.json",
        enabled=False,
    )
    _write_case(
        validation_root / "bench_case" / "bench_case.json",
        enabled=False,
    )

    case_names = [
        case.name for case in run_benchmarks.discover_all_cases(validation_root)
    ]
    assert case_names == ["bench_case", "disabled_case", "enabled_case"]


def test_discover_all_cases_includes_direct_tcl_cases(tmp_path: Path):
    validation_root = tmp_path / "validation"
    entry_tcl = tmp_path / "examples" / "Ex1a.Canti2D.EQ.modif.tcl"
    entry_tcl.parent.mkdir(parents=True, exist_ok=True)
    entry_tcl.write_text("puts ok\n", encoding="utf-8")
    _write_direct_tcl_case(
        validation_root / "direct_case" / "direct_tcl_case.json",
        entry_tcl=entry_tcl,
        enabled=False,
    )

    cases = run_benchmarks.discover_all_cases(validation_root)

    assert [case.name for case in cases] == ["direct_case"]
    assert cases[0].tcl_path == entry_tcl.resolve()


def test_resolve_engine_mode_defaults_to_both_without_mp():
    assert run_benchmarks._resolve_engine_mode(None, False, env={}) == "both"


def test_resolve_engine_mode_defaults_to_all_with_mp():
    assert run_benchmarks._resolve_engine_mode(None, True, env={}) == "all"


def test_resolve_engine_mode_uses_env_when_engine_unspecified():
    assert (
        run_benchmarks._resolve_engine_mode(
            None, False, env={"STRUT_BENCH_ENGINE": "strut"}
        )
        == "strut"
    )


def test_resolve_engine_mode_prefers_explicit_engine_over_mp_and_env():
    assert (
        run_benchmarks._resolve_engine_mode(
            "openseesmp", False, env={"STRUT_BENCH_ENGINE": "both"}
        )
        == "openseesmp"
    )


def test_build_argument_parser_treats_bare_cases_as_interactive():
    parser = run_benchmarks.build_argument_parser()

    args = parser.parse_args(["--cases"])

    assert args.cases == [run_benchmarks.INTERACTIVE_CASE_SENTINEL]


def test_compute_only_is_opt_in():
    parser = run_benchmarks.build_argument_parser()
    assert parser.parse_args([]).compute_only is False
    assert parser.parse_args(["--compute-only"]).compute_only is True


def test_select_case_with_fzf_returns_selected_case_name(monkeypatch, tmp_path: Path):
    validation_root = tmp_path / "validation"
    selected_case = run_benchmarks.CaseSpec(
        name="alpha_case",
        json_path=validation_root / "alpha_case" / "alpha_case.json",
        metadata_path=validation_root / "alpha_case" / "alpha_case.json",
    )
    call = {}

    monkeypatch.setattr(run_benchmarks.shutil, "which", lambda name: "/usr/bin/fzf")
    monkeypatch.setattr(
        run_benchmarks,
        "_interactive_case_options",
        lambda root, include_disabled: [("alpha_case", selected_case)],
    )
    monkeypatch.setattr(
        run_benchmarks.Path, "open", lambda self, *args, **kwargs: io.StringIO()
    )

    class FakePopen:
        returncode = 0

        def __init__(self, *args, **kwargs):
            call["kwargs"] = kwargs

        def communicate(self, text):
            call["input"] = text
            return ("alpha_case\n", "")

    def fake_popen(*args, **kwargs):
        call["kwargs"] = kwargs
        return FakePopen(*args, **kwargs)

    monkeypatch.setattr(run_benchmarks.subprocess, "Popen", fake_popen)

    selected = run_benchmarks._select_case_with_fzf(
        validation_root, include_disabled=False
    )

    assert selected == "alpha_case"
    assert call["kwargs"]["stdin"] == run_benchmarks.subprocess.PIPE
    assert call["kwargs"]["stdout"] == run_benchmarks.subprocess.PIPE
    assert call["kwargs"]["stderr"] is not None
    assert call["input"] == "alpha_case\n"


def test_resolve_case_args_expands_interactive_sentinel(monkeypatch, tmp_path: Path):
    validation_root = tmp_path / "validation"
    monkeypatch.setattr(
        run_benchmarks,
        "_select_case_with_fzf",
        lambda root, include_disabled: "picked_case",
    )

    resolved = run_benchmarks._resolve_case_args(
        [run_benchmarks.INTERACTIVE_CASE_SENTINEL, "explicit_case"],
        validation_root,
        include_disabled=True,
    )

    assert resolved == ["picked_case", "explicit_case"]


def test_expand_case_patterns_deduplicates_and_sorts(tmp_path: Path):
    validation_root = tmp_path / "validation"
    _write_case(validation_root / "beta_case" / "beta_case.json")
    _write_case(validation_root / "alpha_case" / "alpha_case.json")

    cases = run_benchmarks.expand_case_patterns(
        validation_root, ["*case", "alpha_case"]
    )
    assert [case.name for case in cases] == ["alpha_case", "beta_case"]


def test_resolve_case_from_name_supports_direct_tcl_manifest(tmp_path: Path):
    validation_root = tmp_path / "validation"
    entry_tcl = tmp_path / "examples" / "case.tcl"
    entry_tcl.parent.mkdir(parents=True, exist_ok=True)
    entry_tcl.write_text("puts ok\n", encoding="utf-8")
    manifest = validation_root / "direct_case" / "direct_tcl_case.json"
    _write_direct_tcl_case(manifest, entry_tcl=entry_tcl, benchmark_size="medium")

    case = run_benchmarks.resolve_case_from_name(validation_root, "direct_case")

    assert case is not None
    assert case.name == "direct_case"
    assert case.tcl_path == entry_tcl.resolve()
    assert case.benchmark_size == "medium"


def test_direct_tcl_case_spec_reads_benchmark_skip_reason(tmp_path: Path):
    entry_tcl = tmp_path / "case.tcl"
    entry_tcl.write_text("puts ok\n", encoding="utf-8")
    manifest = tmp_path / "direct_case" / "direct_tcl_case.json"
    _write_direct_tcl_case(manifest, entry_tcl=entry_tcl)
    assert run_benchmarks._direct_tcl_case_spec(manifest).benchmark_skip is None

    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["benchmark_skip"] = "OpenSees stops early"
    manifest.write_text(json.dumps(data) + "\n", encoding="utf-8")

    case = run_benchmarks._direct_tcl_case_spec(manifest)
    assert case.benchmark_skip == "OpenSees stops early"


def test_opt_full_suite_includes_new_ex9_direct_tcl_benchmarks():
    suite = run_benchmarks.BENCHMARK_SUITES["opt_full_v1"]

    assert "opensees_example_ex9_moment_curvature_2d" in suite
    assert "opensees_example_ex9_analyze_moment_curvature_2d" in suite


def test_strut_slower_than_opensees_lines_only_reports_slower_cases():
    lines = run_benchmarks._strut_slower_than_opensees_lines(
        [
            {
                "name": "faster_case",
                "opensees": {"median_s": 0.0002},
                "strut": {"median_s": 0.0001},
            },
            {
                "name": "slower_case",
                "opensees": {"median_s": 0.00012, "analysis_us": 9999},
                "strut": {"median_s": 0.00015},
            },
            {
                "name": "tie_case",
                "opensees": {"median_s": 5e-05},
                "strut": {"median_s": 5e-05},
            },
        ]
    )

    assert lines == [
        "Strut slower than OpenSees (median wall time):",
        "- slower_case: strut=0.000150 s opensees=0.000120 s (x1.2 slower)",
    ]


def test_write_solver_input_json_round_trips(tmp_path: Path):
    payload = {"model": {"ndm": 2, "ndf": 3}, "recorders": []}
    out_path = tmp_path / "solver.json"

    result = run_benchmarks._write_solver_input_json(payload, out_path)

    assert result == out_path
    assert out_path.exists()
    assert json.loads(out_path.read_text(encoding="utf-8")) == payload


def test_default_strut_solver_path_switches_with_profile_flag(tmp_path: Path):
    assert run_benchmarks.default_strut_solver_path(tmp_path, profile=False) == (
        tmp_path / "build" / "strut" / "strut"
    )
    assert run_benchmarks.default_strut_solver_path(tmp_path, profile=True) == (
        tmp_path / "build" / "strut" / "strut_profile"
    )


def test_ensure_strut_solver_builds_profile_binary_without_overwriting_default(
    monkeypatch, tmp_path: Path
):
    calls = []

    def fake_run(cmd, env=None, verbose=False):
        calls.append((cmd, dict(env) if env is not None else None, verbose))

    monkeypatch.setattr(run_benchmarks.shutil, "which", lambda name: "/usr/bin/uv")
    monkeypatch.setattr(run_benchmarks, "run", fake_run)
    monkeypatch.setattr(run_benchmarks, "log", lambda *args, **kwargs: None)
    monkeypatch.delenv("STRUT_MOJO_BIN", raising=False)

    solver_path = run_benchmarks.ensure_strut_solver(
        tmp_path, verbose=True, profile=True
    )

    assert solver_path == tmp_path / "build" / "strut" / "strut_profile"
    assert calls[0][0] == [
        "/usr/bin/uv",
        "run",
        "python",
        str(tmp_path / "scripts" / "build_mojo_solver.py"),
    ]
    assert calls[0][1] is not None
    assert calls[0][1]["STRUT_PROFILE"] == "1"
    assert calls[0][2] is True


def test_prepare_benchmark_case_mirror_shared_parent_assets(tmp_path: Path):
    bundle_root = tmp_path / "OpenSeesExamplesAdvanced"
    script_dir = bundle_root / "example"
    script_dir.mkdir(parents=True, exist_ok=True)
    entry_tcl = script_dir / "Ex1.Canti2D.EQ.tcl"
    entry_tcl.write_text("puts ok\n", encoding="utf-8")
    (script_dir / "ReadSMDFile.tcl").write_text("puts reader\n", encoding="utf-8")
    (bundle_root / "BM68elc.acc").write_text("0.0\n", encoding="utf-8")
    gmfiles = bundle_root / "GMfiles"
    gmfiles.mkdir()
    (gmfiles / "gm.dat").write_text("1.0\n", encoding="utf-8")
    sibling_example = bundle_root / "other_example"
    sibling_example.mkdir()
    (sibling_example / "other.tcl").write_text('puts "other"\n', encoding="utf-8")

    manifest = tmp_path / "validation" / "direct_case" / "direct_tcl_case.json"
    _write_direct_tcl_case(manifest, entry_tcl=entry_tcl)
    case = run_benchmarks._direct_tcl_case_spec(manifest)
    entry = run_benchmarks._prepare_benchmark_case(
        case, tmp_path, tmp_path / "results", {}, False, reference=True, strut=False
    )
    timed_wrapper = Path(entry["tcl"])

    mirrored_script_dir = timed_wrapper.parent
    assert (mirrored_script_dir / "BM68elc.acc").read_text(encoding="utf-8") == "0.0\n"
    assert (mirrored_script_dir / "GMfiles" / "gm.dat").read_text(
        encoding="utf-8"
    ) == "1.0\n"
    assert (mirrored_script_dir / "ReadSMDfile.tcl").read_text(
        encoding="utf-8"
    ) == "puts reader\n"
    assert not (mirrored_script_dir / "other_example").exists()


def test_prepare_benchmark_case_use_manifest_source_files_order(
    tmp_path: Path,
):
    bundle_root = tmp_path / "OpenSeesExamplesAdvanced"
    script_dir = bundle_root / "example"
    script_dir.mkdir(parents=True, exist_ok=True)
    analyze = script_dir / "Ex3.Canti2D.analyze.Dynamic.EQ.Uniform.tcl"
    analyze.write_text("puts analyze\n", encoding="utf-8")
    elastic = script_dir / "Ex3.Canti2D.build.ElasticElement.tcl"
    elastic.write_text("puts elastic\n", encoding="utf-8")
    inelastic = script_dir / "Ex3.Canti2D.build.InelasticSection.tcl"
    inelastic.write_text("puts inelastic\n", encoding="utf-8")
    fiber = script_dir / "Ex3.Canti2D.build.InelasticFiberSection.tcl"
    fiber.write_text("puts fiber\n", encoding="utf-8")

    manifest = tmp_path / "validation" / "direct_case" / "direct_tcl_case.json"
    _write_direct_tcl_case(
        manifest,
        entry_tcl=analyze,
        source_files=[
            "Ex3.Canti2D.build.InelasticFiberSection.tcl",
            "Ex3.Canti2D.analyze.Dynamic.EQ.Uniform.tcl",
        ],
    )
    case = run_benchmarks._direct_tcl_case_spec(manifest)
    entry = run_benchmarks._prepare_benchmark_case(
        case, tmp_path, tmp_path / "results", {}, False, reference=True, strut=False
    )
    timed_wrapper = Path(entry["tcl"])

    mirrored_script_dir = timed_wrapper.parent
    entry_wrapper = mirrored_script_dir / f"__strut_{analyze.stem}_entry.tcl"
    assert entry_wrapper.read_text(encoding="utf-8").splitlines() == [
        "source {Ex3.Canti2D.build.InelasticFiberSection.tcl}",
        "source {Ex3.Canti2D.analyze.Dynamic.EQ.Uniform.tcl}",
    ]
    timed_text = timed_wrapper.read_text(encoding="utf-8")
    compat_wrapper = (
        mirrored_script_dir / f"__strut_opensees_{entry_wrapper.stem}_entry.tcl"
    )
    compat_text = compat_wrapper.read_text(encoding="utf-8")
    assert "in {Fiber fiberSec}" in compat_text
    assert "-torsion" in compat_text
    assert f"source {{{entry_wrapper.name}}}" in compat_text
    assert f"{{{compat_wrapper.name}}}" in timed_text


def test_prepare_direct_tcl_entry_uses_explicit_source_files_order(
    tmp_path: Path,
):
    bundle_root = tmp_path / "OpenSeesExamplesAdvanced"
    script_dir = bundle_root / "example"
    script_dir.mkdir(parents=True, exist_ok=True)
    analyze = script_dir / "Ex3.Canti2D.analyze.Dynamic.EQ.Uniform.tcl"
    analyze.write_text("puts analyze\n", encoding="utf-8")
    elastic = script_dir / "Ex3.Canti2D.build.ElasticElement.tcl"
    elastic.write_text("puts elastic\n", encoding="utf-8")
    fiber = script_dir / "Ex3.Canti2D.build.InelasticFiberSection.tcl"
    fiber.write_text("puts fiber\n", encoding="utf-8")
    (bundle_root / "BM68elc.acc").write_text("0.0\n", encoding="utf-8")

    entry_wrapper = run_benchmarks._prepare_direct_tcl_entry(
        analyze,
        tmp_path / "mirror_root",
        source_files=[fiber, analyze],
    )

    assert entry_wrapper.read_text(encoding="utf-8").splitlines() == [
        "source {Ex3.Canti2D.build.InelasticFiberSection.tcl}",
        "source {Ex3.Canti2D.analyze.Dynamic.EQ.Uniform.tcl}",
    ]
    assert (entry_wrapper.parent / "BM68elc.acc").read_text(encoding="utf-8") == "0.0\n"


def test_filter_cases_by_enabled_counts_disabled_and_skipped(tmp_path: Path):
    validation_root = tmp_path / "validation"
    enabled_case = validation_root / "enabled_case" / "enabled_case.json"
    benchmark_disabled_case = (
        validation_root / "benchmark_disabled" / "benchmark_disabled.json"
    )
    disabled_case = validation_root / "disabled_case" / "disabled_case.json"
    _write_case(enabled_case, enabled=True)
    _write_case(benchmark_disabled_case, enabled=False)
    data = json.loads(benchmark_disabled_case.read_text())
    data["reference_runnable"] = True
    benchmark_disabled_case.write_text(json.dumps(data))
    _write_case(disabled_case, enabled=False)

    case_specs = [
        run_benchmarks.CaseSpec(name="enabled_case", json_path=enabled_case),
        run_benchmarks.CaseSpec(
            name="benchmark_disabled", json_path=benchmark_disabled_case
        ),
        run_benchmarks.CaseSpec(name="disabled_case", json_path=disabled_case),
    ]

    filtered, disabled_selected, skipped_disabled = (
        run_benchmarks.filter_cases_by_enabled(case_specs, include_disabled=False)
    )

    assert [case.name for case in filtered] == ["enabled_case"]
    assert disabled_selected == 2
    assert skipped_disabled == 2
    reference_cases, _, skipped = run_benchmarks.filter_cases_by_enabled(
        case_specs, include_disabled=False, reference_only=True
    )
    assert [case.name for case in reference_cases] == [
        "enabled_case",
        "benchmark_disabled",
    ]
    assert skipped == 1


def test_filter_cases_by_enabled_include_disabled_keeps_all_cases(tmp_path: Path):
    validation_root = tmp_path / "validation"
    enabled_case = validation_root / "enabled_case" / "enabled_case.json"
    disabled_case = validation_root / "disabled_case" / "disabled_case.json"
    _write_case(enabled_case, enabled=True)
    _write_case(disabled_case, enabled=False)

    case_specs = [
        run_benchmarks.CaseSpec(name="enabled_case", json_path=enabled_case),
        run_benchmarks.CaseSpec(name="disabled_case", json_path=disabled_case),
    ]

    filtered, disabled_selected, skipped_disabled = (
        run_benchmarks.filter_cases_by_enabled(case_specs, include_disabled=True)
    )

    assert [case.name for case in filtered] == ["enabled_case", "disabled_case"]
    assert disabled_selected == 1
    assert skipped_disabled == 0


def test_case_free_dofs_counts_boolean_and_index_constraints(tmp_path: Path):
    case_data = {
        "model": {"ndf": 3},
        "nodes": [
            {"id": 1, "constraints": [True, False, True]},
            {"id": 2, "constraints": [1]},
            {"id": 3},
        ],
    }
    # Total DOFs = 3 nodes * 3 ndf = 9. Constrained = 2 (bool) + 1 (index list) = 3.
    assert run_benchmarks._case_free_dofs(case_data) == 6


def test_prepare_json_case_resolves_staged_motion_before_timing(tmp_path: Path):
    case_json = tmp_path / "case.json"
    motion = tmp_path / "gm.acc"
    motion.write_text("0.0 1.0\n")
    data = {
        "model": {"ndm": 2, "ndf": 3},
        "analysis": {"stages": [{"time_series": [{"type": "Path", "path": "gm.acc"}]}]},
        "recorders": [{"type": "node_displacement", "nodes": [1], "dofs": [2]}],
    }
    case_json.write_text(json.dumps(data))
    case = run_benchmarks.CaseSpec("case", json_path=case_json)

    entry = run_benchmarks._prepare_benchmark_case(
        case, tmp_path, tmp_path / "results", {}, False, reference=False, strut=True
    )

    assert Path(entry["json"]) == case_json
    staged = json.loads(Path(entry["strut_input"]).read_text())
    assert staged["analysis"]["stages"][0]["time_series"] == [
        {"type": "Path", "values_path": str(motion)}
    ]
    assert staged["recorders"] == data["recorders"]
    assert json.loads(case_json.read_text()) == data


def test_inject_opensees_timing_wraps_all_analyze_calls_and_accumulates():
    lines = ["wipe", "analyze 10", "analyze 5"]
    timed = run_benchmarks._inject_opensees_timing(lines, "analysis_time_us.txt")

    assert timed[0] == "set __strut_analysis_us 0"
    assert timed.count("set __strut_t0 [clock microseconds]") == 2
    assert (
        timed.count("incr __strut_analysis_us [expr {$__strut_t1 - $__strut_t0}]") == 2
    )
    assert timed[-3] == 'set __strut_fp [open "analysis_time_us.txt" w]'
    assert timed[-2] == "puts $__strut_fp $__strut_analysis_us"
    assert timed[-1] == "close $__strut_fp"
    assert "analyze 10" in timed
    assert "analyze 5" in timed


def test_inject_opensees_timing_wraps_analyze_and_eigen_in_staged_patterns():
    lines = [
        "set strut_tr_ok [analyze 1 0.01]",
        "if {$strut_tr_ok != 0} {",
        "  set strut_tr_ok [analyze 1 0.01]",
        "}",
        "set modes [eigen 2]",
    ]
    timed = run_benchmarks._inject_opensees_timing(lines, "analysis_time_us.txt")

    assert timed.count("set __strut_t0 [clock microseconds]") == 3
    assert timed.count("set __strut_t1 [clock microseconds]") == 3
    assert (
        timed.count("incr __strut_analysis_us [expr {$__strut_t1 - $__strut_t0}]") == 3
    )


def test_inject_opensees_timing_requires_analyze_or_eigen():
    with pytest.raises(ValueError, match="failed to inject timing"):
        run_benchmarks._inject_opensees_timing(
            ["wipe", "puts ok"], "analysis_time_us.txt"
        )


def test_normalize_opensees_benchmark_outputs_writes_parity_filenames(tmp_path: Path):
    output_dir = tmp_path / "opensees_case"
    (output_dir / "Data").mkdir(parents=True, exist_ok=True)
    (output_dir / "Data" / "Disp.out").write_text(
        "0.0 1.0\n0.1 2.0\n", encoding="utf-8"
    )
    case_data = {
        "recorders": [
            {
                "type": "node_displacement",
                "nodes": [1],
                "output": "disp",
                "raw_path": "Data/Disp.out",
                "include_time": True,
            }
        ]
    }

    run_benchmarks._normalize_opensees_benchmark_outputs(case_data, output_dir)

    assert (output_dir / "disp_node1.out").read_text(encoding="utf-8") == "1.0\n2.0\n"


@pytest.mark.parametrize(
    "normalize_outputs",
    [
        run_case._normalize_reference_outputs,
        run_benchmarks._normalize_reference_outputs,
    ],
)
def test_normalize_reference_outputs_splits_envelope_group_layout_with_time_pairs(
    tmp_path: Path,
    normalize_outputs,
):
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    (reference_dir / "ele32.out").write_text(
        "\n".join(
            [
                "7.0 -1 7.0 2 1.0 3 1.0 4 1.0 5 1.0 6 7.0 -7 1.0 8 1.0 9 1.0 10 7.0 11 1.0 12",
                "1.0 -13 1.0 14 7.0 15 7.0 16 7.0 17 7.0 18 1.0 -19 7.0 20 7.0 21 7.0 22 1.0 23 7.0 24",
                "7.0 -25 1.0 26 7.0 27 7.0 28 1.0 29 7.0 30 7.0 -31 7.0 32 7.0 33 7.0 34 7.0 35 7.0 36",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    case_data = {
        "recorders": [
            {
                "type": "envelope_element_force",
                "elements": [1],
                "output": "env",
                "raw_path": "ele32.out",
                "include_time": True,
                "group_layout": {
                    "type": "envelope_element_force",
                    "elements": [1, 2],
                    "values_per_element": [6, 6],
                },
            },
            {
                "type": "envelope_element_force",
                "elements": [2],
                "output": "env",
                "raw_path": "ele32.out",
                "include_time": True,
                "group_layout": {
                    "type": "envelope_element_force",
                    "elements": [1, 2],
                    "values_per_element": [6, 6],
                },
            },
        ]
    }

    normalize_outputs(case_data, reference_dir)

    assert (reference_dir / "env_ele1.out").read_text(encoding="utf-8") == (
        "-1 2 3 4 5 6\n-13 14 15 16 17 18\n-25 26 27 28 29 30\n"
    )
    assert (reference_dir / "env_ele2.out").read_text(encoding="utf-8") == (
        "-7 8 9 10 11 12\n-19 20 21 22 23 24\n-31 32 33 34 35 36\n"
    )


def test_normalize_reference_outputs_splits_envelope_node_group_layout_with_time_pairs(
    tmp_path: Path,
):
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    (reference_dir / "disp.out").write_text(
        "\n".join(
            [
                "7.0 -1 7.0 2",
                "1.0 -3 1.0 4",
                "3.0 5 3.0 6",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    case_data = {
        "recorders": [
            {
                "type": "envelope_node_displacement",
                "nodes": [3],
                "dofs": [1],
                "output": "env_disp",
                "raw_path": "disp.out",
                "include_time": True,
                "group_layout": {
                    "type": "envelope_node_displacement",
                    "nodes": [3, 4],
                    "values_per_node": [1, 1],
                },
            },
            {
                "type": "envelope_node_displacement",
                "nodes": [4],
                "dofs": [1],
                "output": "env_disp",
                "raw_path": "disp.out",
                "include_time": True,
                "group_layout": {
                    "type": "envelope_node_displacement",
                    "nodes": [3, 4],
                    "values_per_node": [1, 1],
                },
            },
        ]
    }

    run_benchmarks._normalize_reference_outputs(case_data, reference_dir)

    assert (reference_dir / "env_disp_node3.out").read_text(encoding="utf-8") == (
        "-1\n-3\n5\n"
    )
    assert (reference_dir / "env_disp_node4.out").read_text(encoding="utf-8") == (
        "2\n4\n6\n"
    )


def test_normalize_reference_outputs_preserves_existing_grouped_targets_on_mismatch(
    tmp_path: Path,
):
    reference_dir = tmp_path / "reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    (reference_dir / "ele32.out").write_text(
        "7.0 -1 7.0 2 1.0 3 1.0 4 1.0 5 1.0 6 7.0 -7 1.0 8 1.0 9 1.0 10 7.0 11 1.0\n",
        encoding="utf-8",
    )
    (reference_dir / "env_ele1.out").write_text("keep1\n", encoding="utf-8")
    (reference_dir / "env_ele2.out").write_text("keep2\n", encoding="utf-8")
    case_data = {
        "recorders": [
            {
                "type": "envelope_element_force",
                "elements": [1],
                "output": "env",
                "raw_path": "ele32.out",
                "include_time": True,
                "group_layout": {
                    "type": "envelope_element_force",
                    "elements": [1, 2],
                    "values_per_element": [6, 6],
                },
            },
            {
                "type": "envelope_element_force",
                "elements": [2],
                "output": "env",
                "raw_path": "ele32.out",
                "include_time": True,
                "group_layout": {
                    "type": "envelope_element_force",
                    "elements": [1, 2],
                    "values_per_element": [6, 6],
                },
            },
        ]
    }

    run_benchmarks._normalize_reference_outputs(case_data, reference_dir)

    assert (reference_dir / "env_ele1.out").read_text(encoding="utf-8") == "keep1\n"
    assert (reference_dir / "env_ele2.out").read_text(encoding="utf-8") == "keep2\n"


def test_compare_mode_shape_vectors_tolerates_sign_flip():
    ok, errors = run_benchmarks._compare_mode_shape_vectors([1.0, 2.0], [-2.0, -4.0])
    assert ok is True
    assert errors == []


def test_element_response_recorder_types_include_link_and_zero_length_outputs():
    assert run_benchmarks.ELEMENT_RESPONSE_RECORDER_TYPES == (
        "element_force",
        "element_local_force",
        "element_basic_force",
        "element_deformation",
    )


def test_summarize_parity_failures_compacts_paths_and_groups_by_case():
    failures = [
        "beam_case: missing OpenSees output: /tmp/results/opensees/beam_case/node_disp_node1.out",
        "beam_case: missing Mojo output: /tmp/results/strut/beam_case/node_disp_node1.out",
        "beam_case: node 1 mismatch at step 4",
        "  dof 1: ref=1.000000e+00 got=2.000000e+00 abs=1.000e+00 rel=1.000e+00",
        "beam_case: unsupported recorder type: weird_recorder",
    ]

    summary = run_benchmarks._summarize_parity_failures(failures)
    assert summary[0] == "Error: beam_case"
    assert 'Missing Opensees outputs: ["node_disp_node1.out"]' in summary
    assert 'Missing Mojo outputs: ["node_disp_node1.out"]' in summary
    assert (
        "Node Mismatch: "
        '["node 1 mismatch at step 4", "dof 1: ref=1.000000e+00 got=2.000000e+00 abs=1.000e+00 rel=1.000e+00"]'
        in summary
    )
    assert (
        'Unsupported Recorder: ["unsupported recorder type: weird_recorder"]' in summary
    )
    assert all("/tmp/results/" not in line for line in summary)


def test_summarize_parity_failures_reports_all_missing_opensees_outputs():
    failures = [
        "frame_case: missing OpenSees output: /tmp/results/opensees/frame_case/a.out",
        "frame_case: missing OpenSees output: /tmp/results/opensees/frame_case/b.out",
    ]

    summary = run_benchmarks._summarize_parity_failures(failures)
    assert summary == [
        "Error: frame_case",
        "Missing all Opensees Outputs",
    ]


def test_summarize_parity_failures_reports_all_missing_strut_outputs():
    failures = [
        "frame_case: missing Mojo output: /tmp/results/strut/frame_case/a.out",
        "frame_case: missing Mojo output: /tmp/results/strut/frame_case/b.out",
    ]

    summary = run_benchmarks._summarize_parity_failures(failures)
    assert summary == [
        "Error: frame_case",
        "Missing all Mojo Outputs",
    ]


def test_summarize_benchmark_failures_includes_runtime_context():
    runtime_failures = [
        run_benchmarks.RuntimeFailure(
            case_name="beam_case",
            case_file="/tmp/cases/beam_case.json",
            engine="opensees",
            phase="total",
            detail="opensees total pass aborted (exit 1); stderr=bad recorder",
            error_file="/tmp/results/opensees/beam_case/case_error.txt",
        )
    ]
    parity_failures = [
        "beam_case: node 1 mismatch at step 4",
        "  dof 1: ref=1.000000e+00 got=2.000000e+00 abs=1.000e+00 rel=1.000e+00",
    ]

    summary = run_benchmarks._summarize_benchmark_failures(
        runtime_failures, parity_failures
    )

    assert summary[0] == "FAILED beam_case"
    assert summary[1] == "  Case File: /tmp/cases/beam_case.json"
    assert (
        '  Runtime Failures: ["opensees total: opensees total pass aborted (exit 1); stderr=bad recorder '
        '[error_file=/tmp/results/opensees/beam_case/case_error.txt]"]' in summary
    )
    assert (
        '  Node Mismatch: ["node 1 mismatch at step 4", "dof 1: ref=1.000000e+00 got=2.000000e+00 abs=1.000e+00 rel=1.000e+00"]'
        in summary
    )


def test_format_subprocess_failure_prefers_abort_marker_over_stack_tail():
    exc = subprocess.CalledProcessError(
        4,
        ["build/strut/strut", "--input", "case.json"],
        stderr="\n".join(
            [
                "ABORT: [precheck-fail] rigidDiaphragm perp_dirn must be in 1..3",
                "#0 stack frame",
                "strut.mojo:0:0",
            ]
        ),
    )

    message = run_benchmarks._format_subprocess_failure(
        "strut wall-time pass aborted", exc
    )

    assert (
        "stderr=ABORT: [precheck-fail] rigidDiaphragm perp_dirn must be in 1..3"
        in message
    )


def test_format_subprocess_failure_prefers_load_fail_marker():
    exc = subprocess.CalledProcessError(
        4,
        ["build/strut/strut", "--input", "case.json"],
        stderr="\n".join(
            [
                "note: setup info",
                "[load-fail] rigidDiaphragm constrained_node not found",
                "tail line",
            ]
        ),
    )

    message = run_benchmarks._format_subprocess_failure(
        "strut wall-time pass aborted", exc
    )

    assert "stderr=[load-fail] rigidDiaphragm constrained_node not found" in message


def test_read_runtime_failures_collects_case_error_files(tmp_path: Path):
    case_dir = tmp_path / "results" / "opensees" / "beam_case"
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "case_error.txt").write_text(
        "opensees wall-time pass aborted (exit 1)\ncmd=run\nstderr=bad\n",
        encoding="utf-8",
    )

    failures = run_benchmarks._read_runtime_failures(
        case_entries=[
            {"name": "beam_case", "case_file": "/tmp/cases/beam_case.json"},
        ],
        results_root=tmp_path / "results",
        run_opensees=True,
        run_strut=False,
    )

    assert failures == [
        run_benchmarks.RuntimeFailure(
            case_name="beam_case",
            case_file="/tmp/cases/beam_case.json",
            engine="opensees",
            phase="wall time",
            detail="opensees wall-time pass aborted (exit 1) | cmd=run | stderr=bad",
            error_file=str(case_dir / "case_error.txt"),
        )
    ]


def test_read_runtime_failures_ignores_whitespace_only_case_error_files(tmp_path: Path):
    case_dir = tmp_path / "results" / "opensees" / "beam_case"
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "case_error.txt").write_text("\r\n", encoding="utf-8")

    failures = run_benchmarks._read_runtime_failures(
        case_entries=[
            {"name": "beam_case", "case_file": "/tmp/cases/beam_case.json"},
        ],
        results_root=tmp_path / "results",
        run_opensees=True,
        run_strut=False,
    )

    assert failures == []


def test_analysis_is_transient_for_top_level_transient():
    analysis = {"type": "transient_nonlinear", "steps": 10, "dt": 0.01}
    assert run_benchmarks._analysis_is_transient(analysis) is True


def test_analysis_is_transient_for_staged_with_transient_stage():
    analysis = {
        "type": "staged",
        "stages": [
            {"analysis": {"type": "static_nonlinear", "steps": 5}},
            {"analysis": {"type": "transient_nonlinear", "steps": 10, "dt": 0.01}},
        ],
    }
    assert run_benchmarks._analysis_is_transient(analysis) is True


def test_analysis_is_transient_false_for_non_transient_staged():
    analysis = {
        "type": "staged",
        "stages": [
            {"analysis": {"type": "static_linear", "steps": 1}},
            {"analysis": {"type": "static_nonlinear", "steps": 5}},
        ],
    }
    assert run_benchmarks._analysis_is_transient(analysis) is False


def test_compare_transient_rows_max_abs_uses_peaks_not_first_mismatch():
    failures = []

    run_benchmarks._compare_transient_rows(
        ref_vals=[[0.0, 1.0], [1.0, 3.0]],
        strut_vals=[[0.0, 2.0], [1.0, 3.05]],
        label="case: node 1",
        failures=failures,
        rtol=0.05,
        atol=0.0,
        parity_mode="max_abs",
    )

    assert failures == []


def test_compare_case_envelope_uses_complete_component_histories(tmp_path):
    reference, actual = (tmp_path / name for name in ("reference", "actual"))
    reference.mkdir()
    actual.mkdir()
    recorder = "node_accel_node1.out"
    (reference / recorder).write_text("-1 3\n2 -4\n")
    result = actual / recorder
    result.write_text("2 3\n-1 -4\n")
    data = {
        "analysis": {"type": "transient_linear"},
        "recorders": [{"type": "node_acceleration", "nodes": [1]}],
    }
    assert compare_case._compare_output_dirs(data, reference, actual)
    data["comparison"] = "envelope"
    assert compare_case._compare_output_dirs(data, reference, actual) == []

    result.write_text("2 2\n-1 -4\n")
    data["parity_tolerance"] = {"rtol": 1.0, "atol": 1.0}
    failures = compare_case._compare_output_dirs(data, reference, actual)
    assert failures[0] == "node 1 envelope maximum mismatch"
    assert len(failures) == 2

    result.write_text("2 -4\n")
    assert compare_case._compare_output_dirs(data, reference, actual) == [
        "node 1 step count mismatch: 2 != 1",
        "case compared no nonempty output",
    ]


def test_resolve_recorder_tolerance_prefers_per_recorder_override():
    rtol, atol = run_benchmarks._resolve_recorder_tolerance(
        "element_force",
        global_rtol=0.2,
        global_atol=0.001,
        has_global_override=True,
        per_category_overrides={},
        per_recorder_overrides={"element_force": {"rtol": 0.3, "atol": 0.01}},
    )

    assert rtol == pytest.approx(0.3)
    assert atol == pytest.approx(0.01)


def test_resolve_recorder_tolerance_applies_category_override():
    rtol, atol = run_benchmarks._resolve_recorder_tolerance(
        "node_reaction",
        global_rtol=run_benchmarks.REL_TOL,
        global_atol=run_benchmarks.ABS_TOL,
        has_global_override=False,
        per_category_overrides={"force": {"rtol": 0.25, "atol": 0.002}},
        per_recorder_overrides={},
    )

    assert rtol == pytest.approx(0.25)
    assert atol == pytest.approx(0.002)


def test_write_benchmark_plots_calls_plot_helper(monkeypatch, tmp_path: Path):
    calls = []

    class FakePlotBenchmarksModule:
        @staticmethod
        def write_plots_pdf(**kwargs):
            calls.append(kwargs)
            kwargs["output_path"].write_text("pdf", encoding="utf-8")
            return kwargs["output_path"]

    monkeypatch.setattr(
        run_benchmarks.importlib,
        "import_module",
        lambda name: (
            FakePlotBenchmarksModule
            if name == "plot_benchmarks"
            else (_ for _ in ()).throw(AssertionError(f"unexpected import {name}"))
        ),
    )

    summary_json = tmp_path / "summary.json"
    archive_dir = tmp_path / "archive"
    plots_pdf = tmp_path / "plots.pdf"
    summary_json.write_text('{"cases": []}\n', encoding="utf-8")

    result = run_benchmarks._write_benchmark_plots(
        results_path=summary_json,
        archive_dir=archive_dir,
        output_path=plots_pdf,
    )

    assert result == plots_pdf
    assert calls == [
        {
            "results_path": summary_json,
            "archive_dir": archive_dir,
            "output_path": plots_pdf,
        }
    ]


@pytest.mark.parametrize("engine", ["strut", "both", "all", "opensees"])
@pytest.mark.parametrize("threads", [1, 8])
def test_collect_run_metadata_tracks_threads_per_engine(
    monkeypatch, tmp_path, engine, threads
):
    monkeypatch.setattr(run_benchmarks, "_opensees_version", lambda repo_root: "3.8.0")
    monkeypatch.setattr(run_benchmarks, "git_rev", lambda repo_root: "deadbeef")
    monkeypatch.setattr(run_benchmarks, "_git_branch", lambda repo_root: "main")
    monkeypatch.setattr(run_benchmarks, "_read_cpu_model", lambda: "cpu")
    monkeypatch.setattr(
        run_benchmarks,
        "_safe_check_output",
        lambda cmd, cwd=None: "stubbed",
    )

    args = SimpleNamespace(
        benchmark_suite=None,
        compute_only=False,
        engine=engine,
        opensees_threads=threads,
        repeat=2,
        warmup=1,
        profile=None,
    )

    metadata = run_benchmarks.collect_run_metadata(
        repo_root=tmp_path,
        args=args,
        results_root=tmp_path / "results",
        profile_root=None,
        strut_solver=tmp_path / "strut",
    )

    runner = metadata["runner"]
    assert runner["opensees_thread_env"] == (
        {"OPENBLAS_NUM_THREADS": str(threads), "OMP_NUM_THREADS": str(threads)}
        if engine != "strut"
        else {}
    )


def test_finalize_benchmark_outputs_skips_archive_when_disabled(
    monkeypatch, tmp_path: Path
):
    results_root = tmp_path / "results"
    archive_root = tmp_path / "archive"
    results_root.mkdir(parents=True, exist_ok=True)

    summary_json = results_root / "summary.json"
    summary_csv = results_root / "summary.csv"
    metadata_json = results_root / "metadata.json"
    phase_summary_csv = results_root / "phase_summary.csv"
    phase_rollup_csv = results_root / "phase_rollup.csv"
    for path in (
        summary_json,
        summary_csv,
        metadata_json,
        phase_summary_csv,
        phase_rollup_csv,
    ):
        path.write_text("data\n", encoding="utf-8")

    archive_calls = []
    plot_calls = []

    monkeypatch.setattr(
        run_benchmarks,
        "_archive_benchmark_artifacts",
        lambda *args, **kwargs: archive_calls.append((args, kwargs)) or [],
    )
    monkeypatch.setattr(
        run_benchmarks,
        "_write_benchmark_plots",
        lambda **kwargs: plot_calls.append(kwargs) or kwargs["output_path"],
    )

    result = run_benchmarks._finalize_benchmark_outputs(
        no_archive=True,
        archive_root=archive_root,
        results_root=results_root,
        summary_json=summary_json,
        summary_csv=summary_csv,
        metadata_json=metadata_json,
        phase_summary_csv=phase_summary_csv,
        phase_rollup_csv=phase_rollup_csv,
    )

    assert result == results_root / "plots.pdf"
    assert archive_calls == []
    assert plot_calls == [
        {
            "results_path": summary_json,
            "archive_dir": archive_root,
            "output_path": results_root / "plots.pdf",
        }
    ]


def test_finalize_benchmark_outputs_archives_summary_and_plot(
    monkeypatch, tmp_path: Path
):
    results_root = tmp_path / "results"
    archive_root = tmp_path / "archive"
    results_root.mkdir(parents=True, exist_ok=True)

    summary_json = results_root / "summary.json"
    summary_csv = results_root / "summary.csv"
    metadata_json = results_root / "metadata.json"
    phase_summary_csv = results_root / "phase_summary.csv"
    phase_rollup_csv = results_root / "phase_rollup.csv"
    for path in (
        summary_json,
        summary_csv,
        metadata_json,
        phase_summary_csv,
        phase_rollup_csv,
    ):
        path.write_text("data\n", encoding="utf-8")

    archive_calls = []
    plot_calls = []
    plots_pdf = results_root / "plots.pdf"

    monkeypatch.setattr(
        run_benchmarks,
        "_archive_benchmark_artifacts",
        lambda archive_root, stamp, artifacts: (
            archive_calls.append((archive_root, stamp, list(artifacts))) or []
        ),
    )
    monkeypatch.setattr(
        run_benchmarks,
        "_write_benchmark_plots",
        lambda **kwargs: plot_calls.append(kwargs) or plots_pdf,
    )

    fixed_now = SimpleNamespace(
        strftime=lambda fmt: "20260303T120000Z",
    )
    monkeypatch.setattr(
        run_benchmarks,
        "datetime",
        SimpleNamespace(now=lambda tz: fixed_now),
    )

    result = run_benchmarks._finalize_benchmark_outputs(
        no_archive=False,
        archive_root=archive_root,
        results_root=results_root,
        summary_json=summary_json,
        summary_csv=summary_csv,
        metadata_json=metadata_json,
        phase_summary_csv=phase_summary_csv,
        phase_rollup_csv=phase_rollup_csv,
    )

    assert result == plots_pdf
    assert plot_calls == [
        {
            "results_path": summary_json,
            "archive_dir": archive_root,
            "output_path": plots_pdf,
        }
    ]
    assert archive_calls == [
        (
            archive_root,
            "20260303T120000Z",
            [
                summary_json,
                summary_csv,
                metadata_json,
                phase_summary_csv,
                phase_rollup_csv,
            ],
        ),
        (
            archive_root,
            "20260303T120000Z",
            [plots_pdf],
        ),
    ]


def test_build_phase_row_prefers_phase_json_splits_and_keeps_extra_metrics():
    row = run_benchmarks._build_phase_row(
        case_name="demo_case",
        dofs=42,
        phase_times={
            "case_load_parse_us": 10,
            "model_build_dof_map_us": 20,
            "output_write_us": 30,
            "solve_total_us": 40,
            "total_case_us": 50,
            "element_state_update_us": 60,
            "predictor_section_eval_us": 11,
            "corrector_section_eval_us": 12,
            "local_flexibility_accumulation_us": 13,
            "local_3x3_solve_us": 14,
            "local_commit_revert_us": 15,
            "global_nonlinear_iterations": 16,
            "tangent_factorizations": 17,
            "element_type_timing_us": {"forceBeamColumn2d": 123},
        },
        frame_totals={"nonlinear_iter": 999, "nonlinear_step": 1},
    )

    assert row["element_state_update_us"] == 60
    assert row["predictor_section_eval_us"] == 11
    assert row["corrector_section_eval_us"] == 12
    assert row["local_flexibility_accumulation_us"] == 13
    assert row["local_3x3_solve_us"] == 14
    assert row["local_commit_revert_us"] == 15
    assert row["global_nonlinear_iterations"] == 16
    assert row["tangent_factorizations"] == 17
    assert row["element_type_timing_us"] == {"forceBeamColumn2d": 123}


@pytest.mark.parametrize("value", [None, "", "zero", "0", "-1", "nan", "inf"])
def test_no_positive_analysis_time(tmp_path, value):
    metric = tmp_path / "analysis_time_us.txt"
    if value is not None:
        metric.write_text(value)
    assert run_benchmarks._read_analysis_us(metric) is None


@pytest.mark.parametrize(
    ("ending", "error"),
    [
        ("", None),
        ("exit 0\nerror unreachable\n", None),
        ("exit 2\n", "script exited with status 2"),
        ("error broken\n", "broken"),
    ],
)
def test_direct_timing_handles_nested_analysis_and_tcl_errors(tmp_path, ending, error):
    import shutil

    tclsh = shutil.which("tclsh")
    if not tclsh:
        pytest.skip("requires Tcl")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    (scripts / "nested.tcl").write_text(
        "proc solve {} {if {[analyze 1] != 0} {error failed}}\n"
    )
    (scripts / "entry.tcl").write_text("source nested.tcl\nsolve\n" + ending)
    wrapper = run_benchmarks._write_opensees_timing_wrapper(
        scripts / "entry.tcl", direct_tcl=True
    )
    subprocess.run(
        [tclsh],
        input=(
            "proc analyze {args} {after 2; return 0}\n"
            "proc wipe {} {}\n"
            f"source {{{wrapper}}}\n"
        ),
        text=True,
        cwd=output,
        check=True,
        capture_output=True,
    )
    if error:
        assert error in (output / "case_error.txt").read_text()
        assert not (output / "analysis_time_us.txt").exists()
    else:
        assert run_benchmarks._read_analysis_us(output / "analysis_time_us.txt") > 0


def test_compute_only_disables_recorders_in_sourced_tcl(tmp_path):
    import shutil

    tclsh = shutil.which("tclsh")
    if not tclsh:
        pytest.skip("requires Tcl")
    (tmp_path / "nested.tcl").write_text(
        "recorder Node -file disp.out\n"
        "remove recorder 1\n"
        "remove recorders\n"
        "remove loadPattern 42\n"
        "analyze 1\n"
    )
    entry = tmp_path / "entry.tcl"
    entry.write_text("source nested.tcl\n")
    wrapper = run_benchmarks._write_opensees_timing_wrapper(
        entry, direct_tcl=True, compute_only=True
    )
    script = tmp_path / "driver.tcl"
    script.write_text(
        "proc recorder args {error {recorder should be disabled}}\n"
        "proc remove args {\n"
        "  if {$args ne {loadPattern 42}} {error {unexpected remove}}\n"
        "  close [open removed-load-pattern w]\n"
        "}\n"
        "proc analyze args {after 2; return 0}\n"
        "proc wipe {} {}\n"
        f"source {{{wrapper}}}\n"
    )
    subprocess.run([tclsh, script], cwd=tmp_path, check=True, capture_output=True)
    assert (tmp_path / "removed-load-pattern").is_file()
    assert run_benchmarks._read_analysis_us(tmp_path / "analysis_time_us.txt") > 0


def test_compute_only_emits_modal_analysis_without_recorder_outputs(tmp_path):
    from json_to_tcl import emit_case

    case = (
        REPO_ROOT
        / "tests/validation/strut_shell_mitc4_modal/strut_shell_mitc4_modal.json"
    )
    wall_tcl = tmp_path / "wall.tcl"
    compute_tcl = tmp_path / "compute.tcl"
    emit_case(case, wall_tcl)
    emit_case(case, compute_tcl, compute_only=True)
    assert "eigen " in compute_tcl.read_text()
    assert "eigenvalues.out" in wall_tcl.read_text()
    assert "eigenvalues.out" not in compute_tcl.read_text()
    assert "nodeEigenvector" not in compute_tcl.read_text()


def test_preparation_failure_names_case_and_continues(capsys, tmp_path):
    broken = run_benchmarks.CaseSpec("broken", json_path=tmp_path / "broken.json")
    healthy = run_benchmarks.CaseSpec("healthy", json_path=tmp_path / "healthy.json")

    def prepare(case):
        if case == broken:
            raise RuntimeError("unexpected problem")
        return {"name": case.name}

    entries, failures = run_benchmarks._prepare_benchmark_cases(
        [broken, healthy], prepare
    )
    assert entries == [{"name": "healthy"}]
    assert [failure.case_name for failure in failures] == ["broken"]
    captured = capsys.readouterr()
    assert "[broken] Preparation failed" in captured.out
    assert "Traceback" in captured.err


@pytest.mark.parametrize(
    ("entry", "args"),
    [
        ({"json": "case.json"}, ["--input", "case.json"]),
        ({"input_tcl": "case.tcl"}, ["--input-tcl", "case.tcl"]),
        (
            {"interactive_tcl": "case.tcl", "replay_tcl": "live"},
            ["--interactive-tcl", "case.tcl", "--replay-mode", "live"],
        ),
    ],
)
def test_strut_command_uses_native_binary(entry, args, tmp_path):
    binary = tmp_path / "strut"
    cmd = run_benchmarks._strut_command(str(binary), entry, tmp_path / "out")
    assert cmd == [
        str(binary),
        *args[:2],
        "--output",
        str(tmp_path / "out"),
        *args[2:],
    ]


def test_wall_time_times_results_without_requiring_a_strut_solve_metric(
    monkeypatch, tmp_path
):
    target = tmp_path / "out"
    solver = tmp_path / "solver"

    def run(cmd, *, env, **kwargs):
        assert cmd[0] == str(solver)
        assert cmd[-2:] == ["--replay-mode", "live"]
        (target / "result.out").write_text("42\n")
        (target / ".direct_tcl_recorders.json").write_text('{"result.out": {}}')

    monkeypatch.setattr(run_benchmarks, "run", run)
    result = run_benchmarks._run_benchmark_pass(
        entry={"interactive_tcl": "script.tcl", "replay_tcl": "live"},
        engine="strut",
        target=target,
        launch=[str(solver)],
        env={},
        verbose=False,
        repeat=2,
        warmup=1,
    )
    assert len(result["times_s"]) == 2
    assert result["median_s"] > 0
    assert result["analysis_us"] is None
    assert (target / "result.out").exists()


def test_wall_time_strut_rejects_replay_without_recorders(monkeypatch, tmp_path):
    target = tmp_path / "out"

    def run(*args, **kwargs):
        (target / ".direct_tcl_recorders.json").write_text('{"missing.out": {}}')

    monkeypatch.setattr(run_benchmarks, "run", run)
    with pytest.raises(ValueError, match="replay recorder output is missing"):
        run_benchmarks._run_benchmark_pass(
            entry={"interactive_tcl": "script.tcl", "replay_tcl": "live"},
            engine="strut",
            target=target,
            launch=[str(tmp_path / "strut")],
            env={},
            verbose=False,
            repeat=1,
            warmup=0,
        )


def test_wall_time_strut_accepts_declared_files_in_fresh_replay_bundles(
    monkeypatch, tmp_path
):
    target = tmp_path / "out"
    source = tmp_path / "staged"
    source.mkdir()
    entry = source / "driver.tcl"
    entry.write_text("puts initial\n")

    def run(cmd, *, cwd, **kwargs):
        assert cwd == target
        trial = Path(cmd[2])
        assert trial == target / "bundle" / entry.name
        assert trial.read_text() == "puts initial\n"
        assert not (trial.parent / "values.out").exists()
        trial.write_text("# script edited the mirror\n")
        (trial.parent / "values.out").write_text("42\n")
        (target / "report.out").write_text("expected report\n")
        (target / ".direct_tcl_recorders.json").write_text("{}")

    monkeypatch.setattr(run_benchmarks, "run", run)
    result = run_benchmarks._run_benchmark_pass(
        entry={
            "interactive_tcl": str(entry),
            "replay_tcl": "live",
            "strut_tcl_bundle": str(source),
            "replay_files": ["values.out", "report.out"],
        },
        engine="strut",
        target=target,
        launch=[str(tmp_path / "strut")],
        env={},
        verbose=False,
        repeat=2,
        warmup=1,
    )
    assert result["repeats"] == 2
    assert (target / "values.out").read_text() == "42\n"
    assert entry.read_text() == "puts initial\n"


@pytest.mark.parametrize(
    ("index", "options", "files", "error"),
    [
        ({}, {}, {"unrelated.out": "1\n"}, "recorder output is missing"),
        (
            {},
            {"replay_files": ["expected.out"]},
            {"unrelated.out": "1\n"},
            "declared output is missing: expected.out",
        ),
        (
            {"missing.out": {}},
            {"replay_files": ["expected.out"]},
            {"expected.out": ""},
            "recorder output is missing",
        ),
        (
            {},
            {"replay_empty_query_rows": {"query.out": 2}},
            {"query.out": "\n"},
            "expected 2 blank rows: query.out",
        ),
        (
            {},
            {"replay_empty_query_rows": {"query.out": 2}},
            {"query.out": "1\n\n"},
            "expected 2 blank rows: query.out",
        ),
    ],
)
def test_replay_checks_every_required_output(tmp_path, index, options, files, error):
    (tmp_path / ".direct_tcl_recorders.json").write_text(json.dumps(index))
    for path, contents in files.items():
        (tmp_path / path).write_text(contents)
    with pytest.raises(ValueError, match=error):
        run_benchmarks._check_replay_outputs(options, tmp_path, tmp_path)


def test_replay_accepts_declared_empty_query_files(tmp_path):
    (tmp_path / ".direct_tcl_recorders.json").write_text("{}")
    (tmp_path / "empty.out").write_text("")
    (tmp_path / "blank-rows.out").write_text("\n\n")
    run_benchmarks._check_replay_outputs(
        {"replay_empty_query_rows": {"empty.out": 0, "blank-rows.out": 2}},
        tmp_path,
        tmp_path,
    )


def test_wall_time_opensees_requires_completion_marker(monkeypatch, tmp_path):
    target = tmp_path / "out"

    def run(cmd, *, cwd, **kwargs):
        assert cwd == target
        assert cmd[-1] == "script.tcl"

    monkeypatch.setattr(run_benchmarks, "run", run)
    with pytest.raises(ValueError, match="completion marker"):
        run_benchmarks._run_benchmark_pass(
            entry={"tcl": "script.tcl"},
            engine="opensees",
            target=target,
            launch=[str(tmp_path / "OpenSees")],
            env={},
            verbose=False,
            repeat=1,
            warmup=0,
        )


@pytest.mark.parametrize("engine", ["opensees", "strut"])
@pytest.mark.parametrize("metric", [None, "0"])
def test_compute_only_fails_without_positive_analysis_time(
    monkeypatch, tmp_path, engine, metric
):
    target = tmp_path / "out"

    def run(*args, **kwargs):
        if metric is not None:
            (target / "analysis_time_us.txt").write_text(metric)

    monkeypatch.setattr(run_benchmarks, "run", run)
    with pytest.raises(ValueError, match="wrote no positive analysis time"):
        run_benchmarks._run_benchmark_pass(
            entry={"tcl": "script.tcl", "json": "case.json"},
            engine=engine,
            target=target,
            launch=[engine],
            env={},
            verbose=False,
            repeat=1,
            warmup=0,
            compute_only=True,
        )


@pytest.mark.parametrize("engine", ["opensees", "openseesmp"])
def test_wall_time_references_retain_direct_tcl_outputs(monkeypatch, tmp_path, engine):
    target = tmp_path / "out"
    wrapper = tmp_path / "staged" / "wrap.tcl"
    wrapper.parent.mkdir()
    wrapper.write_text("source model.tcl\n")
    ticks = iter([0, 99, 100, 104, 110, 112, 120, 126])
    monkeypatch.setattr(run_benchmarks.time, "perf_counter", lambda: next(ticks))
    launch = (
        ["OpenSees"] if engine == "opensees" else ["mpiexec", "-n", "4", "OpenSeesMP"]
    )
    phase_times = iter([777, 31, 25, 30])

    def run(cmd, *, cwd, **kwargs):
        trial_wrapper = target / "bundle" / wrapper.name
        assert cmd == [*launch, str(trial_wrapper)]
        assert trial_wrapper.read_text() == "source model.tcl\n"
        assert cwd == target
        recorder = trial_wrapper.parent / "Data" / "recorder.txt"
        assert not recorder.exists()
        analysis_us = next(phase_times)
        (target / "analysis_time_us.txt").write_text(str(analysis_us))
        recorder.write_text(str(analysis_us))

    monkeypatch.setattr(run_benchmarks, "run", run)
    stats = run_benchmarks._run_benchmark_pass(
        entry={"tcl": str(wrapper), "tcl_bundle": str(wrapper.parent)},
        engine=engine,
        target=target,
        launch=launch,
        env={},
        verbose=False,
        repeat=3,
        warmup=1,
    )
    assert stats["times_s"] == [4, 2, 6]
    assert stats["median_s"] == 4
    assert stats["min_s"] == 2
    assert stats["analysis_us"] == 30
    assert stats["analysis_min_us"] == 25
    assert stats["repeats"] == 3
    assert (target / "bundle" / "Data" / "recorder.txt").read_text() == "30"
    assert not (wrapper.parent / "Data").exists()


def test_json_tcl_wrapper_records_in_benchmark_output(tmp_path):
    import shutil

    tclsh = shutil.which("tclsh")
    if not tclsh:
        pytest.skip("requires Tcl")
    model = tmp_path / "model.tcl"
    model.write_text(
        'recorder Node -file "disp.out"\nanalyze 1\n',
        encoding="utf-8",
    )
    out = tmp_path / "out"
    out.mkdir()
    wrapper = run_benchmarks._write_opensees_timing_wrapper(model, direct_tcl=False)
    subprocess.run(
        [tclsh],
        input=(
            "proc recorder {type flag name} {close [open $name w]}\n"
            "proc analyze {args} {after 2; return 0}\n"
            "proc wipe {} {}\n"
            f"source {{{wrapper}}}\n"
        ),
        text=True,
        check=True,
        cwd=out,
        capture_output=True,
    )
    assert (out / "disp.out").exists()
    assert (out / "analysis_time_us.txt").exists()
    assert not (model.parent / "disp.out").exists()


@pytest.mark.parametrize("compute_only", [False, True])
def test_json_case_cli_writes_summaries_for_native_engines(
    monkeypatch, tmp_path, compute_only
):
    import csv

    from json_to_tcl import emit_case

    case = (
        REPO_ROOT
        / "tests/validation/elastic_beam_cantilever/elastic_beam_cantilever.json"
    )
    result = tmp_path / "benchmark" / ("results-compute" if compute_only else "results")
    mode = "compute_only" if compute_only else "wall_time"
    monkeypatch.setattr(
        run_benchmarks, "__file__", str(tmp_path / "scripts" / "run_benchmarks.py")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_benchmarks.py",
            "--cases",
            str(case),
            "--engine",
            "both",
            "--strut-single-thread",
            "--repeat",
            "2",
            "--warmup",
            "1",
            *(["--compute-only"] if compute_only else []),
            "--no-archive",
        ],
    )
    monkeypatch.setenv("STRUT_THREADS", "8")
    monkeypatch.setattr(
        run_benchmarks, "_opensees_binary", lambda _: tmp_path / "OpenSees"
    )
    monkeypatch.setattr(
        run_benchmarks, "ensure_strut_solver", lambda *_: tmp_path / "strut"
    )
    monkeypatch.setattr(run_benchmarks, "_opensees_version", lambda _: "3.8.0")
    monkeypatch.setattr(run_benchmarks, "_safe_check_output", lambda *_, **__: None)
    monkeypatch.setattr(
        run_benchmarks, "_finalize_benchmark_outputs", lambda **_: result / "plots.pdf"
    )
    counts = {"opensees": 0, "strut": 0, "strut_single_thread": 0}

    def run(cmd, *, env, cwd=None, **kwargs):
        if cmd[0] == "uv":
            assert ("--compute-only" in cmd) is compute_only
            emit_case(Path(cmd[4]), Path(cmd[5]), compute_only=compute_only)
            return
        if cmd[0] == str(tmp_path / "OpenSees"):
            engine = "opensees"
            output = cwd
            tcl = (Path(cmd[1]).parent / "model.tcl").read_text()
            assert ("recorder Node" in tcl) is not compute_only
        else:
            assert cmd[:4] == [
                str(tmp_path / "strut"),
                "--input",
                str(case),
                "--output",
            ]
            assert cmd[5:] == (["--compute-only"] if compute_only else [])
            output = Path(cmd[4])
            engine = output.parent.name
            assert env["STRUT_THREADS"] == (
                "1" if engine == "strut_single_thread" else "8"
            )
        assert output == result / engine / case.stem
        counts[engine] += 1
        (output / "analysis_time_us.txt").write_text(
            str([600, 10, 20][counts[engine] - 1])
        )
        if not compute_only:
            (output / "node_disp_node2.out").write_text("0 0 0\n")

    monkeypatch.setattr(run_benchmarks, "run", run)
    run_benchmarks.main()

    assert counts == {"opensees": 3, "strut": 3, "strut_single_thread": 3}
    summary = json.loads((result / "summary.json").read_text())
    assert summary["mode"] == mode
    assert summary["metadata"]["runner"]["mode"] == mode
    metadata = json.loads((result / "metadata.json").read_text())
    assert metadata["runner"]["mode"] == mode
    (entry,) = summary["cases"]
    with (result / "summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["engine"] for row in rows] == list(counts)
    for engine, row in zip(counts, rows, strict=True):
        assert len(entry[engine]["times_s"]) == 2
        assert 0 < entry[engine]["min_s"] <= entry[engine]["median_s"]
        assert entry[engine]["analysis_us"] == 15
        assert entry[engine]["analysis_min_us"] == 10
        recorder = result / engine / case.stem / "node_disp_node2.out"
        assert recorder.exists() is not compute_only
        if compute_only:
            assert row["mode"] == mode
            assert float(row["analysis_min_us"]) == 10
        else:
            assert "mode" not in row
            assert "analysis_min_us" not in row


@pytest.mark.parametrize(
    ("mode", "expected_times"),
    [
        ("compute_only", (20, 10)),
        ("wall_time", (1000, 2000)),
        (None, (1000, 2000)),
    ],
)
def test_compare_benchmarks_uses_the_summary_mode(mode, expected_times):
    from compare_benchmarks import compare_summaries

    baseline = {
        "cases": [{"name": "case", "strut": {"median_s": 0.001, "analysis_us": 20}}]
    }
    candidate = {
        "cases": [{"name": "case", "strut": {"median_s": 0.002, "analysis_us": 10}}]
    }
    if mode is not None:
        baseline["mode"] = candidate["mode"] = mode
    rows, warnings = compare_summaries(baseline, candidate, engine="strut")
    assert not warnings
    (row,) = rows
    assert (row.baseline_us, row.candidate_us) == expected_times


@pytest.mark.parametrize("wall", [{}, {"mode": "wall_time"}])
def test_compare_benchmarks_rejects_mixed_modes(wall):
    from compare_benchmarks import compare_summaries

    with pytest.raises(SystemExit, match="Benchmark modes must match"):
        compare_summaries(wall, {"mode": "compute_only"}, engine="strut")


def test_wall_time_pass_records_median_resource_usage(monkeypatch, tmp_path):
    target = tmp_path / "out"
    rss = iter([500.0, 100.0, 120.0, 110.0])

    def run(cmd, **kwargs):
        (target / "analysis_time_us.txt").write_text("10")
        return {"peak_rss_mib": next(rss), "minor_page_faults": 7}

    monkeypatch.setattr(run_benchmarks, "run", run)
    stats = run_benchmarks._run_benchmark_pass(
        entry={"json": "case.json"},
        engine="strut",
        target=target,
        launch=["strut"],
        env={},
        verbose=False,
        repeat=3,
        warmup=1,
    )
    # The warmup run's 500 MiB is left out.
    assert stats["resource_usage"] == {"peak_rss_mib": 110.0, "minor_page_faults": 7}


def test_run_returns_child_resource_usage(tmp_path):
    usage = run_benchmarks.run(
        [sys.executable, "-c", "print('hi')"], capture_on_error=True, cwd=tmp_path
    )
    assert usage["peak_rss_mib"] > 0
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_benchmarks.run(
            [sys.executable, "-c", "import sys; print('bad'); sys.exit(2)"],
            capture_on_error=True,
        )
    assert error.value.returncode == 2
    assert error.value.output == "bad\n"


def test_compare_benchmarks_shows_resource_use_where_both_have_it():
    from compare_benchmarks import resource_lines

    def summary(rss, faults):
        usage = {
            "peak_rss_mib": rss,
            "minor_page_faults": faults,
            "cpu_utilization": 1.0,
        }
        return {
            "cases": [
                {"name": "both", "strut": {"median_s": 1.0, "resource_usage": usage}},
                {"name": "old", "strut": {"median_s": 1.0}},
            ]
        }

    lines = resource_lines(summary(100.0, 10_000), summary(150.0, 30_000), "strut")
    assert lines == [
        "both: peak RSS (MiB)=100.0->150.0 (+50.0%) CPU/wall=1.00->1.00 (+0.0%) "
        "minor page faults=10,000->30,000 (+200.0%)"
    ]
    assert resource_lines({"cases": []}, summary(1.0, 1), "strut") == []


def test_grouped_strut_case_uses_generated_live_tcl(monkeypatch, tmp_path):
    case_json = tmp_path / "case.json"
    case_json.write_text(
        json.dumps(
            {
                "group_tcl_recorders": True,
                "model": {"ndf": 1},
                "nodes": [],
                "elements": [],
                "analysis": {"stages": [{"analysis": {"steps": 1}}]},
                "recorders": [],
            }
        )
    )
    script = tmp_path / "model.tcl"
    monkeypatch.setattr(run_benchmarks, "_emit_case_tcl", lambda *args, **kw: script)
    entry = run_benchmarks._prepare_benchmark_case(
        run_benchmarks.CaseSpec("case", json_path=case_json),
        tmp_path,
        tmp_path / "results",
        {},
        False,
        reference=False,
        strut=True,
    )
    target = tmp_path / "out"
    assert run_benchmarks._strut_command("strut", entry, target) == [
        "strut",
        str(script),
        "--output",
        str(target),
    ]


def test_grouped_recorders_validate_shape_then_restore_canonical_files(tmp_path):
    data = {
        "analysis": {"stages": [{"analysis": {"steps": 2}}]},
        "recorders": [
            {
                "type": "node_reaction",
                "nodes": [node],
                "dofs": [3],
                "output": "reaction",
                "raw_path": "reaction.txt",
                "include_time": True,
            }
            for node in (1, 2)
        ],
    }
    source = tmp_path / "reaction.txt"
    source.write_text("0.1 2 3\n0.2 4\n")
    with pytest.raises(ValueError, match="2 rows of 3 values"):
        run_benchmarks._check_grouped_recorders(data, tmp_path)
    assert not (tmp_path / "reaction_node1.out").exists()
    source.write_text("0.1 2 3\n0.2 4 5\n")
    run_benchmarks._check_grouped_recorders(data, tmp_path)
    assert (tmp_path / "reaction_node1.out").read_text() == "2\n4\n"
    assert (tmp_path / "reaction_node2.out").read_text() == "3\n5\n"


@pytest.mark.parametrize(
    ("system", "tight", "expected_system", "numberer"),
    [
        (None, False, "SparseSYM", "RCM"),
        ("UmfPack", False, "UmfPack", "Plain"),
        (None, True, "UmfPack", "RCM"),
    ],
)
def test_megatall_ordering_only_changes_for_umfpack_timing(
    monkeypatch, system, tight, expected_system, numberer
):
    import build_megatall_benchmark_case as builder

    stages = [
        {
            "analysis": {
                "type": kind,
                "steps": steps,
                "system": "SparseSYM",
                "numberer": "RCM",
                "tol": 0.05,
            }
        }
        for kind, steps in [("static_nonlinear", 10), ("transient_nonlinear", 2000)]
    ]
    data = {
        "analysis": {"stages": stages},
        "time_series": [],
        "recorders": [{"raw_path": "reaction.txt"}, {"raw_path": "dispx.txt"}],
    }
    monkeypatch.setattr(builder, "load_megatall_case", lambda: data)
    case = builder.build_case(10, 30, tight, system=system)
    assert case["group_tcl_recorders"]
    assert case["recorders"] == [{"raw_path": "reaction.txt"}]
    for stage in case["analysis"]["stages"]:
        assert stage["analysis"]["system"] == expected_system
        assert stage["analysis"]["numberer"] == numberer
        assert stage["analysis"]["tol"] == (builder.TIGHT_TOLERANCE if tight else 0.05)


def test_benchmark_pass_rejects_timeout_instead_of_timing_partial_run(tmp_path):
    with pytest.raises(TimeoutError, match="wall-time limit"):
        run_benchmarks._run_benchmark_pass(
            entry={"tcl": "import time; time.sleep(10)", "benchmark_timeout_s": 0.05},
            engine="opensees",
            target=tmp_path / "output",
            launch=[sys.executable, "-c"],
            env={},
            verbose=False,
            repeat=1,
            warmup=0,
        )
