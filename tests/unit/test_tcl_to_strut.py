import importlib.util
import json
import shutil
import subprocess
import tempfile
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
TCL_TO_STRUT_PATH = REPO_ROOT / "scripts" / "tcl_to_strut.py"
RUN_CASE_PATH = REPO_ROOT / "scripts" / "run_case.py"
SYNTHETIC_GM_PATH = REPO_ROOT / "scripts" / "synthetic_ground_motion.py"
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "opensees"


def _load_tcl_to_strut_module():
    module_name = "strut_tcl_to_strut_test_module"
    spec = importlib.util.spec_from_file_location(module_name, TCL_TO_STRUT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


tcl_to_strut = _load_tcl_to_strut_module()
run_case_spec = importlib.util.spec_from_file_location(
    "strut_run_case_test_module", RUN_CASE_PATH
)
assert run_case_spec is not None
assert run_case_spec.loader is not None
run_case = importlib.util.module_from_spec(run_case_spec)
sys.modules["strut_run_case_test_module"] = run_case
run_case_spec.loader.exec_module(run_case)


synthetic_gm_spec = importlib.util.spec_from_file_location(
    "strut_synthetic_ground_motion_test_module", SYNTHETIC_GM_PATH
)
assert synthetic_gm_spec is not None
assert synthetic_gm_spec.loader is not None
synthetic_gm = importlib.util.module_from_spec(synthetic_gm_spec)
sys.modules["strut_synthetic_ground_motion_test_module"] = synthetic_gm
synthetic_gm_spec.loader.exec_module(synthetic_gm)

EX1A_BASIC_DIR = (
    "OpenSeesExamplesBasic/time_history_analysis_of_a_2d_elastic_cantilever_column"
)
EX2A_DIR = "OpenSeesExamplesAdvanced/opensees_example_2a_elastic_cantilever_column_with_variables"
EX5_DIR = (
    "OpenSeesExamplesAdvanced/"
    "opensees_example_5_2d_frame_3_story_3_bay_reinforced_concrete_section_steel_w_section"
)


def _copy_committed_example(rel_dir: str, root: Path) -> Path:
    """Copy one committed example directory to ``root/rel_dir``.

    Pinned downloads (real ground motions) that may be installed next to the
    committed Tcl are left out, so tests only see the synthetic motions they
    write themselves.
    """
    pinned = {
        entry["path"]
        for entry in json.loads(
            (FIXTURE_ROOT / "reference-data.lock.json").read_text(encoding="utf-8")
        )["files"]
    }
    source = FIXTURE_ROOT / rel_dir
    target = root / rel_dir
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir()):
        if path.is_file() and f"{rel_dir}/{path.name}" not in pinned:
            shutil.copy2(path, target / path.name)
    return target


def _write_synthetic_motion(path: Path, seed: int, dt: float, npts: int) -> None:
    synthetic_gm.write_motion(
        path, synthetic_gm.MotionParams(seed=seed, dt=dt, npts=npts, pga=0.3)
    )


def _convert_direct_tcl_manifest(case_name: str) -> dict:
    manifest = REPO_ROOT / "tests" / "validation" / case_name / "direct_tcl_case.json"
    entry = run_case._resolve_entry_tcl_from_manifest(manifest, REPO_ROOT)
    source_files = run_case._resolve_direct_tcl_source_files(entry, manifest)
    # A private context directory keeps parallel tests that convert the same
    # case from overwriting each other's generated Tcl.
    context_dir = Path(tempfile.mkdtemp(prefix=f"{case_name}_"))
    try:
        runtime_entry, _ = run_case.direct_tcl_support.prepare_direct_tcl_entry(
            entry,
            source_files or [entry],
            context_dir / "_direct_tcl_context",
            excluded_roots=[manifest.parent],
        )
        return tcl_to_strut.convert_tcl_to_case(runtime_entry, REPO_ROOT)
    finally:
        shutil.rmtree(context_dir, ignore_errors=True)


def test_prepare_direct_tcl_entry_upgrades_versioned_sourced_series(tmp_path: Path):
    bundle = tmp_path / "fixtures" / "example"
    bundle.mkdir(parents=True)
    entry = bundle / "entry.tcl"
    entry.write_text("source motion.tcl\n", encoding="utf-8")
    motion = bundle / "motion.tcl"
    original = (
        'set accel "Series -dt $dt -filePath $record -factor $scale"; # acceleration\n'
        'set disp "Series -dT $dt -filePath $record"\n'
        'set pathFirst "Path -filePath $record -dt $dt -factor $scale"\n'
        'set tagged "Series 7 -dt $dt -filePath $record"\n'
        "pattern UniformExcitation 2 1 -accel $accel\n"
    )
    motion.write_text(original, encoding="utf-8")
    manifest = tmp_path / "direct_tcl_case.json"
    manifest.write_text('{"tcl_source_version": "3.7.1"}', encoding="utf-8")

    runtime_entry, inputs = run_case._prepare_direct_tcl_entry(
        entry, tmp_path / "case", manifest_path=manifest
    )
    staged = runtime_entry.with_name(motion.name).read_text(encoding="utf-8")
    assert "timeSeries Path $accel -dt $dt -filePath $record -factor $scale" in staged
    assert "timeSeries Path $disp -dt $dt -filePath $record" in staged
    assert (
        "timeSeries Path $pathFirst -filePath $record -dt $dt -factor $scale" in staged
    )
    assert 'set tagged "Series 7 -dt $dt -filePath $record"' in staged
    assert "pattern UniformExcitation 2 1 -accel $accel" in staged
    assert motion in inputs
    assert motion.read_text(encoding="utf-8") == original
    assert runtime_entry.read_text(encoding="utf-8") == "source {entry.tcl}\n"

    unversioned_entry, _ = run_case._prepare_direct_tcl_entry(
        entry, tmp_path / "unversioned"
    )
    assert (
        unversioned_entry.with_name(motion.name).read_text(encoding="utf-8") == original
    )


def test_prepare_direct_tcl_entry_preserves_legacy_mass_arity_in_source(tmp_path: Path):
    bundle_root = tmp_path / "OpenSeesExamplesAdvanced"
    script_dir = bundle_root / "example"
    script_dir.mkdir(parents=True, exist_ok=True)
    entry = script_dir / "Example.tcl"
    entry.write_text(
        "\n".join(
            [
                "model BasicBuilder -ndm 2 -ndf 3",
                "node 21 0.0 0.0",
                "set nodeID 21",
                "set MassNode 1.0",
                "mass $nodeID $MassNode 0.0 0.0 0.0 0.0 0.0;",
                "",
            ]
        ),
        encoding="utf-8",
    )

    runtime_entry, _ = run_case._prepare_direct_tcl_entry(
        entry, tmp_path / "case_root", [entry]
    )

    mirrored_entry = runtime_entry.parent / "Example.tcl"
    mirrored_text = mirrored_entry.read_text(encoding="utf-8")
    assert "mass $nodeID $MassNode 0.0 0.0 0.0 0.0 0.0;" in mirrored_text

    opensees_wrapper = run_case._prepare_opensees_compat_entry(runtime_entry)
    wrapper_text = opensees_wrapper.read_text(encoding="utf-8")
    assert "rename section __strut_builtin_section" in wrapper_text
    assert "set args [linsert $args 2 -GJ 1.0e-12]" in wrapper_text
    assert "rename nDMaterial" not in wrapper_text
    assert "rename mass __strut_builtin_mass" in wrapper_text
    assert f"source {{{runtime_entry.name}}}" in wrapper_text


def test_legacy_fiber_upgrade_uses_active_dimension_and_hashes_helpers(tmp_path: Path):
    from direct_tcl_dialects import PINNED_TCL_VERSION

    bundle = tmp_path / "fixtures" / "bundle"
    bundle.mkdir(parents=True)
    entry = bundle / "entry.tcl"
    entry.write_text("source fibers.tcl\n", encoding="utf-8")
    helper = bundle / "fibers.tcl"
    original = (
        b"proc legacy {tag} {\r\n"
        b"    section fiberSec $tag { fiber 1 2 1 1 }\r\n"
        b"}\r\n"
        b"section Fiber 3 -GJ 2.0 {}\r\n"
        b"section Fiber 4 -torsion 8 {}\r\n"
        b"# section Fiber 5 {}\r\n"
    )
    helper.write_bytes(original)
    manifest = tmp_path / "direct_tcl_case.json"
    manifest.write_text('{"tcl_source_version": "3.0.2"}', encoding="utf-8")

    runtime_entry, hash_inputs = run_case._prepare_direct_tcl_entry(
        entry, tmp_path / "case", manifest_path=manifest
    )
    mirrored_helper = runtime_entry.with_name(helper.name)
    mirrored = mirrored_helper.read_bytes()
    assert mirrored_helper in hash_inputs
    assert helper.read_bytes() == original
    assert (
        mirrored.splitlines(keepends=True)[2:] == original.splitlines(keepends=True)[2:]
    )

    builder = tcl_to_strut.TclStrutBuilder(runtime_entry, REPO_ROOT)
    interp = builder.interp
    captured = []
    interp.createcommand("section", lambda *args: captured.append(args) or "")
    interp.eval(f"source {{{runtime_entry}}}")
    interp.eval("model BasicBuilder -ndm 2; legacy 1; wipe")
    interp.eval("set ndm 3; model BasicBuilder -ndm $ndm; legacy 2")
    assert captured == [
        ("Fiber", "3", "-GJ", "2.0", ""),
        ("Fiber", "4", "-torsion", "8", ""),
        ("fiberSec", "1", " fiber 1 2 1 1 "),
        ("fiberSec", "2", "-GJ", "1.0e-10", " fiber 1 2 1 1 "),
    ]

    unversioned, _ = run_case._prepare_direct_tcl_entry(entry, tmp_path / "unversioned")
    assert unversioned.with_name(helper.name).read_bytes() == original
    manifest.write_text(json.dumps({"tcl_source_version": PINNED_TCL_VERSION}))
    pinned, pinned_inputs = run_case._prepare_direct_tcl_entry(
        entry, tmp_path / "pinned", manifest_path=manifest
    )
    assert pinned.with_name(helper.name).read_bytes() == original
    assert pinned.with_name(helper.name) not in pinned_inputs


def test_gallery_tcl_upgrade_translates_supported_forms(tmp_path: Path):
    from direct_tcl_dialects import upgrade_mirrored_tcl

    script = tmp_path / "gallery.tcl"
    script.write_bytes(
        b"# model basic 2 3\n"
        b"model basic 2 3; # model dimensions\n"
        b"model basic -ndm 3\n"
        b"model BasicBuilder $ndm\n"
        b"section FiberSec 8 -GJ 9.0 {}\n"
        b"nDMaterial DruckerPrager 2 \\\n"
        b"    -G $G -K $K -Fy 5 -Rvol 0.4 -Rbar 0.3 -Fo 6 -Fs 7 \\\n"
        b"    -Hsat 0.8 -H 9 -theta 0.1 -delta2 0.2; # material\n"
        b"nDMaterial DruckerPrager 3 -K 20 -unsupported 1\n"
        b'element SSPquad $tag 1 2 3 4 0.5 "PlaneStrain" 2 7.0 8.0 9.0 10.0\n'
        b"element SSPquad $tag 5 6 7 8 $thick PlaneStress $mat $p $rho\n"
        b"section LayeredShell $numLayers $thickness 1 $thickness 1\n"
        b"verify value [getTime] 3\n"
    )
    assert upgrade_mirrored_tcl("openseesrt-fd3958f", tmp_path) == [script]
    assert script.read_bytes() == (
        b"# model basic 2 3\n"
        b"model BasicBuilder -ndm 2 -ndf 3; # model dimensions\n"
        b"model basic -ndm 3\n"
        b"model BasicBuilder -ndm $ndm\n"
        b"section Fiber 8 -GJ 9.0 {}\n"
        b"nDMaterial DruckerPrager 2 $K $G 5 0.4 0.3 7 6 0.8 0.2 9 0.1 0.0 101.0; # material\n"
        b"nDMaterial DruckerPrager 3 -K 20 -unsupported 1\n"
        b'element SSPquad $tag 1 2 3 4 2 "PlaneStrain" 0.5 9.0 10.0\n'
        b"element SSPquad $tag 5 6 7 8 $mat PlaneStress $thick {*}[lrange [list $p $rho] 2 end]\n"
        b"section LayeredShell $numLayers $thickness 1 $thickness 1\n"
        b"verify value [getTime] 3\n"
    )


def test_tcl_dialect_upgrade_follows_registry_to_binary_pin(
    tmp_path: Path, monkeypatch
):
    import direct_tcl_dialects as dialects

    script = tmp_path / "legacy.tcl"
    script.write_bytes(b"section Fiber 1 {}\n")
    monkeypatch.setattr(dialects, "PINNED_TCL_VERSION", "3.8.0")
    monkeypatch.setitem(
        dialects.TCL_UPGRADES,
        "3.7.1",
        ("3.8.0", lambda text: text.replace(b"1.0e-10", b"checked-after-fiber")),
    )
    dialects.upgrade_mirrored_tcl("3.0.2", tmp_path)
    assert b"-GJ checked-after-fiber" in script.read_bytes()
    with pytest.raises(ValueError, match="no Tcl upgrade path"):
        dialects.upgrade_mirrored_tcl("unknown", tmp_path)


def test_prepare_direct_tcl_entry_injects_missing_w_section_tags(tmp_path: Path):
    bundle_root = tmp_path / "OpenSeesExamplesAdvanced"
    script_dir = (
        bundle_root
        / "opensees_example_6_generic_2d_frame_n_story_n_bay_reinforced_concrete_section_steel_w_section"
    )
    script_dir.mkdir(parents=True, exist_ok=True)
    entry = script_dir / "Ex6.genericFrame2D.build.InelasticFiberWSection.tcl"
    entry.write_text(
        "\n".join(
            [
                "# define MATERIAL properties ----------------------------------------",
                "set matIDhard 1",
                "Wsection  $ColSecTag $matIDhard 1 1 1 1 1 1 1 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    runtime_entry, _ = run_case._prepare_direct_tcl_entry(
        entry, tmp_path / "case_root", [entry]
    )

    mirrored_text = (runtime_entry.parent / entry.name).read_text(encoding="utf-8")
    assert "set ColSecTag 1" in mirrored_text
    assert "set BeamSecTag 4" in mirrored_text


def test_prepare_direct_tcl_entry_trims_legacy_2d_pushover_load(tmp_path: Path):
    script_dir = tmp_path / "bundle" / "example"
    script_dir.mkdir(parents=True)
    entry = script_dir / "Ex2a.Canti2D.ElasticElement.Push.tcl"
    original = "load 2 0 -100 0\n\tload 2 $Hload 0.0 0.0 0.0 0.0 0.0; # lateral load\n"
    entry.write_text(original, encoding="utf-8")

    runtime_entry, _ = run_case._prepare_direct_tcl_entry(
        entry, tmp_path / "case_root", [entry]
    )
    assert entry.read_text(encoding="utf-8") == original
    assert (runtime_entry.parent / entry.name).read_text(encoding="utf-8") == (
        "load 2 0 -100 0\n\tload 2 $Hload 0.0 0.0; # lateral load\n"
    )


def test_convert_starts_recorders_at_their_registration_stage(tmp_path: Path):
    entry = tmp_path / "record_after_gravity.tcl"
    entry.write_text(
        "\n".join(
            [
                "model BasicBuilder -ndm 2 -ndf 3",
                "node 1 0 0",
                "node 2 1 0",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 1.0 200.0 1.0 1",
                "pattern Plain 1 Linear {load 2 0 -1 0}",
                "recorder Node -file early.out -node 2 -dof 2 disp",
                "integrator LoadControl 0.1",
                "analysis Static",
                "analyze 2",
                "recorder EnvelopeElement -file late.out -time -ele 1 forces",
                "analyze 3",
                "",
            ]
        ),
        encoding="utf-8",
    )
    case = tcl_to_strut.convert_tcl_to_case(entry, REPO_ROOT)
    assert [stage["analysis"]["steps"] for stage in case["analysis"]["stages"]] == [
        2,
        3,
    ]
    assert "start_stage" not in case["recorders"][0]
    assert case["recorders"][1]["start_stage"] == 1


def test_convert_removes_only_the_requested_recorder_group(tmp_path: Path):
    entry = tmp_path / "remove_recorder.tcl"
    entry.write_text(
        """model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 1.0 200.0 1.0 1
pattern Plain 1 Linear {load 2 0 -1 0}
set group [recorder Node -file early.out -node 1 2 -dof 2 disp]
recorder Node -file persistent.out -node 2 -dof 2 disp
integrator LoadControl 0.1
analysis Static
analyze 2
remove recorder $group
set pending [recorder Node -file pending.out -node 2 -dof 2 disp]
remove recorder $pending
analyze 3
remove recorders
analyze 1
""",
        encoding="utf-8",
    )
    case = tcl_to_strut.convert_tcl_to_case(entry, REPO_ROOT)
    assert [stage["analysis"]["steps"] for stage in case["analysis"]["stages"]] == [
        2,
        3,
        1,
    ]
    assert [(r["output"], r["end_stage"]) for r in case["recorders"]] == [
        ("early", 1),
        ("early", 1),
        ("persistent", 2),
    ]


def test_resolve_json_case_root_keeps_generated_case_json_in_canonical_case_dir(
    tmp_path: Path,
):
    repo_root = tmp_path / "repo"
    case_root = repo_root / "tests" / "validation" / "example_case"
    generated_case_json = case_root / "generated" / "case.json"
    generated_case_json.parent.mkdir(parents=True, exist_ok=True)
    generated_case_json.write_text("{}\n", encoding="utf-8")

    case_name, resolved_case_root, resolved_case_json = (
        run_case._resolve_json_case_root(repo_root, generated_case_json)
    )

    assert case_name == "example_case"
    assert resolved_case_root == case_root.resolve()
    assert resolved_case_json == generated_case_json.resolve()


def test_explicit_time_series_does_not_replace_inline_gravity(tmp_path: Path):
    entry = tmp_path / "frame.tcl"
    entry.write_text(
        """model Basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
mass 2 1 0
uniaxialMaterial Elastic 1 1000
element truss 1 1 2 1 1
pattern Plain 1 Linear {load 2 1 0}
integrator LoadControl 1
analysis Static
analyze 1
loadConst -time 0
timeSeries Constant 1 -factor 2
pattern UniformExcitation 2 1 -accel 1
wipeAnalysis
integrator Newmark 0.5 0.25
analysis Transient
analyze 1 0.01
""",
        encoding="utf-8",
    )
    case = tcl_to_strut.convert_tcl_to_case(entry, tmp_path)
    gravity, transient = case["analysis"]["stages"]
    series_by_tag = {series["tag"]: series for series in case["time_series"]}
    assert series_by_tag[gravity["pattern"]["time_series"]]["type"] == "Linear"
    assert transient["pattern"]["accel"] == 1
    assert series_by_tag[1]["type"] == "Constant"


def test_convert_stops_loop_waiting_on_stubbed_response(tmp_path: Path):
    entry = tmp_path / "pushover.tcl"
    # LoadControl gives no displacement prediction, so `nodeDisp` stays 0 and
    # the loop would run fake steps until the memory cap. `catch` must not
    # swallow the stop.
    entry.write_text(
        """model Basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 1000
element truss 1 1 2 1 1
pattern Plain 1 Linear {load 2 1 0}
integrator LoadControl 1
analysis Static
set d 0.0
while {$d < 1.0} {
    catch {analyze 1; set d [nodeDisp 2 1]}
}
""",
        encoding="utf-8",
    )
    with pytest.raises(tcl_to_strut.TclToStrutError, match="needs the live Tcl runner"):
        tcl_to_strut.convert_tcl_to_case(entry, tmp_path)


def test_convert_ex1a_builds_staged_case(tmp_path: Path):
    example_dir = _copy_committed_example(EX1A_BASIC_DIR, tmp_path)
    _write_synthetic_motion(example_dir / "A10000.tcl", seed=1, dt=0.005, npts=7990)
    entry = example_dir / "Ex1a.Canti2D.EQ.modif.tcl"

    case = tcl_to_strut.convert_tcl_to_case(entry, tmp_path)

    assert case["analysis"]["type"] == "staged"
    assert len(case["analysis"]["stages"]) == 2

    gravity = case["analysis"]["stages"][0]
    dynamic = case["analysis"]["stages"][1]

    assert gravity["analysis"]["type"] == "static_nonlinear"
    assert gravity["analysis"]["steps"] == 10
    assert gravity["load_const"] == {"time": 0.0}
    assert gravity["pattern"] == {"type": "Plain", "tag": 1, "time_series": 1}
    assert gravity["loads"] == [{"node": 2, "dof": 2, "value": -2000.0}]
    assert case["pattern"] == {"type": "Plain", "tag": 1, "time_series": 1}
    assert case["loads"] == [{"node": 2, "dof": 2, "value": -2000.0}]

    assert dynamic["analysis"]["type"] == "transient_linear"
    assert dynamic["analysis"]["steps"] == 3995
    assert dynamic["analysis"]["dt"] == 0.01
    assert dynamic["pattern"] == {
        "type": "UniformExcitation",
        "tag": 2,
        "direction": 1,
        "accel": 2,
    }
    assert dynamic["rayleigh"]["betaKComm"] == pytest.approx(0.007997, rel=5e-4)

    assert case["time_series"] == [
        {"type": "Linear", "tag": 1, "factor": 1.0},
        {
            "type": "Path",
            "tag": 2,
            "dt": 0.005,
            "values_path": str((entry.parent / "A10000.tcl").resolve()),
            "factor": 386.0,
        },
    ]

    recorders = {rec["type"]: rec for rec in case["recorders"]}
    assert recorders["node_displacement"]["raw_path"] == "Data/DFree.out"
    assert recorders["node_displacement"]["include_time"] is True
    assert recorders["drift"]["raw_path"] == "Data/Drift.out"
    assert recorders["element_force"]["raw_path"] == "Data/FCol.out"


def test_convert_example31_preserves_initialize_profilespd_and_rcm():
    entry = (
        REPO_ROOT
        / "tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts"
        / "Example3.1.tcl"
    )

    case = tcl_to_strut.convert_tcl_to_case(entry, REPO_ROOT)

    assert case["analysis"]["type"] == "staged"
    assert len(case["analysis"]["stages"]) == 1
    stage = case["analysis"]["stages"][0]

    assert stage["initialize"] is True
    assert stage["analysis"]["type"] == "static_nonlinear"
    assert stage["analysis"]["steps"] == 10
    assert stage["analysis"]["constraints"] == "Transformation"
    assert stage["analysis"]["numberer"] == "RCM"
    assert stage["analysis"]["system"] == "ProfileSPD"
    assert stage["analysis"]["algorithm"] == "Newton"
    assert stage["analysis"]["test_type"] == "NormDispIncr"
    assert stage["analysis"]["integrator"]["type"] == "LoadControl"
    assert stage["analysis"]["integrator"]["step"] == pytest.approx(0.1)
    assert [element["type"] for element in case["elements"]] == [
        "forceBeamColumn2d",
        "forceBeamColumn2d",
        "elasticBeamColumn2d",
    ]
    assert case["elements"][0]["geomTransf"] == "Corotational"
    assert case["elements"][1]["geomTransf"] == "Corotational"
    assert case["elements"][2]["geomTransf"] == "Linear"


def test_convert_advanced_ex1a_eq_accepts_plural_element_deformations():
    entry = (
        REPO_ROOT
        / "tests/fixtures/opensees/OpenSeesExamplesAdvanced"
        / "opensees_example_1a_2d_elastic_cantilever_column"
        / "Ex1a.Canti2D.EQ.tcl"
    )

    case = tcl_to_strut.convert_tcl_to_case(entry, REPO_ROOT)

    recorders = {rec["output"]: rec for rec in case["recorders"]}
    assert recorders["DCol"]["type"] == "element_deformation"
    assert recorders["DCol"]["raw_path"] == "Data/DCol.out"
    assert recorders["DCol"]["include_time"] is True
    assert recorders["DCol"]["parity"] is False


def test_convert_advanced_ex1b_eq_expands_grouped_drift_nodes():
    entry = (
        REPO_ROOT
        / "tests/fixtures/opensees/OpenSeesExamplesAdvanced"
        / "opensees_example_1b_elastic_portal_frame"
        / "Ex1b.Portal2D.EQ.tcl"
    )

    case = tcl_to_strut.convert_tcl_to_case(entry, REPO_ROOT)

    drifts = [rec for rec in case["recorders"] if rec["type"] == "drift"]
    assert len(drifts) == 2
    assert {(rec["i_node"], rec["j_node"]) for rec in drifts} == {(1, 3), (2, 4)}
    assert all(rec["raw_path"] == "Data/Drift.out" for rec in drifts)
    assert all(rec["include_time"] is True for rec in drifts)


def test_convert_uniform_excitation_accepts_inline_sine_and_vel0(tmp_path: Path):
    script = tmp_path / "uniform_sine.tcl"
    script.write_text(
        "\n".join(
            (
                "model BasicBuilder -ndm 2 -ndf 2",
                "node 1 0 0",
                "node 2 1 0",
                "fix 1 1 1",
                "fix 2 0 1",
                'pattern UniformExcitation 400 1 -accel "Sine 0.0 3.0 0.35 -factor 193.2" -vel0 -10.76',
                "integrator Newmark 0.5 0.25",
                "analysis Transient",
                "analyze 3 0.01",
                "",
            )
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["time_series"] == [
        {
            "type": "Trig",
            "tag": 1,
            "t_start": 0.0,
            "t_finish": 3.0,
            "period": 0.35,
            "factor": pytest.approx(193.2),
        }
    ]
    stage = case["analysis"]["stages"][0]
    assert stage["pattern"] == {
        "type": "UniformExcitation",
        "tag": 400,
        "direction": 1,
        "accel": 1,
        "vel0": pytest.approx(-10.76),
    }


def test_convert_multiple_support_pattern_downgrades_to_none_with_parity_disabled(
    tmp_path: Path,
):
    gm_path = tmp_path / "gm.g3"
    gm_path.write_text("0.0\n0.1\n", encoding="utf-8")
    script = tmp_path / "multiple_support.tcl"
    script.write_text(
        "\n".join(
            (
                "model BasicBuilder -ndm 2 -ndf 2",
                "node 1 0 0",
                "node 2 1 0",
                "fix 1 1 1",
                "fix 2 0 1",
                "pattern MultipleSupport 400 {",
                f'  groundMotion 500 Plain -disp "Series -dt 0.01 -filePath {gm_path} -factor 1.0"',
                "  imposedMotion 1 1 500",
                "}",
                "recorder Node -file Data/DFree.out -time -node 2 -dof 1 disp",
                "integrator Newmark 0.5 0.25",
                "analysis Transient",
                "analyze 2 0.01",
                "",
            )
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    stage = case["analysis"]["stages"][0]
    assert stage["pattern"] == {"type": "None"}
    assert all(recorder.get("parity") is False for recorder in case["recorders"])


@pytest.mark.parametrize(
    "arguments, expected",
    [
        ("1 2", {"materials": [1, 2]}),
        (
            "1 2 -iter 25 1e-15",
            {"materials": [1, 2], "maxIterations": 25, "tolerance": 1e-15},
        ),
    ],
)
def test_convert_series_material(tmp_path: Path, arguments, expected):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "series.tcl", REPO_ROOT)
    builder._cmd_uniaxial_material("Steel02", "1", "10", "1000", "0.04")
    builder._cmd_uniaxial_material("Elastic", "2", "2000")
    builder._cmd_uniaxial_material("Series", "3", *arguments.split())
    assert builder.materials_by_id[3]["params"] == expected


@pytest.mark.parametrize(
    "arguments, message",
    [
        ("8", "Series requires existing child materials"),
        ("1 -iter 2", "Series -iter expects maxIterations and tolerance"),
    ],
)
def test_convert_series_rejects_invalid_arguments(tmp_path: Path, arguments, message):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "series.tcl", REPO_ROOT)
    builder._cmd_uniaxial_material("Elastic", "1", "1000")
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        builder._cmd_uniaxial_material("Series", "3", *arguments.split())


@pytest.mark.parametrize("material_type", ["InitStrain", "InitStrainMaterial"])
def test_convert_init_strain_material(tmp_path: Path, material_type):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "init-strain.tcl", REPO_ROOT)
    builder._cmd_uniaxial_material("Steel02", "1", "10", "1000", "0.04")
    builder._cmd_uniaxial_material(material_type, "3", "1", "0.013")
    assert builder.materials_by_id[3] == {
        "id": 3,
        "type": "InitStrainMaterial",
        "params": {"material": 1, "epsInit": 0.013},
    }
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match="expects tag existingMaterial epsInit"
    ):
        builder._cmd_uniaxial_material(material_type, "4", "8", "0.01")


@pytest.mark.parametrize(
    "arguments, expected",
    [
        (("1000",), {"E": 1000.0}),
        (("1000", "4.5"), {"E": 1000.0, "eta": 4.5}),
        (("1000", "0", "0"), {"E": 1000.0, "eta": 0.0, "Eneg": 0.0}),
        (("1000", "4.5", "640"), {"E": 1000.0, "eta": 4.5, "Eneg": 640.0}),
    ],
)
def test_convert_elastic_optional_parameters(tmp_path: Path, arguments, expected):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "elastic.tcl", REPO_ROOT)
    builder._cmd_uniaxial_material("Elastic", "1", *arguments)
    assert builder.materials_by_id[1]["params"] == expected
    with pytest.raises(tcl_to_strut.TclToStrutError, match="Elastic expects tag E"):
        builder._cmd_uniaxial_material("Elastic", "2", "1000", "0", "640", "extra")


@pytest.mark.parametrize(
    "material_type, arguments, expected",
    [
        (
            "ElasticMultiLinear",
            "1.3 -strain -0.04 0.02 -stress -9 7",
            {"eta": 1.3, "strains": [-0.04, 0.02], "stresses": [-9.0, 7.0]},
        ),
        (
            "MultiLinear",
            "0.02 8 0.04 9",
            {"strains": [0.02, 0.04], "stresses": [8.0, 9.0]},
        ),
        (
            "ElasticPPGap",
            "900 15 0.003",
            {"E": 900.0, "Fy": 15.0, "gap": 0.003},
        ),
        (
            "ElasticPPGap",
            "900 -15 -0.003 0.1 Damage",
            {"E": 900.0, "Fy": -15.0, "gap": -0.003, "eta": 0.1, "damage": True},
        ),
        (
            "ElasticBilinear",
            "900 50 -0.012 800 40 0.015",
            {
                "E1P": 900.0,
                "E2P": 50.0,
                "eps2P": -0.012,
                "E1N": 800.0,
                "E2N": 40.0,
                "eps2N": 0.015,
            },
        ),
    ],
)
def test_convert_piecewise_uniaxial_material(
    tmp_path: Path, material_type, arguments, expected
):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "piecewise.tcl", REPO_ROOT)
    builder._cmd_uniaxial_material(material_type, "1", *arguments.split())
    definition = builder.materials_by_id[1]
    assert definition["params"] == expected
    assert definition["type"] == (
        "ElasticBilin" if material_type == "ElasticBilinear" else material_type
    )


@pytest.mark.parametrize(
    "material_type, arguments, message",
    [
        ("ElasticMultiLinear", "-strain 0.02 0.01 -stress 1 2", "strictly increasing"),
        (
            "ElasticMultiLinear",
            "-strain 0.01 0.02 -stress 1",
            "equal strain and stress",
        ),
        ("MultiLinear", "0.01 5 0.02", "expects tag strain1 stress1"),
        ("ElasticPPGap", "900 15 0.003 0.1 unknown", "expects damage or noDamage"),
        ("ElasticBilin", "900 50 0.012 800", "expects tag E1P E2P"),
    ],
)
def test_convert_piecewise_uniaxial_material_rejects_invalid_arguments(
    tmp_path: Path, material_type, arguments, message
):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "piecewise.tcl", REPO_ROOT)
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        builder._cmd_uniaxial_material(material_type, "1", *arguments.split())


@pytest.mark.parametrize(
    "mode, expected", [("Cycle", "cycle"), ("DamageEnergy", "energy")]
)
def test_convert_pinching4_damage_modes(tmp_path: Path, mode, expected):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "pinching4.tcl", REPO_ROOT)
    values = "10 .007 14 .02 13 .04 7 .08 .45 .35 .1 .15 .13 1 1.1 .5 .08 .10 1 .9 .3 .1 .25 1.1 1 .45 10"
    builder._cmd_uniaxial_material("Pinching4", "1", *values.split(), mode)
    assert builder.materials_by_id[1]["params"] == {
        "damage": expected,
        "values": list(map(float, values.split())),
    }
    with pytest.raises(tcl_to_strut.TclToStrutError, match="expects cycle or energy"):
        builder._cmd_uniaxial_material("Pinching4", "2", *values.split(), "other")


@pytest.mark.parametrize(
    "material, arguments, key, expected",
    [
        (
            "ReinforcingSteel",
            "60 95 29000 600 .012 .12 -DMBuck 8 .9 -IsoHard 2 .1",
            "values",
            [
                60,
                95,
                29000,
                600,
                0.012,
                0.12,
                2,
                8,
                0.9,
                1,
                0.5,
                0,
                -4.46,
                0,
                1 / 3,
                18,
                4,
                2,
                0.1,
            ],
        ),
        ("Concrete04", "5 .002 .006 4200 .55 .004 .15", "beta", 0.15),
        ("Concrete06", "5 .002 2 1.2 .55 .44 .00015 .45 .65", "alphaT", 0.65),
        (
            "Steel4",
            "60 29000 -kin .02 21 .17 .13 -mem 0 -init 7",
            "values",
            [
                60,
                29000,
                0.02,
                21,
                0.17,
                0.13,
                0.02,
                21,
                0.17,
                0.13,
                0,
                1,
                0,
                50,
                0,
                0,
                1,
                0,
                50,
                6e9,
                50,
                6e9,
                50,
                0,
                7,
            ],
        ),
        (
            "BoucWen",
            ".11 1500 1.7 32 51 .93 .021 .085 .13 1e-10 35",
            "maxIterations",
            35,
        ),
        ("SelfCentering", "1000 160 8 .65 .023 .038 2.8", "BearDef", 0.038),
        (
            "IMKBilin",
            "1000 .012 .04 .13 10 1.25 .27 -.013 -.035 -.112 -8.5 1.18 .22 .95 .75 1.15 1 1 1 1 .8",
            "values",
            [
                1000,
                0.012,
                0.04,
                0.13,
                10,
                1.25,
                0.27,
                -0.013,
                -0.035,
                -0.112,
                -8.5,
                1.18,
                0.22,
                0.95,
                0.75,
                1.15,
                1,
                1,
                1,
                1,
                0.8,
            ],
        ),
        (
            "IMKPinching",
            "1000 .012 .04 .13 10 1.25 .27 -.013 -.035 -.112 -8.5 1.18 .22 .95 .75 1.05 1.15 1 1 1 1 1 .8 .38 .45",
            "values",
            [
                1000,
                0.012,
                0.04,
                0.13,
                10,
                1.25,
                0.27,
                -0.013,
                -0.035,
                -0.112,
                -8.5,
                1.18,
                0.22,
                0.95,
                0.75,
                1.05,
                1.15,
                1,
                1,
                1,
                1,
                1,
                0.8,
                0.38,
                0.45,
            ],
        ),
    ],
)
def test_convert_advanced_uniaxial_material(
    tmp_path, material, arguments, key, expected
):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "material.tcl", REPO_ROOT)
    builder._cmd_uniaxial_material(material, "1", *arguments.split())
    assert builder.materials_by_id[1]["params"][key] == expected


def test_convert_hysteretic_sm_xy_envelope_and_options(tmp_path):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "material.tcl", REPO_ROOT)
    args = "-posEnvXY .01 10 .06 20 -pinch .4 -damage -.03 .001 -rotY .004"
    builder._cmd_uniaxial_material("HystereticSM", "1", *args.split())
    values = builder.materials_by_id[1]["params"]["values"]
    assert values[:4] == pytest.approx([10, 0.01, 12, 0.02])
    assert values[:14] == values[14:28]
    assert values[28:] == [0.4, 0.4, -0.03, 0.001, 0, 0, 0, 0.004, 0.004]
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match="unsupported HystereticSM option"
    ):
        builder._cmd_uniaxial_material("HystereticSM", "2", *args.split(), "-unknown")


@pytest.mark.parametrize(
    "material, arguments, message",
    [
        ("ReinforcingSteel", "60 95 29000 600 .012 .12 -DMBuck 8 1.2", "alpha must be"),
        ("Concrete04", "5 .002 .006 4200 .55", "Concrete04 expects"),
        ("Concrete06", "5 .002 2 1.2 .55 .44 .00015 .45", "Concrete06 expects"),
        ("Steel4", "60 29000 -asym -kin .02 21 .1 .2", "expects 8 numbers"),
        ("BoucWen", ".11 1500 1.7 32 51 .93 .021 .085", "BoucWen expects"),
        ("SelfCentering", "1000 160 8", "SelfCentering expects"),
        ("IMKBilin", "1000", "21 parameters"),
        ("IMKPinching", "1000", "25 parameters"),
    ],
)
def test_convert_advanced_uniaxial_material_rejects_invalid_arguments(
    tmp_path, material, arguments, message
):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "material.tcl", REPO_ROOT)
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        builder._cmd_uniaxial_material(material, "1", *arguments.split())


@pytest.mark.parametrize(
    "fixture",
    [
        "elastic_damped",
        "elastic_multilinear",
        "multilinear",
        "elastic_pp_gap",
        "init_stress",
        "pinching4_cycle",
        "reinforcing_steel_buckling",
        "concrete04",
        "concrete06",
        "steel4",
        "bouc_wen",
        "self_centering",
        "hysteretic_sm",
        "imk_bilin",
        "imk_pinching",
    ],
)
def test_uniaxial_material_tcl_json_round_trip(tmp_path: Path, fixture):
    source = (
        REPO_ROOT / "tests" / "fixtures" / "strut_parity" / f"material_{fixture}.tcl"
    )
    materials = tcl_to_strut.convert_tcl_to_case(source, REPO_ROOT)["materials"]
    case = {
        "model": {"ndm": 2, "ndf": 2},
        "nodes": [],
        "elements": [],
        "materials": materials,
        "analysis": {"type": "static_linear", "steps": 1},
    }
    case_path = tmp_path / "input.json"
    case_path.write_text(json.dumps(case), encoding="utf-8")
    output_path = tmp_path / "round_trip.tcl"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/json_to_tcl.py"),
            case_path,
            output_path,
        ],
        check=True,
    )
    builder = tcl_to_strut.TclStrutBuilder(output_path, REPO_ROOT)
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("uniaxialMaterial "):
            builder._cmd_uniaxial_material(*line.split()[1:])
    assert builder.materials == materials


@pytest.mark.parametrize("material_type", ["InitStress", "InitStressMaterial"])
def test_convert_init_stress_material(tmp_path: Path, material_type):
    builder = tcl_to_strut.TclStrutBuilder(tmp_path / "init-stress.tcl", REPO_ROOT)
    builder._cmd_uniaxial_material("Steel02", "1", "10", "1000", "0.04")
    builder._cmd_uniaxial_material(material_type, "3", "1", "10.8")
    assert builder.materials_by_id[3] == {
        "id": 3,
        "type": "InitStressMaterial",
        "params": {"material": 1, "sigInit": 10.8},
    }
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match="expects tag existingMaterial sigInit"
    ):
        builder._cmd_uniaxial_material(material_type, "4", "8", "0.01")


def test_convert_hardening_uniaxial_material_preserves_parameters(tmp_path: Path):
    script = tmp_path / "hardening_material.tcl"
    script.write_text(
        "\n".join(
            (
                "model BasicBuilder -ndm 2 -ndf 2",
                "node 1 0 0",
                "node 2 1 0",
                "fix 1 1 1",
                "uniaxialMaterial Hardening 1 29000.0 60.0 2000.0 1000.0 0.25",
                "element truss 1 1 2 1.0 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "  load 2 1.0 0.0",
                "}",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            )
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["materials"][0] == {
        "id": 1,
        "type": "Hardening",
        "params": {
            "E": 29000.0,
            "sigmaY": 60.0,
            "Hiso": 2000.0,
            "Hkin": 1000.0,
            "eta": 0.25,
        },
    }


def test_convert_drops_load_with_oversized_vector(tmp_path: Path):
    script = tmp_path / "oversized_load.tcl"
    script.write_text(
        "\n".join(
            (
                "model BasicBuilder -ndm 2 -ndf 3",
                "node 1 0 0",
                "node 2 0 1",
                "fix 1 1 1 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "  load 2 5.0 0.0 0.0 0.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            )
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case.get("loads", []) == []


def test_convert_displacement_control_with_empty_plain_pattern_is_noop(tmp_path: Path):
    script = tmp_path / "disp_control_empty_pattern.tcl"
    script.write_text(
        "\n".join(
            (
                "model BasicBuilder -ndm 2 -ndf 3",
                "node 1 0 0",
                "node 2 0 1",
                "fix 1 1 1 1",
                "timeSeries Linear 1",
                "pattern Plain 10 1 {",
                "  load 2 0.0 -1.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "loadConst -time 0.0",
                "pattern Plain 1 1 {",
                "  load 2 5.0 0.0 0.0 1.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Newton",
                "integrator DisplacementControl 2 1 0.1",
                "analysis Static",
                "analyze 5",
                "",
            )
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert len(case["analysis"]["stages"]) == 1
    assert case["analysis"]["stages"][0]["loads"] == [
        {"node": 2, "dof": 2, "value": -1.0}
    ]


def test_convert_displacement_control_preserves_zero_increment(tmp_path: Path):
    script = tmp_path / "disp_control_zero_step.tcl"
    script.write_text(
        "\n".join(
            (
                "model BasicBuilder -ndm 2 -ndf 3",
                "node 1 0 0",
                "node 2 0 1",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 1.0 1000.0 1.0 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "  load 2 1.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Newton",
                "integrator DisplacementControl 2 1 0.0",
                "analysis Static",
                "analyze 2",
                "integrator DisplacementControl 2 1 0.1",
                "analyze 1",
                "",
            )
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    zero_stage, push_stage = (stage["analysis"] for stage in case["analysis"]["stages"])
    assert zero_stage["steps"] == 2
    assert zero_stage["integrator"]["du"] == 0.0
    assert push_stage["steps"] == 1
    assert push_stage["integrator"]["du"] == pytest.approx(0.1)


def test_convert_ex2a_eq_resolves_ground_motion_from_example_root_when_available(
    tmp_path: Path,
):
    # Same layout as the pinned fixtures: one copy of the motion in the bundle
    # root and one next to the example. The example's own copy wins.
    example_dir = _copy_committed_example(EX2A_DIR, tmp_path)
    _write_synthetic_motion(example_dir / "BM68elc.acc", seed=2, dt=0.01, npts=4000)
    _write_synthetic_motion(
        example_dir.parent / "BM68elc.acc", seed=3, dt=0.01, npts=4000
    )
    entry = example_dir / "Ex2a.Canti2D.ElasticElement.EQ.tcl"

    case = tcl_to_strut.convert_tcl_to_case(entry, tmp_path)

    assert case["time_series"][1]["values_path"] == str(
        (example_dir / "BM68elc.acc").resolve()
    )


def test_convert_reports_unknown_command_with_location(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text("wipe\nbogusCommand 1 2\n", encoding="utf-8")

    with pytest.raises(tcl_to_strut.TclToStrutError) as exc_info:
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    message = str(exc_info.value)
    assert "bogusCommand" in message
    assert str(script) in message
    assert "line 2" in message


def test_convert_typed_case_returns_dataclass_model(tmp_path: Path):
    example_dir = _copy_committed_example(EX1A_BASIC_DIR, tmp_path)
    _write_synthetic_motion(example_dir / "A10000.tcl", seed=4, dt=0.005, npts=7990)
    entry = example_dir / "Ex1a.Canti2D.EQ.modif.tcl"

    case = tcl_to_strut.convert_tcl_to_typed_case(entry, tmp_path)

    assert case.model.ndm == 2
    assert case.model.ndf == 3
    assert case.analysis.constraints == "Plain"
    assert case.time_series[1].data["values_path"] == str(
        (entry.parent / "A10000.tcl").resolve()
    )


def test_convert_ex5_keeps_transient_force_beam_recorders_in_parity(tmp_path: Path):
    # Originally read Ex5.Frame2D.complete.Dynamic.EQ.Uniform.tcl from the wiki's
    # Ex5Fram2DEQ.zip, which no longer exists. The manifest sources the same
    # build + EQ-uniform analysis scripts. The Tcl's ReadSMDFile proc opens
    # ../GMfiles/H-e12140.at2 and takes DT from the PEER header, so a synthetic
    # record goes there. It is named like the wiki zip member (H-E12140.AT2),
    # which only resolves through the converter's case-insensitive lookup.
    example_dir = _copy_committed_example(EX5_DIR, tmp_path)
    gm_dt = 0.004
    gm_npts = 2500
    _write_synthetic_motion(
        example_dir.parent / "GMfiles" / "H-E12140.AT2",
        seed=5,
        dt=gm_dt,
        npts=gm_npts,
    )
    manifest_data = json.loads(
        (
            REPO_ROOT
            / "tests/validation/opensees_example_ex5_frame2d_eq_uniform_rc_fiber"
            / "direct_tcl_case.json"
        ).read_text(encoding="utf-8")
    )
    entry = example_dir / Path(manifest_data["entry_tcl"]).name
    manifest_data["entry_tcl"] = str(entry)
    case_root = tmp_path / "validation" / manifest_data["name"]
    case_root.mkdir(parents=True)
    manifest = case_root / "direct_tcl_case.json"
    manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
    source_files = run_case._resolve_direct_tcl_source_files(entry, manifest)
    runtime_entry, _ = run_case._prepare_direct_tcl_entry(
        entry, case_root, source_files
    )

    case = tcl_to_strut.convert_tcl_to_case(runtime_entry, tmp_path)

    accel_series = [ts for ts in case["time_series"] if ts["type"] == "Path"]
    assert len(accel_series) == 1
    assert accel_series[0]["dt"] == pytest.approx(gm_dt)
    converted_values = Path(accel_series[0]["values_path"])
    assert converted_values.name.lower() == "h-e12140.g3"
    assert len(converted_values.read_text(encoding="ascii").split()) == gm_npts

    recorders = {}
    for recorder in case["recorders"]:
        key = (recorder["type"], recorder.get("output"))
        recorders[key] = recorder

    assert all(recorder.get("parity", True) for recorder in recorders.values())
    assert "parity_tolerance" not in case
    assert "parity_tolerance_by_category" not in case
    assert "parity_tolerance_by_recorder" not in case
    assert "parity_mode" not in case


def test_convert_ex9_2d_aggregator_moment_curvature_wrapper(tmp_path: Path):
    example_dir = (
        REPO_ROOT
        / "tests/fixtures/opensees/OpenSeesExamplesAdvanced"
        / "opensees_example_9_build_analyze_a_section_example"
    )
    entry = tmp_path / "Ex9.complete.Ex9AnalyzeMomentCurvature2D.tcl"
    entry.write_text(
        "\n".join(
            [
                f"source {{{example_dir / 'Ex9a.build.UniaxialSection2D.tcl'}}}",
                f"source {{{example_dir / 'Ex9.analyze.MomentCurvature2D.tcl'}}}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(entry, REPO_ROOT)

    assert case["model"] == {"ndm": 2, "ndf": 3}
    assert any(section["type"] == "AggregatorSection2d" for section in case["sections"])
    assert any(element["type"] == "zeroLengthSection" for element in case["elements"])
    assert case["analysis"]["type"] == "staged"
    recorders = {rec["type"]: rec for rec in case["recorders"]}
    assert recorders["node_displacement"]["raw_path"] == "data/Mphi.out"


def test_convert_rcframepushover_preserves_runtime_test_without_injected_fallback():
    entry = (
        REPO_ROOT
        / "tests/fixtures/opensees/OpenSeesExamplesBasic"
        / "reinforced_concrete_frame_pushover_analysis"
        / "RCFramePushover.tcl"
    )

    case = tcl_to_strut.convert_tcl_to_case(entry, REPO_ROOT)

    stages = case["analysis"]["stages"]
    assert len(stages) == 2

    gravity = stages[0]["analysis"]
    assert "step_retry" not in gravity

    pushover = stages[1]["analysis"]
    assert pushover["type"] == "static_nonlinear"
    assert pushover["integrator"]["type"] == "DisplacementControl"
    assert pushover["algorithm"] == "Newton"
    assert "step_retry" not in pushover
    assert pushover["test_type"] == "NormDispIncr"
    assert pushover["tol"] == pytest.approx(1.0e-12)
    assert pushover["max_iters"] == 10
    assert pushover["test_print_flag"] == 3
    assert pushover["solver_chain"] == [
        {
            "algorithm": "Newton",
            "test_type": "NormDispIncr",
            "tol": pytest.approx(1.0e-12),
            "max_iters": 10,
        },
        {
            "algorithm": "ModifiedNewtonInitial",
            "test_type": "NormDispIncr",
            "tol": pytest.approx(1.0e-12),
            "max_iters": 1000,
        },
    ]


def test_convert_ex4_static_push_uses_solver_chain_and_continuation_policy():
    case = _convert_direct_tcl_manifest(
        "opensees_example_ex4_portal2d_analyze_static_push"
    )

    stages = case["analysis"]["stages"]
    pushover = stages[1]["analysis"]

    assert pushover["integrator"]["type"] == "DisplacementControl"
    assert len(pushover["solver_chain"]) == 4
    assert pushover["solver_chain"][0] == {
        "algorithm": "Newton",
        "test_type": "EnergyIncr",
        "tol": pytest.approx(1.0e-8),
        "max_iters": 6,
    }
    assert pushover["solver_chain"][1] == {
        "algorithm": "ModifiedNewtonInitial",
        "test_type": "NormDispIncr",
        "tol": pytest.approx(1.0e-8),
        "max_iters": 2000,
    }
    assert pushover["solver_chain"][2] == {
        "algorithm": "Broyden",
        "test_type": "EnergyIncr",
        "tol": pytest.approx(1.0e-8),
        "max_iters": 6,
    }
    assert pushover["solver_chain"][3] == {
        "algorithm": "NewtonLineSearch",
        "algorithm_options": {"alpha": pytest.approx(0.8)},
        "test_type": "EnergyIncr",
        "tol": pytest.approx(1.0e-8),
        "max_iters": 6,
    }
    assert pushover["step_retry"] == {
        "type": "continue_after_failure",
        "restore_primary_after_success": True,
        "continue_after_failure": "displacement_control_single_steps",
        "continue_target_disp": pytest.approx(43.2),
        "continue_max_steps": 102,
    }


def test_convert_ex5_static_push_uses_default_parity():
    case = _convert_direct_tcl_manifest(
        "opensees_example_ex5_frame2d_analyze_static_push"
    )

    assert "parity_mode" not in case
    assert "parity_tolerance" not in case
    assert "parity_tolerance_by_category" not in case
    assert "parity_tolerance_by_recorder" not in case


def test_convert_ex4_static_cycle_uses_solver_chain_per_step():
    case = _convert_direct_tcl_manifest(
        "opensees_example_ex4_portal2d_analyze_static_cycle"
    )

    first_cycle = next(
        stage["analysis"]
        for stage in case["analysis"]["stages"]
        if stage["analysis"]["integrator"]["type"] == "DisplacementControl"
    )

    assert "step_retry" not in first_cycle
    assert len(first_cycle["solver_chain"]) == 4
    assert first_cycle["solver_chain"][0] == {
        "algorithm": "Newton",
        "test_type": "EnergyIncr",
        "tol": pytest.approx(1.0e-8),
        "max_iters": 6,
    }
    assert first_cycle["solver_chain"][1] == {
        "algorithm": "ModifiedNewtonInitial",
        "test_type": "NormDispIncr",
        "tol": pytest.approx(1.0e-8),
        "max_iters": 2000,
    }
    assert first_cycle["solver_chain"][2] == {
        "algorithm": "Broyden",
        "test_type": "EnergyIncr",
        "tol": pytest.approx(1.0e-8),
        "max_iters": 6,
    }
    assert first_cycle["solver_chain"][3] == {
        "algorithm": "NewtonLineSearch",
        "algorithm_options": {"alpha": pytest.approx(0.8)},
        "test_type": "EnergyIncr",
        "tol": pytest.approx(1.0e-8),
        "max_iters": 6,
    }


def test_convert_rigid_diaphragm_preserves_opensees_small_rotation_mapping(
    tmp_path: Path,
):
    script = tmp_path / "rigid_diaphragm.tcl"
    script.write_text(
        "\n".join(
            [
                "model BasicBuilder -ndm 3 -ndf 6",
                "node 10 0.0 0.0 0.0",
                "node 11 3.0 4.0 0.0",
                "rigidDiaphragm 3 10 11",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "}",
                "constraints Transformation",
                "numberer RCM",
                "system SparseSYM",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["mp_constraints"] == [
        {
            "type": "rigidDiaphragm",
            "retained_node": 10,
            "constrained_node": 11,
            "perp_dirn": 3,
            "constrained_dofs": [1, 2, 6],
            "retained_dofs": [1, 2, 6],
            "matrix": [[1.0, 0.0, -4.0], [0.0, 1.0, 3.0], [0.0, 0.0, 1.0]],
            "dx": pytest.approx(3.0),
            "dy": pytest.approx(4.0),
            "dz": pytest.approx(0.0),
        }
    ]


def test_convert_megatall_direct_tcl_completes_full_bundle_import():
    case = _convert_direct_tcl_manifest("opensees_megatall_building_model1_dynamiccpu")

    assert case["model"] == {"ndm": 3, "ndf": 6}
    assert len(case["nodes"]) > 27000
    assert len(case["elements"]) > 50000
    assert len(case.get("mp_constraints", [])) > 1000
    assert any(
        recorder.get("raw_path") == "reaction.txt" for recorder in case["recorders"]
    )
    assert any(
        recorder.get("raw_path") == "storyx.txt" for recorder in case["recorders"]
    )
    assert any(
        recorder.get("raw_path") == "drift1.txt" for recorder in case["recorders"]
    )


def test_solver_input_matches_json_adapter_for_tcl_case():
    entry = (
        REPO_ROOT
        / "tests/fixtures/opensees/OpenSeesExamplesBasic"
        / "time_history_analysis_of_a_2d_elastic_cantilever_column"
        / "Ex1a.Canti2D.EQ.modif.tcl"
    )

    case = tcl_to_strut.convert_tcl_to_typed_case(entry, REPO_ROOT)
    json_case = case.to_json_dict()
    solver_input = case.to_solver_input(entry_path=entry)

    assert solver_input["model"] == json_case["model"]
    assert solver_input["nodes"] == json_case["nodes"]
    assert solver_input["materials"] == json_case["materials"]
    assert solver_input["sections"] == json_case["sections"]
    assert solver_input["elements"] == json_case["elements"]
    assert solver_input["time_series"] == json_case["time_series"]
    assert solver_input["analysis"] == json_case["analysis"]
    assert solver_input["recorders"] == json_case["recorders"]
    assert solver_input["__strut_case_dir"] == str(entry.parent.resolve())
    assert solver_input["__strut_case_json_path"] == str(entry.resolve())


def test_convert_rejects_cyclic_source(tmp_path: Path):
    script_a = tmp_path / "a.tcl"
    script_b = tmp_path / "b.tcl"
    script_a.write_text("source b.tcl\n", encoding="utf-8")
    script_b.write_text("source a.tcl\n", encoding="utf-8")

    with pytest.raises(tcl_to_strut.TclToStrutError) as exc_info:
        tcl_to_strut.convert_tcl_to_case(script_a, REPO_ROOT)

    assert "cyclic source detected" in str(exc_info.value)


def test_convert_evaluates_set_substitution_and_expr(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "set height 144.0",
                "set tipLoad 2000.0",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 [expr $height]",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 3600 3225 1080000 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 0.0 [expr -$tipLoad] 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["nodes"][1]["y"] == pytest.approx(144.0)
    assert case["analysis"]["stages"][0]["loads"] == [
        {"node": 2, "dof": 2, "value": -2000.0}
    ]


def test_convert_rejects_builtin_outside_restricted_runtime(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text("exec echo nope\n", encoding="utf-8")

    with pytest.raises(tcl_to_strut.TclToStrutError) as exc_info:
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert "unsupported Tcl/OpenSees command `exec`" in str(exc_info.value)


def test_convert_accepts_model_basicbuilder_alias(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model BasicBuilder -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 3600 3225 1080000 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 0.0 -2000.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["model"] == {"ndm": 2, "ndf": 3}
    assert case["analysis"]["stages"][0]["analysis"]["type"] == "static_nonlinear"


def test_convert_normalizes_section_alias(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0",
                "fix 1 1 1 1",
                "section fiberSec 1 {",
                "    patch rect 1 2 1 -0.2 -0.1 0.2 0.1",
                "}",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 10.0 3000.0 100.0 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 1.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["sections"][0]["type"] == "FiberSection2d"


def test_convert_imports_inline_fiber_section_2d(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "uniaxialMaterial Elastic 1 3000.0",
                "node 1 0.0 0.0",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 1 1.0 0.0 0.0",
                "}",
                "section Fiber 7 {",
                "    fiber -0.2 0.1 0.05 1",
                "    fiber 0.2 -0.1 0.05 1",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["sections"] == [
        {
            "id": 7,
            "type": "FiberSection2d",
            "params": {
                "patches": [],
                "layers": [],
                "fibers": [
                    {"y": -0.2, "z": 0.1, "area": 0.05, "material": 1},
                    {"y": 0.2, "z": -0.1, "area": 0.05, "material": 1},
                ],
            },
        }
    ]


def test_convert_imports_inline_fiber_section_3d(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 3 -ndf 6",
                "uniaxialMaterial Elastic 1 3000.0",
                "node 1 0.0 0.0 0.0",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 1 1.0 0.0 0.0 0.0 0.0 0.0",
                "}",
                "section Fiber 14 -GJ 2400000.0 {",
                "    fiber -0.2 0.1 0.05 1",
                "    fiber 0.2 -0.1 0.05 1",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["sections"] == [
        {
            "id": 14,
            "type": "FiberSection3d",
            "params": {
                "G": 2400000.0,
                "J": 1.0,
                "patches": [],
                "layers": [],
                "fibers": [
                    {"y": -0.2, "z": 0.1, "area": 0.05, "material": 1},
                    {"y": 0.2, "z": -0.1, "area": 0.05, "material": 1},
                ],
            },
        }
    ]


def test_convert_2d_beam_uniform_preserves_opensees_wy_wx_order(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 3600 3225 1080000 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    eleLoad -ele 1 -type -beamUniform 0.0 -0.0095",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["analysis"]["stages"][0]["element_loads"] == [
        {"element": 1, "type": "beamUniform", "wy": 0.0, "wx": -0.0095}
    ]


def test_convert_3d_beam_uniform_preserves_wy_wz_and_optional_wx(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        """
        model basic -ndm 3 -ndf 6
        node 1 0 0 0
        node 2 3 0 0
        fix 1 1 1 1 1 1 1
        geomTransf Linear 1 0 0 1
        element elasticBeamColumn 1 1 2 2 12 4 1 1 2 1
        pattern Plain 1 Linear {
            eleLoad -ele 1 -type -beamUniform -2 4
            eleLoad -ele 1 -type -beamUniform 0 0 5
        }
        integrator LoadControl 1
        analysis Static
        analyze 1
        """,
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["analysis"]["stages"][0]["element_loads"] == [
        {"element": 1, "type": "beamUniform", "wy": -2.0, "wz": 4.0},
        {"element": 1, "type": "beamUniform", "wy": 0.0, "wz": 0.0, "wx": 5.0},
    ]


def test_convert_3d_node_range_uses_existing_nodes(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        """
        model basic -ndm 3 -ndf 6
        node 10 0 0 0
        node 12 3 0 0
        node 15 6 0 0
        recorder Node -file disp.out -nodeRange 14 10 -dof 1 disp
        integrator LoadControl 1
        analysis Static
        analyze 1
        """,
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert [recorder["nodes"] for recorder in case["recorders"]] == [[10], [12]]


@pytest.mark.parametrize("initialize_with_eigen", [False, True])
def test_convert_3d_preserves_bidirectional_uniform_excitation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, initialize_with_eigen: bool
):
    monkeypatch.setattr(
        tcl_to_strut.TclStrutBuilder,
        "_solve_frame3d_eigenvalues",
        lambda self, num_modes: [1.0],
    )
    script = tmp_path / "case.tcl"
    script.write_text(
        f"""
        model basic -ndm 3 -ndf 6
        node 1 0 0 0
        recorder Node -file disp.out -node 1 -dof 1 3 disp
        timeSeries Constant 10
        timeSeries Constant 30
        integrator Newmark 0.5 0.25
        analysis Transient
        {"eigen 1" if initialize_with_eigen else ""}
        pattern UniformExcitation 1 1 -accel 10 -vel0 0.4
        pattern UniformExcitation 2 3 -accel 30
        analyze 1 0.1
        """,
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["analysis"]["stages"][0]["pattern"] == {
        "type": "UniformExcitation",
        "excitations": [
            {
                "type": "UniformExcitation",
                "tag": 1,
                "direction": 1,
                "accel": 10,
                **({} if initialize_with_eigen else {"vel0": 0.4}),
            },
            {"type": "UniformExcitation", "tag": 2, "direction": 3, "accel": 30},
        ],
    }
    assert case["recorders"][0].get("parity", True)


@pytest.mark.parametrize("initialize_with_eigen", [False, True])
def test_convert_3d_multiple_support_checks_cached_constraints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, initialize_with_eigen: bool
):
    monkeypatch.setattr(
        tcl_to_strut.TclStrutBuilder,
        "_solve_frame3d_eigenvalues",
        lambda self, num_modes: [1.0],
    )
    script = tmp_path / "case.tcl"
    script.write_text(
        f"""
        model basic -ndm 3 -ndf 6
        node 1 0 0 0
        fix 1 1 1 1 1 1 1
        recorder Node -file disp.out -node 1 -dof 1 disp
        constraints Transformation
        integrator Newmark 0.5 0.25
        analysis Transient
        {"eigen 1" if initialize_with_eigen else ""}
        pattern MultipleSupport 1 {{
            groundMotion 1 Plain -disp "Sine 0.0 1.0 0.5 -factor 1"
            imposedMotion 1 1 1
        }}
        analyze 1 0.1
        """,
        encoding="utf-8",
    )
    if initialize_with_eigen:
        case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
        assert case["analysis"]["stages"][0]["pattern"] == {"type": "None"}
        assert case["recorders"][0].get("parity", True)
    else:
        with pytest.raises(
            tcl_to_strut.TclToStrutError, match="active MultipleSupport"
        ):
            tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


@pytest.mark.parametrize(
    ("command", "algorithm", "options"),
    [
        ("Newton -initial", "ModifiedNewtonInitial", None),
        ("BFGS -count 4 -initial", "BFGS", {"max_iters": 4, "tangent": "initial"}),
    ],
)
def test_convert_3d_transient_recovers_with_single_step_solver_chain(
    tmp_path: Path, command, algorithm, options
):
    script = tmp_path / "case.tcl"
    script.write_text(
        """
        model basic -ndm 3 -ndf 6
        node 1 0 0 0
        constraints Transformation
        test EnergyIncr 1e-8 10
        algorithm ModifiedNewton
        integrator Newmark 0.5 0.25
        analysis Transient
        set dt 0.005
        set ok [analyze 10 $dt]
        if {$ok != 0} {
            set ok 0
            while {$ok == 0 && [getTime] < 0.05} {
                set ok [analyze 1 $dt]
                if {$ok != 0} {
                    test NormDispIncr 1e-8 1000
                    algorithm RETRY_ALGORITHM
                    set ok [analyze 1 $dt]
                }
            }
        }
        """.replace("RETRY_ALGORITHM", command),
        encoding="utf-8",
    )
    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    analysis = case["analysis"]["stages"][0]["analysis"]
    assert [attempt["algorithm"] for attempt in analysis["solver_chain"]] == [
        "ModifiedNewton",
        algorithm,
    ]
    assert analysis["solver_chain"][1]["max_iters"] == 1000
    assert analysis["solver_chain"][1].get("algorithm_options") == options


@pytest.mark.parametrize("element_type", ["elasticBeamColumn", "dispBeamColumn"])
def test_eigen_uses_consistent_beam_mass(tmp_path: Path, element_type: str):
    script = tmp_path / "consistent_mass.tcl"
    properties = "4 2 1 1" if element_type == "elasticBeamColumn" else "3 1 1"
    script.write_text(
        f"""
        model Basic -ndm 2 -ndf 3
        node 1 0 0
        node 2 2 0
        node 3 4 0
        fix 1 1 1 1
        fix 2 0 1 1
        fix 3 0 1 1
        geomTransf Linear 1
        section Elastic 1 4 2 1
        element {element_type} 1 1 2 {properties} -mass 3 -cMass
        element {element_type} 2 2 3 {properties} -mass 3 -cMass
        eigen -fullGenLapack 2
        """,
        encoding="utf-8",
    )
    builder = tcl_to_strut.TclStrutBuilder(script, tmp_path)
    builder.convert()

    # The reduced matrices are K = [[8, -4], [-4, 4]] and M = [[4, 1], [1, 2]].
    assert builder.last_eigenvalues == pytest.approx(
        [(40 - 1152**0.5) / 14, (40 + 1152**0.5) / 14]
    )


@pytest.mark.parametrize(
    ("element", "section", "torsional_rigidity"),
    [
        ("forceBeamColumn", "section Aggregator 1 1 P 2 Mz 3 My 4 T", 80.0),
        ("dispBeamColumn", "section Aggregator 1 1 P 2 Mz 3 My 4 T", 80.0),
        (
            "forceBeamColumn",
            "section Fiber 9 -torsion 4 {patch rect 5 2 2 -1 -1 1 1}\n"
            "section Aggregator 1 6 T -section 9",
            16.0,
        ),
        (
            "dispBeamColumn",
            "section Fiber 9 -torsion 4 {patch rect 5 2 2 -1 -1 1 1}\n"
            "section Aggregator 1 6 T -section 9",
            100.0,
        ),
    ],
)
def test_standard_eigen_uses_3d_aggregated_section(
    tmp_path: Path, element: str, section: str, torsional_rigidity: float
):
    script = tmp_path / "case.tcl"
    script.write_text(
        f"""
        model basic -ndm 3 -ndf 6
        node 1 0 0 0
        node 2 2 0 0
        fix 1 1 1 1 1 1 1
        fix 2 0 1 1 0 1 1
        geomTransf Linear 1 0 0 1
        uniaxialMaterial Elastic 1 24
        uniaxialMaterial Elastic 2 6
        uniaxialMaterial Elastic 3 6
        uniaxialMaterial Elastic 4 80
        uniaxialMaterial Elastic 5 6
        uniaxialMaterial Elastic 6 20
        {section}
        element {element} 1 1 2 3 1 1
        eigen -standard -symmBandLapack 2
        """,
        encoding="utf-8",
    )

    builder = tcl_to_strut.TclStrutBuilder(script, tmp_path)
    case = builder.convert().to_json_dict()

    assert builder.last_eigenvalues == pytest.approx(
        sorted([12.0, torsional_rigidity / 2.0])
    )
    assert case["analysis"]["stages"][0]["analysis"]["standard_eigen"] is True


@pytest.mark.parametrize(
    ("element", "expected"),
    [
        (
            "forceBeamColumn",
            [1.0 / (1.0 / 9.0 + 2.0 / 12.0), 1.0 / (1.0 / 9.0 + 2.0 / 24.0)],
        ),
        ("dispBeamColumn", [9.0, 9.0]),
    ],
)
def test_standard_eigen_uses_3d_fiber_shear_aggregation(
    tmp_path: Path, element: str, expected: list[float]
):
    script = tmp_path / "case.tcl"
    script.write_text(
        f"""
        model basic -ndm 3 -ndf 6
        node 1 0 0 0
        node 2 2 0 0
        fix 1 1 1 1 1 1 1
        fix 2 1 0 0 1 1 1
        geomTransf Linear 1 0 0 1
        uniaxialMaterial Elastic 1 6
        uniaxialMaterial Elastic 2 12
        uniaxialMaterial Elastic 3 24
        section Fiber 1 -GJ 10 {{patch rect 1 2 2 -1 -1 1 1}}
        section Aggregator 2 2 Vy 3 Vz -section 1
        element {element} 1 1 2 3 2 1
        eigen standard 2
        """,
        encoding="utf-8",
    )

    builder = tcl_to_strut.TclStrutBuilder(script, tmp_path)
    builder.convert()

    assert builder.last_eigenvalues == pytest.approx(expected)


@pytest.mark.parametrize("after_gravity", [False, True])
def test_convert_3d_eigen_uses_rigid_diaphragm_mass(
    tmp_path: Path, after_gravity: bool
):
    script = tmp_path / "case.tcl"
    initial_analysis = (
        "constraints Transformation\n"
        "integrator LoadControl 1\n"
        "analysis Static\n"
        "analyze 1\n"
        "loadConst -time 0"
    )
    script.write_text(
        f"""
        model basic -ndm 3 -ndf 6
        node 1 0 0 0
        node 2 3 0 0
        node 3 7 0 0
        fix 1 1 1 1 1 1 1
        fix 2 0 1 1 1 1 0
        fix 3 0 0 1 1 1 0
        rigidDiaphragm 3 2 3
        mass 3 0 2 0 0 0 0
        geomTransf Linear 1 0 0 1
        element elasticBeamColumn 1 1 2 2 12 4 1 1 2 1
        pattern Plain 1 Linear {{load 2 0 0 0 0 0 1}}
        {initial_analysis if after_gravity else ""}
        rayleigh [eigen 1] 0 0 0
        constraints Transformation
        integrator LoadControl 1
        analysis Static
        analyze 1
        """,
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    # K_theta = 4 E Iz / L = 32, and M_theta = 2 * 4**2 = 32.
    assert case["analysis"]["stages"][-1]["rayleigh"]["alphaM"] == pytest.approx(1.0)


def test_convert_normalizes_element_alias(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0",
                "fix 1 1 1 1",
                "uniaxialMaterial Elastic 1 3000.0",
                "section Fiber 1 {",
                "    patch rect 1 2 1 -0.2 -0.1 0.2 0.1",
                "}",
                "geomTransf Linear 1",
                "element nonlinearBeamColumn 1 1 2 5 1 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 1.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["elements"][0]["type"] == "forceBeamColumn2d"


def test_convert_imports_elastic_beam_column_3d_with_mass(tmp_path: Path):
    script = tmp_path / "beam3d_elastic.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 3 -ndf 6",
                "node 1 0.0 0.0 0.0",
                "node 2 0.0 0.0 144.0",
                "fix 1 1 1 1 1 1 1",
                "geomTransf Linear 7 0.0 0.0 1.0",
                "element elasticBeamColumn 1 1 2 10.0 3000.0 1200.0 4.0 20.0 30.0 7 -mass 1.25 -cMass",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 1.0 0.0 0.0 0.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["elements"][0] == {
        "id": 1,
        "type": "elasticBeamColumn3d",
        "nodes": [1, 2],
        "section": 1,
        "geomTransf": "Linear",
        "vecxz": [0.0, 0.0, 1.0],
        "rho": pytest.approx(1.25),
        "cMass": True,
    }
    assert case["sections"][0] == {
        "id": 1,
        "type": "ElasticSection3d",
        "params": {
            "E": pytest.approx(3000.0),
            "A": pytest.approx(10.0),
            "Iy": pytest.approx(20.0),
            "Iz": pytest.approx(30.0),
            "G": pytest.approx(1200.0),
            "J": pytest.approx(4.0),
        },
    }


def test_convert_reassigns_generated_elastic_beam_section_id_on_explicit_collision(
    tmp_path: Path,
):
    script = tmp_path / "beam3d_section_collision.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 3 -ndf 6",
                "uniaxialMaterial Elastic 1 3000.0",
                "node 1 0.0 0.0 0.0",
                "node 2 0.0 0.0 144.0",
                "geomTransf Linear 1 0.0 0.0 1.0",
                "element elasticBeamColumn 10 1 2 10.0 3000.0 1200.0 4.0 20.0 30.0 1",
                "section Fiber 1 -GJ 2400000.0 {",
                "    fiber -0.2 0.1 0.05 1",
                "    fiber 0.2 -0.1 0.05 1",
                "}",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 1.0 0.0 0.0 0.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    sections_by_id = {section["id"]: section for section in case["sections"]}
    assert sections_by_id[1]["type"] == "FiberSection3d"
    elastic_sections = [
        section for section in case["sections"] if section["type"] == "ElasticSection3d"
    ]
    assert len(elastic_sections) == 1
    assert elastic_sections[0]["id"] != 1
    assert case["elements"][0]["section"] == elastic_sections[0]["id"]


def test_convert_imports_disp_beam_column_3d_with_mass(tmp_path: Path):
    script = tmp_path / "beam3d_disp.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 3 -ndf 6",
                "node 1 0.0 0.0 0.0",
                "node 2 0.0 0.0 144.0",
                "fix 1 1 1 1 1 1 1",
                "section Elastic 5 3000.0 10.0 30.0 20.0 1200.0 4.0",
                "geomTransf PDelta 7 0.0 0.0 1.0",
                "element dispBeamColumn 2 1 2 3 5 7 -mass 2.5",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 1.0 0.0 0.0 0.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["elements"][0] == {
        "id": 2,
        "type": "dispBeamColumn3d",
        "nodes": [1, 2],
        "section": 5,
        "geomTransf": "PDelta",
        "vecxz": [0.0, 0.0, 1.0],
        "integration": "Legendre",
        "num_int_pts": 3,
        "rho": pytest.approx(2.5),
    }


def test_convert_imports_force_beam_column_3d_with_inline_integration(tmp_path: Path):
    script = tmp_path / "beam3d_force.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 3 -ndf 6",
                "node 1 0.0 0.0 0.0",
                "node 2 0.0 0.0 144.0",
                "fix 1 1 1 1 1 1 1",
                "section Elastic 5 3000.0 10.0 30.0 20.0 1200.0 4.0",
                "geomTransf Corotational 7 0.0 0.0 1.0",
                "element forceBeamColumn 3 1 2 7 Legendre 5 4 -mass 3.5 -iter 25 1.0e-10",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 1.0 0.0 0.0 0.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["elements"][0] == {
        "id": 3,
        "type": "forceBeamColumn3d",
        "nodes": [1, 2],
        "section": 5,
        "geomTransf": "Corotational",
        "vecxz": [0.0, 0.0, 1.0],
        "integration": "Legendre",
        "num_int_pts": 4,
        "rho": pytest.approx(3.5),
        "max_iters": 25,
        "tol": pytest.approx(1.0e-10),
    }


def test_convert_preserves_distinct_3d_geom_transf_vecxz_vectors(tmp_path: Path):
    script = tmp_path / "beam3d_vecxz.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 3 -ndf 6",
                "node 1 0.0 0.0 0.0",
                "node 2 0.0 0.0 144.0",
                "node 3 0.0 0.0 288.0",
                "fix 1 1 1 1 1 1 1",
                "section Elastic 5 3000.0 10.0 30.0 20.0 1200.0 4.0",
                "geomTransf PDelta 7 0.0 1.0 0.0",
                "geomTransf PDelta 8 1.0 1.0 0.0",
                "element dispBeamColumn 1 1 2 3 5 7",
                "element dispBeamColumn 2 2 3 3 5 8",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["elements"][0]["geomTransf"] == "PDelta"
    assert case["elements"][0]["vecxz"] == pytest.approx([0.0, 1.0, 0.0])
    assert case["elements"][1]["geomTransf"] == "PDelta"
    assert case["elements"][1]["vecxz"] == pytest.approx([1.0, 1.0, 0.0])


def test_convert_3d_torsion_aggregator_clones_base_section(tmp_path: Path):
    script = tmp_path / "beam3d_aggregator.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 3 -ndf 6",
                "uniaxialMaterial Elastic 9 123.0",
                "section Fiber 1 {",
                "    patch rect 9 2 2 -0.2 -0.1 0.2 0.1",
                "}",
                "section Aggregator 2 9 T -section 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    sections = {section["id"]: section for section in case["sections"]}
    assert sections[1]["type"] == "FiberSection3d"
    assert "G" not in sections[1]["params"]
    assert sections[2]["type"] == "FiberSection3d"
    assert sections[2]["params"]["G"] == pytest.approx(123.0)
    assert sections[2]["params"]["J"] == pytest.approx(1.0)
    assert sections[2]["params"]["patches"] == sections[1]["params"]["patches"]


def test_convert_accepts_inline_node_mass(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0 -mass 1.5 2.5 0.0",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 10.0 3000.0 100.0 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 0.0 -1.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "set rxn [nodeReaction 1]",
                "puts $rxn",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["masses"] == [
        {"node": 2, "dof": 1, "value": pytest.approx(1.5)},
        {"node": 2, "dof": 2, "value": pytest.approx(2.5)},
    ]


def test_convert_imports_zero_length_section(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "uniaxialMaterial Elastic 1 3000.0",
                "node 1 0.0 0.0",
                "node 2 0.0 0.0",
                "fix 1 1 1 1",
                "fix 2 0 1 0",
                "section Fiber 9 {",
                "    patch rect 1 2 1 -0.2 -0.1 0.2 0.1",
                "}",
                "element zeroLengthSection 6 1 2 9",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 0.0 0.0 1.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system SparseGeneral -piv",
                "algorithm Newton",
                "integrator DisplacementControl 2 3 0.01 1 0.01 0.01",
                "analysis Static",
                "analyze 5",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["elements"] == [
        {"id": 6, "type": "zeroLengthSection", "nodes": [1, 2], "section": 9}
    ]


def test_convert_imports_block2d_quad_and_solves_eigen(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 2",
                "nDMaterial ElasticIsotropic 1 1000.0 0.25 3.0",
                'block2D 1 1 1 1 quad "1 PlaneStress2D 1" {',
                "    1 0 0",
                "    2 40 0",
                "    3 40 10",
                "    4 0 10",
                "}",
                "fix 1 1 1",
                "fix 2 0 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 3 0.0 -1.0",
                "    load 4 0.0 -1.0",
                "}",
                "constraints Plain",
                "numberer RCM",
                "system ProfileSPD",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "rayleigh 0.0 0.0 0.0 [expr 2*0.02/sqrt([eigen 1])]",
                "wipeAnalysis",
                "setTime 0.0",
                "remove loadPattern 1",
                "test EnergyIncr 1.0e-12 10 0",
                "algorithm Newton",
                "numberer RCM",
                "constraints Plain",
                "integrator Newmark 0.5 0.25",
                "system BandGeneral",
                "analysis Transient",
                "analyze 2 0.5",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["materials"] == [
        {
            "id": 1,
            "type": "ElasticIsotropic",
            "params": {"E": 1000.0, "nu": 0.25, "rho": 3.0},
        }
    ]
    assert case["elements"] == [
        {
            "id": 1,
            "type": "fourNodeQuad",
            "nodes": [1, 2, 4, 3],
            "material": 1,
            "thickness": 1.0,
            "formulation": "PlaneStress",
        }
    ]
    assert len(case["analysis"]["stages"]) == 2
    assert case["analysis"]["stages"][1]["rayleigh"]["betaKComm"] == pytest.approx(
        0.0677788242279052, rel=1e-12
    )


def test_convert_imports_block2d_curved_quad_geometry(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 2",
                "nDMaterial ElasticIsotropic 1 1000.0 0.25 0.0",
                'block2D 1 1 10 20 quad "2.0 PlaneStress 1" {',
                "    1 0 0",
                "    2 10 0",
                "    3 12 8",
                "    4 -1 9",
                "    5 4 0",
                "    6 11 3",
                "    7 5 9",
                "    8 -1 4",
                "    9 5 5",
                "}",
                "fix 10 1 1",
                "fix 11 0 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 12 0.0 -1.0",
                "    load 13 0.0 -1.0",
                "}",
                "constraints Plain",
                "numberer RCM",
                "system ProfileSPD",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["nodes"] == [
        {"id": 10, "x": 0.0, "y": 0.0, "constraints": [1, 2]},
        {"id": 11, "x": 10.0, "y": 0.0, "constraints": [2]},
        {"id": 12, "x": -1.0, "y": 9.0},
        {"id": 13, "x": 12.0, "y": 8.0},
    ]
    assert case["elements"] == [
        {
            "id": 20,
            "type": "fourNodeQuad",
            "nodes": [10, 11, 13, 12],
            "material": 1,
            "thickness": 2.0,
            "formulation": "PlaneStress",
        }
    ]


def test_convert_imports_block2d_shell_geometry(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 3 -ndf 6",
                "section ElasticMembranePlateSection 1 3000.0 0.25 1.175 1.27",
                'block2D 1 1 1 1 shell "1" {',
                "    1 -20 0 0",
                "    2 -20 0 40",
                "    3 20 0 40",
                "    4 20 0 0",
                "    9 0 10 20",
                "}",
                "fix 1 1 1 1 0 1 1",
                "fix 2 1 1 1 0 1 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 3 0.0 -0.5 0.0 0.0 0.0 0.0",
                "    load 4 0.0 -0.5 0.0 0.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer RCM",
                "system SparseGeneral -piv",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["sections"] == [
        {
            "id": 1,
            "type": "ElasticMembranePlateSection",
            "params": {"E": 3000.0, "nu": 0.25, "h": 1.175, "rho": 1.27},
        }
    ]
    assert case["nodes"] == [
        {"id": 1, "x": -20.0, "y": 0.0, "z": 0.0, "constraints": [1, 2, 3, 5, 6]},
        {"id": 2, "x": -20.0, "y": 0.0, "z": 40.0, "constraints": [1, 2, 3, 5, 6]},
        {"id": 3, "x": 20.0, "y": 0.0, "z": 0.0},
        {"id": 4, "x": 20.0, "y": 0.0, "z": 40.0},
    ]
    assert case["elements"] == [
        {"id": 1, "type": "shell", "nodes": [1, 2, 4, 3], "section": 1}
    ]


def test_convert_imports_layered_shell_materials_and_shellmitc4(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 3 -ndf 6",
                "node 1 0.0 0.0 0.0",
                "node 2 1.0 0.0 0.0",
                "node 3 1.0 1.0 0.0",
                "node 4 0.0 1.0 0.0",
                "fix 1 1 1 1 1 1 1",
                "fix 2 1 1 1 1 1 1",
                "uniaxialMaterial Steel02 77997 4.0e8 1.99999995904e11 0 18.5 0.925 0.15",
                "nDMaterial ConcreteS 73 1000.0 0.2 -30.0 3.0 2000.0",
                "nDMaterial PlateFromPlaneStress 7399 73 0.15833333E+11",
                "nDMaterial PlateRebar 77998 77997 90",
                "nDMaterial PlateRebar 7798 77997 0",
                "section LayeredShell 8501 4 7399 0.0200040024 77998 0.0120000001 7798 0.0060000001 7399 0.0200040024",
                "element ShellMITC4 20076 1 2 3 4 8501",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 3 0.0 0.0 -1.0 0.0 0.0 0.0",
                "    load 4 0.0 0.0 -1.0 0.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer RCM",
                "system BandGeneral",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["materials"] == [
        {
            "id": 73,
            "type": "ConcreteS",
            "params": {"E": 1000.0, "nu": 0.2, "fc": -30.0, "ft": 3.0, "Es": 2000.0},
        },
        {
            "id": 7399,
            "type": "PlateFromPlaneStress",
            "params": {"material": 73, "gmod": 0.15833333e11},
        },
        {
            "id": 7798,
            "type": "PlateRebar",
            "params": {"material": 77997, "angle": 0.0},
        },
        {
            "id": 77997,
            "type": "Steel02",
            "params": {
                "Fy": 4.0e8,
                "E0": 1.99999995904e11,
                "b": 0.0,
                "R0": 18.5,
                "cR1": 0.925,
                "cR2": 0.15,
            },
        },
        {
            "id": 77998,
            "type": "PlateRebar",
            "params": {"material": 77997, "angle": 90.0},
        },
    ]
    assert case["sections"] == [
        {
            "id": 8501,
            "type": "LayeredShellSection",
            "params": {
                "layers": [
                    {"material": 7399, "thickness": 0.0200040024},
                    {"material": 77998, "thickness": 0.0120000001},
                    {"material": 7798, "thickness": 0.0060000001},
                    {"material": 7399, "thickness": 0.0200040024},
                ]
            },
        }
    ]
    assert case["elements"] == [
        {"id": 20076, "type": "shell", "nodes": [1, 2, 3, 4], "section": 8501}
    ]


def test_convert_rejects_nine_node_connectivity_for_four_node_quad(
    tmp_path: Path,
):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 2",
                "nDMaterial ElasticIsotropic 1 1000.0 0.25 0.0",
                'block2D 2 2 1 1 quad "1.0 PlaneStress 1" -numEleNodes 9 {',
                "    1 0 0",
                "    2 10 0",
                "    3 10 10",
                "    4 0 10",
                "}",
                "constraints Plain",
                "numberer RCM",
                "system ProfileSPD",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(tcl_to_strut.TclToStrutError, match="numEleNodes 9"):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


def test_convert_block2d_nine_node_connectivity(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        """
model basic -ndm 2 -ndf 2
nDMaterial ElasticIsotropic 1 1000.0 0.25 0.0
block2D 4 2 11 21 quad9n {2.0 PlaneStress 1} -numEleNodes 9 {
  1 0 0
  2 4 0
  3 4 2
  4 0 2
  7 2 3
}
integrator LoadControl 1.0
analysis Static
analyze 1
""",
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    assert [(e["id"], e["type"], e["nodes"]) for e in case["elements"]] == [
        (21, "quad9n", [11, 13, 23, 21, 12, 18, 22, 16, 17]),
        (22, "quad9n", [13, 15, 25, 23, 14, 20, 24, 18, 19]),
    ]
    assert [(n["x"], n["y"]) for n in case["nodes"] if n["id"] == 23] == [(2.0, 3.0)]


def test_convert_applies_fixy_to_matching_nodes(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 10.0 0.0",
                "node 3 0.0 5.0",
                "fixY 0.0 1 1 0",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 3 1.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer RCM",
                "system BandGeneral",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["nodes"] == [
        {"id": 1, "x": 0.0, "y": 0.0, "constraints": [1, 2]},
        {"id": 2, "x": 10.0, "y": 0.0, "constraints": [1, 2]},
        {"id": 3, "x": 0.0, "y": 5.0},
    ]


def test_convert_mass_ignores_extra_trailing_dofs(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "mass 1 2.5 0.0 1.5 0.0 0.0 0.0",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 1 1.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer RCM",
                "system BandGeneral",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["masses"] == [
        {"node": 1, "dof": 1, "value": 2.5},
        {"node": 1, "dof": 3, "value": 1.5},
    ]


def test_convert_allows_nodebounds_in_display_helper_proc(tmp_path: Path):
    helper = tmp_path / "helper.tcl"
    helper.write_text(
        "\n".join(
            [
                "proc ShowBounds {} {",
                "    set bounds [nodeBounds]",
                "    vrp 0 0 0",
                "    plane 1 -1",
                "    projection 1",
                "    fill 1",
                "    port -1 1 -1 1",
                "    return [llength $bounds]",
                "}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 10.0 5.0",
                f"source {helper}",
                "ShowBounds",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 1.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer RCM",
                "system BandGeneral",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["nodes"] == [
        {"id": 1, "x": 0.0, "y": 0.0},
        {"id": 2, "x": 10.0, "y": 5.0},
    ]


def test_convert_ignores_plot_recorder(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 1.0 0.0",
                "recorder plot Data/DFree.out ForceDisp 910 10 400 400 -columns 2 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 1.0 0.0 0.0",
                "}",
                "constraints Plain",
                "numberer RCM",
                "system BandGeneral",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["recorders"] == []


def test_convert_skips_truss_basic_force_recorders(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 2",
                "node 1 0.0 0.0",
                "node 2 144.0 0.0",
                "fix 1 1 1",
                "uniaxialMaterial Elastic 1 3000.0",
                "element truss 1 1 2 10.0 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 1.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "recorder Element -file local.out -ele 1 basicForces",
                "analyze 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["recorders"] == []


def test_convert_preserves_algorithm_integrator_test_and_system_options(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 3600 3225 1080000 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 0.0 -2000.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system SparseGeneral -piv",
                "test NormDispIncr 1.0e-12 10 3 7 1.0e6",
                "algorithm Broyden 8",
                "integrator LoadControl 0.1 5 0.01 0.2 extraLC",
                "analysis Static",
                "analyze 1",
                "algorithm NewtonLineSearch 0.8",
                "integrator DisplacementControl 2 1 0.01 6 1.0e-6 0.1 extraDC",
                "analyze 1",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    stages = case["analysis"]["stages"]
    assert len(stages) == 2

    first = stages[0]["analysis"]
    assert first["algorithm"] == "Broyden"
    assert "max_iters" not in first["algorithm_options"]
    assert first["algorithm_options"]["raw_args"] == ["8"]
    assert first["integrator"]["type"] == "LoadControl"
    assert first["integrator"]["step"] == pytest.approx(0.1)
    assert first["integrator"]["num_iter"] == 5
    assert first["integrator"]["min_step"] == pytest.approx(0.01)
    assert first["integrator"]["max_step"] == pytest.approx(0.2)
    assert first["integrator"]["extra_args"] == ["extraLC"]
    assert first["test_type"] == "NormDispIncr"
    assert first["test_print_flag"] == 3
    assert first["test_extra_args"] == ["7", "1.0e6"]
    assert first["numberer"] == "Plain"
    assert first["system"] == "SuperLU"
    assert first["system_options"] == ["-piv"]

    second = stages[1]["analysis"]
    assert second["algorithm"] == "NewtonLineSearch"
    assert second["algorithm_options"]["alpha"] == pytest.approx(0.8)
    assert second["integrator"]["type"] == "DisplacementControl"
    assert second["integrator"]["node"] == 2
    assert second["integrator"]["dof"] == 1
    assert second["integrator"]["du"] == pytest.approx(0.01)
    assert second["integrator"]["num_iter"] == 6
    assert second["integrator"]["min_du"] == pytest.approx(1.0e-6)
    assert second["integrator"]["max_du"] == pytest.approx(0.1)
    assert second["integrator"]["extra_args"] == ["extraDC"]
    assert second["numberer"] == "Plain"


def test_convert_preserves_krylov_newton_max_dim_option(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 3600 3225 1080000 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 0.0 -2000.0 0.0",
                "}",
                "constraints Plain",
                "numberer Plain",
                "system FullGeneral",
                "test NormDispIncr 1.0e-10 10",
                "algorithm KrylovNewton -maxDim 5",
                "integrator LoadControl 0.1",
                "analysis Static",
                "analyze 1",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    analysis = case["analysis"]["stages"][0]["analysis"]
    assert analysis["algorithm"] == "KrylovNewton"
    assert analysis["algorithm_options"]["maxDim"] == 5
    assert analysis["algorithm_options"]["raw_args"] == ["-maxDim", "5"]


def test_convert_maps_corot_truss_section_syntax_and_preserves_print_commands(
    tmp_path: Path,
):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model BasicBuilder -ndm 2 -ndf 2",
                "node 1 0.0 0.0",
                "node 2 144.0 0.0",
                "fix 1 1 1",
                "fix 2 0 0",
                "uniaxialMaterial Elastic 1 3000.0",
                "section Elastic 1 3000.0 5.0 10000.0",
                "element corotTruss 1 1 2 1",
                "timeSeries Linear 1",
                "pattern Plain 1 1 {",
                "    load 2 1.0 0.0",
                "}",
                "constraints Plain",
                "numberer RCM",
                "system BandSPD",
                "algorithm Newton",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
                "print node 2",
                "print ele",
                "",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["materials"] == [{"id": 1, "type": "Elastic", "params": {"E": 3000.0}}]
    assert case["elements"] == [
        {"id": 1, "type": "corotTruss", "nodes": [1, 2], "area": 5.0, "material": 1}
    ]
    stage = case["analysis"]["stages"][0]
    assert stage["analysis"]["numberer"] == "RCM"
    assert stage["analysis"]["system"] == "BandSPD"
    assert stage["print_commands"] == [
        {"args": ["node", "2"]},
        {"args": ["ele"]},
    ]


def test_convert_adds_envelope_element_group_layout(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0",
                "node 3 0.0 288.0",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 3600 3225 1080000 1",
                "element elasticBeamColumn 2 2 3 3600 3225 1080000 1",
                "recorder EnvelopeElement -file ele32.out -ele 1 2 forces",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    recorders = [
        rec for rec in case["recorders"] if rec["type"] == "envelope_element_force"
    ]
    assert len(recorders) == 2
    for recorder in recorders:
        layout = recorder.get("group_layout")
        assert layout is not None
        assert layout["type"] == "envelope_element_force"
        assert layout["elements"] == [1, 2]
        assert layout["values_per_element"] == [6, 6]


def test_convert_adds_envelope_element_group_layout_with_time_without_doubling(
    tmp_path: Path,
):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0",
                "node 3 0.0 288.0",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 3600 3225 1080000 1",
                "element elasticBeamColumn 2 2 3 3600 3225 1080000 1",
                "recorder EnvelopeElement -file ele32.out -time -ele 1 2 forces",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    recorders = [
        rec for rec in case["recorders"] if rec["type"] == "envelope_element_force"
    ]
    assert len(recorders) == 2
    for recorder in recorders:
        layout = recorder.get("group_layout")
        assert layout is not None
        assert layout["values_per_element"] == [6, 6]


def test_convert_adds_envelope_local_force_and_node_recorders(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0",
                "node 3 0.0 288.0",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 3600 3225 1080000 1",
                "element elasticBeamColumn 2 2 3 3600 3225 1080000 1",
                "recorder EnvelopeElement -file ele32.out -time -ele 1 2 localForce",
                "recorder EnvelopeNode -time -file disp.out -node 2 3 -dof 1 disp",
                "recorder EnvelopeNode -time -file accel.out -timeSeries 1 -node 2 3 -dof 1 accel",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    local_force = [
        rec
        for rec in case["recorders"]
        if rec["type"] == "envelope_element_local_force"
    ]
    assert len(local_force) == 2
    for recorder in local_force:
        assert recorder["group_layout"]["type"] == "envelope_element_local_force"
        assert recorder["group_layout"]["values_per_element"] == [6, 6]

    disp = [
        rec for rec in case["recorders"] if rec["type"] == "envelope_node_displacement"
    ]
    assert len(disp) == 2
    for recorder in disp:
        assert recorder["group_layout"]["type"] == "envelope_node_displacement"
        assert recorder["group_layout"]["nodes"] == [2, 3]
        assert recorder["group_layout"]["values_per_node"] == [1, 1]

    accel = [
        rec for rec in case["recorders"] if rec["type"] == "envelope_node_acceleration"
    ]
    assert len(accel) == 2
    for recorder in accel:
        assert recorder["time_series"] == 1
        assert recorder["group_layout"]["type"] == "envelope_node_acceleration"
        assert recorder["group_layout"]["values_per_node"] == [1, 1]


def test_convert_accepts_xml_plastic_rotation_recorder_and_skips_it(tmp_path: Path):
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 144.0",
                "fix 1 1 1 1",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 3600 3225 1080000 1",
                "recorder Element -xml Data/PlasticRotation.out -time -ele 1 plasticRotation",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)

    assert case["recorders"] == []


def test_convert_uniform_excitation_inline_series_resolves_values_path_case(
    tmp_path: Path,
):
    (tmp_path / "GMfiles").mkdir(parents=True, exist_ok=True)
    (tmp_path / "GMfiles" / "H-e12140.at2").write_text("0.0\n", encoding="utf-8")
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "fix 1 1 1 1",
                'set AccelSeries "Series -dt 0.02 -filePath GMfiles/H-E12140.at2 -factor 2.0"',
                "pattern UniformExcitation 1 1 -accel $AccelSeries",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator Newmark 0.5 0.25",
                "analysis Transient",
                "analyze 1 0.01",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    path_series = [ts for ts in case["time_series"] if ts["type"] == "Path"]
    assert len(path_series) == 1
    assert path_series[0]["values_path"] == str(
        (tmp_path / "GMfiles" / "H-e12140.at2").resolve()
    )


def test_convert_uniform_excitation_time_series_path_resolves_values_path_case(
    tmp_path: Path,
):
    (tmp_path / "GMfiles").mkdir(parents=True, exist_ok=True)
    (tmp_path / "GMfiles" / "H-e12140.at2").write_text("0.0\n", encoding="utf-8")
    script = tmp_path / "case.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "fix 1 1 1 1",
                "timeSeries Path 3 -dt 0.01 -filePath GMfiles/h-e12140.at2 -factor 1.0",
                "pattern UniformExcitation 1 1 -accel 3",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator Newmark 0.5 0.25",
                "analysis Transient",
                "analyze 1 0.01",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    path_series = [ts for ts in case["time_series"] if ts["type"] == "Path"]
    assert len(path_series) == 1
    assert path_series[0]["values_path"] == str(
        (tmp_path / "GMfiles" / "H-e12140.at2").resolve()
    )


def test_convert_patch_circ_layer_circ_and_aggregator_3d(tmp_path: Path):
    script = tmp_path / "circ3d.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 3 -ndf 6",
                "node 1 0.0 0.0 0.0",
                "node 2 0.0 0.0 0.0",
                "fix 1 1 1 1 1 1 1",
                "fix 2 0 1 1 1 1 0",
                "uniaxialMaterial Elastic 1 4000.0",
                "uniaxialMaterial Elastic 2 29000.0",
                "uniaxialMaterial Elastic 3 1.0e10",
                "section Fiber 1 {",
                "  patch circ 1 8 4 0.0 0.0 0.0 12.0 0.0 360.0",
                "  patch circ 1 8 2 0.0 0.0 12.0 15.0",
                "  layer circ 2 10 0.6 0.0 0.0 11.0 18.0 342.0",
                "  layer circ 2 6 0.5 0.0 0.0 10.0",
                "}",
                "section Aggregator 2 3 T -section 1",
                "section Aggregator 3 1 P 2 Mz 3 T",
                "element zeroLengthSection 1 1 2 2",
                "timeSeries Linear 1",
                "pattern Plain 1 1 { load 2 0.0 0.0 0.0 0.0 0.0 1.0 }",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    sec1 = next(sec for sec in case["sections"] if sec["id"] == 1)
    sec2 = next(sec for sec in case["sections"] if sec["id"] == 2)
    sec3 = next(sec for sec in case["sections"] if sec["id"] == 3)
    assert sec1["type"] == "FiberSection3d"
    assert len(sec1["params"]["patches"]) == 2
    assert sec1["params"]["patches"][0] == {
        "type": "circ",
        "material": 1,
        "num_subdiv_circ": 8,
        "num_subdiv_rad": 4,
        "y_center": 0.0,
        "z_center": 0.0,
        "int_rad": 0.0,
        "ext_rad": 12.0,
        "start_ang": 0.0,
        "end_ang": 360.0,
    }
    assert sec1["params"]["patches"][1]["start_ang"] == 0.0
    assert sec1["params"]["patches"][1]["end_ang"] == 360.0
    assert len(sec1["params"]["layers"]) == 2
    assert sec1["params"]["layers"][0]["start_ang"] == 18.0
    assert sec1["params"]["layers"][0]["end_ang"] == 342.0
    assert "start_ang" not in sec1["params"]["layers"][1]
    assert sec2["type"] == "FiberSection3d"
    assert sec2["params"]["G"] == pytest.approx(1.0e10)
    assert sec2["params"]["J"] == pytest.approx(1.0)
    assert sec3["type"] == "AggregatorSection3d"
    assert sec3["params"]["axial_material"] == 1
    assert sec3["params"]["flexural_material"] == 2
    assert sec3["params"]["torsion_material"] == 3


def test_convert_section_uniaxial_and_latin1_source(tmp_path: Path):
    helper = tmp_path / "helper_latin1.tcl"
    # Embed non-UTF-8 byte 0xd7 (multiplication sign in latin-1, as in Wsection.tcl).
    helper.write_bytes(b"# W14\xd790 helper comment\nset secE 29000.0\n")
    script = tmp_path / "uniaxial_sec.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "source helper_latin1.tcl",
                "node 1 0.0 0.0",
                "node 2 0.0 0.0",
                "fix 1 1 1 1",
                "fix 2 1 1 0",
                "uniaxialMaterial Elastic 1 $secE",
                "section Uniaxial 7 1 Mz",
                "element zeroLengthSection 1 1 2 7",
                "timeSeries Linear 1",
                "pattern Plain 1 1 { load 2 0.0 0.0 1.0 }",
                "constraints Plain",
                "numberer Plain",
                "system BandGeneral",
                "algorithm Linear",
                "integrator LoadControl 1.0",
                "analysis Static",
                "analyze 1",
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    assert case["materials"][0]["params"]["E"] == pytest.approx(29000.0)
    sec = case["sections"][0]
    assert sec["id"] == 7
    assert sec["type"] == "AggregatorSection2d"
    assert sec["params"]["flexural_material"] == 1


def test_convert_eigen_only_script_synthesizes_modal_eigen_stage(tmp_path: Path):
    script = tmp_path / "eigen_only.tcl"
    script.write_text(
        "\n".join(
            [
                "wipe",
                "model basic -ndm 2 -ndf 3",
                "node 1 0.0 0.0",
                "node 2 0.0 3.0",
                "fix 1 1 1 1",
                "mass 2 10.0 0.0 0.0",
                "geomTransf Linear 1",
                "element elasticBeamColumn 1 1 2 0.1 2.0e11 1.0e-4 1",
                "set lam [eigen 1]",
                'recorder Node -file mode1.out -node 2 -dof 1 "eigen 1"',
            ]
        ),
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    assert case["analysis"]["type"] == "staged"
    assert case["analysis"]["stages"][0]["analysis"]["type"] == "modal_eigen"
    assert case["analysis"]["stages"][0]["analysis"]["num_modes"] == 1


def test_eigen_reads_the_committed_tangent_of_a_loaded_3d_fiber_beam(tmp_path: Path):
    script = tmp_path / "loaded_beam.tcl"
    script.write_text(
        """model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 100 0 0
fix 1 1 1 1 1 1 1
mass 2 1 1 1 0 0 0
uniaxialMaterial Concrete02 1 -4 -0.002 -0.8 -0.006 0.1 0.4 100
uniaxialMaterial Steel02 2 60 29000 0.02 18 0.925 0.15
section Fiber 1 -GJ 1e6 {
    patch rect 1 8 8 -8 -8 8 8
    fiber -6 -6 1 2
    fiber -6 6 1 2
    fiber 6 -6 1 2
    fiber 6 6 1 2
}
geomTransf Linear 1 0 0 1
element nonlinearBeamColumn 1 1 2 5 1 1
pattern Plain 1 Linear {
    eleLoad -ele 1 -type -beamUniform -0.05 0 -1
}
constraints Transformation
numberer RCM
system BandGeneral
test EnergyIncr 1e-8 10
algorithm Newton
integrator LoadControl 0.1
analysis Static
analyze 10
loadConst -time 0
set values [eigen -fullGenLapack 3]
""",
        encoding="utf-8",
    )

    builder = tcl_to_strut.TclStrutBuilder(script, REPO_ROOT)
    builder.convert()

    # OpenSees 3.8.0, immediately after the tenth gravity commit.
    assert builder.last_eigenvalues == pytest.approx(
        [74.85831273464797, 74.87218591474392, 11170.254291135496], rel=1e-9
    )


def test_convert_ex9_moment_curvature_proc_detects_step_retry_policy():
    case = _convert_direct_tcl_manifest("opensees_example_ex9f_build_rcsection_circ2d")
    mc_stage = case["analysis"]["stages"][1]["analysis"]
    assert mc_stage["integrator"]["type"] == "DisplacementControl"
    assert len(mc_stage["solver_chain"]) == 4
    assert mc_stage["solver_chain"][1]["algorithm"] == "ModifiedNewtonInitial"
    assert mc_stage["solver_chain"][1]["tol"] == pytest.approx(1.0e-9)
    assert mc_stage["solver_chain"][2]["algorithm"] == "Broyden"
    assert mc_stage["solver_chain"][3]["algorithm"] == "NewtonLineSearch"
    assert mc_stage["step_retry"]["type"] == "continue_after_failure"
    assert mc_stage["step_retry"]["continue_target_disp"] == pytest.approx(0.01)


def test_prepare_ex8_uniform_sine_uses_newton_in_runtime_mirror(tmp_path: Path):
    bundle = tmp_path / "OpenSeesExamplesAdvanced" / "example"
    bundle.mkdir(parents=True)
    entry = bundle / "Ex8.genericFrame3D.analyze.Dynamic.sine.Uniform.tcl"
    source = (
        "source LibAnalysisDynamicParameters.tcl; # Analysis setup\nanalyze 10 0.005\n"
    )
    entry.write_text(source, encoding="utf-8")

    runtime_entry, _ = run_case._prepare_direct_tcl_entry(
        entry, tmp_path / "case_root", [entry]
    )

    assert entry.read_text(encoding="utf-8") == source
    assert (runtime_entry.parent / entry.name).read_text(encoding="utf-8") == (
        "source LibAnalysisDynamicParameters.tcl; # Analysis setup\n"
        "set algorithmTypeDynamic Newton\n"
        "algorithm $algorithmTypeDynamic\n"
        "analyze 10 0.005\n"
    )


def test_inline_series_arguments_get_tagged_paths_for_3_8():
    import tkinter

    from direct_tcl_dialects import _upgrade_legacy_path_series

    script = (
        b"pattern Plain 10 {Series -time {0 10 20} -values {0 0 1} -factor 1} {\n"
        b"  load 1 1.0\n}\n"
        b'pattern UniformExcitation 2 1 -accel "Series -factor 9.81 -dt 0.01 -filePath a.txt"\n'
        b"pattern Plain 3 1 {\n}\n"
    )
    upgraded = _upgrade_legacy_path_series(script)
    assert b"{Series" not in upgraded and b'"Series' not in upgraded
    assert upgraded.endswith(b"pattern Plain 3 1 {\n}\n")
    tcl = tkinter.Tcl()
    tcl.eval(
        "proc timeSeries {args} {lappend ::made $args}\n"
        "proc pattern {args} {lappend ::patterns [lrange $args 0 3]}"
    )
    tcl.eval(upgraded.decode())
    assert tcl.eval("set made") == (
        "{Path 1000000001 -time {0 10 20} -values {0 0 1} -factor 1} "
        "{Path 1000000002 -factor 9.81 -dt 0.01 -filePath a.txt}"
    )
    assert tcl.eval("lrange [lindex $patterns 0] 0 2") == "Plain 10 1000000001"
    assert tcl.eval("lrange [lindex $patterns 1] 0 3") == "UniformExcitation 2 1 -accel"


def test_convert_ground_motion_completes_missing_series(tmp_path: Path):
    entry = tmp_path / "motions.tcl"
    entry.write_text(
        """model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 1
fix 1 1 1 1 1 1 1
mass 2 1 1 1 0 0 0
geomTransf Linear 1 1 0 0
element elasticBeamColumn 1 1 2 1 1000 400 1 1 1 1
timeSeries Path 1 -dt 0.5 -startTime 2 -useLast -values {0 1 2}
timeSeries Constant 2 -factor 3
timeSeries Constant 3 -factor 7
pattern MultipleSupport 1 {
    groundMotion 1 Plain -disp 1 -dtInt 0.25
    imposedMotion 1 1 1
    groundMotion 2 Series -velocity 2
    imposedMotion 1 2 2
    groundMotion 3 Plain -displacement 1 -vel 2 -accel 3 -factor 2
    imposedMotion 1 3 3
}
recorder Node -file vel.out -node 1 -dof 1 2 3 vel
recorder Node -file accel.out -node 1 -dof 1 2 3 accel
constraints Plain
integrator Newmark 0.5 0.25
analysis Transient
setTime 2.0
analyze 1 0.25
""",
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(entry, REPO_ROOT)
    series = {item["tag"]: item for item in case["time_series"]}
    disp_only, vel_only, complete = case["analysis"]["stages"][0]["analysis"][
        "support_motions"
    ]

    velocity = series[disp_only["velocity_series"]]
    assert velocity["start_time"] == 2.0
    assert velocity["dt"] == 0.25
    assert velocity["use_last"]
    assert velocity["values"] == [0, 4, 0, 4, 0, 0, 0]
    assert series[disp_only["acceleration_series"]]["values"] == [
        0,
        32,
        -64,
        96,
        -128,
        128,
        -128,
        128,
    ]

    assert vel_only["velocity_series"] == 2
    assert series[vel_only["time_series"]]["values"] == [0.015]
    assert series[vel_only["acceleration_series"]]["values"] == [600.0]

    assert complete == {
        "node": 1,
        "dof": 3,
        "time_series": 1,
        "velocity_series": 2,
        "acceleration_series": 3,
        "factor": 2.0,
    }

    output = tmp_path / "output"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_strut_case.py"),
            "--input-tcl",
            str(entry),
            "--output",
            str(output),
        ],
        check=True,
    )
    assert [
        float(value) for value in (output / "vel_node1.out").read_text().split()
    ] == [4.0, 3.0, 6.0]
    assert [
        float(value) for value in (output / "accel_node1.out").read_text().split()
    ] == [32.0, 600.0, 14.0]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            "Newmark 0.5 0 -form acceleration",
            {"type": "Newmark", "gamma": 0.5, "beta": 0.0, "form": "A"},
        ),
        (
            "Newmark 0.6 0.3 -form V",
            {"type": "Newmark", "gamma": 0.6, "beta": 0.3, "form": "V"},
        ),
        ("HHT 0.8", {"type": "HHT", "alpha_f": 0.8}),
        ("HHT 0.8 0.7 0.3", {"type": "HHT", "alpha_f": 0.8, "gamma": 0.7, "beta": 0.3}),
        (
            "GeneralizedAlpha 0.9 0.8 0.3 0.6",
            {
                "type": "GeneralizedAlpha",
                "alpha_m": 0.9,
                "alpha_f": 0.8,
                "beta": 0.3,
                "gamma": 0.6,
            },
        ),
        ("TRBDF2", {"type": "TRBDF2"}),
        ("Bathe", {"type": "Bathe"}),
        ("BackwardEuler 1", {"type": "BackwardEuler", "option": 1}),
        ("Houbolt", {"type": "Houbolt"}),
        ("WilsonTheta 1.4", {"type": "WilsonTheta", "theta": 1.4}),
        (
            "Collocation 1.1 0.32 0.6",
            {"type": "Collocation", "theta": 1.1, "beta": 0.32, "gamma": 0.6},
        ),
        ("CentralDifference", {"type": "CentralDifference"}),
        ("ExplicitDifference", {"type": "ExplicitDifference"}),
        ("Explicitdifference", {"type": "Explicitdifference"}),
        ("NewmarkExplicit 0.6", {"type": "NewmarkExplicit", "gamma": 0.6}),
        ("HHTExplicit 0.85", {"type": "HHTExplicit", "alpha_f": 0.85}),
        (
            "HHTExplicit 0.85 0.6 -updateElemDisp",
            {
                "type": "HHTExplicit",
                "alpha_f": 0.85,
                "gamma": 0.6,
                "update_element_disp": True,
            },
        ),
        (
            "KRAlphaExplicit 0.65 -updateElemDisp",
            {
                "type": "KRAlphaExplicit",
                "rho_inf": 0.65,
                "update_element_disp": True,
            },
        ),
        (
            "AlphaOS 0.85 0.33 0.65 -updateElemDisp",
            {
                "type": "AlphaOS",
                "alpha_f": 0.85,
                "beta": 0.33,
                "gamma": 0.65,
                "update_element_disp": True,
            },
        ),
        ("AlphaOSGeneralized 0.65", {"type": "AlphaOSGeneralized", "rho_inf": 0.65}),
        (
            "AlphaOSGeneralized 0.8 0.6 0.36 0.7 -updateElemDisp",
            {
                "type": "AlphaOSGeneralized",
                "alpha_m": 0.8,
                "alpha_f": 0.6,
                "beta": 0.36,
                "gamma": 0.7,
                "update_element_disp": True,
            },
        ),
    ],
)
def test_convert_transient_integrator(tmp_path: Path, command: str, expected: dict):
    script = tmp_path / "integrator.tcl"
    script.write_text(
        f"""model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
timeSeries Linear 1
pattern Plain 1 1 {{ load 1 1 0 }}
algorithm Linear
integrator {command}
analysis Transient
analyze 2 0.01
""",
        encoding="utf-8",
    )
    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    analysis = case["analysis"]["stages"][0]["analysis"]
    assert analysis["type"] == "transient_linear"
    assert analysis["algorithm"] == "Linear"
    assert analysis["integrator"] == expected


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("Newmark 0.5 0.25 -form x", "Newmark expects -form"),
        ("HHT 0.8 0.6", "HHT expects"),
        ("GeneralizedAlpha x 0.8", "invalid GeneralizedAlpha integrator arguments"),
        ("BackwardEuler 0.5", "invalid BackwardEuler integrator arguments"),
        ("Bathe 0.01", "Bathe expects no arguments"),
        ("CentralDifference 0.01", "CentralDifference expects no arguments"),
        (
            "ExplicitDifference -updateElemDisp",
            "ExplicitDifference expects no arguments",
        ),
        ("NewmarkExplicit", "NewmarkExplicit expects"),
        ("HHTExplicit 0.85 -unknown", "invalid HHTExplicit integrator arguments"),
        ("KRAlphaExplicit x", "invalid KRAlphaExplicit integrator arguments"),
        ("AlphaOS 0.85 0.6 0.3 -unknown", "AlphaOS expects"),
        ("AlphaOSGeneralized 0.8 0.6 0.36", "AlphaOSGeneralized expects"),
    ],
)
def test_reject_invalid_transient_integrator(
    tmp_path: Path, command: str, message: str
):
    script = tmp_path / "integrator.tcl"
    script.write_text(f"integrator {command}\n", encoding="utf-8")
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


@pytest.mark.parametrize("mode", ["static", "transient"])
def test_convert_newton_line_search_options(mode):
    case = _convert_direct_tcl_manifest(f"strut_parity_analysis_line_search_{mode}")
    options = [
        stage["analysis"]["algorithm_options"] for stage in case["analysis"]["stages"]
    ]
    assert [item["type"] for item in options] == [
        "Bisection",
        "Secant",
        "RegulaFalsi",
        "InitialInterpolated",
    ]
    for item in options:
        assert item["tol"] == 0.3
        assert item["maxIter"] == 4
        assert item["minEta"] == 0.2
        assert item["maxEta"] == 6.0


@pytest.mark.parametrize(
    "options, message",
    [
        ("-type GoldenSection", "unsupported NewtonLineSearch type"),
        ("-maxIter 2.5", "invalid NewtonLineSearch -maxIter value"),
        ("-minEta", "NewtonLineSearch -minEta requires a value"),
        ("-unknown 1", "unsupported NewtonLineSearch option"),
    ],
)
def test_convert_rejects_bad_newton_line_search_options(tmp_path, options, message):
    script = tmp_path / "case.tcl"
    script.write_text(
        f"wipe\nmodel basic -ndm 1 -ndf 1\nalgorithm NewtonLineSearch {options}\n"
    )
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


@pytest.mark.parametrize("mode", ["static", "transient"])
def test_convert_cutoffs_and_norm_types(mode):
    case = _convert_direct_tcl_manifest(f"strut_parity_analysis_convergence_{mode}")
    analyses = {
        stage["analysis"]["test_type"]: stage["analysis"]
        for stage in case["analysis"]["stages"]
    }
    assert analyses["RelativeNormDispIncr"]["test_extra_args"] == ["1"]
    assert analyses["RelativeNormUnbalance"]["test_extra_args"] == ["3"]
    assert analyses["RelativeTotalNormDispIncr"]["test_extra_args"] == ["0"]
    assert analyses["FixedNumIter"]["max_iters"] == 2
    assert analyses["FixedNumIter"]["test_extra_args"] == ["1"]
    assert analyses["NormDispAndUnbalance"]["tol"] == 0.008
    assert analyses["NormDispAndUnbalance"]["test_unbalance_tol"] == 0.03
    assert analyses["NormDispAndUnbalance"]["test_max_incr"] == 20
    assert analyses["NormDispOrUnbalance"]["test_extra_args"] == ["0"]


@pytest.mark.parametrize(
    "command, message",
    [
        ("test FixedNumIter 2.5", "invalid numeric argument for test FixedNumIter"),
        ("test NormDispAndUnbalance 0.01 20", "NormDispAndUnbalance expects"),
        ("test RelativeEnergyIncr 1e-4 10 0 bad", "invalid numeric argument"),
        ("test MaxDispIncr 1e-4 10", "unsupported convergence test `MaxDispIncr`"),
    ],
)
def test_convert_rejects_bad_test_arguments(tmp_path, command, message):
    script = tmp_path / "case.tcl"
    script.write_text(f"wipe\nmodel basic -ndm 1 -ndf 1\n{command}\n")
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


@pytest.mark.parametrize("mode", ["static", "transient"])
def test_max_disp_incr_matches_open_sees_infinity_norm(tmp_path, mode):
    case = _convert_direct_tcl_manifest(f"strut_parity_analysis_convergence_{mode}")
    analysis = case["analysis"]["stages"][-2]["analysis"]
    assert analysis["test_extra_args"] == ["0"]
    outputs = []
    for test_name in ("NormDispIncr", "MaxDispIncr"):
        analysis["test_type"] = test_name
        case_path = tmp_path / f"{test_name}.json"
        case_path.write_text(json.dumps(case))
        out = tmp_path / test_name
        subprocess.check_call(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_strut_case.py"),
                "--input",
                str(case_path),
                "--output",
                str(out),
            ]
        )
        outputs.append((out / "disp_node2.out").read_text())
    assert outputs[0]
    assert outputs[0] == outputs[1]


def test_convert_secant_newton_options():
    case = _convert_direct_tcl_manifest("strut_parity_analysis_secant_newton_transient")
    stages = case["analysis"]["stages"]
    assert stages[0]["analysis"]["algorithm"] == "SecantNewton"
    assert stages[0]["analysis"]["algorithm_options"]["increment"] == "current"
    assert stages[1]["analysis"]["algorithm_options"]["maxDim"] == 2
    assert stages[1]["analysis"]["algorithm_options"]["numTerms"] == 1
    options = stages[2]["analysis"]["algorithm_options"]
    assert options["iterate"] == "current"
    assert options["increment"] == "initial"
    assert options["cutOut"] == [1.15, 0.15]


@pytest.mark.parametrize(
    "options, message",
    [
        ("-iterate secant", "invalid SecantNewton -iterate value"),
        ("-increment", "SecantNewton -increment requires a value"),
        ("-maxDim 2.5", "invalid SecantNewton -maxDim value"),
        ("-cutOut 3.5", "SecantNewton -cutOut requires R1 and R2"),
        ("-unknown 1", "unsupported SecantNewton option"),
    ],
)
def test_convert_rejects_bad_secant_newton_arguments(tmp_path, options, message):
    script = tmp_path / "case.tcl"
    script.write_text(
        f"wipe\nmodel basic -ndm 1 -ndf 1\nalgorithm SecantNewton {options}\n"
    )
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


def test_convert_static_bfgs_secant():
    case = _convert_direct_tcl_manifest("strut_parity_analysis_bfgs_secant_static")
    analysis = case["analysis"]["stages"][0]["analysis"]
    assert analysis["integrator"]["type"] == "DisplacementControl"
    assert analysis["algorithm"] == "BFGS"
    options = analysis["algorithm_options"]
    assert options["tangent"] == "secant"
    assert options["max_iters"] == 4


def test_convert_raphson_newton_options(tmp_path):
    case = _convert_direct_tcl_manifest("strut_parity_analysis_raphson_newton_static")
    analyses = [stage["analysis"] for stage in case["analysis"]["stages"]]
    assert analyses[0]["algorithm"] == "RaphsonNewton"
    assert analyses[0]["algorithm_options"]["increment"] == "initial"
    assert analyses[1]["algorithm_options"]["iterate"] == "noTangent"
    script = tmp_path / "case.tcl"
    script.write_text(
        "wipe\nmodel basic -ndm 1 -ndf 1\nalgorithm RaphsonNewton -maxDim 3\n"
    )
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match="unsupported RaphsonNewton option"
    ):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


def test_convert_periodic_newton_options(tmp_path):
    case = _convert_direct_tcl_manifest(
        "strut_parity_analysis_periodic_newton_transient"
    )
    analyses = [stage["analysis"] for stage in case["analysis"]["stages"]]
    assert analyses[0]["algorithm"] == "PeriodicNewton"
    assert analyses[0]["algorithm_options"]["maxDim"] == 3
    assert analyses[0]["algorithm_options"]["increment"] == "initial"
    assert analyses[1]["algorithm_options"]["iterate"] == "initial"
    script = tmp_path / "case.tcl"
    script.write_text(
        "wipe\nmodel basic -ndm 1 -ndf 1\nalgorithm PeriodicNewton -maxDim bad\n"
    )
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match="invalid PeriodicNewton -maxDim value"
    ):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


def test_convert_express_newton_options(tmp_path):
    case = _convert_direct_tcl_manifest(
        "strut_parity_analysis_express_newton_transient"
    )
    analyses = [stage["analysis"] for stage in case["analysis"]["stages"]]
    assert analyses[0]["algorithm"] == "ExpressNewton"
    options = analyses[0]["algorithm_options"]
    assert options["nIter"] == 2
    assert options["kMultiplier"] == 1.15
    assert options["tangent"] == "current"
    assert options["factorOnce"] is True
    assert analyses[1]["algorithm_options"]["tangent"] == "initial"
    script = tmp_path / "case.tcl"
    script.write_text(
        "wipe\nmodel basic -ndm 1 -ndf 1\nalgorithm ExpressNewton 2 1 -unknown\n"
    )
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match="unsupported ExpressNewton option"
    ):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


def test_convert_newton_hall_options(tmp_path):
    case = _convert_direct_tcl_manifest("strut_parity_analysis_newton_hall_m_static")
    analyses = [stage["analysis"] for stage in case["analysis"]["stages"]]
    assert [analysis["algorithm"] for analysis in analyses] == ["NewtonHallM"] * 3
    assert analyses[0]["algorithm_options"]["initialFactor"] == 0.15
    assert analyses[0]["algorithm_options"]["alpha"] == 0.25
    assert analyses[1]["algorithm_options"]["method"] == "sigmoid"
    assert analyses[1]["algorithm_options"]["c"] == 2.5
    assert analyses[2]["algorithm_options"]["method"] == "constant"
    script = tmp_path / "case.tcl"
    script.write_text("wipe\nmodel basic -ndm 1 -ndf 1\nalgorithm NewtonHallM\n")
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match="NewtonHallM requires an initial factor"
    ):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


@pytest.mark.parametrize("integrator", ["ArcLength", "ArcLength1"])
def test_convert_arc_length(integrator, tmp_path):
    script = tmp_path / "arc.tcl"
    script.write_text(
        "model basic -ndm 2 -ndf 2\n"
        "node 1 0 0\nnode 2 0 1\nfix 1 1 1\n"
        "uniaxialMaterial Elastic 1 100.0\n"
        "element corotTruss 1 1 2 1.0 1\n"
        "timeSeries Linear 1\npattern Plain 1 1 { load 2 0.0 1.0 }\n"
        f"integrator {integrator} 0.125 0.5\nanalysis Static\nanalyze 4\n",
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    assert case["analysis"]["stages"][0]["analysis"]["integrator"] == {
        "type": integrator,
        "arc_length": 0.125,
        "alpha": 0.5,
    }


@pytest.mark.parametrize("integrator", ["ArcLength", "ArcLength1"])
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ("0.125", "expects arcLength alpha"),
        ("0.125 x", "expects numeric arcLength and alpha"),
        ("0.125 0.5 -det", "expects arcLength alpha"),
        ("0.125 0.5 -numIter 4", "expects arcLength alpha"),
        ("0.125 0.5 -expon 0.5", "expects arcLength alpha"),
        ("0.125 0.5 -minLambda 0.1", "expects arcLength alpha"),
        ("0.125 0.5 -maxLambda 0.3", "expects arcLength alpha"),
    ],
)
def test_reject_invalid_arc_length_arguments(integrator, args, expected, tmp_path):
    script = tmp_path / "arc.tcl"
    script.write_text(f"integrator {integrator} {args}\n", encoding="utf-8")
    with pytest.raises(tcl_to_strut.TclToStrutError, match=expected):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


@pytest.mark.parametrize("flag", ["-det", "-determinant"])
def test_convert_min_unbal_disp_norm(flag, tmp_path):
    script = tmp_path / "min.tcl"
    script.write_text(
        "model basic -ndm 2 -ndf 2\n"
        "node 1 0 0\nnode 2 0 1\nfix 1 1 1\n"
        "uniaxialMaterial Elastic 1 100.0\n"
        "element corotTruss 1 1 2 1.0 1\n"
        "timeSeries Linear 1\npattern Plain 1 1 { load 2 0.0 1.0 }\n"
        f"integrator MinUnbalDispNorm 0.2 4 0.1 0.5 {flag}\n"
        "analysis Static\nanalyze 2\n",
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    analysis = case["analysis"]["stages"][0]["analysis"]
    assert analysis["system"] == "ProfileSPD"
    assert analysis["integrator"] == {
        "type": "MinUnbalDispNorm",
        "step": 0.2,
        "num_iter": 4,
        "min_step": 0.1,
        "max_step": 0.5,
        "use_determinant": True,
    }


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ("0.125 -det", "requires Jd minLambda maxLambda before -det"),
        ("0.125 3 0.1", "expects dlambda1"),
        ("0.125 1.5 0.1 0.2", "invalid MinUnbalDispNorm integrator arguments"),
        ("0.125 3 0.1 0.2 -unknown", "expects dlambda1"),
    ],
)
def test_reject_invalid_min_unbal_disp_norm_arguments(args, message, tmp_path):
    script = tmp_path / "min.tcl"
    script.write_text(f"integrator MinUnbalDispNorm {args}\n", encoding="utf-8")
    with pytest.raises(tcl_to_strut.TclToStrutError, match=message):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


@pytest.mark.parametrize("parameters", ["", " 4 -0.05 -0.005"])
def test_convert_displacement_control_initial_tangent(parameters, tmp_path):
    script = tmp_path / "control.tcl"
    script.write_text(
        "model basic -ndm 2 -ndf 2\n"
        "node 1 0 0\nnode 2 0 1\nfix 1 1 1\n"
        "uniaxialMaterial Elastic 1 100.0\n"
        "element corotTruss 1 1 2 1.0 1\n"
        "timeSeries Linear 1\npattern Plain 1 1 { load 2 0.0 1.0 }\n"
        f"integrator DisplacementControl 2 2 -0.01{parameters} -initial\n"
        "analysis Static\nanalyze 2\n",
        encoding="utf-8",
    )

    case = tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)
    integrator = case["analysis"]["stages"][0]["analysis"]["integrator"]
    assert integrator["initial_tangent"] is True
    if parameters:
        assert integrator["signed_bounds"] is True
        assert integrator["num_iter"] == 4
        assert integrator["min_du"] == -0.05
        assert integrator["max_du"] == -0.005


@pytest.mark.parametrize(
    ("integrator", "args"),
    [
        ("LoadControl", "0.1 -numIter 3"),
        ("DisplacementControl", "2 2 0.1 -numIter 3 -dUmin 0.05 -dUmax 0.2"),
        ("DisplacementControl", "2 2 0.1 -dUmin 0.05"),
        ("DisplacementControl", "2 2 0.1 -dUmax 0.2"),
    ],
)
def test_reject_named_adaptive_control_arguments(integrator, args, tmp_path):
    script = tmp_path / "control.tcl"
    script.write_text(f"integrator {integrator} {args}\n", encoding="utf-8")
    with pytest.raises(
        tcl_to_strut.TclToStrutError, match=f"unsupported {integrator} option"
    ):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ("0.125", "expects arcLength method"),
        ("0.125 2.5", "invalid EQPath integrator arguments"),
        ("0.125 10", "method must be between 1 and 9"),
        ("0.125 1 -det", "expects arcLength method"),
    ],
)
def test_reject_invalid_eq_path_arguments(args, expected, tmp_path):
    script = tmp_path / "eq.tcl"
    script.write_text(f"integrator EQPath {args}\n", encoding="utf-8")
    with pytest.raises(tcl_to_strut.TclToStrutError, match=expected):
        tcl_to_strut.convert_tcl_to_case(script, REPO_ROOT)


@pytest.mark.parametrize(
    "fixture",
    [
        "pm4sand_single_quadup",
        "pm4silt_single_quad9up",
        "manzari_single_sspbrickup",
    ],
)
def test_up_soil_elements_survive_tcl_json_round_trip(tmp_path, fixture):
    source = REPO_ROOT / "tests/fixtures/strut_parity_geo" / f"{fixture}.tcl"
    case = tcl_to_strut.convert_tcl_to_case(source, REPO_ROOT)
    stages = case["analysis"]["stages"]
    # Use the load-controlled stages to check element and material definitions.
    case["analysis"]["stages"] = [
        stage
        for stage in stages
        if stage["analysis"]["integrator"]["type"] == "LoadControl"
    ]
    json_path = tmp_path / "case.json"
    json_path.write_text(json.dumps(case), encoding="utf-8")
    tcl_path = tmp_path / "round_trip.tcl"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/json_to_tcl.py"),
            str(json_path),
            str(tcl_path),
        ],
        check=True,
    )

    regenerated = tcl_to_strut.convert_tcl_to_case(tcl_path, REPO_ROOT)
    assert regenerated["elements"] == case["elements"]
    assert regenerated["materials"] == case["materials"]
    assert regenerated["nodes"] == case["nodes"]
    assert [
        stage.get("nd_material_parameters", [])
        for stage in regenerated["analysis"]["stages"]
    ] == [
        stage.get("nd_material_parameters", []) for stage in case["analysis"]["stages"]
    ]


def test_force_beam_3d_fiber_stress_strain_recorder(tmp_path):
    entry = tmp_path / "fiber_recorder.tcl"
    entry.write_text(
        """model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
fix 1 1 1 1 1 1 1
fix 2 0 1 1 1 1 1
uniaxialMaterial Elastic 1 1000
uniaxialMaterial Steel01 2 10 2000 0.01
section Fiber 1 -GJ 1000 {
    fiber -1 -1 1 1
    fiber  1  1 1 1
    fiber -1  1 1 2
    fiber  1 -1 1 2
}
geomTransf Linear 1 0 0 1
element nonlinearBeamColumn 1 1 2 3 1 1
recorder Element -file by_coordinates.out -ele 1 section 1 fiber -1 -1 1 stressStrain
recorder Element -file by_tag.out -ele 1 section 3 fiber -1 -1 2 stressStrain
timeSeries Linear 1
pattern Plain 1 1 { load 2 3 0 0 0 0 0 }
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 10
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
""",
        encoding="utf-8",
    )
    case = tcl_to_strut.convert_tcl_to_case(entry, REPO_ROOT)
    assert [rec["type"] for rec in case["recorders"]] == [
        "section_fiber_stress_strain"
    ] * 2
    assert [
        (rec["fiber_y"], rec["fiber_z"], rec["fiber_material"])
        for rec in case["recorders"]
    ] == [(-1.0, -1.0, 1), (-1.0, -1.0, 2)]
    output = tmp_path / "output"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/run_strut_case.py"),
            "--input-tcl",
            str(entry),
            "--output",
            str(output),
        ],
        check=True,
    )
    for name, expected in (
        ("by_coordinates_ele1_sec1.out", [0.5, 0.0005]),
        ("by_tag_ele1_sec3.out", [1.0, 0.0005]),
    ):
        assert list(map(float, (output / name).read_text().split())) == pytest.approx(
            expected
        )
