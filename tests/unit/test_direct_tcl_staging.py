import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_case


@pytest.mark.skipif(sys.platform != "linux", reason="Linux dynamic linker only")
@pytest.mark.parametrize("with_superlu", [False, True])
@pytest.mark.parametrize("with_arpack", [False, True])
def test_strut_parity_env_prepends_reference_openblas(
    tmp_path, monkeypatch, with_superlu, with_arpack
):
    from setup_superlu import library_dir

    monkeypatch.setenv("STRUT_CACHE_DIR", str(tmp_path / "cache"))
    if with_superlu:
        library_dir().mkdir(parents=True)
        (library_dir() / "libsuperlu.so.6").touch()
    binary = tmp_path / "prefix" / "bin" / "OpenSees"
    monkeypatch.setenv("OPENSEES_BIN", str(binary))
    openblas = binary.parent.parent / "lib" / "libopenblas.so.0"
    openblas.parent.mkdir(parents=True)
    openblas.touch()
    arpack = openblas.with_name("libarpack.so.2")
    if with_arpack:
        arpack.touch()
    env = {"LD_LIBRARY_PATH": "/system-libs"}
    with ExitStack() as cleanup:
        strut_env = run_case._strut_parity_env(REPO_ROOT, tmp_path, env, cleanup)
        assert strut_env["STRUT_LAPACK_LIBRARY"] == str(openblas)
        assert "STRUT_LAPACK_LIBRARY" not in env
        shim_path, *extra, tail = strut_env["LD_LIBRARY_PATH"].split(":")
        assert extra == ([str(library_dir())] if with_superlu else [])
        shim = Path(shim_path)
        assert tail == env["LD_LIBRARY_PATH"] == "/system-libs"
        expected = dict.fromkeys(
            ("libopenblas.so.0", "libblas.so.3", "liblapack.so.3"), openblas
        )
        if with_arpack:
            expected[arpack.name] = arpack
        assert {link.name: link.readlink() for link in shim.iterdir()} == expected
    assert not shim.exists()


@pytest.mark.parametrize(
    ("setting", "override"),
    [
        ("OPENBLAS_CORETYPE", "Sandybridge"),
        ("OPENBLAS_NUM_THREADS", "4"),
        ("OMP_NUM_THREADS", "2"),
    ],
)
def test_direct_tcl_reference_cache_tracks_blas_settings(
    tmp_path, monkeypatch, setting, override
):
    entry = tmp_path / "fixtures" / "entry.tcl"
    entry.parent.mkdir()
    entry.write_text("set x 1\n")
    case_root = tmp_path / "case"
    case_root.mkdir()
    manifest = case_root / "direct_tcl_case.json"
    manifest.write_text(json.dumps({"entry_tcl": str(entry), "interactive_tcl": True}))
    reference = tmp_path / "OpenSees"
    reference.touch()
    solver = tmp_path / "strut"
    defaults = {
        "OPENBLAS_CORETYPE": "Haswell",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    for name in defaults:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENSEES_BIN", str(reference))
    monkeypatch.delenv("STRUT_REFRESH_REFERENCE", raising=False)
    monkeypatch.setattr(sys, "argv", ["run_case.py", str(manifest)])
    monkeypatch.setattr(run_case, "find_solver", lambda *args, **kwargs: solver)
    monkeypatch.setattr(
        run_case, "_strut_parity_env", lambda repo_root, case_root, env, cleanup: env
    )
    launches = []

    def record_launch(cmd, *, env, **kwargs):
        engine = Path(cmd[0]).name
        if engine in {"run_opensees.sh", solver.name}:
            launches.append((engine, {name: env[name] for name in defaults}))

    monkeypatch.setattr(run_case, "run", record_launch)
    run_case.main()
    run_case.main()
    assert launches == [
        ("run_opensees.sh", defaults),
        ("strut", defaults),
        ("strut", defaults),
    ]
    launches.clear()

    monkeypatch.setenv(setting, override)
    run_case.main()
    run_case.main()
    overridden = {**defaults, setting: override}
    assert launches == [
        ("run_opensees.sh", overridden),
        ("strut", overridden),
        ("strut", overridden),
    ]


def test_ex2b_stages_a_three_dof_pushover_load(tmp_path):
    entry = tmp_path / "Ex2b.Canti2D.InelasticSection.Push.tcl"
    original = "\tload 2 $Hload 0.0 0.0 0.0 0.0 0.0; # lateral load\n"
    entry.write_text(original)

    wrapper, _ = run_case._prepare_direct_tcl_entry(entry, tmp_path / "case")

    assert wrapper.with_name(entry.name).read_text() == (
        "\tload 2 $Hload 0.0 0.0; # lateral load\n"
    )
    assert entry.read_text() == original


@pytest.mark.parametrize(
    "bundle_parent",
    [
        ".",
        "opensees/OpenSeesSource/EXAMPLES",
        "opensees/upstream/OpenSeesSource/EXAMPLES",
    ],
)
def test_direct_fixture_bundle_stages_only_its_scripts_and_explicit_inputs(
    tmp_path: Path,
    monkeypatch,
    bundle_parent: str,
):
    fixtures = tmp_path / "tests" / "fixtures"
    monkeypatch.setattr(run_case.direct_tcl_support, "_FIXTURES_ROOT", fixtures)
    bundle = fixtures / bundle_parent / "future_bundle"
    sibling = bundle.parent / "shared"
    bundle.mkdir(parents=True)
    sibling.mkdir()
    entry = bundle / "entry.tcl"
    entry.write_text("source helper.tcl\n")
    (bundle / "helper.tcl").write_text("set x 1\n")
    (bundle / "local.dat").write_text("local input\n")
    peer = sibling / "peer.tcl"
    peer.write_text("section Fiber 3 -GJ 2.0 {}\n")
    data = sibling / "shared.dat"
    data.write_text("shared input\n")
    (sibling / "unrelated.dat").write_text("unrelated fixture\n")
    (bundle.parent / "unrelated.txt").write_text("unrelated fixture\n")
    manifest = tmp_path / "direct_tcl_case.json"
    manifest.write_text(
        json.dumps(
            {
                "file_aliases": {"alias.dat": "../shared/shared.dat"},
                "source_files": ["../shared/peer.tcl", "entry.tcl"],
                "tcl_source_version": "3.7.1",
            }
        )
    )
    sources = run_case._resolve_direct_tcl_source_files(entry, manifest)
    wrapper, hash_inputs = run_case._prepare_direct_tcl_entry(
        entry, tmp_path / "case", sources, manifest_path=manifest
    )

    mirror = wrapper.parent.parent
    assert wrapper.read_text() == "source {../shared/peer.tcl}\nsource {entry.tcl}\n"
    assert (wrapper.parent / "helper.tcl").is_file()
    assert (wrapper.parent / "local.dat").is_file()
    assert (wrapper.parent / "alias.dat").read_text() == "shared input\n"
    assert {path.name for path in mirror.iterdir()} == {"shared", bundle.name}
    assert sorted(path.name for path in (mirror / "shared").iterdir()) == [
        "peer.tcl",
        "shared.dat",
    ]
    assert peer in hash_inputs
    assert data in hash_inputs
    if bundle_parent != ".":
        assert bundle / "local.dat" in hash_inputs
    assert mirror / "shared" / "peer.tcl" in hash_inputs


def test_direct_tcl_links_audited_archives_and_keeps_writable_dirs_local(
    tmp_path: Path,
    monkeypatch,
):
    fixtures = tmp_path / "tests" / "fixtures"
    monkeypatch.setattr(run_case.direct_tcl_support, "_FIXTURES_ROOT", fixtures)
    opensees = fixtures / "opensees"
    scripts = opensees / "strut_shell_element_check"
    (scripts / "Data").mkdir(parents=True)
    entry = scripts / "model.tcl"
    entry.write_text("set shellType ASDShellQ4\n")
    archive = opensees / "OpenSeesPyDoc"
    archive.mkdir()
    original_input = archive / "motion.dat"
    original_input.write_text("fixture input\n")
    gmfiles = opensees / "GMfiles"
    gmfiles.mkdir()
    (gmfiles / "sample.at2").write_text("ground motion\n")

    wrapper, hash_inputs = run_case._prepare_direct_tcl_entry(entry, tmp_path / "case")
    mirrored_scripts = wrapper.parent
    mirrored_parent = mirrored_scripts.parent
    for directory in (mirrored_scripts, mirrored_parent):
        assert (directory / archive.name).is_symlink()
        assert (directory / archive.name / original_input.name).read_text() == (
            "fixture input\n"
        )
        assert not (directory / "GMfiles").is_symlink()
        assert (directory / "GMfiles" / "sample.dt2").is_file()
    assert original_input in hash_inputs
    assert not mirrored_scripts.is_symlink()
    assert not (mirrored_scripts / "Data").is_symlink()
    assert not (gmfiles / "sample.dt2").exists()
    (mirrored_scripts / "Data" / "output.out").write_text("recorder output\n")
    assert not (scripts / "Data" / "output.out").exists()

    manifest = tmp_path / "direct_tcl_case.json"
    manifest.write_text(
        json.dumps({"extra_files": {"OpenSeesPyDoc/motion.dat": "overwrite"}})
    )
    with pytest.raises(SystemExit, match="output must stay in its mirror"):
        run_case._prepare_direct_tcl_entry(
            entry, tmp_path / "case", manifest_path=manifest
        )
    assert original_input.read_text() == "fixture input\n"


def test_run_case_removes_direct_tcl_mirror_when_reference_fails(
    tmp_path: Path,
    monkeypatch,
):
    scripts = tmp_path / "fixtures" / "example"
    scripts.mkdir(parents=True)
    entry = scripts / "entry.tcl"
    entry.write_text("set x 1\n")
    case_root = tmp_path / "case"
    case_root.mkdir()
    manifest = case_root / "direct_tcl_case.json"
    manifest.write_text(json.dumps({"entry_tcl": str(entry)}))
    mirror_root = case_root / run_case.direct_tcl_support.CASE_MIRROR_PATH
    monkeypatch.setattr(sys, "argv", ["run_case.py", str(manifest)])
    monkeypatch.setenv("STRUT_REFRESH_REFERENCE", "1")

    def fail_reference(cmd, **kwargs):
        script = Path(cmd[cmd.index("--script") + 1])
        assert script.is_file()
        assert script.is_relative_to(mirror_root)
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(run_case, "run", fail_reference)
    with pytest.raises(subprocess.CalledProcessError):
        run_case.main()
    assert not mirror_root.exists()
    assert entry.read_text() == "set x 1\n"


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


def test_legacy_fiber_upgrade_uses_active_dimension_and_hashes_helpers(
    tmp_path: Path, monkeypatch
):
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

    import tkinter

    interp = tkinter.Tcl()
    interp.eval(
        "proc model {args} {set ::ndm [lindex $args 2]}; "
        "proc getNDM {} {return $::ndm}; proc wipe {} {unset -nocomplain ::ndm}"
    )
    captured = []
    interp.createcommand("section", lambda *args: captured.append(args) or "")
    monkeypatch.chdir(runtime_entry.parent)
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


def test_synthetic_sweep_logs_without_masking_opensees_prefix(tmp_path):
    from sweep_synthetic_parity import sweep_environment

    binary = tmp_path / "prefix/bin/OpenSees"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\necho stdout\necho stderr >&2\n")
    binary.chmod(0o755)
    case = tmp_path / "bundle/example/model.tcl"
    case.parent.mkdir(parents=True)
    case.touch()
    env, log = sweep_environment(tmp_path, binary)
    # run_case discovers OpenBLAS relative to OPENSEES_BIN.
    assert Path(env["OPENSEES_BIN"]) == binary.resolve()
    subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts/run_opensees.sh"),
            "--script",
            str(case),
            "--output",
            str(tmp_path / "reference"),
        ],
        env=env,
        check=True,
    )
    assert log.read_text().splitlines() == ["stdout", "stderr"]
