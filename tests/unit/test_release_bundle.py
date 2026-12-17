from pathlib import Path

from scripts.release import bundle_cli


def test_cpu_staging_precompiles_materials_and_keeps_build_inputs(
    tmp_path, monkeypatch
):
    def precompile(*args, **kwargs):
        assert args[:5] == ("uv", "run", "--locked", "mojo", "precompile")
        assert Path(args[5]).joinpath("__init__.mojo").is_file()
        Path(args[-1]).write_bytes(b"materials")

    monkeypatch.setattr(bundle_cli, "run", precompile)
    bundle_cli.stage_cpu_sources(tmp_path)
    source = tmp_path / "cpu_src"

    for name in (
        "strut.mojo",
        "shared_solver.mojo",
        "python_module.mojo",
        "materials.mojoc",
        "gpu_targets/host/strut_gpu/__init__.mojo",
    ):
        assert (source / name).is_file()
    defaults = (source / "calibration_defaults.mojo").read_text(encoding="utf-8")
    assert "comptime HYBRID_PREFIX_PERCENTAGES =" in defaults
    assert not (source / "materials").exists()
    assert not (source / "gpu_targets/device").exists()


def test_release_builds_one_shared_library_per_target(monkeypatch):
    builds = []
    monkeypatch.setattr(bundle_cli, "run", lambda *args, **kwargs: builds.append(args))
    bundle_cli.build_native("1.2.3")
    assert [args[-2:] for args in builds] == [("--shared", "v3"), ("--shared", "v4")]
