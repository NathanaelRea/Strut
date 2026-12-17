import pytest
from strut import _cpu

FLAGS = "avx avx2 bmi1 bmi2 fma f16c movbe xsave"


def test_parse_cpu_flags_and_lzcnt_aliases():
    assert (
        _cpu.missing_cpu_flags(
            f"processor : 0\nflags\t: {FLAGS} abm\nflags: {FLAGS} lzcnt"
        )
        == []
    )


def test_requires_flags_on_each_processor():
    cpuinfo = f"flags: {FLAGS} abm\nflags: {FLAGS.replace('avx2', '')}\n"
    assert _cpu.missing_cpu_flags(cpuinfo) == ["avx2", "lzcnt/abm"]


def test_matches_complete_flags_and_ignores_other_fields():
    cpuinfo = f"model name: avx2\nflags: {FLAGS.replace('avx2', 'avx512')} abm"
    assert _cpu.missing_cpu_flags(cpuinfo) == ["avx2"]


def test_cpu_check_error_and_bypass(monkeypatch, tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    monkeypatch.setattr(_cpu, "_CPUINFO", cpuinfo)
    monkeypatch.setattr(_cpu.sys, "platform", "linux")
    monkeypatch.setattr(_cpu.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("STRUT_SKIP_CPU_CHECK", raising=False)
    _cpu.check_cpu()  # Unreadable cpuinfo is skipped.
    cpuinfo.write_text(f"flags: {FLAGS.replace('avx2', '')} abm\n")
    with pytest.raises(ImportError, match=r"x86-64-v3.*Missing CPU flags: avx2.*WSL2"):
        _cpu.check_cpu()
    monkeypatch.setenv("STRUT_SKIP_CPU_CHECK", "1")
    _cpu.check_cpu()


def test_prebuilt_selection_requires_v4_on_all_processors(monkeypatch, tmp_path):
    monkeypatch.setattr(_cpu.sys, "platform", "linux")
    monkeypatch.setattr(_cpu.platform, "machine", lambda: "x86_64")
    cpuinfo = tmp_path / "cpuinfo"
    monkeypatch.setattr(_cpu, "_CPUINFO", cpuinfo)
    v4 = tmp_path / "v4"
    v4.mkdir()
    (v4 / "_native.so").touch()
    (v4 / "strut").touch(mode=0o755)
    v4_flags = "avx512f avx512bw avx512cd avx512dq avx512vl"
    assert _cpu.bundled_directory(tmp_path) == tmp_path
    cpuinfo.write_text(f"flags: {FLAGS} abm {v4_flags}\nflags: {FLAGS} abm")
    assert _cpu.bundled_directory(tmp_path) == tmp_path
    cpuinfo.write_text(f"flags: {FLAGS} abm {v4_flags}\nflags: {FLAGS} abm {v4_flags}")
    assert _cpu.bundled_directory(tmp_path) == v4
    assert _cpu.bundled_directory(tmp_path, gpu=True) == tmp_path
    (v4 / "_native.so").unlink()
    assert _cpu.bundled_directory(tmp_path) == tmp_path
