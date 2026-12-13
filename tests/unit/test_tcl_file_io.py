import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("flags", [[], ["--input-tcl"], ["--interactive-tcl"]])
def test_tcl_only_script(tmp_path, flags):
    source = tmp_path / "convert.tcl"
    source.write_text(
        """set channel [open out.txt w]
puts $channel "0.1 0.2"
close $channel
puts converted
"""
    )
    result = subprocess.run(
        [find_solver(ROOT), *flags, source, "--output", tmp_path / "output"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "converted\n"
    assert (tmp_path / "out.txt").read_text() == "0.1 0.2\n"


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_source_detects_encoding_without_repeating_commands(tmp_path, mode):
    scripts = tmp_path / "helpers"
    scripts.mkdir()
    (scripts / "outer.tcl").write_text(
        """
incr outerRuns
set utf8 caféλ
source inner.tcl
""",
        encoding="utf-8",
    )
    (scripts / "inner.tcl").write_text(
        """
incr innerRuns
set latin1 café
error {nested invalid or incomplete multibyte or wide character}
""",
        encoding="iso8859-1",
    )
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        r"""
proc checkSource {} {
    set expected café
    set outerRuns 0
    set innerRuns 0
    if {![catch {source helpers/outer.tcl} message]} {
        error "missing source error"
    }
    if {$message ne "nested invalid or incomplete multibyte or wide character"} {
        error $message
    }
    if {$outerRuns != 1 || $innerRuns != 1} {
        error "source script ran more than once"
    }
    if {$latin1 ne $expected || $utf8 ne "${expected}\u03bb"} {
        error "incorrect script encoding"
    }
}
checkSource
puts {source encoding verified}
""",
        encoding="iso8859-1",
    )
    result = subprocess.run(
        [find_solver(ROOT), mode, entry, "--output", tmp_path / "output"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout == "source encoding verified\n"


@pytest.mark.parametrize("flags", [[], ["--interactive-tcl"]])
def test_live_tcl_uses_generated_series_and_keeps_files(tmp_path, flags):
    source = tmp_path / "model.tcl"
    source.write_text(
        """proc convert {} {
    file mkdir empty
    file mkdir motion/nested
    set series [open motion/nested/series.dat w]
    puts $series 0
    close $series
    set series [open motion/nested/series.dat a]
    puts $series 2
    close $series
    set log [open log.txt a]
    puts $log appended
    close $log
}
convert
model basic -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
uniaxialMaterial Elastic 1 2
element truss 1 1 2 1 1
timeSeries Path 1 -dt 1 -filePath motion/nested/series.dat -useLast
pattern Plain 1 1 {load 2 1}
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator LoadControl 1
analysis Static
analyze 1
if {abs([nodeDisp 2 1] - 1) > 1e-12} {error "wrong series displacement"}
"""
    )
    log = tmp_path / "log.txt"
    log.write_text("original\n")
    output = tmp_path / "output"
    result = subprocess.run(
        [find_solver(ROOT), *flags, source, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "empty").is_dir()
    assert (tmp_path / "motion/nested/series.dat").read_text() == "0\n2\n"
    assert log.read_text() == "original\nappended\n"
    assert not (output / "log.txt").exists()


@pytest.mark.parametrize("flags", [[], ["--interactive-tcl"]])
def test_live_tcl_open_and_mkdir_accept_absolute_and_parent_paths(tmp_path, flags):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    for mode, command in (
        ("reference", [pinned]),
        ("strut", [find_solver(ROOT), *flags]),
    ):
        cwd = tmp_path / mode / "model"
        cwd.mkdir(parents=True)
        source = cwd / "convert.tcl"
        source.write_text("""\
set absolute [file join [pwd] absolute]
file mkdir $absolute
file mkdir ../parent
foreach path [list $absolute/result.txt ../parent/result.txt] {
    set channel [open $path w]
    puts $channel converted
    close $channel
    set channel [open $path r]
    if {[gets $channel] ne "converted"} {error "wrong file contents"}
    close $channel
}
""")
        subprocess.run([*command, source], cwd=cwd, capture_output=True, check=True)
        assert (cwd / "absolute/result.txt").read_text() == "converted\n"
        assert (cwd.parent / "parent/result.txt").read_text() == "converted\n"


@pytest.mark.parametrize("flags", [[], ["--interactive-tcl"]])
def test_tcl_delete_and_regenerate_on_rerun(tmp_path, flags):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    for mode, command in (
        ("reference", [pinned]),
        ("strut", [find_solver(ROOT), *flags]),
    ):
        cwd = tmp_path / mode
        cwd.mkdir()
        source = cwd / "convert.tcl"
        source.write_text("""\
# Read a result from the previous invocation before replacing it.
set previous 0
if {[file exists converted.dat]} {
    set channel [open converted.dat r]
    set previous [gets $channel]
    close $channel
}
if {$previous == 1} {
    file delete -force -force -- converted.dat
} else {
    file delete converted.dat
}
set channel [open converted.dat w]
puts $channel [expr {$previous + 1}]
close $channel
model basic -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
uniaxialMaterial Elastic 1 1
element truss 1 1 2 1 1
pattern Plain 1 Linear {load 2 1}
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator LoadControl 1
analysis Static
analyze 1
if {[nodeDisp 2 1] != 1} {error "wrong displacement"}
""")
        for expected in ("1\n", "2\n", "3\n"):
            subprocess.run([*command, source], cwd=cwd, capture_output=True, check=True)
            assert (cwd / "converted.dat").read_text() == expected
