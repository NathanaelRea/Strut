import subprocess
from pathlib import Path

import pytest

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
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "converted\n"
    assert (tmp_path / "out.txt").read_text() == "0.1 0.2\n"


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
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "empty").is_dir()
    assert (tmp_path / "motion/nested/series.dat").read_text() == "0\n2\n"
    assert log.read_text() == "original\nappended\n"
    assert not (output / "log.txt").exists()
