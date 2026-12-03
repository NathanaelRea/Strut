import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "algorithm",
    ["Linear", "ModifiedNewton", "KrylovNewton", "NewtonLineSearch", "BFGS", "Broyden"],
)
def test_envelope_recorder_time_reset_and_algorithm_trials(tmp_path, algorithm):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "recorders.tcl"
    script.write_text(
        """
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 10 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 20
"""
        + f"algorithm {algorithm}\n"
        + """
set n [recorder EnvelopeNode -time -file en.out -node 1 2 -dof 1 disp]
set e [recorder EnvelopeElement -time -file ee.out -ele 1 force]
set a [algorithmRecorder Node -time -file a.out -node 2 -dof 1 disp]
set b [algorithmRecorder EnvelopeNode -time -file ae.out -node 2 -dof 1 disp]
puts "TAGS $n $e $a $b"
proc row {tag off cols} {
    set values {}
    for {set i 1} {$i <= $cols} {incr i} {
        lappend values [format %.8g [recorderValue $tag $i $off]]
    }
    return $values
}
integrator LoadControl .25
analysis Static
if {[analyze 2] != 0} {error "initial solve failed"}
foreach o {2 1 0} {puts "BEFORE $o [row $n $o 4] [row $e $o 8]"}
puts "RESET [format %.8g [recorderValue $n 4 0 -reset]] [format %.8g [recorderValue $e 2 2 -reset]]"
foreach o {2 1 0} {puts "HELD $o [row $n $o 4] [row $e $o 8]"}
integrator LoadControl -.125
if {[analyze 1] != 0} {error "next solve failed"}
foreach o {2 1 0} {puts "AFTER $o [row $n $o 4] [row $e $o 8]"}
wipe
puts "DONE 1"
"""
    )

    def run(command):
        result = subprocess.run(
            command, cwd=tmp_path, text=True, capture_output=True, check=True
        )
        kinds = {"TAGS", "BEFORE", "RESET", "HELD", "AFTER", "DONE"}
        rows = [
            line.split()
            for line in (result.stdout + result.stderr).splitlines()
            if line.split()[:1] and line.split()[0] in kinds
        ]
        return [(row[0], [float(value) for value in row[1:]]) for row in rows]

    expected = run([pinned, script])
    assert len(expected) == 12
    assert expected[0] == ("TAGS", [0, 1, 2, 3])
    assert expected[4] == ("RESET", [0.05, -5])
    assert [row for _, row in expected[1:4]] == [row for _, row in expected[5:8]]
    assert [row[1:5] for _, row in expected[8:11]] == [[0.375, 0, 0.375, 0.0375]] * 3
    output = tmp_path / "native"
    actual = run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            output,
        ]
    )
    assert actual == expected
    metadata = json.loads((output / ".direct_tcl_recorders.json").read_text())
    paths = {Path(name).name: output / name for name in metadata}
    for name in ("en.out", "ee.out", "a.out", "ae.out"):
        reference = tmp_path / name
        if algorithm == "Linear" and name in {"a.out", "ae.out"}:
            assert reference.read_text().strip() == ""
            assert paths[name].read_text().strip() == ""
        else:
            pinned_rows = np.loadtxt(reference, ndmin=2)
            np.testing.assert_allclose(
                np.loadtxt(paths[name], ndmin=2), pinned_rows[:, 1::2], atol=1e-12
            )
