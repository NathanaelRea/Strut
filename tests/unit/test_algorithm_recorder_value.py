import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


def test_newton_trial_recorders_and_recorded_values(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "recorded-values.tcl"
    script.write_text("""
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
set n [recorder Node -time -file node.out -node 2 -dof 1 disp]
set e [recorder Element -time -file force.out -ele 1 force]
set q [recorder EnvelopeNode -file env.out -node 2 -dof 1 disp]
if {[algorithmRecorder Node -file unused.out -node 2 -dof 1 disp] ne ""} {
    error "an algorithm recorder without an algorithm must return an empty result"
}
puts "VALUE [recorderValue $n 1] [recorderValue $n 2] [recorderValue $e 2]"
timeSeries Linear 1
pattern Plain 1 1 {load 2 10 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 20
algorithm Newton
set a [algorithmRecorder Node -time -file trial.out -node 2 -dof 1 disp]
set b [algorithmRecorder Element -file trialForce.out -ele 1 force]
puts "TAGS $n $e $q $a $b"
integrator LoadControl .25
analysis Static
for {set i 0} {$i < 2} {incr i} {
    if {[analyze 1] != 0} {error "static solve failed"}
    puts "VALUE [recorderValue $n 1] [recorderValue $n 2 7 -reset] [recorderValue $e 2] [recorderValue $q 1 2]"
}
wipe
""")

    def rows(command):
        result = subprocess.run(
            command, cwd=tmp_path, text=True, capture_output=True, check=True
        )
        return [
            [float(value) for value in line.split()[1:]]
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith(("VALUE ", "TAGS "))
        ]

    expected = rows([pinned, script])
    assert expected == [
        [0, 0, 0],
        [0, 1, 2, 3, 4],
        [0.25, 0.025, -2.5, 0.025],
        [0.5, 0.05, -5, 0.025],
    ]
    pinned_node = np.loadtxt(tmp_path / "trial.out", ndmin=2)
    pinned_force = np.loadtxt(tmp_path / "trialForce.out", ndmin=2)
    np.testing.assert_allclose(
        pinned_node, [[0, 0.025], [0, 0.025], [0, 0.05], [0, 0.05]]
    )
    assert not (tmp_path / "unused.out").exists()
    output = tmp_path / "native"
    assert (
        rows(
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
        == expected
    )
    metadata = json.loads((output / ".direct_tcl_recorders.json").read_text())
    paths = {Path(name).name: output / name for name in metadata}
    np.testing.assert_allclose(
        np.loadtxt(paths["trial.out"], ndmin=2), pinned_node[:, 1:], atol=1e-12
    )
    np.testing.assert_allclose(
        np.loadtxt(paths["trialForce.out"], ndmin=2), pinned_force, atol=1e-12
    )


def test_update_materials_broadcasts_elastic_truss_parameter(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "update-materials.tcl"
    script.write_text("""
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
parameter 31 7
if {![catch {updateMaterials -material 1 E 200 -parameter 31}]} {
    error "updateMaterials accepted a duplicate parameter"
}
updateMaterials -material 99 E 250.5 -parameter 32
puts "TAGS [getParamTags]"
timeSeries Linear 1
pattern Plain 1 1 {load 2 10 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 20
algorithm Newton
integrator LoadControl 1
analysis Static
puts "RESULT [analyze 1] [nodeDisp 2 1]"
wipe
""")

    def sample(command):
        proc = subprocess.run(
            command, cwd=tmp_path, text=True, capture_output=True, check=True
        )
        rows = (proc.stdout + proc.stderr).splitlines()
        tags = next(line.split()[1:] for line in rows if line.startswith("TAGS "))
        values = next(line.split()[1:] for line in rows if line.startswith("RESULT "))
        assert tags == ["31"]
        return float(values[0]), float(values[1])

    expected = sample([pinned, script])
    assert expected == pytest.approx((0, 10 / 250.5), abs=1e-12)
    actual = sample(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "native",
        ]
    )
    assert actual == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("family", ["Elastic", "Steel01"])
def test_update_materials_committed_truss_copies(tmp_path, family):
    material = "Elastic 1 100" if family == "Elastic" else "Steel01 1 50 100 0.05"
    script = tmp_path / "update-copies.tcl"
    script.write_text(f"""
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 0 1
node 4 1 1
fix 1 1 1
fix 2 0 1
fix 3 1 1
fix 4 0 1
uniaxialMaterial {material}
element truss 1 1 2 1 1
set result [updateMaterials -material 90 E 200.5 -parameter 31]
if {{$result ne {{expected integer but got "200.5"}}}} {{
    error "unexpected Tcl result from updateMaterials"
}}
element truss 2 3 4 1 1
timeSeries Linear 1
pattern Plain 1 1 {{load 2 10 0; load 4 10 0}}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 20
algorithm Newton
integrator LoadControl 1
analysis Static
puts "ROW [analyze 1] [nodeDisp 2 1] [nodeDisp 4 1]"
updateMaterials -material 99 E 400.5 -parameter 32
puts "ROW [eleForce 1 3] [eleForce 2 3]"
puts "ROW [analyze 1] [nodeDisp 2 1] [nodeDisp 4 1]"
""")

    def run(command):
        proc = subprocess.run(
            command, cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return [
            list(map(float, line.split()[1:]))
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith("ROW ")
        ]

    pinned = opensees_executable()
    expected = run([pinned, script])
    assert expected[0] == pytest.approx([0, 10 / 200.5, 0.1], abs=1e-12)
    if family == "Elastic":
        assert expected[1] == pytest.approx([400.5 * 10 / 200.5, 40.05], abs=1e-12)
        assert expected[2] == pytest.approx([0, 20 / 400.5, 20 / 400.5], abs=1e-12)
    else:
        assert expected[1] == pytest.approx([10, 10], abs=1e-12)
        assert expected[2] == pytest.approx(
            [0, 10 / 200.5 + 10 / 400.5, 0.1 + 10 / 400.5], abs=1e-12
        )
    actual = run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "out",
        ]
    )
    np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
    np.testing.assert_allclose(actual[1], expected[1], atol=1e-12)
    np.testing.assert_allclose(actual[2], expected[2], atol=1e-12)

    script.write_text(
        script.read_text().replace(
            "timeSeries Linear 1",
            "updateMaterials -material 99 E 1000 -parameter 31\ntimeSeries Linear 1",
        )
    )
    expected = run([pinned, script])
    assert expected[0] == pytest.approx([0, 0.1, 0.1], abs=1e-12)
    actual = run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "integer",
        ]
    )
    for row, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(row, reference, atol=1e-12, rtol=1e-12)
