import json
import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
MODEL = """\
model basic -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
mass 2 3
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 2}
constraints Plain
numberer Plain
system FullGeneral
algorithm Newton
test NormDispIncr 1e-10 20
integrator LoadControl .125
analysis Static
eigen -fullGenLapack 1
set a [recorder Node -file [file join [pwd] absolute.out] -precision 3 -time -node 2 -dof 1 {eigen 1}]
set b [recorder Node -file relative.out -precision 5 -time -node 2 -dof 1 eigen]
initialize
analyze 2
record
puts "REMOVE $a $b [catch {remove recorder $a}] [catch {remove recorder $a}]"
analyze 1
remove recorders
analyze 1
wipe
"""


@pytest.mark.parametrize(
    "flags",
    [[], ["--interactive-tcl"], ["--input-tcl"]],
    ids=["default", "interactive", "staged"],
)
def test_node_range_eigen_recorder(tmp_path, flags):
    script = tmp_path / "model.tcl"
    script.write_text("""\
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 100
node 3 0 200
fix 1 1 1 1
mass 2 1 1 0
mass 3 1 1 0
geomTransf Linear 1
element elasticBeamColumn 1 1 2 10 1000 1000 1
element elasticBeamColumn 2 2 3 10 1000 1000 1
recorder Node -file mode1.out -nodeRange 2 3 -dof 1 {eigen 1}
eigen 2
record
""")
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    subprocess.run([pinned, script], cwd=tmp_path, capture_output=True, check=True)
    expected = (tmp_path / "mode1.out").read_text().split()
    output = tmp_path / "native"
    result = subprocess.run(
        [find_solver(ROOT), *flags, script, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if flags == ["--input-tcl"]:
        assert result.returncode != 0
        assert (
            "recorder: unsupported Node eigen recorder in staged Tcl" in result.stderr
        )
        assert not (output / "mode1.out").exists()
    else:
        assert result.returncode == 0, result.stderr
        assert (output / "mode1.out").read_text().split() == expected


def test_modal_recorder_physical_files_and_removal(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    pin_dir = tmp_path / "pin"
    native_dir = tmp_path / "native"
    out = tmp_path / "replay"
    for directory in (pin_dir, native_dir):
        directory.mkdir()
        (directory / "model.tcl").write_text(MODEL)

    expected = subprocess.run(
        [pinned, "model.tcl"], cwd=pin_dir, capture_output=True, text=True, check=True
    )
    assert "REMOVE 0 1 0 -1" in expected.stdout + expected.stderr
    assert (pin_dir / "absolute.out").read_text().splitlines() == [
        "0 0.577",
        "0.125 0.577",
        "0.25 0.577",
        "0.25 0.577",
    ]
    assert (pin_dir / "relative.out").read_text().splitlines() == [
        "0 0.57735",
        "0.125 0.57735",
        "0.25 0.57735",
        "0.25 0.57735",
        "0.375 0.57735",
    ]

    actual = subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            native_dir / "model.tcl",
            "--replay-mode",
            "live",
            "--output",
            out,
        ],
        cwd=native_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "REMOVE 0 1 0 -1" in actual.stdout + actual.stderr
    metadata = json.loads((out / ".direct_tcl_recorders.json").read_text())
    for name, count in (("absolute.out", 4), ("relative.out", 5)):
        assert (native_dir / name).read_text() == (pin_dir / name).read_text()
        (manifest_path,) = [path for path in metadata if Path(path).name == name]
        assert metadata[manifest_path] == {
            "category": "modal_eigen",
            "include_time": True,
        }
        rows = (out / manifest_path).read_text().splitlines()
        assert [float(row) for row in rows] == pytest.approx([3**-0.5] * count)
