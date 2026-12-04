import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_coordinate_refresh_before_analysis(tmp_path, mode):
    entry = tmp_path / "coordinates.tcl"
    entry.write_text("""wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1
setNodeCoord 2 1 2 extra
domainChange extra
if {[nodeCoord 2 1] != 2 || [lindex [nodeBounds] 3] != 1} {error "node coordinates"}
updateElementDomain extra
recorder Node -time -precision 16 -file d.out -node 2 -dof 1 disp
timeSeries Linear 1
pattern Plain 1 1 {load 2 10 0}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
test NormDispIncr 1e-10 8 0
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "failed geometry solve"}
wipe
""")
    subprocess.run(
        [opensees_executable(), entry], cwd=tmp_path, check=True, capture_output=True
    )
    expected = np.loadtxt(tmp_path / "d.out")
    assert expected[1] == pytest.approx(0.2)
    (tmp_path / "d.out").unlink()
    output = tmp_path / "native"
    command = [find_solver(ROOT), mode, entry, "--output", output]
    if mode == "--interactive-tcl":
        command.extend(["--replay-mode", "live"])
    subprocess.run(command, cwd=tmp_path, check=True)
    if mode == "--interactive-tcl":
        metadata = json.loads((output / ".direct_tcl_recorders.json").read_text())
        (output_file,) = [path for path in metadata if Path(path).name == "d.out"]
        assert metadata[output_file]["include_time"] is True
    else:
        output_file = "d_node2.out"
    # Native recorder files store response columns without OpenSees pseudo-time.
    np.testing.assert_allclose(
        np.loadtxt(output / output_file), expected[1], atol=1e-12
    )


@pytest.mark.parametrize(
    ("element", "displacements"),
    [
        ("corotTruss", [0.1, 0.2, 0.6, 0.8, 1.0, 2.4]),
        ("truss", [0.1, 0.2, 0.86, 1.08, 1.3, 2.6]),
    ],
)
def test_tcl_coordinate_refresh_between_solves(tmp_path, element, displacements):
    entry = tmp_path / "live-coordinates.tcl"
    entry.write_text(
        """wipe
model BasicBuilder -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
element ELEMENT_KIND 1 1 2 1 1
setNodeCoord 2 1 2
timeSeries Linear 1
pattern Plain 1 1 {load 2 10 0}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
test NormDispIncr 1e-10 8 0
integrator LoadControl 1
analysis Static
foreach action {none domainChange updateElementDomain edit domainChange updateElementDomain} {
    if {$action eq "edit"} {
        setNodeCoord 2 1 4
    } elseif {$action ne "none"} {
        $action extra
        if {$action eq "updateElementDomain" && "ELEMENT_KIND" eq "truss"} {
            if {abs([eleResponse 1 axialForce] - 10*[getTime]) > 1e-10} {
                error "refresh changed the committed material force"
            }
        }
    }
    if {[analyze 1] != 0} {error "failed geometry solve"}
    puts "ROW [nodeCoord 2 1] [nodeDisp 2 1] [eleResponse 1 axialForce]"
}
wipe
""".replace("ELEMENT_KIND", element)
    )

    def rows(command):
        result = subprocess.run(
            command, cwd=tmp_path, capture_output=True, text=True, check=True
        )
        values = [
            list(map(float, line.split()[1:]))
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        ]
        assert len(values) == 6
        return values

    expected = rows([opensees_executable(), entry])
    np.testing.assert_allclose(np.array(expected)[:, 1], displacements)
    actual = rows(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            entry,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "native",
        ]
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize(
    ("element", "displacements"),
    [
        ("corotTruss", [0.1, 0.2, 0.6, 0.8, 2.0]),
        ("truss", [0.1, 0.2, 0.86, 1.08, 2.2]),
    ],
)
def test_python_coordinate_refresh_between_spatial_solves(element, displacements):
    from strut import opensees as native

    pinned = pytest.importorskip("openseespy.opensees")

    def history(module):
        module.wipe()
        module.model("basic", "-ndm", 3, "-ndf", 3)
        module.node(1, 0.0, 0.0, 0.0)
        module.node(2, 0.0, 0.0, 1.0)
        module.fix(1, 1, 1, 1)
        module.fix(2, 1, 1, 0)
        module.uniaxialMaterial("Elastic", 1, 100.0)
        module.element(element, 1, 1, 2, 1, 1)
        assert module.setNodeCoord(2, 3, 2.0, "ignored") is None
        assert module.nodeCoord(2, 3) == 2.0
        module.timeSeries("Linear", 1)
        module.pattern("Plain", 1, 1)
        module.load(2, 0.0, 0.0, 10.0)
        module.constraints("Plain")
        module.numberer("Plain")
        module.system("BandGeneral")
        module.algorithm("Newton")
        module.test("NormDispIncr", 1e-10, 8, 0)
        module.integrator("LoadControl", 1.0)
        module.analysis("Static")
        result = []
        for action in (
            None,
            "domainChange",
            "updateElementDomain",
            "edit",
            "updateElementDomain",
        ):
            if action == "edit":
                module.setNodeCoord(2, 3, 4.0)
            elif action:
                assert getattr(module, action)("ignored") is None
            assert module.analyze(1) == 0
            result.append([module.nodeCoord(2, 3), module.nodeDisp(2, 3)])
        module.wipe()
        return result

    expected = history(pinned)
    np.testing.assert_allclose(np.array(expected)[:, 1], displacements)
    np.testing.assert_allclose(history(native), expected, atol=1e-12)
