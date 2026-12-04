import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]

TAGS = """
model basic -ndm 3 -ndf 6
foreach tag {1 2 3 4 5 6 7 8 9} {node $tag $tag 0 0}
set a [equalDOF 1 2 1 2]
set b [equalDOF_Mixed 1 3 2 1 2 3 1]
rigidLink -beam 1 4
rigidDiaphragm 3 1 5 19 6
set c [equalDOF_Mixed 1 7 1 2 3]
rigidDiaphragm 4 1 9
rigidDiaphragm 3 18 9
rigidDiaphragm 3 1
rigidDiaphragm 3 1 1 9
set e [equalDOF_Mixed 1 8 0]
remove mp -tag 2
remove MPconstraint 7
puts "ROW [list $a $b $c $e [getConstrainedNodes]]"
wipe
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0
puts "ROW [equalDOF_Mixed 1 2 1 2 3]"
fix 1 1 1 1 1 1 1
fix 2 0 1 0 1 1 1
uniaxialMaterial Elastic 1 25
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Linear 1
pattern Plain 1 1 { load 2 1 0 0 0 0 0 }
constraints Transformation
numberer Plain
system BandGeneral
algorithm Newton
integrator LoadControl 1.0
analysis Static
if {[analyze 1] != 0} {error "constraint-tag fixture analysis failed"}
"""


def test_tcl_public_constraint_tags(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "constraint_tags.tcl"
    script.write_text(TAGS)

    def rows(command):
        proc = subprocess.run(command, capture_output=True, text=True, check=True)
        return [
            [int(v) for v in line[4:].replace("{", "").replace("}", "").split()]
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith("ROW ")
        ]

    expected = rows([pinned, script])
    assert expected == [[0, 1, 5, 6, 2, 3, 5, 6, 8], [7]]
    assert (
        rows(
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
        == expected
    )


def _rigid_link(ops, kind):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        ops.node(1, 0.0, 0.0, 0.0)
        ops.node(2, 0.0, 0.0, 0.0)
        ops.node(3, 2.0, 3.0, 4.0)
        ops.fix(1, 1, 1, 1, 1, 1, 1)
        ops.uniaxialMaterial("Elastic", 1, 25.0)
        ops.element("zeroLength", 1, 1, 2, "-mat", *([1] * 6), "-dir", *range(1, 7))
        assert ops.rigidLink(kind, 2, 3) is None
        if kind == "-bar":
            ops.fix(3, 0, 0, 0, 1, 1, 1)
        ops.rigidDiaphragm(4, 2, 3)
        ops.rigidDiaphragm(3, 9, 3)
        assert ops.getConstrainedDOFs(3, 2) == (
            [1, 2, 3] if kind == "-bar" else list(range(1, 7))
        )
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(3, 1.0, -2.0, 3.0, 0.0, 0.0, 0.0)
        ops.constraints("Transformation")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.25)
        ops.analysis("Static")
        result = []
        for _ in range(4):
            assert ops.analyze(1) == 0
            result.extend(ops.nodeDisp(2))
            result.extend(ops.nodeDisp(3))
        return result
    finally:
        ops.wipe()


@pytest.mark.parametrize("kind", ["-beam", "-bar"])
def test_rigid_link_variations(kind):
    from openseespy import opensees as reference

    from strut import opensees as actual

    np.testing.assert_allclose(
        _rigid_link(actual, kind), _rigid_link(reference, kind), rtol=1e-9, atol=1e-11
    )


def test_1d_rigid_bar():
    from openseespy import opensees as reference

    from strut import opensees as actual

    for ops in (reference, actual):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 1, "-ndf", 1)
            for tag in range(1, 4):
                ops.node(tag, float(tag - 1))
            ops.fix(1, 1)
            ops.uniaxialMaterial("Elastic", 1, 30.0)
            ops.element("truss", 1, 1, 2, 1.0, 1)
            assert ops.rigidLink("-bar", 2, 3) is None
            assert ops.getConstrainedDOFs(3, 2) == [1]
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(3, 5.0)
            ops.constraints("Transformation")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 1.0)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            assert ops.nodeDisp(2) == pytest.approx([1 / 6])
            assert ops.nodeDisp(3) == pytest.approx([1 / 6])
        finally:
            ops.wipe()
