import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from solver_runner import find_solver


def _bent_beam(ops, ndm, transform, distributed):
    ops.wipe()
    try:
        ndf = 3 if ndm == 2 else 6
        ops.model("basic", "-ndm", ndm, "-ndf", ndf)
        ops.node(1, *([0.0] * ndm))
        ops.node(2, *[3.0, 1.0, 0.7][:ndm])
        ops.fix(1, *([1] * ndf))
        ops.geomTransf(transform, 1, *([0.0, 0.0, 1.0] if ndm == 3 else []))
        ops.section(
            "Elastic",
            1,
            *([2000.0, 2.0, 3.0] if ndm == 2 else [2000.0, 2.0, 3.0, 4.0, 1000.0, 5.0]),
        )
        ops.beamIntegration("Lobatto", 1, 1, 5)
        ops.element("forceBeamColumn", 1, 1, 2, 1, 1)
        assert ops.cbdiDisplacement(1, 0.37) == [0.0, 0.0, 0.0]
        assert ops.sectionDisplacement(1, 3) == [0.0, 0.0, 0.0]
        for method, index in [
            (ops.cbdiDisplacement, -0.1),
            (ops.sectionDisplacement, 0),
        ]:
            with pytest.raises(ops.OpenSeesError):
                method(1, index)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(
            2,
            *([12.0, -35.0, 8.0] if ndm == 2 else [12.0, -35.0, 21.0, 7.0, -11.0, 8.0]),
        )
        if distributed:
            ops.eleLoad(
                "-ele",
                1,
                "-type",
                "-beamUniform",
                *([-5.0, 1.0] if ndm == 2 else [-5.0, 2.0, 1.0]),
            )
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormUnbalance", 1.0e-8, 20)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.1)
        ops.analysis("Static")
        result = []
        for _ in range(4):
            assert ops.analyze(1) == 0
            endpoint = ops.cbdiDisplacement(1, 1.0)
            if ndm == 2 and transform == "PDelta" and distributed:
                # Check equilibrium independently from the interior CBDI evaluation.
                node = ops.nodeDisp(2)
                np.testing.assert_allclose(endpoint[:2], node[:2], atol=1.0e-12)
                end_forces = ops.eleForce(1)
                np.testing.assert_allclose(
                    end_forces[3:],
                    np.array([12.0, -35.0, 8.0]) * ops.getTime(),
                    atol=1.0e-8,
                )
                result.extend([node, end_forces[:3]])
            result.extend(
                [
                    ops.cbdiDisplacement(1, 0.3701183701729),
                    endpoint,
                    ops.sectionDisplacement(1, 3),
                    ops.sectionDisplacement(1, 3, "-local"),
                ]
            )
        return result
    finally:
        ops.wipe()


@pytest.mark.parametrize(
    "ndm,transform,distributed",
    [
        (2, "Linear", False),
        (2, "PDelta", True),
        (2, "Corotational", False),
        (3, "Linear", True),
        (3, "PDelta", False),
        (3, "Corotational", False),
    ],
)
def test_python_curvature_displacements(ndm, transform, distributed):
    from openseespy import opensees as reference
    from strut import opensees as actual

    expected = _bent_beam(reference, ndm, transform, distributed)
    np.testing.assert_allclose(
        _bent_beam(actual, ndm, transform, distributed),
        expected,
        rtol=1.0e-8,
        atol=1.0e-10,
    )


def test_python_nonresponding_element():
    from openseespy import opensees as reference
    from strut import opensees as actual

    for ops in (reference, actual):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0.0, 0.0)
            ops.node(2, 1.0, 0.0)
            ops.uniaxialMaterial("Elastic", 1, 200.0)
            ops.element("truss", 1, 1, 2, 1.0, 1)
            assert ops.cbdiDisplacement(1, -0.5) is None
            assert ops.sectionDisplacement(1, -1) is None
            with pytest.raises(ops.OpenSeesError):
                ops.sectionDisplacement(999, 1)
        finally:
            ops.wipe()


def test_tcl_section_displacement(tmp_path):
    script = tmp_path / "section-displacement.tcl"
    script.write_text("""
if {[llength [info commands cbdiDisplacement]]} {error "cbdiDisplacement is Python-only"}
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 3 1 .7
fix 1 1 1 1 1 1 1
geomTransf Linear 1 0 0 1
section Elastic 1 2000 2 3 4 1000 5
beamIntegration Lobatto 1 1 5
element forceBeamColumn 1 1 2 1 1
uniaxialMaterial Elastic 1 100
element truss 2 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 12 -35 21 7 -11 8}
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-8 20
algorithm Newton
integrator LoadControl .1
analysis Static
if {[analyze 10] != 0} {error "beam analysis failed"}
proc compare {values expected} {
    if {[llength $values] != 3} {error "invalid point displacement"}
    foreach x $values y $expected {
        if {abs($x - $y) > 1e-9} {error "displacement $x vs $y"}
    }
}
compare [sectionDisplacement 1 3] {.0059034197316288 -.0193943938718875 .0112647190657164}
compare [sectionDisplacement 1 3 -local] {.0019146341463415 -.0202659627756656 .0111135819012686}
if {[sectionDisplacement 2 1] ne ""} {error "nonresponding element should return an empty result"}
if {![catch {sectionDisplacement 1 9}]} {error "out-of-range section should fail"}
""")
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--output",
            tmp_path / "native",
        ],
        check=True,
    )
