import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from solver_runner import find_solver


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
@pytest.mark.parametrize("element", ["forceBeamColumn", "dispBeamColumn"])
@pytest.mark.parametrize("section", ["1 P 2 Mz", "2 Mz 1 P"])
def test_aggregator_basic_stiffness_recorder(tmp_path, mode, element, section):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    model = f"""\
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 100 0
fix 1 1 1 1
uniaxialMaterial Elastic 1 1000.0
uniaxialMaterial Elastic 2 50000.0
section Aggregator 1 {section}
geomTransf Linear 1
beamIntegration Legendre 1 1 3
element {element} 1 1 2 1 1
recorder Element -file stiffness.out -ele 1 basicStiffness
pattern Plain 1 Linear {{load 2 1.0 2.0 3.0}}
system BandGeneral
numberer Plain
constraints Plain
integrator LoadControl 0.5
algorithm Newton
test NormDispIncr 1e-10 10
analysis Static
if {{[analyze 2] != 0}} {{error "static analysis failed"}}
"""
    if mode == "--interactive-tcl":
        model += 'puts "BASIC [basicStiffness 1]"\n'
    rows = []
    for name, command, flags in (
        ("reference", [pinned], []),
        ("strut", [find_solver(ROOT), mode], ["--output", "."]),
    ):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "model.tcl").write_text(model)
        result = subprocess.run(
            [*command, "model.tcl", *flags],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
        )
        data = np.loadtxt(directory / "stiffness.out", ndmin=2)
        assert data.shape == (2, 9), result.stderr
        if mode == "--interactive-tcl":
            (basic,) = (
                line
                for line in (result.stdout + result.stderr).splitlines()
                if line.startswith("BASIC ")
            )
            np.testing.assert_allclose(
                list(map(float, basic.split()[1:])), data[-1], rtol=5e-6, atol=1e-10
            )
        rows.append(data)
    np.testing.assert_allclose(rows[0][0], [10, 0, 0, 0, 2000, 1000, 0, 1000, 2000])
    np.testing.assert_allclose(rows[1], rows[0], rtol=5e-6, atol=1e-10)


def _elastic(ops, spatial, element):
    ops.wipe()
    if spatial:
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        ops.node(1, 0.0, 0.0, 0.0)
        ops.node(2, 3.0, 0.0, 0.0)
        ops.fix(1, 1, 1, 1, 1, 1, 1)
        ops.geomTransf("Linear", 1, 0.0, 0.0, 1.0)
        ops.section("Elastic", 1, 200.0, 4.0, 7.0, 5.0, 90.0, 11.0)
        ops.element("elasticBeamColumn", 2, 1, 2, 4.0, 200.0, 90.0, 11.0, 5.0, 7.0, 1)
    else:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 3.0, 0.0)
        ops.fix(1, 1, 1, 1)
        ops.geomTransf("Linear", 1)
        ops.section("Elastic", 1, 200.0, 4.0, 7.0)
        ops.element("elasticBeamColumn", 2, 1, 2, 4.0, 200.0, 7.0, 1)
    ops.beamIntegration("Lobatto", 1, 1, 3)
    ops.element(element, 1, 1, 2, 1, 1)


def _analyze(ops, load, steps):
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, *load)
    ops.constraints("Transformation")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormUnbalance", 1.0e-10, 30)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    assert ops.analyze(steps) == 0


def _elastic_query(ops, spatial, element):
    _elastic(ops, spatial, element)
    try:
        matrix = [
            ops.basicStiffness(1),
            ops.basicStiffness(2),
            ops.sectionStiffness(1, 2),
            ops.sectionFlexibility(1, 2),
        ]
        codes = [
            ops.sectionResponseType(1, 2),
            ops.sectionResponseType(1, 2, 2),
            ops.sectionResponseType(1, 2, 50),
            ops.sectionResponseType(1, 4),
            ops.sectionStiffness(1, 4),
            ops.sectionFlexibility(2, 1),
        ]
        _analyze(ops, (6, -3, 5, 1, 2, 4) if spatial else (6, -3, 4), 3)
        matrix.extend(
            [
                ops.basicStiffness(1),
                ops.sectionStiffness(1, 2),
                ops.sectionFlexibility(1, 2),
            ]
        )
        return matrix, codes
    finally:
        ops.wipe()


@pytest.mark.parametrize("element", ["forceBeamColumn", "dispBeamColumn"])
@pytest.mark.parametrize("spatial", [False, True])
def test_openseespy_elastic_beam_matrix_queries(spatial, element):
    from openseespy import opensees as reference
    from strut import opensees as actual

    expected, expected_codes = _elastic_query(reference, spatial, element)
    values, codes = _elastic_query(actual, spatial, element)
    assert codes == expected_codes
    for value, pinned in zip(values, expected, strict=True):
        assert value == pytest.approx(pinned, rel=1.0e-10, abs=1.0e-10)


def _fiber_query(ops, element):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 3.0, 0.0)
        ops.fix(1, 1, 1, 1)
        ops.geomTransf("Linear", 1)
        ops.uniaxialMaterial("Steel01", 1, 5.0, 200.0, 0.1)
        ops.section("Fiber", 1)
        for y, area in [(-0.8, 1.0), (0.1, 2.0), (0.6, 1.0)]:
            ops.fiber(y, 0.0, area, 1)
        ops.beamIntegration("Lobatto", 1, 1, 3)
        ops.element(element, 1, 1, 2, 1, 1)
        initial = ops.sectionStiffness(1, 1)
        _analyze(ops, (2, -3, 1), 15)
        return [
            ops.basicStiffness(1),
            ops.sectionStiffness(1, 1),
            ops.sectionFlexibility(1, 1),
            ops.sectionStiffness(1, 3),
            initial,
        ]
    finally:
        ops.wipe()


@pytest.mark.parametrize("element", ["forceBeamColumn", "dispBeamColumn"])
def test_openseespy_yielded_fiber_beam_matrix_queries(element):
    from openseespy import opensees as reference
    from strut import opensees as actual

    expected = _fiber_query(reference, element)
    assert abs(expected[1][1]) > 0.1
    assert expected[1] != expected[3]
    for value, pinned in zip(_fiber_query(actual, element), expected, strict=True):
        assert value == pytest.approx(pinned, rel=1.0e-9, abs=1.0e-9)


def test_tcl_beam_matrix_queries(tmp_path):
    script = tmp_path / "matrices.tcl"
    script.write_text("""
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
geomTransf Linear 1
section Elastic 1 1000 2 3
beamIntegration Lobatto 1 1 3
element forceBeamColumn 1 1 2 1 1
proc closeList {actual expected} {
    if {[llength $actual] != [llength $expected]} {error "matrix dimensions"}
    foreach value $actual target $expected {
        if {abs($value-$target)>1.0e-7} {error "matrix entry $value, expected $target"}
    }
}
closeList [basicStiffness 1] {1000 0 0 0 6000 3000 0 3000 6000}
closeList [sectionStiffness 1 2] {2000 0 0 3000}
closeList [sectionFlexibility 1 2] {.0005 0 0 .0003333333333333333}
closeList [sectionStiffness 1 4] {0}
if {[llength [info commands sectionResponseType]]} {error "sectionResponseType is Python-only"}
""")
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "out",
        ],
        check=True,
    )
