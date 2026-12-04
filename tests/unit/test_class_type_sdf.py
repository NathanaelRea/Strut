import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from solver_runner import find_solver


def _class_types(ops, spatial):
    ops.wipe()
    ops.model("basic", "-ndm", 3 if spatial else 2, "-ndf", 6 if spatial else 3)
    ops.uniaxialMaterial("Elastic", 10, 200.0)
    ops.uniaxialMaterial("ElasticPP", 11, 200.0, 0.01)
    ops.uniaxialMaterial("MinMaxMaterial", 12, 10, "-min", -0.1, "-max", 0.1)
    ops.uniaxialMaterial("InitStrain", 13, 10, 0.001)
    ops.uniaxialMaterial(
        "DoddRestrepo", 14, 60.0, 95.0, 0.012, 0.15, 29000.0, 0.045, 75.0, 0.2
    )
    ops.section("Elastic", 10, 200.0, 3.0, 4.0, *([5.0, 70.0, 6.0] if spatial else []))
    ops.section(
        "Elastic",
        11,
        200.0,
        3.0,
        4.0,
        *([5.0, 70.0, 6.0, 0.9, 0.7] if spatial else [70.0, 0.9]),
    )
    ops.section("Aggregator", 12, 10, "P")
    ops.section("FiberThermal", 13, *(["-GJ", 200] if spatial else []))
    ops.fiber(0.0, 0.0, 1.0, 10)
    ops.section("NDFiber", 14, *(["-GJ", 1.0] if spatial else []))
    if spatial:
        ops.section("FiberAsym", 15, 0.0, 0.0, "-GJ", 30.0)
    else:
        ops.section("NDFiberWarping", 15)
    ops.section("ElasticPlateSection", 16, 200.0, 0.3, 0.04)
    ops.damping("SecStif", 10, 0.04)
    try:
        return (
            [ops.classType("uniaxialMaterial", tag) for tag in range(10, 15)],
            [ops.classType("section", tag) for tag in range(10, 17)],
            ops.classType("damping", 10),
            ops.classType("nDMaterial", 10),
        )
    finally:
        ops.wipe()


@pytest.mark.parametrize("spatial", [False, True])
def test_class_type(spatial):
    from openseespy import opensees as reference
    from strut import opensees as actual

    result = _class_types(actual, spatial)
    assert result == _class_types(reference, spatial)
    assert result[0][-1] == result[1][-1] == "UnknownMovableObject"
    for ops in [reference, actual]:
        with pytest.raises(ops.OpenSeesError):
            ops.classType("section", 10)
        with pytest.raises(ops.OpenSeesError):
            ops.classType("uniaxialMaterial")


def _oscillator(ops, path):
    ops.wipe()
    ops.timeSeries("Path", 1, "-dt", 0.1, "-values", 0.0, 10.0, -20.0, 30.0, -10.0, 5.0)
    ops.timeSeries(
        "Path",
        2,
        "-time",
        0.2,
        0.35,
        0.52,
        0.69,
        0.86,
        1.07,
        "-values",
        0.0,
        10.0,
        -20.0,
        30.0,
        -10.0,
        5.0,
    )
    ops.timeSeries("Constant", 3, "-factor", 4.0)
    ops.timeSeries("Linear", 4, "-factor", 5.0)
    ops.timeSeries("Trig", 5, 0.12, 0.76, 0.3, "-factor", 3.0)
    base = (1.0, 0.04, 100.0, 3.5, 0.06)
    try:
        return [
            ops.sdfResponse(*base, 1, 0.075),
            ops.sdfResponse(*base, 2, 0.075),
            ops.sdfResponse(*base, 0.1, str(path), 0.075),
            ops.sdfResponse(
                *base, 1, 0.075, "-tend", 0.45, "-uresidual", 0.007, "-umaxprev", 0.02
            ),
            ops.sdfResponse(*base, 3, 0.075),
            ops.sdfResponse(*base, 4, 0.075, "-tend", 0.45),
            ops.sdfResponse(*base, 5, 0.075),
        ]
    finally:
        ops.wipe()


def test_python_sdf_response(tmp_path):
    from openseespy import opensees as reference
    from strut import opensees as actual

    data = tmp_path / "oscillator.dat"
    data.write_text("0 10 -20 30 -10 5\n")
    expected = _oscillator(reference, data)
    assert expected[0] == expected[2]
    assert expected[0][2] != 0.0
    for got, want in zip(_oscillator(actual, data), expected, strict=True):
        assert got == pytest.approx(want, rel=1.0e-12, abs=1.0e-12)


def test_tcl_sdf_response(tmp_path):
    script = tmp_path / "sdf.tcl"
    script.write_text("""
if {[llength [info commands classType]]} {error "classType is Python-only"}
model basic -ndm 2 -ndf 3
timeSeries Path 1 -dt .1 -values {0 10 -20 30 -10 5}
set response [sdfResponse 1 .04 100 3.5 .06 1 .075 -tend .45 -uresid .007 -umaxprev .02]
if {[llength $response] != 5} {error "oscillator response length"}
foreach actual $response expected {.0762787153069 .0762787153069 .0388019923885 28.52023716352 .375} {
    if {abs($actual - $expected) > 1.e-7} {error "oscillator $actual vs $expected"}
}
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
