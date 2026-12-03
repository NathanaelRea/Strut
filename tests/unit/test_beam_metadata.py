import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def test_python_integration_stations():
    import openseespy.opensees as reference
    import strut.opensees as native

    def evaluate(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0, 0)
        ops.node(2, 3, 4)
        ops.geomTransf("Linear", 1)
        ops.section("Elastic", 37, 200.0, 10.0, 2.0)
        ops.section("Elastic", 38, 220.0, 10.0, 2.0)
        ops.beamIntegration("Lobatto", 1, 37, 4)
        ops.element("forceBeamColumn", 8, 1, 2, 1, 1)
        ops.element("elasticBeamColumn", 9, 1, 2, 10.0, 200.0, 2.0, 1)
        ops.beamIntegration(
            "UserDefined", 2, 3, 37, 38, 37, 0.1, 0.4, 0.9, 0.2, 0.3, 0.5
        )
        ops.element("mixedBeamColumn", 10, 1, 2, 1, 2)
        results = []
        for command in (ops.sectionLocation, ops.sectionWeight, ops.sectionTag):
            assert command(9) is None
            for tag in (8, 10):
                for args in ((), (0,), (1,), (2,), (99,)):
                    results.append(command(tag, *args))
        ops.wipe()
        return results

    for actual, expected in zip(evaluate(native), evaluate(reference), strict=True):
        assert actual == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl"])
def test_tcl_integration_stations(tmp_path, mode):
    script = tmp_path / "station.tcl"
    script.write_text("""model basic -ndm 2 -ndf 3
node 1 0 0
node 2 3 4
geomTransf Linear 1
section Elastic 37 200 10 2
element forceBeamColumn 8 1 2 1 Lobatto 37 4
element elasticBeamColumn 9 1 2 10 200 2 1
if {[sectionTag 8 2] ne "37 " || [sectionTag 8 99] ne "37 37 37 37 "} {error "section tags"}
if {[sectionLocation 8 4] ne [format "%35.20f " 5.0]} {error "section end"}
if {abs([sectionWeight 8 2]-25.0/12.0) > 1e-13} {error "section weight"}
if {[llength [sectionWeight 8 99]] != 4 || [sectionTag 9] ne ""} {error "section query size"}
if {![catch {sectionLocation 99}]} {error "missing element accepted"}
""")
    subprocess.run(
        [find_solver(ROOT), mode, script, "--output", tmp_path / "out"], check=True
    )


@pytest.mark.parametrize(
    "rule,count",
    [
        ("Chebyshev", 4),
        ("Simpson", 4),
        ("Simpson", 5),
        ("RegularizedHinge", 2),
        ("RegularizedHinge", 4),
    ],
)
def test_python_loaded_integration_rule(rule, count):
    import openseespy.opensees as pinned
    import strut.opensees as native

    def run(ops, length):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0.0, 0.0)
        ops.node(2, length, 0.0)
        ops.fix(1, 1, 1, 1)
        ops.geomTransf("Linear", 1)
        ops.section("Elastic", 10, 200.0, 2.0, 3.0)
        ops.section("Elastic", 11, 300.0, 4.0, 1.0)
        tags = [10, 11] + [10] * (count - 2)
        if rule == "RegularizedHinge":
            ops.beamIntegration("Lobatto", 1, count, *tags)
            ops.beamIntegration(rule, 2, 1, 0.2, 0.1, 0.5, 0.3)
        else:
            ops.beamIntegration(rule, 2, count, *tags)
        ops.element("forceBeamColumn", 1, 1, 2, 1, 2)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1.0, -2.0, 0.7)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormUnbalance", 1.0e-10, 15)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 1.0)
        ops.analysis("Static")
        assert ops.analyze(1) == 0
        return (
            ops.sectionTag(1),
            ops.sectionLocation(1),
            ops.sectionWeight(1),
            ops.nodeDisp(2),
        )

    for length in (4.0, 7.0):
        expected = run(pinned, length)
        for actual, reference in zip(run(native, length), expected, strict=True):
            assert actual == pytest.approx(reference, rel=2e-11, abs=1e-12)
