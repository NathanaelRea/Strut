import subprocess
import sys
from pathlib import Path

import pytest
from _opensees_subprocess import run_pinned_solve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from solver_runner import find_solver


def test_tcl_element_output_queries(tmp_path):
    subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            ROOT / "tests/fixtures/strut_parity/element_output_queries.tcl",
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "out",
        ],
        check=True,
    )


def test_tcl_loaded_beam_local_force_recorders(tmp_path):
    script = tmp_path / "loaded_beam.tcl"
    script.write_text("""model basic -ndm 2 -ndf 3
node 1 0 0
node 2 4 0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 0.09 200000 0.003 1
timeSeries Linear 1
pattern Plain 1 1 {
    eleLoad -ele 1 -type -beamUniform -3 0.5
}
recorder Element -file localForce.out -precision 17 -time -ele 1 localForce
recorder Element -file localForces.out -precision 17 -time -ele 1 localForces
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "static solve failed"}
""")
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--interactive-tcl", script, "--output", output],
        cwd=tmp_path,
        check=True,
    )
    # The uniform load has a resultant of (2, -12) at the beam midpoint.
    # The fixed end balances that force and its moment, and the free end carries zero.
    expected = pytest.approx([1, -2, 12, 24, 0, 0, 0], abs=1e-10)
    for response in ("localForce", "localForces"):
        row = (output / f"{response}.out").read_text().split()
        assert [float(value) for value in row] == expected, response


def test_zero_length_force_in_mixed_dof_transient_model(tmp_path):
    script = tmp_path / "mixed_dof.tcl"
    script.write_text("""model basic -ndm 3 -ndf 3
node 1 0 0 0
node 2 0 0 0
fix 1 1 1 1
fix 2 1 1 0
uniaxialMaterial Elastic 1 10
element zeroLength 1 1 2 -mat 1 -dir 3
model basic -ndm 3 -ndf 4
node 3 1 0 0
fix 3 1 1 1 1
timeSeries Constant 1
pattern Plain 1 1 {load 2 0 0 12}
constraints Penalty 1.e14 1.e14
numberer Plain
system SparseGeneral
test NormDispIncr 1e-10 10
algorithm KrylovNewton
integrator Newmark 0.5 0.25
analysis Transient
recorder Element -file force.out -ele 1 forces
if {[analyze 1 0.01] != 0} {error "transient solve failed"}
puts "FORCE [eleForce 1]"
""")
    result = subprocess.run(
        [find_solver(ROOT), script, "--backend", "cpu", "--output", tmp_path / "out"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    force = next(
        line for line in result.stdout.splitlines() if line.startswith("FORCE ")
    )
    expected = pytest.approx([0, 0, -12, 0, 0, 12])
    assert [float(value) for value in force.split()[1:]] == expected
    assert [
        float(value) for value in (tmp_path / "out/force.out").read_text().split()
    ] == expected


def test_python_element_output_queries():
    from openseespy import opensees as reference
    from strut import opensees as actual

    def query(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 3)
            ops.node(1, 0, 0)
            ops.node(2, 3, 0)
            ops.fix(1, 1, 1, 1)
            ops.geomTransf("Linear", 1)
            ops.section("Elastic", 1, 200, 4, 7)
            ops.beamIntegration("Lobatto", 1, 1, 3)
            ops.element("forceBeamColumn", 1, 1, 2, 1, 1)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 6, -3, 4)
            ops.constraints("Transformation")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.test("NormUnbalance", 1e-10, 12)
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 0.1)
            ops.analysis("Static")
            assert ops.analyze(10) == 0
            return [
                ops.basicForce(1),
                ops.basicDeformation(1),
                ops.sectionForce(1, 2),
                ops.sectionForce(1, 2, 1),
                ops.sectionForce(1, 2, 7),
                ops.sectionDeformation(1, 3),
                ops.sectionDeformation(1, 3, 2),
            ]
        finally:
            ops.wipe()

    expected = query(reference)
    for value, pinned in zip(query(actual), expected, strict=True):
        assert value == pytest.approx(pinned, rel=1e-10, abs=1e-10)


def _parallel_beams_section_force_sensitivity(ops):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 2, "-ndf", 3)
        ops.node(1, 0.0, 0.0)
        ops.node(2, 3.0, 0.0)
        ops.fix(1, 1, 1, 1)
        ops.geomTransf("Linear", 1)
        ops.section("Elastic", 41, 200.0, 2.0, 3.0)
        ops.beamIntegration("Lobatto", 1, 41, 3)
        ops.element("dispBeamColumn", 7, 1, 2, 1, 1)
        ops.element("dispBeamColumn", 8, 1, 2, 1, 1)
        ops.parameter(1, "element", 7, "E")
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 4.0, 0.0, 7.0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 1.0)
        ops.analysis("Static")
        ops.sensitivityAlgorithm("-computeAtEachStep")
        assert ops.analyze(1) == 0
        return [ops.sensSectionForce(tag, 1, 1, 1) for tag in (7, 8)]
    finally:
        ops.wipe()


def test_parallel_beams_section_force_sensitivity():
    from strut import opensees as actual

    expected = run_pinned_solve(__file__, "_parallel_beams_section_force_sensitivity")
    for observed, target, sign in zip(
        _parallel_beams_section_force_sensitivity(actual),
        expected,
        (1, -1),
        strict=True,
    ):
        assert target == pytest.approx([sign * 0.005, sign * 0.00875])
        assert observed == pytest.approx(target)


def test_truss_area_parameter_changes_force_before_next_step():
    from openseespy import opensees as reference
    from strut import opensees as actual

    def query(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0.0, 0.0)
            ops.node(2, 1.0, 0.0)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.uniaxialMaterial("Elastic", 1, 100.0)
            ops.element("truss", 1, 1, 2, 2.0, 1)
            ops.parameter(1, "element", 1, "A")
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 20.0, 0.0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.test("NormUnbalance", 1e-12, 8)
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 1.0)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            force_before = ops.eleForce(1, 3)
            ops.updateParameter(1, 3.0)
            force_after = ops.eleForce(1, 3)
            axial_force = ops.eleResponse(1, "axialForce")[0]
            unchanged_displacement = ops.nodeDisp(2, 1)
            assert ops.analyze(1) == 0
            return (
                force_before,
                force_after,
                axial_force,
                unchanged_displacement,
                ops.nodeDisp(2, 1),
            )
        finally:
            ops.wipe()

    expected = query(reference)
    assert expected == pytest.approx([20.0, 30.0, 30.0, 0.1, 40.0 / 300.0])
    assert query(actual) == pytest.approx(expected, rel=1e-10)
