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
