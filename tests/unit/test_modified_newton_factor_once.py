import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/strut_parity/analysis_modified_newton_factoronce.tcl"


def test_live_tcl_retains_tangent_until_algorithm_is_replaced(tmp_path):
    script = tmp_path / "factor_once.tcl"
    script.write_text(
        FIXTURE.read_text().split("analyze 2")[0]
        + """
set counts {}
for {set i 0} {$i < 3} {incr i} {
    if {[analyze 1] != 0} {error "unexpected convergence failure"}
    lappend counts [testIter]
}
algorithm ModifiedNewton -FactorOnce
if {[analyze 1] != 0} {error "replacement algorithm failed"}
lappend counts [testIter]
system ProfileSPD
set status [analyze 1]
if {$counts ne {2 11 11 2} || $status != -3 || abs([getTime] - 32) > 1e-12} {
    error "unexpected iteration counts, status or time: $counts, $status, [getTime]"
}
puts FACTOR_ONCE_COMPLETE
"""
    )
    result = subprocess.run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "output",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "FACTOR_ONCE_COMPLETE" in result.stdout + result.stderr


def _python_model(ops, options):
    ops.wipe()
    ops.model("BasicBuilder", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0.0)
    ops.node(2, 0.0)
    ops.fix(1, 1)
    ops.uniaxialMaterial("Steel01", 1, 10.0, 100.0, 0.5)
    ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("ProfileSPD")
    ops.test("NormDispIncr", 1.0e-4, 80)
    ops.algorithm("ModifiedNewton", *options)
    ops.integrator("LoadControl", 8.0)
    ops.analysis("Static")


@pytest.mark.parametrize(
    ("options", "iterations"),
    [
        (("-factoronce",), (2, 11, 11, 2)),
        (("-FactorOnce", "-initial"), (2, 11, 11, 2)),
        (("-factorOnce",), (2, 11, 2, 2)),
        (("-initial", "-factoronce"), (2, 11, 11, 11)),
        (("-hall", "-factoronce"), (2, 11, 5, 5)),
        (("-factoronce", "-secant"), (2, 11, 11, 2)),
    ],
)
def test_python_modified_newton_option_order(options, iterations):
    from openseespy import opensees as reference
    from strut import opensees as actual

    for ops in (reference, actual):
        _python_model(ops, options)
        try:
            for step, count in enumerate(iterations):
                if step == 3:
                    ops.algorithm("ModifiedNewton", *options)
                assert ops.analyze(1) == 0
                assert ops.testIter() == count
        finally:
            ops.wipe()


def test_python_failed_convergence_rearms_factor_once():
    from openseespy import opensees as reference
    from strut import opensees as actual

    for ops in (reference, actual):
        _python_model(ops, ("-factoronce",))
        try:
            assert ops.analyze(2) == 0
            ops.test("NormDispIncr", 1.0e-4, 2)
            assert ops.analyze(1) == -3
            assert ops.getTime() == pytest.approx(16.0)
            ops.test("NormDispIncr", 1.0e-4, 80)
            assert ops.analyze(1) == 0
            assert ops.testIter() == 2
            assert ops.nodeDisp(2, 1) == pytest.approx(0.38)
        finally:
            ops.wipe()


def test_python_secant_first_does_not_enable_factor_once():
    from openseespy import opensees as reference
    from strut import opensees as actual

    for ops in (reference, actual):
        _python_model(ops, ("-secant", "-factoronce"))
        try:
            assert ops.analyze(1) == -3
            assert ops.getTime() == 0.0
        finally:
            ops.wipe()


def test_staged_tcl_json_round_trip_preserves_modified_newton_tangent(tmp_path):
    script = tmp_path / "frame.tcl"
    script.write_text(
        """
model BasicBuilder -ndm 3 -ndf 6
node 1 0.0 0.0 0.0
node 2 1.0 0.0 0.0
fix 1 1 1 1 1 1 1
fix 2 0 1 1 1 1 1
uniaxialMaterial Hardening 1 100.0 10.0 0.0 100.0
element truss 1 1 2 1.0 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 1 0 0 0 0 0}
constraints Transformation
numberer Plain
system ProfileSPD
test NormDispIncr 1.0e-4 80
algorithm ModifiedNewton -factoronce
integrator LoadControl 8.0
analysis Static
recorder Node -file disp.out -precision 16 -time -node 2 -dof 1 disp
analyze 2
test NormDispIncr 1.0e-4 81
analyze 1
"""
    )

    solver = find_solver(ROOT)
    exported = tmp_path / "exported.json"
    subprocess.run(
        [solver, "--input-tcl", script, "--emit-case-json", exported],
        cwd=tmp_path,
        check=True,
    )
    first, second = json.loads(exported.read_text())["analysis"]["stages"]
    assert first["analysis"]["algorithm_options"] == {"factorOnce": True}
    assert second["resume_modified_newton"]

    generated = tmp_path / "generated.tcl"
    subprocess.run(
        [sys.executable, ROOT / "scripts/json_to_tcl.py", exported, generated],
        cwd=tmp_path,
        check=True,
    )
    assert generated.read_text().count("algorithm ModifiedNewton -factoronce") == 1

    output = tmp_path / "output"
    subprocess.run(
        [solver, "--input", exported, "--output", output], cwd=tmp_path, check=True
    )
    recorder = next(output.glob("disp*.out"))
    np.testing.assert_allclose(
        np.loadtxt(recorder), [0.08, 0.21994140625, 0.3799218463897706], rtol=1e-6
    )
