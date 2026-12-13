import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _opensees_subprocess import run_pinned_solve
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
# Tcl only stores these for the next analysis, so the tangent stays factored.
numberer RCM
constraints Plain
lappend counts [analyze 1] [testIter]
system ProfileSPD
set status [analyze 1]
if {$counts ne {2 11 11 2 0 2} || $status != -3 || abs([getTime] - 40) > 1e-12} {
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


def _python_model(ops, options, system="ProfileSPD"):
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
    ops.system(system)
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


@pytest.mark.parametrize(
    ("options", "iterations"),
    [((500, 1), 3), (("-Initial", 500, 1), 11), ((500, "-initial"), 11)],
)
def test_newton_ignores_unrecognized_retry_arguments(options, iterations):
    from openseespy import opensees as reference
    from strut import opensees as actual

    for ops in (reference, actual):
        _python_model(ops, ())
        try:
            ops.algorithm("Newton", *options)
            assert ops.analyze(2) == 0
            assert ops.testIter() == iterations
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


def _fresh_secant_first(ops):
    _python_model(ops, ("-secant", "-factoronce"))
    try:
        return [ops.analyze(1), ops.getTime()]
    finally:
        ops.wipe()


def test_python_secant_first_does_not_enable_factor_once():
    # A fresh secant analysis depends on OpenSees process state that `wipe` does
    # not reset: in-process OpenSeesPy returned 0 here after other test files ran
    # in the same pytest worker. The reference therefore runs in a fresh process.
    from strut import opensees as actual

    assert run_pinned_solve(__file__, "_fresh_secant_first") == [-3, 0.0]
    assert _fresh_secant_first(actual) == [-3, 0.0]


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


@pytest.mark.parametrize(
    ("change", "system", "status"),
    [
        # OpenSeesPy hands a new numberer to the analysis, which resizes the
        # SOE. Only UmfPack keeps its matrix values through the resize.
        ("numberer", "ProfileSPD", -3),
        ("numberer", "UmfPack", 0),
        # OpenSeesPy refuses a new handler once an analysis exists.
        ("constraints", "ProfileSPD", 0),
    ],
)
def test_python_numberer_resizes_factor_once_system(change, system, status):
    from openseespy import opensees as reference
    from strut import opensees as actual

    for ops in (reference, actual):
        _python_model(ops, ("-factoronce",), system)
        try:
            assert ops.analyze(2) == 0
            if change == "numberer":
                ops.numberer("RCM")
            else:
                ops.constraints("Plain")
            assert ops.analyze(1) == status
            assert ops.getTime() == pytest.approx(24.0 if status == 0 else 16.0)
        finally:
            ops.wipe()


@pytest.mark.parametrize("transient", [False, True])
def test_python_hall_leaves_lagrange_constraints_unweighted(transient):
    # OpenSees adds Lagrange constraint tangents without the Hall factors.
    from openseespy import opensees as reference
    from strut import opensees as actual

    histories = []
    for ops in (reference, actual):
        ops.wipe()
        ops.model("BasicBuilder", "-ndm", 1, "-ndf", 1)
        ops.node(1, 0.0)
        ops.node(2, 0.0, "-mass", 1.0)
        ops.node(3, 0.0, "-mass", 1.0)
        ops.fix(1, 1)
        ops.uniaxialMaterial("Steel01", 1, 10.0, 100.0, 0.5)
        ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
        ops.equalDOF(2, 3, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(3, 50.0 if transient else 1.0)
        ops.constraints("Lagrange")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1.0e-8, 100)
        ops.algorithm("ModifiedNewton", "-hall", 1.0, 1.0)
        if transient:
            ops.integrator("Newmark", 0.5, 0.25)
            ops.analysis("Transient")
        else:
            ops.integrator("LoadControl", 0.05)
            ops.analysis("Static")
        history = []
        try:
            for _ in range(6):
                assert (ops.analyze(1, 0.1) if transient else ops.analyze(1)) == 0
                history.append((ops.testIter(), ops.nodeDisp(3, 1)))
        finally:
            ops.wipe()
        histories.append(history)
    expected, got = histories
    assert [count for count, _ in got] == [count for count, _ in expected]
    np.testing.assert_allclose(
        [disp for _, disp in got], [disp for _, disp in expected], rtol=1e-13
    )


def _truss_case(stages):
    return {
        "schema_version": "1.0",
        "model": {"ndm": 3, "ndf": 6},
        "nodes": [
            {"id": 1, "x": 0.0, "y": 0.0, "z": 0.0, "constraints": [1, 2, 3, 4, 5, 6]},
            {"id": 2, "x": 1.0, "y": 0.0, "z": 0.0, "constraints": [2, 3, 4, 5, 6]},
        ],
        "elements": [
            {"id": 1, "type": "truss", "nodes": [1, 2], "area": 1.0, "material": 1}
        ],
        "sections": [],
        "materials": [
            {
                "id": 1,
                "type": "Hardening",
                "params": {
                    "E": 100.0,
                    "sigmaY": 10.0,
                    "Hiso": 0.0,
                    "Hkin": 100.0,
                    "eta": 0.0,
                },
            }
        ],
        "masses": [{"node": 2, "dof": 1, "value": 1.0}],
        "time_series": [{"type": "Linear", "tag": 1, "factor": 1.0}],
        "recorders": [
            {
                "type": "node_displacement",
                "output": "disp",
                "raw_path": "disp.out",
                "include_time": True,
                "nodes": [2],
                "dofs": [1],
            }
        ],
        "analysis": {
            "type": "staged",
            "constraints": "Transformation",
            "stages": stages,
        },
    }


def _factor_once_stage(kind, analysis=None, **stage):
    settings = {
        "type": f"{kind}_nonlinear",
        "constraints": "Transformation",
        "steps": 2,
        "numberer": "Plain",
        "system": "ProfileSPD",
        "algorithm": "ModifiedNewton",
        "algorithm_options": {"factorOnce": True},
        "test_type": "NormDispIncr",
        "tol": 1.0e-4,
        "max_iters": 80,
    }
    if kind == "static":
        settings["integrator"] = {"type": "LoadControl", "step": 8.0}
    else:
        settings["integrator"] = {"type": "Newmark", "gamma": 0.5, "beta": 0.25}
        settings["dt"] = 0.1
    settings.update(analysis or {})
    return {
        "analysis": settings,
        "pattern": {"type": "Plain", "tag": 1, "time_series": 1},
        "loads": [{"node": 2, "dof": 1, "value": 1.0}],
        **stage,
    }


def _exported_lines(tmp_path, case, python=False):
    exported = tmp_path / "case.json"
    exported.write_text(json.dumps(case))
    generated = tmp_path / ("case.py" if python else "case.tcl")
    script = ROOT / "scripts" / ("json_to_py.py" if python else "json_to_tcl.py")
    output = ["-o", generated] if python else [generated]
    subprocess.run(
        [sys.executable, script, exported, *output], cwd=tmp_path, check=True
    )
    return generated.read_text().splitlines()


@pytest.mark.parametrize(
    ("first", "second"),
    [("static", "transient"), ("transient", "static"), ("static", "static")],
)
def test_json_to_tcl_creates_analysis_for_resumed_stage_of_new_kind(
    tmp_path, first, second
):
    stages = [
        _factor_once_stage(first),
        _factor_once_stage(second, resume_modified_newton=True),
    ]
    lines = _exported_lines(tmp_path, _truss_case(stages))

    analyses = [line for line in lines if line.startswith("analysis ")]
    expected = [f"analysis {first.title()}"]
    if second != first:
        expected.append(f"analysis {second.title()}")
    assert analyses == expected
    assert sum(line.startswith("algorithm ") for line in lines) == 1
    assert "wipeAnalysis" not in lines


@pytest.mark.parametrize("reset_system", [False, True])
def test_json_to_tcl_emits_numberer_and_handler_of_resumed_stage(
    tmp_path, reset_system
):
    resumed = _factor_once_stage(
        "static",
        {"constraints": "Plain", "numberer": "RCM"},
        resume_modified_newton=True,
        reset_modified_newton_system=reset_system,
    )
    lines = _exported_lines(
        tmp_path, _truss_case([_factor_once_stage("static"), resumed])
    )

    resumed_lines = lines[lines.index("analysis Static") + 1 :]
    assert "constraints Plain" in resumed_lines
    assert "numberer RCM" in resumed_lines
    assert ("system ProfileSPD" in resumed_lines) == reset_system
    assert sum(line.startswith("algorithm ") for line in lines) == 1
    assert "wipeAnalysis" not in lines


@pytest.mark.parametrize("reset_system", [False, True])
def test_json_to_py_changes_numberer_of_resumed_stage_with_new_system(
    tmp_path, reset_system
):
    # An OpenSeesPy numberer resizes the current SOE, which zeroes the tangent.
    resumed = _factor_once_stage(
        "static",
        {"constraints": "Plain", "numberer": "RCM"},
        resume_modified_newton=True,
        reset_modified_newton_system=reset_system,
    )
    lines = _exported_lines(
        tmp_path, _truss_case([_factor_once_stage("static"), resumed]), python=True
    )

    resumed_lines = lines[lines.index("ops.analysis('Static')") + 1 :]
    assert ("ops.numberer('RCM')" in resumed_lines) == reset_system
    assert ("ops.system('ProfileSPD')" in resumed_lines) == reset_system
    assert sum(line.startswith("ops.algorithm(") for line in lines) == 1
    assert "ops.wipeAnalysis()" not in lines
