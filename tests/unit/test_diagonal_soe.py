import subprocess
from pathlib import Path

import pytest
from _opensees_subprocess import run_pinned_solve

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def coupled_model(ops, system, algorithm, transient):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 1, "-ndf", 1)
        for tag in range(1, 4):
            ops.node(tag, 0)
            ops.mass(tag, 1)
        ops.fix(1, 1)
        ops.uniaxialMaterial("Elastic", 1, 10)
        ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
        ops.element("zeroLength", 2, 2, 3, "-mat", 1, "-dir", 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system(system)
        ops.test("NormUnbalance", 1e-9, 200)
        ops.algorithm(algorithm)
        if transient:
            ops.integrator("Newmark", 0.5, 0.25)
            ops.analysis("Transient")
            assert ops.analyze(1, 0.2) == 0
        else:
            ops.integrator("LoadControl", 1)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
        return (
            [ops.nodeDisp(2, 1), ops.nodeDisp(3, 1)],
            ops.printB("-ret"),
            ops.numIter(),
        )
    finally:
        ops.wipe()


@pytest.mark.parametrize("system", ["Diagonal", "MPIDiagonal"])
@pytest.mark.parametrize("transient", [False, True])
def test_python_diagonal_coupled_tangent_and_full_unbalance(system, transient):
    from strut import opensees

    expected = run_pinned_solve(__file__, "coupled_model", system, "Linear", transient)
    first = 1.0 / 600.0 if transient else 0.05
    assert expected[0] == pytest.approx([first, 0])
    assert expected[1] == pytest.approx([0, 10 * first])
    for algorithm in ["Linear", "Newton"]:
        displacement, residual, iterations = (
            expected
            if algorithm == "Linear"
            else run_pinned_solve(
                __file__, "coupled_model", system, algorithm, transient
            )
        )
        if algorithm == "Newton":
            assert max(abs(force) for force in residual) < 1e-9
            assert iterations > 1
        actual_disp, actual_residual, actual_iterations = coupled_model(
            opensees, system, algorithm, transient
        )
        assert actual_disp == pytest.approx(displacement, abs=1e-10)
        assert actual_residual == pytest.approx(residual, abs=1e-9)
        assert actual_iterations == iterations


@pytest.mark.parametrize(
    ("system", "pivot", "status", "displacement"),
    [
        ("Diagonal", -10.0, 0, -0.1),
        ("Diagonal", 1e-17, 0, 1e17),
        ("Diagonal", 1e-18, -3, 0.0),
        ("Diagonal", 0.0, -3, 0.0),
        ("MPIDiagonal", 1e-19, 0, 1e19),
        ("MPIDiagonal", 0.0, 0, float("inf")),
    ],
)
def test_python_diagonal_pivot_boundary(system, pivot, status, displacement):
    from strut import opensees

    expected = [status, displacement, 0 if status else 1]
    assert run_pinned_solve(__file__, "pivot_model", system, pivot) == pytest.approx(
        expected
    )
    assert pivot_model(opensees, system, pivot) == pytest.approx(expected)


def pivot_model(ops, system, pivot):
    ops.wipe()
    try:
        ops.model("basic", "-ndm", 1, "-ndf", 1)
        ops.node(1, 0)
        ops.node(2, 0)
        ops.node(3, 0)
        ops.fix(1, 1)
        ops.uniaxialMaterial("Elastic", 1, pivot)
        ops.uniaxialMaterial("Elastic", 2, 1)
        ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
        ops.element("zeroLength", 2, 1, 3, "-mat", 2, "-dir", 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system(system)
        ops.algorithm("Linear")
        ops.integrator("LoadControl", 1)
        ops.analysis("Static")
        return ops.analyze(1), ops.nodeDisp(2, 1), ops.getTime()
    finally:
        ops.wipe()


@pytest.mark.parametrize("system", ["Diagonal", "MPIDiagonal"])
def test_tcl_diagonal_uses_serial_backend(tmp_path, system):
    script = tmp_path / "diagonal.tcl"
    template = """
model basic -ndm 1 -ndf 1
node 1 0
node 2 0
fix 1 1
uniaxialMaterial Elastic 1 PIVOT
element zeroLength 1 1 2 -mat 1 -dir 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 1}
constraints Plain
numberer Plain
system SYSTEM
algorithm Linear
integrator LoadControl 1
analysis Static
puts "RESULT [analyze 1] [getTime] [nodeDisp 2 1]"
"""

    def run(command, pivot):
        script.write_text(
            template.replace("SYSTEM", system).replace("PIVOT", str(pivot))
        )
        proc = subprocess.run(command, capture_output=True, text=True, check=True)
        line = next(
            row
            for row in (proc.stdout + proc.stderr).splitlines()
            if row.startswith("RESULT ")
        )
        return list(map(float, line.split()[1:]))

    pinned = [opensees_executable(), script]
    native = [
        find_solver(ROOT),
        "--interactive-tcl",
        script,
        "--replay-mode",
        "live",
        "--output",
        tmp_path / "native",
    ]
    for pivot, expected in [(-10, [0, 1, -0.1]), (1e-19, [-3, 0, 0])]:
        assert run(pinned, pivot) == pytest.approx(expected)
        assert run(native, pivot) == pytest.approx(expected)
