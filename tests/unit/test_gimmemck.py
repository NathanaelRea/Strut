import subprocess
from pathlib import Path

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("name", "weights", "dt", "algorithm", "matrix", "status"),
    [
        ("GimmeMCK", (1, 0, 0), 0, "Linear", 5.0, 0),
        ("GimmeMCK", (0, 1, 0), 0, "Linear", 42.5, 0),
        ("ZZTop", (0, 0, 1), 0, "Linear", 20.0, 0),
        ("GimmeMCK", (0, 0, 0, 1), 0, "Linear", 100.0, 0),
        ("ZZTop", (2, 3, 4, 5), 0.2, "Linear", 717.5, 0),
        ("GimmeMCK", (2, 3, 4, 5), 0, "Newton", 717.5, -3),
        ("GimmeMCK", (0, 0, 0), 0, "Linear", 0.0, 0),
    ],
)
def test_python_gimmemck_assembles_without_advancing(
    name, weights, dt, algorithm, matrix, status
):
    pinned = pytest.importorskip("openseespy.opensees")
    from strut import opensees

    def run(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 1, "-ndf", 1)
            ops.node(1, 0)
            ops.node(2, 1)
            ops.fix(1, 1)
            ops.mass(2, 3)
            ops.uniaxialMaterial("Steel01", 1, 10, 100, 0.2)
            ops.element("truss", 1, 1, 2, 1, 1, "-rho", 4, "-doRayleigh", 1)
            ops.rayleigh(0.1, 0.2, 0.3, 0.4)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 12)

            def configure(algo):
                ops.constraints("Plain")
                ops.numberer("Plain")
                ops.system("FullGeneral")
                ops.test("NormUnbalance", 1e-12, 10)
                ops.algorithm(algo)

            configure("Newton")
            ops.integrator("LoadControl", 1)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            assert ops.getTime() == pytest.approx(1)
            assert ops.nodeDisp(2, 1) == pytest.approx(0.2)

            ops.wipeAnalysis()
            ops.setTime(2)
            configure(algorithm)
            ops.integrator(name, *weights)
            ops.analysis("Transient")
            for _ in range(2):
                assert ops.analyze(1, dt) == status
                assert ops.getTime() == pytest.approx(2)
                assert ops.nodeDisp(2, 1) == pytest.approx(0.2)
                assert ops.nodeVel(2, 1) == pytest.approx(0)
                assert ops.nodeAccel(2, 1) == pytest.approx(0)
                assert ops.eleForce(1) == pytest.approx([-12, 12])
                assert ops.printA("-ret") == pytest.approx([matrix])
                assert ops.printB("-ret") == pytest.approx([12])
                assert ops.printX("-ret") == pytest.approx(
                    [12 / matrix if matrix else 12]
                )
        finally:
            ops.wipe()

    run(pinned)
    run(opensees)


@pytest.mark.parametrize("name", ["GimmeMCK", "ZZTop"])
def test_tcl_gimmemck_matrix(tmp_path, name):
    script = tmp_path / "gimmemck.tcl"
    script.write_text(
        f"""
model basic -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
mass 2 3
uniaxialMaterial Elastic 1 100
element truss 1 1 2 1 1 -rho 4 -doRayleigh 1
rayleigh .1 .2 .3 .4
timeSeries Constant 1
pattern Plain 1 1 {{load 2 12}}
constraints Plain
numberer Plain
system FullGeneral
algorithm Linear
integrator {name} 2 3 4 5
analysis Transient
puts "RESULT [analyze 1 0] [getTime] [nodeDisp 2 1]"
printA -file {{{tmp_path / "tangent.out"}}}
"""
    )

    def run(command):
        (tmp_path / "tangent.out").unlink(missing_ok=True)
        proc = subprocess.run(command, capture_output=True, text=True, check=True)
        row = next(
            line
            for line in (proc.stdout + proc.stderr).splitlines()
            if line.startswith("RESULT ")
        )
        assert [float(value) for value in row.split()[1:]] == [0, 0, 0]
        return float((tmp_path / "tangent.out").read_text().strip())

    expected = run([opensees_executable(), script])
    assert expected == pytest.approx(1181.5)
    native = run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "native",
        ]
    )
    assert native == pytest.approx(expected)


@pytest.mark.parametrize(("stiffness", "status"), [(0.0, 0), (100.0, -3)])
def test_python_gimmemck_distinguishes_first_and_later_singular_pivots(
    stiffness, status
):
    pinned = pytest.importorskip("openseespy.opensees")
    from strut import opensees

    for ops in (pinned, opensees):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 1, "-ndf", 1)
            ops.node(1, 0)
            ops.node(2, 0)
            ops.uniaxialMaterial("Elastic", 1, stiffness)
            ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
            ops.timeSeries("Constant", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(1, 1.0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("FullGeneral")
            ops.algorithm("Linear")
            ops.integrator("GimmeMCK", 0, 0, 1)
            ops.analysis("Transient")

            assert ops.analyze(1, 0) == status
            assert ops.getTime() == 0
            assert ops.nodeDisp(1) == [0]
            assert ops.nodeDisp(2) == [0]
            assert ops.printA("-ret") == [stiffness, -stiffness, -stiffness, stiffness]
            assert ops.printB("-ret") == [1, 0]
            assert ops.printX("-ret") == [1, 0]
        finally:
            ops.wipe()
