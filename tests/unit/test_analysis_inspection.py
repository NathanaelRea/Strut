from pathlib import Path
import subprocess

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
COUNTER_QUERIES = """proc row {} {
    puts "COUNTERS [numIter] [numFact] [solveCPU] [accelCPU] [totalCPU]"
}
if {![catch {numIter}]} {error "algorithm unexpectedly configured"}
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 2 0
fix 1 1 1
fix 2 0 1
fix 3 0 1
uniaxialMaterial Steel01 1 .8 20 .05
uniaxialMaterial Elastic 2 20
element truss 1 1 2 1 1
element truss 2 2 3 1 2
timeSeries Linear 1
pattern Plain 1 1 {load 3 5 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 30
algorithm ALGORITHM
integrator LoadControl .1
analysis Static
for {set i 0} {$i < 3} {incr i} {
    if {[analyze 1] != 0} {error "expected convergence"}
    row
    puts "NORMS [lrange [testNorms] 0 [expr {[testIter] - 1}]]"
}
algorithm KrylovNewton
row
if {[analyze 1] != 0} {error "expected convergence after replacing algorithm"}
row
wipeAnalysis
if {![catch {numIter}]} {error "algorithm unexpectedly retained"}
"""


@pytest.mark.parametrize(
    ("algorithm", "iterations", "factorizations"),
    [
        ("Newton", [2, 3, 2], [0, 0, 0]),
        ("KrylovNewton", [2, 6, 8], [1, 3, 4]),
        ("KrylovNewton -maxDim 1", [2, 6, 8], [1, 3, 4]),
        ("Linear", [0, 0, 0], [0, 0, 0]),
        ("NewtonLineSearch", [0, 0, 0], [0, 0, 0]),
    ],
)
def test_analysis_counters_tcl(tmp_path, algorithm, iterations, factorizations):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "counters.tcl"
    script.write_text(COUNTER_QUERIES.replace("ALGORITHM", algorithm))

    def rows(command):
        process = subprocess.run(command, capture_output=True, text=True, check=True)
        output = (process.stdout + process.stderr).splitlines()
        return tuple(
            [
                [float(value) for value in line.split()[1:]]
                for line in output
                if line.startswith(key + " ")
            ]
            for key in ("COUNTERS", "NORMS")
        )

    expected, expected_norms = rows([pinned, script])
    assert expected == [
        *[[i, f, 0, 0, 0] for i, f in zip(iterations, factorizations)],
        [0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0],
    ]
    actual, actual_norms = rows(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "result",
        ]
    )
    assert actual == expected
    if algorithm.startswith("KrylovNewton"):
        for trace, reference in zip(actual_norms[:3], expected_norms[:3], strict=True):
            assert trace == pytest.approx(reference, abs=1e-12, rel=1e-10)


def test_analysis_counters_python():
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def counts(ops):
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0, 0)
        ops.node(2, 1, 0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Elastic", 1, 20)
        ops.element("truss", 1, 1, 2, 1, 1)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 11, 0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1e-10, 10)
        ops.algorithm("KrylovNewton")
        ops.integrator("LoadControl", 0.1)
        ops.analysis("Static")
        assert ops.analyze(3) == 0
        result = (
            ops.numIter(),
            ops.numFact(),
            ops.solveCPU(),
            ops.accelCPU(),
            ops.totalCPU(),
        )
        ops.wipe()
        return result

    expected = counts(pinned)
    actual = counts(strut)
    assert expected == (6, 3, 0, 0, 0)
    assert actual == expected
    assert tuple(map(type, actual)) == tuple(map(type, expected))
