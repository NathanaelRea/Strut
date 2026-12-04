from pathlib import Path
import subprocess

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
MODEL = """model basic -ndm 2 -ndf 2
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
system SYSTEM
test NormDispIncr .2 30
algorithm Newton
integrator LoadControl .2
analysis Static
if {[analyze 1] != 0} {error "expected convergence"}
puts "B [printB -ret]"
puts "A [printA ret]"
printB file b.txt
printA -file a.txt
"""


@pytest.mark.parametrize(
    "system", ["FullGeneral", "BandGeneral", "ProfileSPD", "UmfPack"]
)
def test_static_soe_tcl(tmp_path, system):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "soe.tcl"
    script.write_text(MODEL.replace("SYSTEM", system))
    expected_dir = tmp_path / "reference"
    actual_dir = tmp_path / "strut"
    expected_dir.mkdir()
    actual_dir.mkdir()

    def rows(command, directory):
        process = subprocess.run(
            command, cwd=directory, capture_output=True, text=True, check=True
        )
        values = {
            line[0]: [float(value) for value in line[2:].split()]
            for line in (process.stdout + process.stderr).splitlines()
            if line.startswith(("A ", "B "))
        }
        assert values["B"] == pytest.approx([0.19, 0], abs=1e-10)
        if system == "FullGeneral":
            assert values["A"] == [21, -20, -20, 20]
            assert (directory / "a.txt").read_text() == "\n21 -20 \n-20 20 \n\n"
        else:
            assert values["A"] == []
            assert not (directory / "a.txt").exists()
        b_text = (directory / "b.txt").read_text()
        assert list(map(float, b_text.split())) == pytest.approx([0.19, 0], abs=1e-10)
        return values

    expected = rows([pinned, script], expected_dir)
    actual = rows(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            actual_dir / "result",
        ],
        actual_dir,
    )
    for key in ("A", "B"):
        assert actual[key] == pytest.approx(expected[key], abs=1e-10)


def test_static_soe_python(tmp_path):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def response(ops, file):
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
        ops.load(2, 6, 0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("FullGeneral")
        ops.test("NormUnbalance", 1e-8, 10)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.1)
        ops.analysis("Static")
        assert ops.analyze(1) == 0
        x = ops.printX("-ret")
        assert ops.printX("-file", str(file)) is None
        rows = (ops.printA("ret"), ops.printB("ret"), x, file.read_text())
        ops.wipe()
        return rows

    expected = response(pinned, tmp_path / "pinned.txt")
    actual = response(strut, tmp_path / "strut.txt")
    assert expected[0] == [20]
    assert expected[1] == pytest.approx([0], abs=1e-12)
    assert expected[2] == pytest.approx([0.03])
    assert expected[3] == "0.03 \n"
    for source, target in zip(expected[:3], actual[:3]):
        assert target == pytest.approx(source, abs=1e-12)
    assert actual[3] == expected[3]


@pytest.mark.parametrize("integrator", ["DisplacementControl", "Newmark"])
def test_soe_solution_python_integrator(integrator):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def solution(ops):
        path = integrator == "DisplacementControl"
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 2)
        ops.node(1, 0, 0)
        ops.node(2, 1, 0, "-mass", 2, 0)
        ops.fix(1, 1, 1)
        ops.fix(2, 0, 1)
        ops.uniaxialMaterial("Elastic", 2, 20)
        if path:
            ops.node(3, 2, 0)
            ops.fix(3, 0, 1)
            ops.uniaxialMaterial("Steel01", 1, 0.8, 20, 0.05)
            ops.element("truss", 1, 1, 2, 1, 1)
            ops.element("truss", 2, 2, 3, 1, 2)
        else:
            ops.element("truss", 1, 1, 2, 1, 2)
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(3 if path else 2, 5 if path else 6, 0)
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("FullGeneral")
        if path:
            ops.test("NormDispIncr", 0.2, 30)
            ops.algorithm("Newton")
            ops.integrator(integrator, 2, 1, 0.05)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
        else:
            ops.test("NormUnbalance", 1e-8, 10)
            ops.algorithm("Newton")
            ops.integrator(integrator, 0.5, 0.25)
            ops.analysis("Transient")
            assert ops.analyze(1, 0.1) == 0
        result = ops.printX("-ret")
        ops.wipe()
        return result

    expected = solution(pinned)
    assert expected == pytest.approx(
        [0, -0.0095] if integrator == "DisplacementControl" else [0.6 / 820]
    )
    assert solution(strut) == pytest.approx(expected, abs=1e-12)


def test_newmark_soe_tcl(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "newmark_soe.tcl"
    script.write_text(
        """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0 -mass .01 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Steel01 1 .8 20 .05
element truss 1 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {load 2 10 0}
constraints Plain
numberer Plain
system FullGeneral
test NormDispIncr .1 10
algorithm Newton
rayleigh 1.7 0 0 0
integrator Newmark .5 .25
analysis Transient
if {[analyze 1 .1] != 0} {error "expected convergence"}
puts "VALUE [printA -ret]"
puts "VALUE [printB -ret]"
"""
    )

    def values(command):
        process = subprocess.run(command, capture_output=True, text=True, check=True)
        return [
            float(line.split()[1])
            for line in (process.stdout + process.stderr).splitlines()
            if line.startswith("VALUE ")
        ]

    expected = values([pinned, script])
    assert expected == pytest.approx([5.34, 19 / 24.34 - 0.76])
    assert values(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "result",
        ]
    ) == pytest.approx(expected, abs=1e-10)
