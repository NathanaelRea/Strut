from pathlib import Path
import subprocess

import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("flag", "when", "expected"),
    [
        (None, "before", [0.525, 0.54, 0.56]),
        (0, "before", [0.02, 0.04, 0.06]),
        (-1, "before", [0.525, 0.54, 0.56]),
        (1, "refresh", [0.525, 0.54, 0.56]),
        (0, "late", [0.02, 0.04, 0.06]),
        (1, "late", [0.02, 0.0604, 0.08]),
    ],
)
def test_tcl_truss_initial_displacement(tmp_path, flag, when, expected):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "truss.tcl"
    before = "setNodeDisp 2 1 .5 -commit" if when == "before" else ""
    refresh = (
        "setNodeDisp 2 1 .5 -commit\nupdateElementDomain" if when == "refresh" else ""
    )
    flags = "" if flag is None else f"-useInitialDisp {flag}"
    script.write_text(f"""
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 2 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100
{before}
element truss 1 1 2 1 1 {flags}
{refresh}
timeSeries Linear 1
pattern Plain 1 1 {{load 2 10 0}}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 15
algorithm Newton
integrator LoadControl .1
analysis Static
for {{set step 0}} {{$step < 3}} {{incr step}} {{
    if {{$step > 0}} {{updateElementDomain}}
    puts "RESULT [analyze 1] [nodeDisp 2 1] [eleForce 1 3]"
}}
""")

    def sample(command):
        result = subprocess.run(command, text=True, capture_output=True, check=True)
        return [
            (int(words[1]), float(words[2]), float(words[3]))
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("RESULT ")
            for words in [line.split()]
        ]

    reference = sample([pinned, script])
    assert [row[1] for row in reference] == pytest.approx(expected)
    actual = sample(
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
    assert len(actual) == len(reference)
    for row, expected_row in zip(actual, reference, strict=True):
        assert row == pytest.approx(expected_row, abs=1e-12, rel=1e-12)


@pytest.mark.parametrize("flag", [0, 1])
def test_python_truss_initial_displacement(flag):
    import openseespy.opensees as pinned
    import strut.opensees as native

    def sample(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0, 0)
            ops.node(2, 2, 0)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.uniaxialMaterial("Elastic", 1, 100)
            ops.setNodeDisp(2, 1, 0.5, "-commit")
            ops.element("Truss", 1, 1, 2, 1, 1, "-useInitialDisp", flag)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 10, 0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.test("NormDispIncr", 1e-12, 15)
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 0.1)
            ops.analysis("Static")
            result = []
            for step in range(3):
                if step:
                    ops.updateElementDomain()
                assert ops.analyze(1) == 0
                result.append(ops.nodeDisp(2, 1))
            return result
        finally:
            ops.wipe()

    assert sample(native) == pytest.approx(sample(pinned), abs=1e-12, rel=1e-12)
