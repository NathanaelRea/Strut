import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def _python_solve(ops, handler, equation):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    for tag in (1, 2, 3):
        ops.node(tag, 0.0, 0.0)
    ops.fix(1, 1, 1)
    ops.fix(3, 0, 1)
    ops.uniaxialMaterial("Elastic", 1, 10)
    ops.element("zeroLength", 1, 1, 2, "-mat", 1, 1, "-dir", 1, 2)
    ops.element("zeroLength", 2, 1, 3, "-mat", 1, "-dir", 1)
    if equation:
        ops.equationConstraint(3, 1, 1.0, 2, 1, -2.0, 2, 2, 1.0)
    else:
        ops.equalDOF_Mixed(2, 3, 1, 2, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(3, 12.0, 0.0)
    ops.constraints(handler, *([1e10, 1e10] if handler == "Penalty" else []))
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    result = [*ops.nodeDisp(2), *ops.nodeDisp(3)]
    ops.wipe()
    return result


@pytest.mark.parametrize("handler", ["Plain", "Transformation", "Penalty", "Lagrange"])
@pytest.mark.parametrize("equation", [False, True], ids=["mixed", "equation"])
def test_equation_constraint(handler, equation):
    import strut.opensees as strut

    # The pinned domain keeps equation constraints across wipe.
    expected = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import json, runpy, sys; "
                    "import openseespy.opensees as ops; "
                    "solve = runpy.run_path(sys.argv[1])['_python_solve']; "
                    "print(json.dumps(solve(ops, sys.argv[2], sys.argv[3] == '1')))"
                ),
                str(Path(__file__).resolve()),
                handler,
                str(int(equation)),
            ],
            cwd=ROOT,
            text=True,
        )
    )
    actual = _python_solve(strut, handler, equation)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)


def test_equal_dof_mixed_tcl(tmp_path):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "mixed.tcl"
    script.write_text("""model basic -ndm 2 -ndf 2
for {set n 1} {$n <= 3} {incr n} {node $n 0 0}
fix 1 1 1
fix 3 0 1
uniaxialMaterial Elastic 1 10
element zeroLength 1 1 2 -mat 1 1 -dir 1 2
element zeroLength 2 1 3 -mat 1 -dir 1
equalDOF_Mixed 2 3 1 2 1
timeSeries Linear 1
pattern Plain 1 1 {load 3 12 0}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "mixed solve failed"}
puts "ROW [nodeDisp 2] [nodeDisp 3]"
""")

    def values(command):
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        line = next(
            line
            for line in (result.stdout + result.stderr).splitlines()
            if line.startswith("ROW ")
        )
        return [float(x) for x in line.split()[1:]]

    expected = values([pinned, script])
    assert expected == pytest.approx([0, 0.6, 0.6, 0])
    actual = values(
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
    assert actual == pytest.approx(expected)
