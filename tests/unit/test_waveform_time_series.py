from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]
CASES = [
    ("Ramp", [0.25, 0.5, "-smooth", 0.6, "-offset", 0.3, "-factor", 2.0]),
    ("Rectangular", [0.25, 0.75, "-factor", -2.0]),
    ("PulseSeries", [0.25, 1.0, 0.5, "-width", 0.3, "-shift", 0.1, "-zeroShift", 0.2]),
    (
        "Triangle",
        [0.25, 1.0, 0.5, "-factor", 1.7, "-phaseShift", -0.1, "-zeroShift", 0.3],
    ),
    ("MPAccSeries", [0.25, 1.0, 0.5, "-gammaMP", 2, "-nuMP", 50, "-AFactor", 3]),
]


def spring_history(ops, kind, args):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    ops.node(1, 0, 0)
    ops.node(2, 1, 0)
    ops.fix(1, 1, 1)
    ops.fix(2, 0, 1)
    ops.uniaxialMaterial("Elastic", 1, 20)
    ops.element("truss", 1, 1, 2, 1, 1)
    ops.timeSeries(kind, 3, *args)
    ops.pattern("Plain", 1, 3)
    ops.load(2, 2, 0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.0625)
    ops.analysis("Static")
    history = []
    for _ in range(20):
        assert ops.analyze(1) == 0
        history.append((ops.getLoadFactor(1), ops.nodeDisp(2, 1)))
    ops.wipe()
    return np.asarray(history)


@pytest.mark.parametrize("kind,args", CASES)
def test_python_waveform_loaded_steps(kind, args):
    import openseespy.opensees as reference
    from strut import opensees as native

    expected = spring_history(reference, kind, args)
    assert np.ptp(expected[:, 0]) > 0.5
    np.testing.assert_allclose(expected[:, 1], expected[:, 0] / 10, atol=1e-13)
    np.testing.assert_allclose(spring_history(native, kind, args), expected, atol=1e-12)


@pytest.mark.parametrize("kind,args", CASES)
def test_tcl_inline_waveform_loaded_steps(tmp_path, kind, args):
    script = tmp_path / "waveform.tcl"
    spec = " ".join(map(str, [kind, *args]))
    script.write_text(f"""
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 20
element truss 1 1 2 1 1
pattern Plain 1 {{{spec}}} {{load 2 2 0}}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
integrator LoadControl 0.0625
analysis Static
for {{set i 0}} {{$i < 20}} {{incr i}} {{
    if {{[analyze 1] != 0}} {{error "waveform analysis failed"}}
    puts "ROW [getLoadFactor 1] [nodeDisp 2 1]"
}}
""")

    def run(command):
        proc = subprocess.run(
            command, cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return np.array(
            [
                [float(x) for x in row.split()[1:]]
                for row in (proc.stdout + proc.stderr).splitlines()
                if row.startswith("ROW ")
            ]
        )

    expected = run([opensees_executable(), script])
    assert expected.shape == (20, 2)
    actual = run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--output",
            tmp_path / "native",
            "--replay-mode",
            "live",
        ]
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12)
