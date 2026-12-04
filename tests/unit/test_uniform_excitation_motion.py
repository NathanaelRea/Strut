import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]
ACCELERATION = ("-acceleration", 1, "-fact", -2.5, "-initialVel", 0.1)
VELOCITY = ("-velocity", 1, "-factor", 2.5, "-int", "Trapezoidal")
DISPLACEMENT = ("-disp", 1, "-fact", 2.5, "-integrator", "Simpson")
PATH = (0, 0.03, 0.08, 0.15, 0.24, 0.35, 0.48)
TCL_SETUP = """
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0 -mass 2 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 80
element truss 1 1 2 1 1
timeSeries Path 1 -dt 0.02 -values {0 .03 .08 .15 .24 .35 .48}
"""
TCL_ANALYSIS = """
puts "INITIAL [getLoadFactor 1] [nodeVel 2 1] [nodeVel 1 1]"
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator Newmark 0.5 0.25
analysis Transient
for {set i 0} {$i < 5} {incr i} {
    set dt [expr {$i < 2 ? 0.01 : 0.005}]
    puts "ROW [analyze 1 $dt] [getTime] [getLoadFactor 1] [nodeDisp 2 1] [nodeVel 2 1] [nodeAccel 2 1] [nodeUnbalance 2 1]"
}
"""


def run_tcl(tmp_path, text):
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    script = tmp_path / "motion.tcl"
    script.write_text(text)

    def result(command):
        completed = subprocess.run(
            command, cwd=tmp_path, check=True, capture_output=True, text=True
        )
        lines = (completed.stdout + completed.stderr).splitlines()
        initial = next(
            line.split()[1:] for line in lines if line.startswith("INITIAL ")
        )
        rows = [line.split()[1:] for line in lines if line.startswith("ROW ")]
        assert len(rows) == 5
        return np.array(initial, dtype=float), np.array(rows, dtype=float)

    expected = result([pinned, script])
    actual = result(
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
    for left, right in zip(actual, expected):
        np.testing.assert_allclose(left, right, rtol=1e-11, atol=1e-10)
    return expected


@pytest.mark.parametrize(
    ("options", "first_acceleration"),
    [(ACCELERATION, -0.0375), (VELOCITY, 7.5), (DISPLACEMENT, 3375.0)],
)
def test_tcl_uniform_excitation_motion_options(tmp_path, options, first_acceleration):
    words = " ".join(map(str, options))
    initial, rows = run_tcl(
        tmp_path, TCL_SETUP + f"pattern UniformExcitation 1 1 {words}\n" + TCL_ANALYSIS
    )
    np.testing.assert_allclose(initial, [0, 0.1 if options == ACCELERATION else 0, 0])
    np.testing.assert_allclose(rows[0, 2], first_acceleration)
    np.testing.assert_allclose(rows[:, 6], -2 * rows[:, 2])


@pytest.mark.parametrize(
    ("dimension", "axis", "y", "z", "applied"),
    [(2, 3, 2, 0, 10), (3, 5, 0, 2, -10), (3, 6, 2, 0, 10)],
)
def test_tcl_rotational_uniform_excitation(tmp_path, dimension, axis, y, z, applied):
    width = 3 if dimension == 2 else 6
    xyz = f"{y}" if dimension == 2 else f"{y} {z}"
    fixed = " ".join(["1"] * width)
    partial = "0 " + " ".join(["1"] * (width - 1))
    mass = "2 " + " ".join(["0"] * (width - 1))
    initial, rows = run_tcl(
        tmp_path,
        f"""
model basic -ndm {dimension} -ndf {width}
node 1 0 {xyz}
node 2 1 {xyz} -mass {mass}
fix 1 {fixed}
fix 2 {partial}
uniaxialMaterial Elastic 1 80
element truss 1 1 2 1 1
timeSeries Constant 1
pattern UniformExcitation 1 {axis} -accel 1 -fact 2.5
"""
        + TCL_ANALYSIS,
    )
    np.testing.assert_allclose(initial, [2.5, 0, 0])
    np.testing.assert_allclose(rows[:, 2], 2.5)
    np.testing.assert_allclose(rows[:, 6], applied)


@pytest.mark.parametrize(
    ("options", "first_acceleration"),
    [(ACCELERATION, -0.0375), (VELOCITY, 3.75), (DISPLACEMENT, 843.75)],
)
def test_python_uniform_excitation_uses_series_increment(options, first_acceleration):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def result(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0, 0)
            ops.node(2, 1, 0, "-mass", 2, 0)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.uniaxialMaterial("Elastic", 1, 80)
            ops.element("truss", 1, 1, 2, 1, 1)
            ops.timeSeries("Path", 1, "-dt", 0.02, "-values", *PATH)
            ops.pattern("UniformExcitation", 1, 1, *options)
            assert ops.nodeVel(2, 1) == pytest.approx(
                0.1 if options == ACCELERATION else 0
            )
            assert ops.nodeVel(1, 1) == 0
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.algorithm("Linear")
            ops.integrator("Newmark", 0.5, 0.25)
            ops.analysis("Transient")
            rows = []
            for dt in (0.01, 0.01, 0.005, 0.005, 0.005):
                assert ops.analyze(1, dt) == 0
                rows.append(
                    [
                        ops.getLoadFactor(1),
                        ops.nodeDisp(2, 1),
                        ops.nodeVel(2, 1),
                        ops.nodeAccel(2, 1),
                        ops.nodeUnbalance(2, 1),
                    ]
                )
            return rows
        finally:
            ops.wipe()

    expected = result(pinned)
    assert expected[0][0] == pytest.approx(first_acceleration)
    np.testing.assert_allclose(result(strut), expected, rtol=1e-11, atol=1e-10)
