import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver


ROOT = Path(__file__).resolve().parents[2]
SERIES = [
    ("ConstantSeries", ("-factor", 2)),
    ("LinearSeries", ("-factor", 3)),
    ("Trig", (0, 1, 0.25)),
    ("Triangle", (0, 1, 0.25)),
    ("Pulse", (0, 1, 0.25)),
    ("Rectangular", (0, 1)),
    ("Ramp", (0, 1)),
    ("MPAcc", (0, 1, 0.25)),
]
STATIC_MODEL = """
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 80
element truss 1 1 2 1 1
"""
STATIC_SOLVE = """
constraints Plain
numberer Plain
system BandGeneral
algorithm Linear
integrator LoadControl 0.5
analysis Static
if {[analyze 1] != 0} {error "static solve failed"}
"""


def _run(command, directory):
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout + result.stderr


def _pin():
    pinned = opensees_executable()
    if not pinned.is_file():
        pytest.skip("Pinned OpenSees unavailable")
    return pinned


def _live(script, directory):
    return _run(
        [
            find_solver(ROOT),
            "--interactive-tcl",
            script,
            "--replay-mode",
            "live",
            "--output",
            directory / "native",
        ],
        directory,
    )


@pytest.mark.parametrize(
    ("kind", "options"), SERIES + [("Constant", ()), ("Linear", ())]
)
def test_tcl_untagged_time_series_registers_zero(tmp_path, kind, options):
    arguments = " ".join(map(str, options))
    script = tmp_path / "optional.tcl"
    script.write_text(
        STATIC_MODEL
        + f"timeSeries {kind} {arguments}\n"
        + "pattern Plain 1 0 {load 2 1 0}\n"
        + STATIC_SOLVE
        + 'puts "RESULT [getLoadFactor 1] [nodeDisp 2 1]"\n'
    )

    def values(console):
        return next(
            [float(v) for v in line.split()[1:]]
            for line in console.splitlines()
            if line.startswith("RESULT ")
        )

    expected = values(_run([_pin(), script], tmp_path))
    assert expected[1] == pytest.approx(expected[0] / 80)
    np.testing.assert_allclose(
        values(_live(script, tmp_path)), expected, rtol=1e-11, atol=1e-12
    )


def test_tcl_inline_series_tags_are_private(tmp_path):
    script = tmp_path / "inline.tcl"
    script.write_text(
        STATIC_MODEL
        + """pattern Plain 9 {ConstantSeries 9 -factor 2} {load 2 1 0}
if {![catch {pattern Plain 8 9 {}}]} {error "inline tag became public"}
if {![catch {pattern Plain 8 0 {}}]} {error "inline series registered tag zero"}
timeSeries LinearSeries -factor 3
pattern Plain 10 0 {load 2 1 0}
timeSeries Constant 9 -factor 4
pattern Plain 11 9 {load 2 1 0}
"""
        + STATIC_SOLVE
        + 'puts "RESULT [getLoadFactor 9] [getLoadFactor 10] [getLoadFactor 11] [nodeDisp 2 1]"\n'
    )
    expected = [2.0, 1.5, 4.0, 0.09375]
    for console in (_run([_pin(), script], tmp_path), _live(script, tmp_path)):
        line = next(line for line in console.splitlines() if line.startswith("RESULT "))
        assert [float(value) for value in line.split()[1:]] == pytest.approx(expected)


@pytest.mark.parametrize(("kind", "options"), SERIES)
def test_python_untagged_time_series_registers_zero(kind, options):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def factors(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0, 0)
            ops.node(2, 1, 0)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.uniaxialMaterial("Elastic", 1, 80)
            ops.element("truss", 1, 1, 2, 1, 1)
            ops.timeSeries(kind, *options)
            ops.pattern("Plain", 1, 0)
            ops.load(2, 1, 0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.algorithm("Linear")
            ops.integrator("LoadControl", 0.5)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            return ops.getLoadFactor(1), ops.nodeDisp(2, 1)
        finally:
            ops.wipe()

    np.testing.assert_allclose(factors(strut), factors(pinned), rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize(
    "spelling", ["MultipleSupport", "MultiSupport", "MultipleSupportExcitation"]
)
def test_tcl_multiple_support_pattern_spellings(tmp_path, spelling):
    script = tmp_path / "support.tcl"
    script.write_text(
        """
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0 -mass 1 0
fix 1 0 1
fix 2 0 1
uniaxialMaterial Elastic 1 80
element truss 1 1 2 1 1
timeSeries Constant -factor 0.1
"""
        + f"set marker [pattern {spelling} 1 {{\n"
        + """    groundMotion 2 Plain -disp 0
    imposedMotion 1 1 2
    set bodyRan yes
}]
if {$marker ne "yes"} {error "pattern body result lost"}
constraints Penalty 1e10 1e10
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 20
algorithm Newton
integrator Newmark .5 .25
analysis Transient
recorder Node -file motion.out -node 1 2 -dof 1 disp
if {[analyze 2 .1] != 0} {error "support analysis failed"}
"""
    )
    _run([_pin(), script], tmp_path)
    expected = np.loadtxt(tmp_path / "motion.out", ndmin=2)
    np.testing.assert_allclose(
        expected, [[0.1, 0.0166667], [0.1, 0.0722222]], atol=1e-7
    )
    _live(script, tmp_path)
    out = tmp_path / "native"
    index = json.loads((out / ".direct_tcl_recorders.json").read_text())
    paths = [out / path for path in index if Path(path).name == "motion.out"]
    assert len(paths) == 1
    np.testing.assert_allclose(np.loadtxt(paths[0], ndmin=2), expected, atol=1e-7)
    dump = tmp_path / "batch.txt"
    _run(
        [find_solver(ROOT), "--input-tcl", script, "--dump-case-input", dump], tmp_path
    )
    assert "support_motions\n1\n" in dump.read_text()


@pytest.mark.parametrize("component", ["-disp", "-accel"])
@pytest.mark.parametrize("fail_first", [False, True])
def test_python_transformation_support_motion_after_gravity(component, fail_first):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def response(ops):
        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0.0, 0.0)
            ops.node(2, 1.0, 0.0)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.mass(2, 1.0, 0.0)
            ops.uniaxialMaterial("Elastic", 1, 20.0)
            ops.element("truss", 1, 1, 2, 1.0, 1)
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 1.0, 0.0)
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 1.0)
            ops.analysis("Static")
            assert ops.analyze(1) == 0
            ops.loadConst("-time", 0.0)
            ops.pattern("MultipleSupport", 2)
            ops.timeSeries("Path", 2, "-dt", 0.01, "-values", 5.0, 1.0, 2.0, 3.0)
            ops.groundMotion(1, "Plain", component, 2)
            ops.imposedMotion(1, 1, 1)
            ops.wipeAnalysis()
            ops.constraints("Transformation")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.algorithm("Newton")
            ops.integrator("Newmark", 0.5, 0.25)
            ops.analysis("Transient")
            if fail_first:
                ops.test("NormDispIncr", 1e-50, 1)
                committed = [
                    read(1, 1) for read in (ops.nodeDisp, ops.nodeVel, ops.nodeAccel)
                ]
                assert ops.analyze(1, 0.01) == -3
                assert ops.getTime() == 0.0
                assert [
                    read(1, 1) for read in (ops.nodeDisp, ops.nodeVel, ops.nodeAccel)
                ] == committed
                ops.test("NormDispIncr", 1e-12, 5)
            history = []
            for _ in range(2):
                assert ops.analyze(1, 0.01) == 0
                history.append(
                    [
                        ops.nodeDisp(1, 1),
                        ops.nodeVel(1, 1),
                        ops.nodeAccel(1, 1),
                        ops.nodeDisp(2, 1),
                    ]
                )
            return np.array(history)
        finally:
            ops.wipe()

    expected = response(pinned)
    assert expected[0, 0] != 0.0
    np.testing.assert_allclose(response(strut), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("recreate_analysis", [False, True])
@pytest.mark.parametrize(
    "pattern_at_first_step", ["absent", "empty", "with_ground_motion", "with_motion"]
)
def test_python_transformation_support_motion_after_transient_step(
    recreate_analysis, pattern_at_first_step
):
    import openseespy.opensees as pinned
    import strut.opensees as strut

    def response(ops):
        def add_ground_motion():
            ops.timeSeries("Path", 1, "-dt", 0.01, "-values", 5.0, 1.0, 2.0, 3.0)
            ops.groundMotion(1, "Plain", "-accel", 1)

        def configure():
            ops.constraints("Transformation")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.algorithm("Newton")
            ops.integrator("Newmark", 0.5, 0.25)
            ops.analysis("Transient")

        ops.wipe()
        try:
            ops.model("basic", "-ndm", 2, "-ndf", 2)
            ops.node(1, 0.0, 0.0)
            ops.node(2, 1.0, 0.0)
            ops.fix(1, 1, 1)
            ops.fix(2, 0, 1)
            ops.mass(2, 1.0, 0.0)
            ops.uniaxialMaterial("Elastic", 1, 20.0)
            ops.element("truss", 1, 1, 2, 1.0, 1)
            configure()
            if pattern_at_first_step != "absent":
                ops.pattern("MultipleSupport", 1)
            if pattern_at_first_step in ("with_ground_motion", "with_motion"):
                add_ground_motion()
            if pattern_at_first_step == "with_motion":
                ops.imposedMotion(1, 2, 1)
            assert ops.analyze(1, 0.01) == 0
            if pattern_at_first_step == "absent":
                ops.pattern("MultipleSupport", 1)
            if pattern_at_first_step in ("absent", "empty"):
                add_ground_motion()
            ops.imposedMotion(1, 1, 1)
            if recreate_analysis:
                ops.wipeAnalysis()
                configure()
            assert ops.analyze(1, 0.01) == 0
            return [
                ops.nodeDisp(1, 1),
                ops.nodeVel(1, 1),
                ops.nodeAccel(1, 1),
                ops.nodeDisp(2, 1),
                ops.nodeDisp(1, 2),
            ]
        finally:
            ops.wipe()

    expected = response(pinned)
    assert (expected[0] != 0.0) == recreate_analysis
    assert expected[2] == 2.0
    assert (expected[4] != 0.0) == (pattern_at_first_step == "with_motion")
    np.testing.assert_allclose(response(strut), expected, rtol=1e-10, atol=1e-12)
