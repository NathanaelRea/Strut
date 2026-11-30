"""Compare native batch loads and analysis commands with the Python converter."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from report_native_tcl import ROOT, assert_case_input_matches
from solver_runner import find_solver

MODEL = """
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 1 0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 10000 0.5 1
"""
TAIL = """
integrator LoadControl 0.25
analysis Static
analyze 4
"""


def check_input(tmp_path, series, loads="load 2 0 -1 0", settings=""):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "values.txt").write_text("0\n1 2\n")
    (bundle / "times.txt").write_text("0\n0.5 1\n")
    subdir = bundle / "sub"
    subdir.mkdir()
    (subdir / "series.tcl").write_text(series)
    entry = bundle / "entry.tcl"
    entry.write_text(
        MODEL
        + f"source sub/series.tcl\npattern Plain 9 9 {{ {loads} }}\n"
        + settings
        + TAIL
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    "series",
    [
        "Constant 9",
        "Constant 9 -factor 2",
        "Linear 9",
        "Linear 9 -factor 2",
        "Trig 9 0 2 1",
        "Sine 9 0 2 1 -phaseShift 0.1 -factor 2 -zeroShift 0.2",
        "Trig 9 0 2 1 -shift 0.1",
        "Path 9 -values {0 1 2} -time {0 .5 1}",
        "Series 9 -values {1 2} -dT .1 -prependZero -useLast -tStart .25 -factor 2",
        "Path 9 -filePath values.txt -dt .5 -startTime .25",
        "Path 9 -filePath values.txt -fileTime times.txt",
    ],
)
def test_series(tmp_path, series):
    check_input(
        tmp_path, f"timeSeries {series}\ntimeSeries Path 8 -dt 1 -values {{0 2}}"
    )


@pytest.mark.parametrize(
    "settings",
    [
        "algorithm Linear",
        "algorithm Newton",
        "algorithm Newton -initial",
        "algorithm ModifiedNewton",
        "algorithm ModifiedNewton -initial",
        "algorithm BFGS",
        "algorithm BFGS -initial -count 4",
        "algorithm BFGS -secant -count 4",
        "algorithm Broyden",
        "algorithm Broyden -count 4",
        "algorithm KrylovNewton",
        "algorithm KrylovNewton -maxDim 2",
        "algorithm NewtonLineSearch",
        "algorithm NewtonLineSearch 0.5",
        "algorithm NewtonLineSearch -type LinearInterpolated -tol .7 -maxIter 4 -minEta .2 -maxEta 5 -pFlag 0",
        "system BandGEN",
        "system BandSPD",
        "system ProfileSPD",
        "system FullGeneral",
        "system SparseGEN -piv -np 2 -npRow 1 -permSpec 0",
        "system SparseGeneral s -unsymm",
        "system Mumps",
        "system Umfpack -factorOnce -lValueFact 20 -printTime",
        "system SparseSPD 2",
        "constraints Plain\nnumberer Plain",
        "test NormDispIncr 1e-7 10\nwipeAnalysis",
        "rayleigh 0.1 0.2 0.3 0.4",
        "region 1 -node 1 2 -rayleigh .1 0 .3 0",
        "region 1 -ele 1 -rayleigh .1 0 .3 0",
        "region 1 -nodeOnly 1 2 -rayleigh .1 0 .3 0",
        "region 1 -eleOnlyRange 2 1 -rayleigh .1 0 .3 0",
        "region 1 -nodeRange 2 1 -rayleigh .1 0 .3 0",
        "region 1 -nodeOnlyRange 2 1 -rayleigh .1 0 .3 0",
        "region 1 -eleRange 1 1 -rayleigh .1 0 .3 0",
        "region 1 -eleOnly 1 -rayleigh .1 0 .3 0",
        "region 1 -ele 1 rayleigh .1 0 .3 0",
        "region 1 -ele 1 -rayleigh .1 0 .3 0\nrayleigh .2 0 .3 0",
        "setTime 0.1",
        "remove sp 1 2",
        "remove SPconstraint 1 2",
        "remove parameter 15",
        "constraints Transformation\nnumberer RCM",
        "constraints Penalty 1e8 2e8",
        "constraints Lagrange",
        "test NormDispIncr 1e-7 10",
        "test NormUnbalance 1e-7 10 1 2 3",
        "test EnergyIncr 1e-7 10 2 1",
        "test NormDispAndUnbalance 1e-7 1e-6 12 3 1 2",
        "test NormDispOrUnbalance 1e-7 1e-6 12",
        "test RelativeNormDispIncr 1e-7 10 0 1 2",
        "test RelativeNormUnbalance 1e-7 10",
        "test RelativeEnergyIncr 1e-7 10",
        "test RelativeTotalNormDispIncr 1e-7 10",
        "test FixedNumIter 10 2 1 3",
    ],
)
def test_analysis_settings(tmp_path, settings):
    check_input(tmp_path, "timeSeries Linear 9", settings=settings + "\n")


@pytest.mark.parametrize(
    "loads",
    [
        "eleLoad -ele 1 -type -beamUniform -2",
        "eleLoad -ele 1 -type -beamUniform -2 3",
        "eleLoad -ele 1 -type -beamThermal 10 -1 20 1",
        "eleLoad -ele 1 -type -beamThermal 10 -2 20 -1 30 0 40 1 50 2",
        "eleLoad -ele 1 -type -beamThermal 1 -4 2 -3 3 -2 4 -1 5 0 6 1 7 2 8 3 9 4",
        "sp 2 2 .5",
        "load 2 0 -1 0 -const",
        "load 2 0 -1 0 -pattern 9",
    ],
)
def test_plain_pattern_loads(tmp_path, loads):
    check_input(
        tmp_path, "timeSeries Linear 9", loads, settings="constraints Transformation\n"
    )


def test_plain_constraint_promotion(tmp_path):
    check_input(
        tmp_path,
        "timeSeries Linear 9",
        settings="node 3 2 0\nnode 4 3 0\nequalDOF 2 3 1 2\nequalDOF 3 4 1\n",
    )


def test_load_const_between_static_stages(tmp_path):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + """
timeSeries Linear 1 -factor 2
timeSeries Trig 2 0 4 2
timeSeries Constant 3 -factor 2
pattern Plain 1 1 { load 2 0 -1 0 }
pattern Plain 2 3 { load 2 1 0 0; eleLoad -ele 1 -type -beamUniform 2 }
pattern Plain 3 2 { load 2 0 0 1 }
setTime 0.1
rayleigh 0.1 0.2 0.3 0.4
"""
        + TAIL
        + """
loadConst -time 0
pattern Plain 4 1 { load 2 0 5 0 }
algorithm ModifiedNewton
system SparseGeneral -piv
test NormDispIncr 1e-8 20
integrator LoadControl 0.1
analyze 2
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    ("integrator", "settings"),
    [
        ("Newmark .5 .25", ""),
        ("Newmark .5 .25 -form D", "algorithm Linear"),
        ("Newmark .5 .25 -form Velocity", "algorithm Linear"),
        ("Newmark .5 .25 -form A", ""),
        ("HHT .9", ""),
        ("HHT .9 .6 .3", ""),
        ("GeneralizedAlpha 1 .8", ""),
        ("GeneralizedAlpha 1 .8 .35 .6", ""),
        ("TRBDF2", ""),
        ("Bathe", ""),
        ("Houbolt", ""),
        ("BackwardEuler", ""),
        ("BackwardEuler 1", ""),
        ("WilsonTheta 1.4", ""),
        ("Collocation 1.4", ""),
        ("Collocation 1.4 .4 .6", ""),
        ("CentralDifference", "algorithm Linear; system Diagonal"),
        ("ExplicitDifference", "algorithm Linear"),
        ("Explicitdifference", "algorithm Linear"),
        ("NewmarkExplicit .5", "algorithm Linear"),
        ("HHTExplicit .9", "algorithm Linear"),
        ("HHTExplicit .9 .6 -updateElemDisp", "algorithm Linear"),
        ("KRAlphaExplicit .8 -updateElemDisp", "algorithm Linear"),
        ("AlphaOS .9", "algorithm Linear"),
        ("AlphaOS .9 .35 .6 -updateElemDisp", "algorithm Linear"),
        ("AlphaOSGeneralized .8", "algorithm Linear"),
        ("AlphaOSGeneralized 1 .8 .35 .6 -updateElemDisp", "algorithm Linear"),
    ],
)
def test_transient_integrators(tmp_path, integrator, settings):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + f"""
mass 2 1 1 1
timeSeries Linear 9
pattern Plain 9 9 {{ load 2 0 -1 0 }}
{settings}
integrator {integrator}
analysis Transient
analyze 4 .1
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    "integrator",
    [
        "LoadControl .1 3 .05 .2",
        "DisplacementControl 2 2 -.01",
        "DisplacementControl 2 2 -.01 -initial",
        "DisplacementControl 2 2 -.01 3 -.02 -.005",
        "DisplacementControl 2 2 -.01 3 -.02 -.005 -initial",
        "ArcLength .01 1",
        "ArcLength1 .01 1",
        "EQPath .01 1",
        "HSConstraint .01",
        "HSConstraint .01 2 3 4",
        "MinUnbalDispNorm .1",
        "MinUnbalDispNorm .1 3 .05 .2 -det",
        "MinUnbalDispNorm .1 3 .05 .2 -determinant",
    ],
)
def test_static_integrators(tmp_path, integrator):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + f"""
timeSeries Linear 9
pattern Plain 9 9 {{ load 2 0 -1 0 }}
integrator {integrator}
analysis Static
analyze 4
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize("velocity", ["", "-vel0 .2"])
def test_uniform_excitation(tmp_path, velocity):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + f"""
mass 2 1 1 1
timeSeries Path 9 -dt .1 -values {{0 1 0 -1 0}}
pattern UniformExcitation 1 2 -accel 9 {velocity}
integrator Newmark .5 .25
analysis Transient
analyze 4 .1
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


def test_multiple_support_requests_fallback(tmp_path):
    entry = tmp_path / "entry.tcl"
    entry.write_text("catch {pattern MultipleSupport 1 {}}\n")
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 78
    assert (
        proc.stderr
        == "native Tcl fallback: pattern: unsupported pattern MultipleSupport\n"
    )
    assert not dump.exists()


@pytest.mark.parametrize(
    "spec",
    [
        "Linear",
        "Constant -factor 2",
        "Sine 0 2 1 -factor 2",
        "Path -dt .1 -values {0 2}",
    ],
)
def test_inline_plain_series(tmp_path, spec):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + f"timeSeries Path 1 -dt 1 -values {{0 1}}\npattern Plain 1 {{{spec}}} {{ load 2 0 1 0 }}\n"
        + TAIL
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize("tag", [1, 2])
def test_remove_load_pattern(tmp_path, tag):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + f"""
mass 2 1 1 1
timeSeries Linear 1 -factor 2
timeSeries Trig 2 0 4 2
pattern Plain 1 1 {{ load 2 0 -1 0 }}
pattern Plain 2 2 {{ eleLoad -ele 1 -type -beamUniform .2 }}
integrator Newmark .5 .25
analysis Transient
analyze 35 .01
remove loadPattern {tag}
analyze 25 .01
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


def test_remove_last_load_pattern(tmp_path):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + """
mass 2 1 1 1
timeSeries Linear 1
pattern Plain 1 1 { load 2 0 -1 0 }
integrator Newmark .5 .25
analysis Transient
analyze 4 .1
remove loadPattern 1
analyze 4 .1
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


def test_frame_3d_uniform_load_and_excitation(tmp_path):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        """
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 1 0 0 -mass 1 1 1 1 1 1
fix 1 1 1 1 1 1 1
geomTransf Linear 1 0 0 1
element elasticBeamColumn 1 1 2 2 10000 4000 0.5 0.3 0.5 1
timeSeries Linear 1
timeSeries Path 2 -dt .1 -values {0 1 0 -1 0}
pattern Plain 1 1 {
    eleLoad -ele 1 -type -beamUniform 2 3
    eleLoad -ele 1 -type -beamUniform 2 3 4
}
integrator LoadControl .25
analysis Static
analyze 4
loadConst -time 0
pattern UniformExcitation 2 2 -accel 2 -vel0 .1
pattern UniformExcitation 3 3 -accel {Path -dt .1 -values {0 2 0 -2 0}}
integrator Newmark .5 .25
analysis Transient
analyze 4 .1
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize("command", ["node 3", "element 2", "ele 2"])
def test_remove_topology_at_stage_boundary(tmp_path, command):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + f"""
node 3 2 0
element elasticBeamColumn 2 2 3 10000 0.5 1 1
timeSeries Linear 9
pattern Plain 9 9 {{ load 2 0 -1 0 }}
"""
        + TAIL
        + f"remove {command}\nanalyze 1\n"
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)
