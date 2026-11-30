"""Compare native batch loads and analysis commands with the Python converter."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from report_native_tcl import ROOT, assert_case_input_matches, staged_case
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
        "eleLoad -ele 1 -type -beamPoint -2 .4",
        "eleLoad -ele 1 -type -beamPoint -2 .4 3",
        "eleLoad -ele 1 -type -selfWeight 1 2",
        "eleLoad -ele 1 -type -SelfWeight 1 2 3",
        "eleLoad -ele 1 -type -beamPoint -2 .5",
        "eleLoad -ele 1 -type -beamPoint -2 .5 3",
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


@pytest.mark.parametrize(
    ("command", "diagnostic"),
    [
        (
            "pattern UniformExcitation 1 1 -vel 1",
            "pattern: unsupported UniformExcitation option -vel",
        ),
        (
            "pattern Plain 1 {Pulse 0 1 2} {}",
            "pattern: unsupported timeSeries type Pulse",
        ),
        ("pattern MultiSupport 1 {}", "pattern: unsupported pattern MultiSupport"),
        (
            "timeSeries Linear -factor 2",
            "timeSeries: unsupported Linear timeSeries without an integer tag",
        ),
        (
            "timeSeries Rectangular 1 0 1",
            "timeSeries: unsupported timeSeries type Rectangular",
        ),
        (
            "algorithm KrylovNewton -initial",
            "algorithm: unsupported algorithm KrylovNewton option -initial",
        ),
        ("load 2 0 -1 0 -pattern 1", "load: unsupported load outside pattern Plain"),
        ("sp 2 2 1 -pattern 1", "sp: unsupported sp outside pattern Plain"),
        (
            "analysis VariableTransient -noWarnings",
            "analysis: unsupported analysis options",
        ),
    ],
)
def test_unsupported_batch_forms_request_fallback(tmp_path, command, diagnostic):
    entry = tmp_path / "entry.tcl"
    entry.write_text(MODEL + f"catch {{{command}}}\n")
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    proc = subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 78
    assert proc.stderr == f"native Tcl fallback: {diagnostic}\n"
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


@pytest.mark.parametrize("point_location", [".4", ".5"])
def test_frame_3d_uniform_load_and_excitation(tmp_path, point_location):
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
    eleLoad -ele 1 -type -beamPoint 2 3 POINT_LOCATION
    eleLoad -ele 1 -type -beamPoint 2 3 POINT_LOCATION 4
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
""".replace("POINT_LOCATION", point_location)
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


@pytest.mark.parametrize(
    "spec",
    [
        "Constant",
        "Constant -factor 2",
        "Linear",
        "Linear -factor .5",
        "Path -values {0 1 -1 0} -time {0 .125 .25 .375}",
        "Series -factor 1 -filePath acceleration.txt -dt .125",
        "Path -values {1 -1 0} -dT .125 -tStart .125 -prependZero -useLast",
        "Sine 0 .5 .25 -factor 2 -shift .125",
        "Trig 0 .5 .25 -phaseShift .125 -zeroShift .125",
    ],
)
@pytest.mark.parametrize("kind", ["Plain", "UniformExcitation", "MultipleSupport"])
def test_inline_series_families(tmp_path, kind, spec):
    (tmp_path / "acceleration.txt").write_text("0\n1\n-1\n0\n")
    entry = tmp_path / "entry.tcl"
    if kind == "Plain":
        pattern = f"pattern Plain 1 {{{spec}}} {{ load 2 0 -1 0 }}"
        analysis = TAIL
    elif kind == "UniformExcitation":
        pattern = f"pattern UniformExcitation 1 2 -accel {{{spec}}} -vel0 .125"
        analysis = "integrator Newmark .5 .25\nanalysis Transient\nanalyze 4 .125"
    else:
        pattern = f"""pattern MultipleSupport 1 {{
    groundMotion 1 Plain -acceleration {{{spec}}} -dtInt .125 -factor .5
    imposedMotion 1 2 1
}}"""
        analysis = "integrator Newmark .5 .25\nanalysis Transient\nanalyze 4 .125"
    entry.write_text(
        MODEL + f"mass 2 1 1 1\nconstraints Plain\n{pattern}\n{analysis}\n"
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


def test_explicit_tag_relocates_inline_series(tmp_path):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + """
pattern Plain 1 Constant { load 2 0 -1 0 }
timeSeries Linear 1
pattern Plain 2 {Series -dt .125 -values {0 1 0}} { load 2 0 0 1 }
timeSeries Constant 2 -factor 2
"""
        + TAIL
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


def test_get_time_across_analysis_settings(tmp_path):
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + """
proc checkTime {expected} {
    set actual [getTime]
    if {abs($actual - $expected) > 1e-12} {
        error "getTime returned $actual, expected $expected"
    }
}
checkTime 0
mass 2 1 1 1
timeSeries Linear 1
pattern Plain 1 1 { load 2 0 -1 0 }
pattern Plain 2 1 { load 2 0 -.5 0 }
setTime .125
checkTime .125
integrator LoadControl .25
analysis Static
analyze 3
checkTime .875
remove loadPattern 2
algorithm ModifiedNewton
integrator LoadControl .125
analyze 2
checkTime 1.125
loadConst -time .125
checkTime .125
pattern Plain 3 1 { load 2 0 -.25 0 }
integrator Newmark .5 .25
analysis Transient
analyze 2 .0625
checkTime .25
"""
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize("in_procedure", [False, True])
def test_step_retry_builds_solver_chain(tmp_path, in_procedure):
    script = """
set status [analyze 2]
if {$status != 0} {
    algorithm ModifiedNewton -initial
    set status [analyze 2]
}
"""
    if in_procedure:
        script = f"proc runAnalysis {{}} {{{script}}}\nrunAnalysis\n"
    entry = tmp_path / "entry.tcl"
    entry.write_text(
        MODEL
        + """
pattern Plain 1 Constant { load 2 0 -1 0 }
integrator LoadControl .25
analysis Static
"""
        + script
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    "script",
    ["pressure_dependent_elastic_brick.tcl", "sspquadup_cyclic.tcl"],
)
def test_staged_soil_parameter_updates(tmp_path, script):
    entry = ROOT / "tests/fixtures/strut_parity_geo" / script
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)


@pytest.mark.parametrize(
    "case",
    [
        "opensees_example_ex7_frame3d_analyze_static_push",
        "opensees_example_ex7_frame3d_analyze_dynamic_sine_multiplesupport",
    ],
)
def test_staged_diaphragm_analysis_input(tmp_path, case):
    entry = staged_case(
        ROOT / "tests/validation" / case / "direct_tcl_case.json",
        tmp_path / "bundle",
    )
    solver = find_solver(ROOT)
    dump = tmp_path / "native.txt"
    subprocess.run(
        [solver, "--input-tcl", entry, "--dump-case-input", dump], check=True
    )
    assert_case_input_matches(solver, entry, dump)
