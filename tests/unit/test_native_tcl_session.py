import os
import subprocess
from math import sqrt
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
TRUSS = """model basic -ndm 2 -ndf 2
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1
fix 2 0 1
uniaxialMaterial Elastic 1 100.0
element truss 1 1 2 1.0 1
timeSeries Linear 1
pattern Plain 1 1 { load 2 20.0 0.0 }
recorder Node -file disp.out -time -node 2 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 4
algorithm Newton
integrator LoadControl 0.25
analysis Static
"""
BEAM = """\
model basic -ndm 2 -ndf 3
node 1 0.0 0.0
node 2 1.0 0.0
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 1.0 100.0 1.0 1
timeSeries Linear 1
pattern Plain 1 1 { load 2 0.0 -20.0 0.0 }
recorder Node -file disp.out -time -node 2 -dof 2 disp
constraints Plain
numberer Plain
system BandGeneral
test NormUnbalance 1e-10 4
algorithm Newton
integrator LoadControl 0.25
analysis Static
for {set i 0} {$i < 3} {incr i} {
    if {[analyze 1] != 0} { error "beam analysis failed" }
    if {[nodeDisp 2 2] >= 0.0} { error "missing beam displacement" }
    eleResponse 1 basicDeformation
    eleResponse 1 localForce
}
"""
NEWMARK = TRUSS.replace(
    "recorder Node -file disp.out -time -node 2 -dof 1 disp",
    """mass 2 1.0 0.0
recorder Node -file disp.out -time -node 2 -dof 1 disp
recorder Node -file vel.out -time -node 2 -dof 1 vel
recorder Node -file accel.out -time -node 2 -dof 1 accel""",
).replace(
    "integrator LoadControl 0.25\nanalysis Static",
    "rayleigh 0.1 0.0 0.0 0.0\nintegrator Newmark 0.5 0.25\nanalysis Transient",
)
TRANSIENT_LOOP = """\
for {set i 0} {$i < 4} {incr i} {
    if {[analyze 1 0.01] != 0} { error "Newmark step failed" }
    nodeDisp 2 1
    nodeVel 2 1
    nodeAccel 2 1
    getTime
}
"""
GENERATED_MOTION = NEWMARK.replace(
    "timeSeries Linear 1\npattern Plain 1 1 { load 2 20.0 0.0 }",
    """set signal [open motion.txt w]
foreach point {0.0 0.5 1.0 -0.5 0.0} { puts $signal $point }
close $signal
timeSeries Path 1 -dt 0.01 -filePath motion.txt
pattern UniformExcitation 1 1 -accel 1""",
)
REMOVE_TOPOLOGY = (
    BEAM.split("for {set i", 1)[0].replace(
        "element elasticBeamColumn 1 1 2 1.0 100.0 1.0 1",
        """element elasticBeamColumn 1 1 2 1.0 100.0 1.0 1
element elasticBeamColumn 2 1 2 1.0 100.0 1.0 1""",
    )
    + """\
analyze 1
remove element 2
analyze 1
nodeDisp 2 2
"""
)


@pytest.fixture(scope="module")
def driver():
    return find_solver(ROOT)


def test_force_beam_3d_failed_update_reverts_static_step(driver, tmp_path):
    source = tmp_path / "case.tcl"
    source.write_text("""model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 1 0 0
fix 1 1 1 1 1 1 1
fix 2 0 1 1 1 1 1
uniaxialMaterial Steel01 1 .8 20 .1
section Fiber 1 -GJ 10 {patch rect 1 2 2 -.5 -.5 .5 .5}
geomTransf Linear 1 0 0 1
element forceBeamColumn 1 1 2 1 Lobatto 1 3 -iter 1 0
timeSeries Linear 1
pattern Plain 1 1 {load 2 4 0 0 0 0 0}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
test NormUnbalance 1e-11 30
integrator LoadControl 1
analysis Static
if {[analyze 1] != -3} {error "expected algorithm failure"}
if {[getTime] != 0 || [nodeDisp 2 1] != 0} {error "failed step was committed"}
""")
    result = subprocess.run(
        [driver, "--interactive-tcl", source],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_displacement_control_applies_small_live_increment(driver, tmp_path):
    source = tmp_path / "case.tcl"
    source.write_text(
        TRUSS.replace("LoadControl 0.25", "DisplacementControl 2 1 0.05")
        + """\
if {[analyze 1] != 0} {error "first increment failed"}
set previous [nodeDisp 2 1]
integrator DisplacementControl 2 1 1e-16
if {[analyze 1] != 0} {error "small increment failed"}
if {[nodeDisp 2 1] <= $previous} {error "small increment was skipped"}
"""
    )
    result = subprocess.run(
        [driver, source], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_rocking_secant_displacement_control_load_factor(driver, tmp_path):
    source = tmp_path / "secant.tcl"
    source.write_text("""model basic -ndm 2 -ndf 3
set height [expr {1.0/tan(0.2)}]
set gravity [expr {2.5*9.81*$height}]
set E [expr {$gravity/5e-6}]
node 1 0 0
node 2 0 [expr {0.5*$height}]
node 3 0 $height
fix 1 1 1 1
element RockingBC 1 2 1 15 $E 0 [expr {-$gravity/0.005}] 1 1 0 -convlim 1e-15 -useshear 0 -blevery 1 -useUelNM 1 -usecomstiff 0
geomTransf Corotational 1
element elasticBeamColumn 2 2 3 1 $E [expr {1./12.}] 1
pattern Plain 1 Linear {load 2 0 [expr {-$gravity}] 0}
constraints Transformation
numberer RCM
system UmfPack
test EnergyIncr 1e-10 100
algorithm Newton
integrator LoadControl 0.1
analysis Static
if {[analyze 10] != 0} {error "gravity failed"}
loadConst -time 0
pattern Plain 2 Linear {load 2 1 0 0}
algorithm SecantNewton
integrator DisplacementControl 2 3 -0.0005
if {[analyze 3] != 0} {error "pushover failed"}
puts "RESULT [getTime] [nodeDisp 2 3]"
""")
    result = subprocess.run(
        [driver, "--interactive-tcl", source, "--output", tmp_path],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    row = next(
        line for line in result.stdout.splitlines() if line.startswith("RESULT ")
    )
    load_factor, rotation = map(float, row.split()[1:])
    # Pinned Tcl prints the load factor to six decimal places.
    assert load_factor == pytest.approx(24.135008, abs=1e-6, rel=0)
    assert rotation == pytest.approx(-0.0015)


def test_rocking_bc_writes_distribution_sidecars(driver, tmp_path):
    source = tmp_path / "case.tcl"
    source.write_text("""wipe
model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 1.3
fix 1 1 1 1
element RockingBC 1 2 1 9 500000 0 -4000 0.7 1 0
recorder Element -file dummy.out -time -ele 1 contact
record
wipe
""")
    output = tmp_path / "out"
    result = subprocess.run(
        [driver, source, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    coordinates = [-0.35, -0.2625, -0.175, -0.0875, 0, 0.0875, 0.175, 0.2625, 0.35]
    for field, expected in [
        ("Ys", coordinates),
        ("Yup", coordinates),
        ("S", [0] * 9),
        ("Up", [0] * 9),
    ]:
        (path,) = output.rglob(f"contact_{field}.txt")
        assert [float(token) for token in path.read_text().split()] == expected
    (dummy,) = output.rglob("dummy.out")
    assert [float(token) for token in dummy.read_text().split()] == [0, 0]


def test_live_rocking_bc_force_ratio_queries(driver, tmp_path):
    source = tmp_path / "case.tcl"
    source.write_text("""model basic -ndm 2 -ndf 3
node 1 0 0
node 2 0 1.3
fix 1 1 1 1
fix 2 1 0 1
mass 2 0 1 0
element RockingBC 1 2 1 9 500000 0 -4000 0.7 1 0
timeSeries Constant 1
pattern Plain 1 1 { load 2 0 -100 0 }
constraints Plain
numberer Plain
system Diagonal
test NormDispIncr 1e4 10
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
set responses {forceratioN forceratioT forceratioNmax forceratioTmax}
foreach response $responses {
    recorder Element -file ${response}.out -precision 16 -ele 1 $response
}
for {set i 0} {$i < 2} {incr i} {
    if {[analyze 1 0.01] != 0} { error "RockingBC step failed" }
    foreach response $responses {
        set values [eleResponse 1 $response]
        if {[llength $values] != 1} { error "expected a scalar force ratio" }
        puts "RATIO $response [lindex $values 0]"
    }
}
""")
    output = tmp_path / "native"
    result = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            output,
            "--replay-mode",
            "live",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [
        line.split() for line in result.stdout.splitlines() if line.startswith("RATIO ")
    ]
    assert len(rows) == 8
    for field in ("forceratioN", "forceratioT", "forceratioNmax", "forceratioTmax"):
        (path,) = output.rglob(f"{field}.out")
        expected = [float(token) for token in path.read_text().split()]
        assert len(expected) == 2
        assert [float(row[2]) for row in rows if row[1] == field] == pytest.approx(
            expected, abs=1e-12
        )


@pytest.mark.parametrize(
    ("mass_flag", "solver_option", "expected"),
    [
        ("-lMass", "-fullGenLapack", [1.44, 8.0]),
        ("-cMass", "", [2.995246116900908, 12.0]),
        ("-cMass", "-UmfPack", [2.995246116900908, 12.0]),
        ("-cMass", "-SuperLU", [2.995246116900908, 12.0]),
        ("-cMass", "-ProfileSPD", [2.995246116900908, 12.0]),
        ("-cMass", "-fullGenLapack", [2.995246116900906, 12.0, 290.7647538830987]),
    ],
)
def test_initial_planar_element_mass_eigen(
    driver, tmp_path, mass_flag, solver_option, expected
):
    source = tmp_path / "case.tcl"
    source.write_text(
        f"""model BasicBuilder -ndm 2 -ndf 3
node 1 0 0
node 2 3 4
fix 1 1 1 1
geomTransf Linear 1
element elasticBeamColumn 1 1 2 2 200 3 1 -mass 4 {mass_flag}
puts [eigen {solver_option} {len(expected)}]
"""
    )
    result = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            tmp_path / "native",
            "--replay-mode",
            "live",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert [float(value) for value in result.stdout.split()] == pytest.approx(
        expected, rel=1e-10
    )


def test_band_arpack_eccentric_diaphragm_mass(driver, tmp_path):
    source = tmp_path / "eccentric_diaphragm.tcl"
    source.write_text("""model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 120 0
node 3 20 120 35
fix 1 1 1 1 1 1 1
fix 2 0 1 0 1 0 1
fix 3 0 1 0 1 0 1
mass 2 1 0 2 0 0.5 0
mass 3 0.1 0 0.1 0 0.1 0
rigidDiaphragm 2 3 2

uniaxialMaterial Elastic 1 29000
section Fiber 1 -GJ 1.0e6 {
    patch rect 1 4 4 -8 -5 8 5
}
geomTransf Linear 1 0 0 1
element forceBeamColumn 1 1 2 1 Lobatto 1 5
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1.e-12 3
algorithm Newton
integrator LoadControl 1
analysis Static
puts [eigen 2]
""")
    result = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--replay-mode",
            "live",
            "--output",
            tmp_path / "native",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert [float(value) for value in result.stdout.split()] == pytest.approx(
        [50.34451871067346, 122.2536006698551], rel=1e-10
    )


def test_spatial_corotational_eigen_preserves_rotation_history(driver, tmp_path):
    source = tmp_path / "corotational_modes.tcl"
    source.write_text("""model BasicBuilder -ndm 3 -ndf 6
node 1 0.0 0.0 0.0
node 2 3.0 4.0 0.0
fix 1 1 1 1 1 1 1
mass 2 1.0 1.0 1.0 0.2 0.2 0.2
geomTransf Corotational 1 0.0 0.0 1.0
element elasticBeamColumn 1 1 2 2.0 13000.0 4500.0 0.45 0.30 0.50 1
system BandGeneral
constraints Plain
numberer Plain
test NormDispIncr 1.0e-12 60 0
algorithm Newton
integrator LoadControl 0.2
analysis Static
foreach {tag fx fy fz mx my mz} {
    1  25.0  15.0 -40.0  45.0   2.0 -10.0
    2 -20.0  35.0  24.0  15.0 -58.0   1.0
    3   5.0 -22.0  12.0 -95.0   5.0  17.0
} {
    pattern Plain $tag Linear {load 2 $fx $fy $fz $mx $my $mz}
    if {[analyze 5] != 0} {error "load stage $tag failed"}
    if {$tag < 3} {loadConst -time 0}
}
puts [eigen -fullGenLapack 3]
""")
    result = subprocess.run(
        [driver, "--interactive-tcl", source, "--output", tmp_path / "native"],
        check=True,
        capture_output=True,
        text=True,
    )
    # OpenSees 3.8.0 linearizes about the three accumulated nodal rotations.
    assert [float(value) for value in result.stdout.split()] == pytest.approx(
        [97.107301083938, 157.9518342173615, 2024.4879431845252], rel=1e-10
    )


def test_lowest_mode_with_stiff_beam_and_massless_rotations(driver, tmp_path):
    # Pinned Tcl 3.8.0 uses a ProfileSPD shift-invert solve. Condensation
    # before diagonalization loses the low sway mode's significant digits.
    source = tmp_path / "stiff.tcl"
    source.write_text("""model basic -ndm 2 -ndf 3
node 1 0 0
node 2 5000 0
node 3 0 3000
node 4 5000 3000
fix 1 1 1 1
fix 2 1 1 1
equalDOF 3 4 2 3
mass 3 0.05 0 0
mass 4 0.05 0 0
geomTransf Linear 1
element elasticBeamColumn 1 1 3 1e12 200 46000000 1
element elasticBeamColumn 2 2 4 1e12 200 46000000 1
element elasticBeamColumn 3 3 4 1e12 200 4.6e19 1
puts [eigen 1]
""")
    result = subprocess.run(
        [driver, "--interactive-tcl", source, "--output", tmp_path / "native"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert float(result.stdout) == pytest.approx(81.77780151778349, rel=1e-12)


def test_elastic_beam_2d_recorder_aliases(driver, tmp_path):
    source = tmp_path / "beam.tcl"
    source.write_text(
        BEAM.replace(
            "constraints Plain",
            """foreach response {deformation deformations basicDisplacement basicDisplacements deformatons basicDeformation basicDeformations} {
    recorder Element -file $response.out -time -ele 1 $response
}
constraints Plain""",
        )
    )
    output = tmp_path / "native"
    subprocess.run(
        [driver, "--interactive-tcl", source, "--output", output], check=True
    )

    def rows(response):
        return [
            [float(value) for value in line.split()]
            for line in (output / f"{response}.out").read_text().splitlines()
        ]

    for alias in (
        "deformation",
        "deformations",
        "basicDisplacement",
        "basicDisplacements",
    ):
        assert rows(alias) == [[0.25], [0.5], [0.75]]
    basic = rows("basicDeformation")
    assert len(basic) == 3 and all(len(row) == 4 for row in basic)
    assert basic == rows("basicDeformations") == rows("deformatons")


def test_interactive_beam_basic_deformation(driver, tmp_path):
    source = tmp_path / "case.tcl"
    script = BEAM.replace(
        "    eleResponse 1 basicDeformation\n    eleResponse 1 localForce",
        """    lassign [eleResponse 1 basicDeformation] axial first second
    set expectedFirst [expr {($i + 1) / 60.0}]
    set expectedSecond [expr {-($i + 1) / 120.0}]
    if {abs($axial) > 1e-12 || abs($first - $expectedFirst) > 1e-12
        || abs($second - $expectedSecond) > 1e-12} {
        error "unexpected beam deformation: $axial $first $second"
    }""",
    )
    source.write_text(script)
    subprocess.run(
        [driver, "--interactive-tcl", source, "--output", tmp_path / "native"],
        check=True,
    )


def test_unported_replay_fails(driver, tmp_path):
    proc = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            tmp_path / "unused.tcl",
            "--output",
            tmp_path / "output",
            "--replay-mode",
            "invalid",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert proc.stderr == "native Tcl error: replay mode invalid\n"


def test_unported_elastic_beam_section_response_fails(driver, tmp_path):
    source = tmp_path / "beam.tcl"
    source.write_text(BEAM + "\neleResponse 1 section 1 force\n")
    run = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            tmp_path / "output",
            "--replay-mode",
            "live",
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 1
    assert run.stderr == (
        "native Tcl error: eleResponse: unsupported eleResponse section for elasticBeamColumn2d\n"
    )


def test_topology_removal_after_analysis_fails(driver, tmp_path):
    source = tmp_path / "remove.tcl"
    source.write_text(REMOVE_TOPOLOGY)
    run = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            tmp_path / "out",
            "--replay-mode",
            "live",
        ],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 1
    assert run.stderr == (
        "native Tcl error: remove: unsupported remove element requires a new domain after analyze\n"
    )


def test_native_interactive_cleans_its_working_directory(driver, tmp_path):
    source = tmp_path / "generated-motion.tcl"
    source.write_text(GENERATED_MOTION + TRANSIENT_LOOP)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    output = tmp_path / "out"
    subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            output,
            "--replay-mode",
            "live",
        ],
        env={**os.environ, "TMPDIR": str(scratch)},
        check=True,
    )
    assert not list(scratch.iterdir())
    assert not (output / ".strut-session").exists()


def test_displacement_control_adds_series_to_nodal_kinematics(driver, tmp_path):
    script = TRUSS.replace(
        "recorder Node -file disp.out -time -node 2 -dof 1 disp",
        """timeSeries Linear 7 -factor 2
foreach response {disp vel accel} {
    recorder Node -file $response.out -time -timeSeries 7 -node 2 -dof 1 $response
}""",
    ).replace("LoadControl 0.25", "DisplacementControl 2 1 0.2")
    source = tmp_path / "case.tcl"
    source.write_text(script + "analyze 3\nwipe\n")
    subprocess.run([driver, source, "--output", tmp_path], cwd=tmp_path, check=True)
    for response, expected in (
        ("disp", [2.2, 4.4, 6.6]),
        ("vel", [2.0, 4.0, 6.0]),
        ("accel", [2.0, 4.0, 6.0]),
    ):
        rows = (tmp_path / f"{response}.out").read_text().splitlines()
        assert [float(row.split()[1]) for row in rows] == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["--interactive-tcl", "--input-tcl"])
@pytest.mark.parametrize("series_tag", [87, 2])
def test_undefined_recorder_time_series_is_bound_at_registration(
    driver, tmp_path, mode, series_tag
):
    script = TRUSS.replace(
        "recorder Node -file disp.out -time -node 2 -dof 1 disp",
        f"""pattern Plain 2 1 -fact 2 {{}}
recorder Node -file missing.out -time -timeSeries {series_tag} -node 2 -dof 1 disp
timeSeries Linear {series_tag} -factor 2
recorder Node -file available.out -time -timeSeries {series_tag} -node 2 -dof 1 disp
timeSeries Linear 0 -factor 1000
recorder Node -file sentinel.out -time -timeSeries 0 -node 2 -dof 1 disp""",
    )
    source = tmp_path / "case.tcl"
    source.write_text(script + "analyze 3\n")
    result = subprocess.run(
        [driver, mode, source, "--output", tmp_path],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (
        result.stderr.count(
            f"TimeSeries *getTimeSeries(int tag) - none found with tag: {series_tag}"
        )
        == 1
    )
    for name, expected in (
        ("missing", [0.05, 0.1, 0.15]),
        ("available", [0.55, 1.1, 1.65]),
        ("sentinel", [0.05, 0.1, 0.15]),
    ):
        rows = (tmp_path / f"{name}.out").read_text().splitlines()
        assert [float(row.split()[1]) for row in rows] == pytest.approx(expected)


def test_sfi_wall_recorders_preserve_zero_steel_strain_during_preload(driver, tmp_path):
    fixture = ROOT / "tests/fixtures/strut_parity/elem_sfi_mvlem_3d_cyclic.tcl"
    source = tmp_path / "wall.tcl"
    # The axial preload produces collinear Krylov vectors. Use the same
    # DGELS implementation as the pinned reference for this exact-zero check.
    from scripts.setup_opensees import env_prefix

    env = os.environ.copy()
    blas = env_prefix() / "lib" / "libopenblas.so.0"
    if blas.is_file():
        env["STRUT_LAPACK_LIBRARY"] = str(blas)
    preload, _, _ = fixture.read_text().partition("loadConst -time 0.0")
    source.write_text(preload)
    output = tmp_path / "native"
    subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            output,
            "--replay-mode",
            "live",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    (steel_x,) = output.glob("__strut_domains/*/steelx.out")
    rows = [tuple(map(float, row.split())) for row in steel_x.read_text().splitlines()]
    assert rows == [(0.0, 0.0)] * 5


def test_rigid_diaphragm_penalty_rcm_numbering(driver, tmp_path):
    source = tmp_path / "rigid_penalty.tcl"
    source.write_text("""\
wipe
model basic -ndm 3 -ndf 6
node 1 0 -1 0
node 2 0 0 0
node 3 1 0 0
node 4 0.5 0 0.5
fix 1 1 1 1 1 1 1
fix 4 0 1 0 1 0 1
rigidDiaphragm 2 4 2 3
geomTransf Linear 1 0 0 1
element elasticBeamColumn 1 1 2 1 1000 300 1 1 1 1
element elasticBeamColumn 2 2 3 1 1000 300 1 1 1 1
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 1 -1 0 0 0 0
}
constraints Penalty 1.0e10 1.0e10
numberer RCM
system BandGeneral
test NormDispIncr 1e-10 8
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {
    error "gravity analysis failed"
}
foreach tag {1 2 3 4} {
    puts "equations $tag [nodeDOFs $tag]"
}
""")
    result = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            tmp_path,
            "--replay-mode",
            "live",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    equations = [
        tuple(map(int, row.split()[1:]))
        for row in result.stdout.splitlines()
        if row.startswith("equations ")
    ]
    assert equations == [
        (1, 18, 19, 20, 21, 22, 23),
        (2, 12, 13, 14, 15, 16, 17),
        (3, 6, 7, 8, 9, 10, 11),
        (4, 0, 1, 2, 3, 4, 5),
    ]


@pytest.mark.parametrize("wipe_analysis", [False, True])
def test_lagrange_diaphragm_to_transformation(driver, tmp_path, wipe_analysis):
    source = tmp_path / "lagrange_handoff.tcl"
    source.write_text(
        """\
wipe
model BasicBuilder -ndm 3 -ndf 6
node 1 0 0 0
node 2 2 0 0
node 3 0 0 3
node 4 2 0 3
node 5 1 0 3
fix 1 1 1 1 1 1 1
fix 2 1 1 1 1 1 1
fix 5 0 0 1 1 1 0
geomTransf PDelta 1 0 1 0
uniaxialMaterial Steel02 1 40 3000 0.005 18 0.925 0.15
section Fiber 1 -GJ 120 {
    fiber 0.1 0.1 1 1
    fiber -0.1 0.1 1 1
    fiber 0.1 -0.1 1 1
    fiber -0.1 -0.1 1 1
}
element forceBeamColumn 1 1 3 1 Lobatto 1 5
element forceBeamColumn 2 2 4 1 Lobatto 1 5
rigidDiaphragm 3 5 3 4
mass 3 2.0 2.0 0.0 0.0 0.0 0.0
mass 4 3.0 3.0 0.0 0.0 0.0 0.0
timeSeries Linear 1
pattern Plain 1 1 {
    eleLoad -ele 1 -type -beamUniform 0 0 -6
    eleLoad -ele 2 -type -beamUniform 0 0 -4
    load 4 0 0 -20 0 0 0
}
constraints Lagrange
numberer RCM
system BandGeneral
test NormDispIncr 1e-12 30
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 2] != 0} {error "gravity failed"}
test NormDispIncr 1e-12 30
if {[analyze 2] != 0} {error "gravity continuation failed"}
puts "layout [systemSize] [getNodeTags]"
puts "before [nodeDisp 4 3] [eleResponse 2 section 1 force]"
loadConst -time 0
__WIPE_ANALYSIS__
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1e-12 30
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
puts "first mode [eigen 1]"
timeSeries Linear 2
pattern Plain 2 2 {
    load 3 5.0 1.0 0 0 0 0
}
for {set i 0} {$i < 4} {incr i} {
    if {[analyze 1 0.1] != 0} {error "transient failed"}
    puts "after [systemSize] [nodeDisp 5 1] [nodeDisp 4 3] [eleResponse 2 section 1 force]"
}
""".replace("__WIPE_ANALYSIS__", "wipeAnalysis" if wipe_analysis else "")
    )
    result = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            tmp_path,
            "--replay-mode",
            "live",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [line.split() for line in result.stdout.splitlines()]
    (layout,) = [tuple(map(int, row[1:])) for row in lines if row[0:1] == ["layout"]]
    assert layout == (51, 1, 2, 3, 4, 5)
    (before,) = [tuple(map(float, row[1:])) for row in lines if row[0:1] == ["before"]]
    assert before == pytest.approx((-0.0065, -32.0, 0.0, 0.0, 0.0), rel=0.0, abs=1e-12)
    (eigenvalue,) = [float(row[2]) for row in lines if row[0:2] == ["first", "mode"]]
    assert eigenvalue == pytest.approx(3.73398855772210, rel=0.0, abs=1e-12)

    history = [tuple(map(float, row[1:])) for row in lines if row[0:1] == ["after"]]
    assert len(history) == 4
    # The multiplier equations disappear while the gravity load and the
    # force beam's accepted section state carry into the first transient step.
    expected = (
        0.00024752475247524764,
        0.001475345554357417,
        0.004624934849136326,
        0.010561655437018765,
    )
    for row, displacement in zip(history, expected, strict=True):
        assert row[0] == 9
        assert row[1:4] == pytest.approx(
            (displacement, -0.0065, -32.0), rel=0.0, abs=1e-12
        )


def test_lagrange_diaphragm_load_control_with_two_plain_patterns(driver, tmp_path):
    source = tmp_path / "lagrange_two_patterns.tcl"
    source.write_text("""\
wipe
model basic -ndm 3 -ndf 6
node 1 1 0 0
node 2 1 0 3
node 3 0 0 3
fix 1 1 1 1 1 1 1
fix 3 0 0 1 1 1 0
geomTransf Linear 1 0 1 0
element elasticBeamColumn 1 1 2 1.0 3000 1000 0.1 0.1 0.1 1
rigidDiaphragm 3 3 2
timeSeries Linear 1
pattern Plain 1 1 { load 2 1 1 -20 0 0 0 }
constraints Lagrange
numberer RCM
system BandGeneral
test NormDispIncr 1e-12 30
algorithm Newton
integrator LoadControl 0.25
analysis Static
if {[analyze 1] != 0} {error "first static step failed"}
puts "step [systemSize] [getTime] [nodeDisp 2 1]"
timeSeries Linear 2 -factor 2
pattern Plain 2 2 { load 2 2 0 -10 0 0 0 }
if {[analyze 1] != 0} {error "second static step failed"}
puts "step [systemSize] [getTime] [nodeDisp 2 1]"
""")
    result = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            tmp_path,
            "--replay-mode",
            "live",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    history = [
        tuple(map(float, line.split()[1:]))
        for line in result.stdout.splitlines()
        if line.startswith("step ")
    ]
    assert len(history) == 2
    assert history[0] == pytest.approx((30, 0.25, 0.0075))
    assert history[1] == pytest.approx((30, 0.5, 0.075))


def test_excluded_rayleigh_links_with_imposed_support_velocity(driver, tmp_path):
    source = tmp_path / "support_rayleigh.tcl"
    model = """\
wipe
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 0 0 -mass 1 0
node 3 0 0 -mass 2 0
fix 1 1 1
fix 2 0 1
fix 3 0 1
uniaxialMaterial Steel01 1 0.1 80 0.05
element zeroLength 1 1 2 -mat 1 -dir 1 -doRayleigh 0
element zeroLength 2 2 3 -mat 1 -dir 1 -doRayleigh 0
constraints Transformation
numberer Plain
system BandGeneral
test EnergyIncr 1e-10 12
algorithm Newton
rayleigh 0 {current} 0 {committed}
integrator Newmark .5 .25
analysis Transient
eigen 1
timeSeries Trig 1 0 1 1 -factor 0.3
timeSeries Constant 2 -factor 0.3
pattern MultipleSupport 1 {{
    groundMotion 1 Plain -vel 2
    imposedMotion 1 1 1
}}
pattern Plain 2 1 {{load 2 3 0}}
recorder Node -precision 16 -time -file motion.out -node 2 -dof 1 disp
analyze 4 .1
"""
    histories = []
    for current, committed in [(0, 0), (0.05, 0), (0, 0.05)]:
        source.write_text(model.format(current=current, committed=committed))
        output = tmp_path / f"rayleigh_{current}_{committed}"
        subprocess.run(
            [driver, "--input-tcl", source, "--output", output],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        history = [
            tuple(map(float, line.split()))
            for line in (output / "motion.out").read_text().splitlines()
        ]
        assert [time for time, _ in history] == pytest.approx([0.1, 0.2, 0.3, 0.4])
        histories.append([disp for _, disp in history])
    baseline, current, committed = histories
    assert current == pytest.approx(baseline, rel=0.0, abs=1e-12)
    assert committed == pytest.approx(baseline, rel=0.0, abs=1e-12)


def test_oriented_zero_length_projects_relative_rotation(driver, tmp_path):
    source = tmp_path / "hinge.tcl"
    source.write_text("""\
model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 0 0 0
node 3 0 0 0
fix 1 1 1 1 0 0 1
fix 2 1 1 1 0 0 1
fix 3 1 1 1 1 1 1
uniaxialMaterial Elastic 1 1e8
uniaxialMaterial Elastic 2 15571.02
element zeroLength 1 1 2 -mat 1 2 -dir 4 5 -orient -1 1 0 -1 -1 0
element zeroLength 2 3 1 -mat 1 1 -dir 4 5
element zeroLength 3 3 2 -mat 1 1 -dir 4 5
timeSeries Constant 1
pattern Plain 1 1 {
    load 1 0 0 0 -75.7238687 -75.72386872 0
    load 2 0 0 0 -0.3515608375 -0.3515608575 0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 4
algorithm Newton
integrator LoadControl 1
analysis Static
recorder Node -file angles.out -precision 17 -node 1 2 -dof 4 5 disp
recorder Element -file deformation.out -precision 17 -ele 1 deformation
recorder Element -file torsion.out -precision 17 -ele 1 material 1 stressStrain
if {[analyze 1] != 0} {error "hinge analysis failed"}
""")
    output = tmp_path / "results"
    subprocess.run(
        [driver, "--input-tcl", source, "--output", output],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    rx1, ry1, rx2, ry2 = map(float, (output / "angles.out").read_text().split())
    torsional_stress, torsional_strain = map(
        float, (output / "torsion.out").read_text().split()
    )
    deformation = float((output / "deformation.out").read_text().split()[0])
    c = 1.0 / sqrt(2.0)
    # Both terms nearly cancel. Project the nodal rotation difference before adding them.
    expected_strain = -(rx2 - rx1) * c + (ry2 - ry1) * c
    assert torsional_strain == deformation == expected_strain
    assert torsional_stress == 1e8 * expected_strain


def test_corot_truss_modal_stiffness_after_axial_loading(driver, tmp_path):
    source = tmp_path / "truss.tcl"
    source.write_text("""\
model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0 -mass 1 1
node 3 1 0
fix 1 1 1
fix 3 1 1
uniaxialMaterial Elastic 1 100
uniaxialMaterial Elastic 2 10
element corotTruss 1 1 2 1 1
element zeroLength 2 3 2 -mat 2 -dir 2
timeSeries Linear 1
pattern Plain 1 1 {load 2 100 0}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 6
algorithm Newton
integrator LoadControl 1
analysis Static
if {[analyze 1] != 0} {error "truss analysis failed"}
puts "E [eigen -fullGenLapack 2]"
""")
    result = subprocess.run(
        [
            driver,
            "--interactive-tcl",
            source,
            "--output",
            tmp_path,
            "--replay-mode",
            "live",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    eigenvalues = next(
        line.split()[1:] for line in result.stdout.splitlines() if line.startswith("E ")
    )
    assert tuple(map(float, eigenvalues)) == pytest.approx(
        (60.0, 100.0), rel=0.0, abs=1e-12
    )
