"""Native Tcl element construction and analysis."""

import subprocess
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from solver_runner import find_solver
from scripts.centrifuge_recon.verify import opensees_executable

ROOT = Path(__file__).resolve().parents[2]


def test_unsupported_element_option_reports_error(tmp_path):
    entry = tmp_path / "unsupported.tcl"
    entry.write_text(
        """
model basic -ndm 2
node 1 0 0
node 2 1 0
element twoNodeLink 1 1 2 -mat 1 -dir 1 -unsupported
"""
    )
    result = subprocess.run(
        [
            find_solver(ROOT),
            "--input-tcl",
            entry,
            "--dump-case-input",
            tmp_path / "case",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert (
        result.stderr
        == "native Tcl error: element: unsupported twoNodeLink option -unsupported\n"
    )


def test_tagged_beam_integration_matches_pinned(tmp_path):
    entry = tmp_path / "beam.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
section Elastic 1 1000 1 1
section Elastic 2 2000 2 3
geomTransf Linear 1
beamIntegration UserDefined 1 2 1 2 .1 .8 .3 .7
element forceBeamColumn 1 1 2 1 1
recorder Node -file disp.out -precision 16 -node 2 -dof 1 2 3 disp
timeSeries Linear 1
pattern Plain 1 1 {load 2 3 -7 .4}
constraints Plain
numberer Plain
system FullGeneral
test NormUnbalance 1e-11 10
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
"""
    )
    subprocess.run(
        [opensees_executable(), entry],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    expected = [float(value) for value in (tmp_path / "disp.out").read_text().split()]
    assert expected == pytest.approx([0.00285, -0.0134, -0.00788], abs=1e-12)

    output = tmp_path / "native"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    actual = [float(value) for value in (output / "disp.out").read_text().split()]
    assert actual == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    ("load", "factor"),
    [("", 1.0), ("-SelfWeight 2 0 0", 0.5), ("-BrickW", 0.25)],
)
def test_twenty_node_brick_body_acceleration_and_stress(tmp_path, load, factor):
    entry = tmp_path / "brick.tcl"
    model = """model basic -ndm 3 -ndf 3
set coords {
    {-1 -1 -1} {1 -1 -1} {1 1 -1} {-1 1 -1}
    {-1 -1 1} {1 -1 1} {1 1 1} {-1 1 1}
    {0 -1 -1} {1 0 -1} {0 1 -1} {-1 0 -1}
    {0 -1 1} {1 0 1} {0 1 1} {-1 0 1}
    {-1 -1 0} {1 -1 0} {1 1 0} {-1 1 0}
}
set i 0
foreach xyz $coords {
    incr i
    node $i {*}$xyz
    if {[lindex $xyz 0] == -1} {fix $i 1 1 1}
}
nDMaterial ElasticIsotropic 1 2000 0.25 2
element 20NodeBrick 1 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 1 1.5
recorder Node -file disp.out -precision 16 -node 2 -dof 1 2 3 disp
recorder Element -file stress.out -precision 16 -ele 1 material 3 stress
recorder Element -file stresses.out -precision 16 -ele 1 stresses
"""
    if load:
        model += (
            "timeSeries Linear 1 -factor 0.25\n"
            f"pattern Plain 1 1 {{eleLoad -ele 1 -type {load}}}\n"
        )
    model += """\
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
"""
    entry.write_text(model)
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )

    # OpenSees 3.8.0 reference solution for the same model.
    disp = [float(x) for x in (output / "disp.out").read_text().split()]
    stress = [float(x) for x in (output / "stress.out").read_text().split()]
    stresses = [float(x) for x in (output / "stresses.out").read_text().split()]
    assert disp == pytest.approx(
        [
            factor * value
            for value in [
                0.00255192013453433078,
                -0.00007772638968470729,
                -0.00007772638968470691,
            ]
        ]
    )
    assert stress == pytest.approx(
        [
            factor * value
            for value in [
                0.7279277090016647,
                -0.03178713239281322,
                -0.03178713239281339,
                0.1990777529382486,
                -0.01983138295817663,
                -0.1990777529382503,
            ]
        ]
    )
    assert len(stresses) == 27 * 6
    assert stresses[12:18] == pytest.approx(stress)


def test_nine_node_mixed_quad_uses_linear_volume_projection(tmp_path):
    entry = tmp_path / "quad.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 2
set coords {{0 0} {3 0} {2 2} {0 2} {1.5 0} {2.5 1} {1 2} {0 1} {1.25 1}}
set i 0
foreach xy $coords {
    incr i
    node $i {*}$xy
    if {[lindex $xy 0] == 0} {fix $i 1 1}
}
nDMaterial ElasticIsotropic 1 2000 0.49 2
element nineNodeMixedQuad 1 1 2 3 4 5 6 7 8 9 1
recorder Node -file disp.out -precision 16 -node 2 -dof 1 2 disp
recorder Element -file stress.out -precision 16 -ele 1 material 3 stress
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.5 2.0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )

    # OpenSees 3.8.0 uses four components for the mixed quad's material response.
    disp = [float(x) for x in (output / "disp.out").read_text().split()]
    stress = [float(x) for x in (output / "stress.out").read_text().split()]
    assert disp == pytest.approx([0.01078981754349172401, 0.03008166059373454382])
    assert stress == pytest.approx(
        [-7.180402102780675, 2.443945878501211, 1.53444988088755, 1.636475647303902]
    )


def test_section_truss_factories_honor_lumped_and_consistent_mass(tmp_path):
    entry = tmp_path / "truss.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 2 0
node 3 0 1
node 4 2 1
fix 1 1 1
fix 2 0 1
fix 3 1 1
fix 4 0 1
section Elastic 1 1000 3 10
element trussSection 1 1 2 1 -rho 2 -cMass 1 -doRayleigh 1
element corotTrussSection 2 3 4 1 -rho 3 -cMass 0
set eigenvalues [eigen -fullGenLapack 2]
if {abs([lindex $eigenvalues 0] - 500) > 1e-9 ||
    abs([lindex $eigenvalues 1] - 1125) > 1e-9} {
    error "unexpected section truss eigenvalues: $eigenvalues"
}
wipeAnalysis
recorder Node -file disp.out -precision 16 -node 2 4 -dof 1 disp
timeSeries Linear 1
pattern Plain 1 1 {
    load 2 1.5 0
    load 4 3.0 0
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )

    # These eigenvalues and displacements match OpenSees 3.8.0.
    disp = [float(value) for value in (output / "disp.out").read_text().split()]
    assert disp == pytest.approx([0.001, 0.002])


def test_surface_loads_use_initial_geometry_and_pattern_scale(tmp_path):
    entry = tmp_path / "pressure.tcl"
    entry.write_text(
        """model basic -ndm 3 -ndf 3
node 1 0 0 0
node 2 2 0 0
node 3 2 1 0
node 4 0 1 0
node 5 0 0 -1
node 6 2 0 -1
node 7 2 1 -1
node 8 0 1 -1
foreach n {5 6 7 8} {fix $n 1 1 1}
foreach n {1 2 3 4} {fix $n 1 1 0}
uniaxialMaterial Elastic 1 100
foreach i {1 2 3 4} {element truss $i [expr {$i + 4}] $i 1 1}
element SurfaceLoad 5 1 2 3 4 12
element TriSurfaceLoad 6 1 2 3 18
timeSeries Linear 1 -factor 0.25
pattern Plain 1 1 {
    eleLoad -ele 5 -type -surfaceLoad
}
recorder Node -file disp.out -node 1 2 3 4 -dof 3 disp
recorder Element -file pressure.out -ele 5 6 forces
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 8
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 2
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )

    # Reference responses from OpenSees 3.8.0 at load factors 0.25 and 0.50.
    disp = [float(x) for x in (output / "disp.out").read_text().split()]
    assert disp == pytest.approx([0.075] * 3 + [0.015] + [0.09] * 3 + [0.03])
    forces = (output / "pressure.out").read_text().splitlines()
    assert len(forces) == 2
    for row, quad_pressure in zip(forces, (-1.5, -3), strict=True):
        expected = [0, 0, quad_pressure] * 4 + [0, 0, -6] * 3
        assert list(map(float, row.split())) == pytest.approx(expected)


def test_mefi_integrates_unequal_strips_on_a_skewed_panel(tmp_path):
    model = """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
node 3 2.6 3
node 4 0.6 3
fix 1 1 1 1
fix 2 1 1 1
section ElasticMembraneSection 1 3000 0.21 0.3 2
nDMaterial ElasticIsotropic 3 1000 0.25 3
nDMaterial ElasticIsotropic 4 1800 0.22 2
section LayeredMembraneSection 2 0.5 2 -mat 3 4 -thick 0.3 0.2
element MEFI 1 1 2 3 4 4 -width 0.3 0.6 0.7 0.4 -sec 1 2 1 2
"""
    entry = tmp_path / "mefi.tcl"
    entry.write_text(
        model
        + """recorder Node -precision 16 -file disp.out -node 3 -dof 1 2 3 disp
recorder Element -precision 16 -file stress.out -ele 1 stresses
recorder Element -precision 16 -file strain.out -ele 1 strains
recorder Element -precision 16 -file fiber.out -ele 1 material 2 forces
timeSeries Linear 1
pattern Plain 1 1 {
    load 3 3 4 2
    load 4 1 2 -1
}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )

    disp = [float(x) for x in (output / "disp.out").read_text().split()]
    stress = [float(x) for x in (output / "stress.out").read_text().split()]
    strain = [float(x) for x in (output / "strain.out").read_text().split()]
    fiber = [float(x) for x in (output / "fiber.out").read_text().split()]
    assert disp == pytest.approx(
        [0.005138481969243851, 0.01500225715276301, 0.01653195901260204]
    )
    assert stress == pytest.approx(
        [
            -0.6123158435872966,
            8.118753911255643,
            -4.061840224858163,
            -0.7681581475366124,
            2.852746675680457,
            -0.261706921371566,
            -0.9899574941224968,
            2.119215892598791,
            3.222825725698593,
            -0.1185572226737756,
            2.611567616267185,
            3.426931781653376,
        ]
    )
    assert len(strain) == 12
    assert strain[3:6] == pytest.approx(
        [-0.0021736989711352, 0.004593310655587877, -0.0009781937624795053]
    )
    assert fiber == pytest.approx(stress[3:6])

    modal = tmp_path / "modal.tcl"
    modal.write_text(
        model
        + """fix 3 0 0 1
fix 4 0 0 1
set expected {62.927858689300415 228.88684653973834 489.6948186151566 766.6571592473769}
set measured [eigen -fullGenLapack 4]
foreach reference $expected value $measured {
    if {abs($reference - $value) > 1e-8} {error "unexpected MEFI eigenvalues: $measured"}
}
"""
    )
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", modal, "--output", tmp_path / "modal"],
        check=True,
        capture_output=True,
        text=True,
    )


def test_inertia_truss_projects_mass_and_acceleration_along_its_chord(tmp_path):
    entry = tmp_path / "inertia_truss.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 3 4
node 3 3 4
fix 1 1 1
fix 3 1 1
mass 2 2 2
uniaxialMaterial Elastic 1 10
uniaxialMaterial Elastic 2 20
element zeroLength 1 3 2 -mat 1 2 -dir 1 2
element InertiaTruss 2 1 2 5
set eigenvalues [eigen -fullGenLapack 2]
if {abs([lindex $eigenvalues 0] - 2) > 1e-9 ||
    abs([lindex $eigenvalues 1] - 7.142857142857141) > 1e-9} {
    error "unexpected InertiaTruss eigenvalues: $eigenvalues"
}
wipeAnalysis
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
recorder Element -precision 16 -file accel.out -ele 2 relativeAcceleration
recorder Element -precision 16 -file force.out -ele 2 axialForce
timeSeries Linear 1
pattern Plain 1 1 {load 2 4 1}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 4 0.1
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )

    disp = [float(x) for x in (output / "disp.out").read_text().split()]
    acceleration = [float(x) for x in (output / "accel.out").read_text().split()]
    force = [float(x) for x in (output / "force.out").read_text().split()]
    assert len(disp) == 8
    assert disp[-2:] == pytest.approx([0.01377605340925937, -0.004075903670140083])
    assert acceleration == pytest.approx(
        [
            0.04566640481801518,
            0.09112963866874474,
            0.1361410570718674,
            0.1803654483238122,
        ]
    )
    assert force == pytest.approx([5 * value for value in acceleration])


@pytest.mark.parametrize(
    ("spatial", "displacement", "axial", "nodal_force"),
    [
        (
            False,
            [-0.06490839889718528, 0.1862294300654851],
            4.779288608971977,
            [1.474789606468224, 2.949579212936446],
        ),
        (
            True,
            [0.0007299315436555988, 0.02891461339426578, -0.01533600188762043],
            1.142609415109883,
            [1.106906421608959, 1.13528863754765, 0.3689688072029863],
        ),
    ],
)
def test_fiber_overlays_integrate_axial_stress_on_an_inclined_chord(
    tmp_path, spatial, displacement, axial, nodal_force
):
    if spatial:
        watched = 7
        dimensions = 3
        load = "3 10 2"
        model = """model basic -ndm 3 -ndf 3
set coords {{0 0 0} {3 0 0} {3 2 0} {0 2 0} {0 0 1} {3 0 1} {3 2 1} {0 2 1}}
set i 0
foreach xyz $coords {
    incr i
    node $i {*}$xyz
    if {[lindex $xyz 1] == 0} {fix $i 1 1 1}
}
nDMaterial ElasticIsotropic 1 1000 0.25
uniaxialMaterial Elastic 2 3000
element stdBrick 1 1 2 3 4 5 6 7 8 1
element Brick8FiberOverlay 2 1 2 3 4 5 6 7 8 2 0.1 0.15 0.2 0.8 0.85
"""
    else:
        watched = 3
        dimensions = 2
        load = "3 10"
        model = """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 3 0
node 3 2.8 2
node 4 0 2
fix 1 1 1
fix 4 1 1
nDMaterial ElasticIsotropic 1 1000 0.25
uniaxialMaterial Elastic 2 3000
element quad 1 1 2 3 4 0.35 PlaneStress 1
element Quad4FiberOverlay 2 1 2 3 4 2 0.1 1.2 3.3
"""
    entry = tmp_path / "overlay.tcl"
    dofs = " ".join(str(d) for d in range(1, dimensions + 1))
    model += f"""recorder Node -file disp.out -node {watched} -dof {dofs} disp
timeSeries Linear 1
pattern Plain 1 1 {{load {watched} {load}}}
"""
    model += """recorder Element -file axial.out -ele 2 axialForce
recorder Element -file force.out -ele 2 forces
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
"""
    entry.write_text(model)
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )

    disp = [float(x) for x in (output / "disp.out").read_text().split()]
    force = [float(x) for x in (output / "force.out").read_text().split()]
    assert disp == pytest.approx(displacement)
    assert float((output / "axial.out").read_text()) == pytest.approx(axial)
    assert len(force) == (24 if spatial else 8)
    assert force[(watched - 1) * dimensions : watched * dimensions] == pytest.approx(
        nodal_force
    )
    for d in range(dimensions):
        assert sum(force[d::dimensions]) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("spatial", "dynamic", "expected"),
    [
        (False, False, [0.0028, 0.013634782608695655, 0.01118608695652174]),
        (
            False,
            True,
            [0.001099663826276183, 0.004725374057103953, 0.004013617636670754],
        ),
        (
            True,
            False,
            [
                0.003,
                0.04157230142566191,
                0.010276738967838447,
                0.0380952380952381,
                -0.0022288706058339576,
                0.023682281059063136,
            ],
        ),
        (
            True,
            True,
            [
                0.0010970188793812273,
                0.017166635881068367,
                0.002858554567922893,
                0.015775078189300414,
                -0.000339046951606905,
                0.009813101856254753,
            ],
        ),
    ],
)
def test_modified_elastic_beams_use_independent_bending_factors(
    tmp_path, spatial, dynamic, expected
):
    if spatial:
        model = """model basic -ndm 3 -ndf 6
node 1 0 0 0
node 2 3 0 0
fix 1 1 1 1 1 1 1
geomTransf Linear 1 0 0 1
element ModElasticBeam3d 1 1 2 1 5000 2100 0.15 0.15 0.5 2.5 3.25 1.2 3.0 2.2 1.3 1 -mass 2 -cMass
timeSeries Linear 1
pattern Plain 1 1 {load 2 5 7 1.5 4 2 3}
recorder Node -file disp.out -node 2 -dof 1 2 3 4 5 6 disp
"""
    else:
        model = """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
geomTransf Linear 1
element modElasticBeam2d 1 1 2 1 5000 0.5 3.5 2.5 1.25 1 -cMass -rho 2
timeSeries Linear 1
pattern Plain 1 1 {load 2 7 10 3}
recorder Node -file disp.out -node 2 -dof 1 2 3 disp
"""
    if dynamic:
        model += """timeSeries Linear 2 -factor 0.5
pattern UniformExcitation 2 2 -accel 2
"""
    model += """constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
"""
    if dynamic:
        model += "integrator Newmark 0.5 0.25\nanalysis Transient\nanalyze 4 0.1\n"
    else:
        model += "integrator LoadControl 1\nanalysis Static\nanalyze 1\n"
    entry = tmp_path / "mod_beam.tcl"
    entry.write_text(
        model.replace(
            "pattern Plain 1 Linear", "timeSeries Linear 1\npattern Plain 1 1"
        )
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = (output / "disp.out").read_text().splitlines()
    assert len(rows) == (4 if dynamic else 1)
    assert [float(x) for x in rows[-1].split()] == pytest.approx(expected)


def test_modified_planar_beam_temperature_uses_end_temperatures(tmp_path):
    entry = tmp_path / "temperature.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
fix 1 1 1 1
geomTransf Linear 1
element ModElasticBeam2d 1 1 2 1 5000 0.5 3.5 2.5 1.25 1 -alpha 0.00001 -d 0.5
recorder Node -file disp.out -node 2 -dof 1 2 3 disp
timeSeries Linear 1
pattern Plain 1 1 {eleLoad -ele 1 -type -beamTemp 50 10 40 5}
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator LoadControl 1
analysis Static
analyze 1
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    values = [float(x) for x in (output / "disp.out").read_text().split()]
    assert values == pytest.approx(
        [0.000525, -0.002156521739130435, -0.002124057971014493]
    )


@pytest.mark.parametrize(
    ("dynamic", "pdelta", "expected"),
    [
        (False, False, [0.5837209302325581, -0.1906976744186047]),
        (True, False, [0.007065109504974813, -0.00739250586478204]),
        (True, True, [0.007066382548638864, -0.007393088104992868]),
    ],
)
def test_matrix_links_transfer_coupled_basic_response(
    tmp_path, dynamic, pdelta, expected
):
    model = """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 3 4
fix 1 1 1
element linearElasticSpring 1 1 2 -dir 1 2 -stiff 16 2 2 11 -damp 3 1 1 4
timeSeries Linear 1
pattern Plain 1 1 {load 2 6 -2}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 2 disp
"""
    if dynamic:
        model += """mass 2 2 3
element inerter 2 1 2 -dof 1 2 -inertia 8 2 2 7 -damp 2 1 1 3 -mass 2 -doRayleigh
rayleigh 0.2 0 0 0
timeSeries Linear 2 -factor 2
pattern UniformExcitation 2 2 -accel 2
"""
    if pdelta:
        model = model.replace("-damp 3 1 1 4", "-damp 3 1 1 4 -pDelta 0.1 0.2")
        model = model.replace(
            "-mass 2 -doRayleigh", "-pDelta 0.1 0.2 -mass 2 -doRayleigh"
        )
        model += """recorder Element -precision 16 -file inerter.out -ele 2 accelANDforce
recorder Element -precision 16 -file spring.out -ele 1 force
"""
    model += """constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
"""
    if dynamic:
        model += "integrator Newmark 0.5 0.25\nanalysis Transient\nanalyze 4 0.1\n"
    else:
        model += "integrator LoadControl 1\nanalysis Static\nanalyze 1\n"
    entry = tmp_path / "coupled_links.tcl"
    entry.write_text(model)
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = (output / "disp.out").read_text().splitlines()
    assert len(rows) == (4 if dynamic else 1)
    assert [float(x) for x in rows[-1].split()] == pytest.approx(expected)
    if pdelta:
        inertia = (output / "inerter.out").read_text().splitlines()
        elastic = (output / "spring.out").read_text().splitlines()
        assert [float(x) for x in inertia[-1].split()] == pytest.approx(
            [
                -0.05657775607001425,
                -0.3372137952964915,
                -1.127049639153097,
                -2.473652079215469,
            ]
        )
        assert [float(x) for x in elastic[-1].split()] == pytest.approx(
            [
                -0.06322588317974449,
                0.1061346287357949,
                0.06322588317974449,
                -0.1061346287357949,
            ]
        )


def test_simple_contact2d_tracks_multiplier_and_friction(tmp_path):
    entry = tmp_path / "simple_contact.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 2 0
node 3 1 0
node 4 3 0
fix 1 1 1
fix 2 1 1
fix 4 0 1
nDMaterial ContactMaterial2D 1 0.5 1500 0 0
element SimpleContact2D 1 1 2 3 4 1 1e-8 1e-8
timeSeries Linear 1
pattern Plain 1 1 {load 3 2 -20}
recorder Node -precision 16 -file disp.out -node 3 -dof 1 2 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file scalar.out -ele 1 forcescalar
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 20
algorithm Newton
integrator LoadControl 0.5
analysis Static
analyze 2
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    for name, expected in [
        ("disp", [1 / 1500, 0.0, 2 / 1500, 0.0]),
        ("force", [1.0, 10.0, 2.0, 20.0]),
        ("scalar", [10.0, 1.0, 20.0, 2.0]),
    ]:
        values = [float(x) for x in (output / f"{name}.out").read_text().split()]
        assert values == pytest.approx(expected)


@pytest.mark.parametrize(
    ("horizontal", "first", "last", "friction"),
    [
        (
            (2, 3),
            (0.02, 0.03),
            (0.02064516129032254, 0.0309677419354839),
            (0.9677419354838703, 1.451612903225803),
        ),
        ((20, 15), (0.2, 0.15), (0.23999999999896, 0.17999999999922), (8.0, 6.0)),
    ],
)
def test_simple_contact3d_closes_and_reports_two_tangential_forces(
    tmp_path, horizontal, first, last, friction
):
    entry = tmp_path / "simple_contact_3d.tcl"
    entry.write_text(
        """model basic -ndm 3 -ndf 3
node 1 -1 -1 0
node 2 1 -1 0
node 3 1 1 0
node 4 -1 1 0
node 5 0 0 0
node 6 3 0 0
node 7 0 0 0
fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
fix 4 1 1 1
fix 6 0 1 1
fix 7 1 1 1
nDMaterial ContactMaterial3D 1 0.5 1500 0 0
element SimpleContact3D 1 1 2 3 4 5 6 1 1e-8 1e-8
uniaxialMaterial Elastic 2 50
element zeroLength 2 7 5 -mat 2 2 2 -dir 1 2 3
timeSeries Linear 1
pattern Plain 1 1 {load 5 F1 F2 -20}
recorder Node -precision 16 -file disp.out -node 5 -dof 1 2 3 disp
recorder Element -precision 16 -file force.out -ele 1 force
recorder Element -precision 16 -file scalar.out -ele 1 forcescalar
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 20
algorithm Newton
integrator LoadControl 0.5
analysis Static
analyze 2
""".replace("F1", str(horizontal[0])).replace("F2", str(horizontal[1]))
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    for name, expected in [
        ("disp", [*first, -0.2, *last, 0.0]),
        ("force", [0.0, 0.0, 0.0, *friction, 20.0]),
        ("scalar", [0.0, 0.0, 0.0, 20.0, *friction]),
    ]:
        values = [float(x) for x in (output / f"{name}.out").read_text().split()]
        assert values == pytest.approx(expected)


def test_matrix_links_accept_explicit_one_dimensional_orientation(tmp_path):
    entry = tmp_path / "matrix_link_1d.tcl"
    entry.write_text(
        """model basic -ndm 1 -ndf 1
node 1 0
node 2 1
fix 1 1
element linearElasticSpring 1 1 2 -dir 1 -stiff 12 -orient 1 0 0 0 1 0 -damp 2
element inerter 2 1 2 -dir 1 -inertia 3 -orient 1 0 0 0 1 0 -damp 3 -mass 2
timeSeries Linear 1
pattern Plain 1 1 {load 2 6}
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
recorder Element -precision 16 -file spring.out -ele 1 force
recorder Element -precision 16 -file inertia.out -ele 2 force
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 4 0.1
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    for name, expected in [
        ("disp", [0.01408258314493573]),
        ("spring", [-0.1689909977392288, 0.1689909977392288]),
        ("inertia", [-1.306981782962553, 1.306981782962553]),
    ]:
        rows = (output / f"{name}.out").read_text().splitlines()
        assert len(rows) == 4
        assert [float(x) for x in rows[-1].split()] == pytest.approx(expected)


def test_acoustic_fluid_quad_with_radiation_and_free_surface(tmp_path):
    entry = tmp_path / "fluid.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 1
node 1 0 0
node 2 2 0.3
node 3 2.2 1.2
node 4 0.1 1
fix 1 1
fix 4 1
element FSIFluidElement2D 1 1 2 3 4 4 -thickness 1.7
element FSIFluidBoundaryElement2D 2 2 3 5 0.13 9.81 -thickness 1.7
set modes [eigen -fullGenLapack 2]
if {abs([lindex $modes 0] - 3.4183612017147795) > 1e-9 ||
    abs([lindex $modes 1] - 73.89113618074474) > 1e-9} {
    error "unexpected acoustic eigenvalues: $modes"
}
wipeAnalysis
timeSeries Linear 1
pattern Plain 1 1 {load 2 2; load 3 -1}
recorder Node -precision 16 -file pressure.out -node 2 3 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 4 0.1
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = (output / "pressure.out").read_text().splitlines()
    assert len(rows) == 4
    assert list(map(float, rows[-1].split())) == pytest.approx(
        [0.2428425886603711, -0.169124018018203]
    )


def test_fluid_structure_interface_uses_nonsymmetric_coupling_blocks(tmp_path):
    entry = tmp_path / "interface.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 3
node 1 0 0
node 2 2 0
node 3 2 0
fix 1 1 1 1
fix 2 1 0 0
fix 3 1 1 1
mass 2 0 2 3
uniaxialMaterial Elastic 1 12
uniaxialMaterial Elastic 2 7
element zeroLength 1 3 2 -mat 1 2 -dir 2 3
element FSIInterfaceElement2D 2 1 2 1.3 -thickness 0.8
timeSeries Linear 1
pattern Plain 1 1 {load 2 0 5 2}
recorder Node -precision 16 -file values.out -node 2 -dof 2 3 disp
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 4 0.1
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = (output / "values.out").read_text().splitlines()
    assert len(rows) == 4
    assert [float(x) for x in rows[-1].split()] == pytest.approx(
        [0.02584269808117902, 0.01299006524311125]
    )


def test_acoustic_hex_uses_lumped_bulk_modulus_mass(tmp_path):
    entry = tmp_path / "acoustic_hex.tcl"
    entry.write_text(
        """model basic -ndm 3 -ndf 1
node 1 0 0 0
node 2 2 0.1 0
node 3 2.2 1.2 0
node 4 0.1 1 0
node 5 0.2 0.1 1
node 6 2 0.1 1.2
node 7 2.2 1.3 1.1
node 8 0 1.1 1.2
fix 1 1
fix 4 1
fix 5 1
fix 8 1
nDMaterial AcousticMedium 1 120 3 0.4
element AC3D8 1 1 2 3 4 5 6 7 8 1
rayleigh 0.4 0.2 0 0
set modes [eigen -fullGenLapack 4]
set expected {18.8007692938175 59.01091727347704 89.29847525007523 96.995568572662}
foreach actual $modes target $expected {
    if {abs($actual - $target) > 1e-9} {error "unexpected AC3D8 eigenvalues: $modes"}
}
wipeAnalysis
timeSeries Linear 1
pattern Plain 1 1 {load 2 2; load 3 -1; load 6 0.6; load 7 -0.2}
recorder Node -precision 16 -file pressure.out -node 2 3 6 7 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 4 0.1
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = (output / "pressure.out").read_text().splitlines()
    assert len(rows) == 4
    assert list(map(float, rows[-1].split())) == pytest.approx(
        [4.325286387199592, -1.529410592641824, 1.150366114811187, 0.3767283083203619]
    )


def test_spatial_wave_elements_couple_and_absorb_transient_motion(tmp_path):
    entry = tmp_path / "wave_boundary.tcl"
    entry.write_text(
        """model basic -ndm 3 -ndf 3
node 1 0 0 0
node 2 2 0 0
node 3 2 1 0
node 4 0 1 0
node 5 0 0 0 -ndf 1
node 6 2 0 0 -ndf 1
node 7 2 1 0 -ndf 1
node 8 0 1 0 -ndf 1
node 9 2 1 0
node 10 0 0 1 -ndf 1
node 11 2 0 1 -ndf 1
node 12 2 1 1 -ndf 1
node 13 0 1 1 -ndf 1
fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 0
fix 4 1 1 1
fix 5 1
fix 6 1
fix 8 1
fix 9 1 1 1
fix 10 1
fix 11 1
fix 12 1
fix 13 1
mass 3 0 0 2
uniaxialMaterial Elastic 1 12
element zeroLength 1 9 3 -mat 1 -dir 3
nDMaterial AcousticMedium 3 120 3
element AC3D8 2 5 6 7 8 10 11 12 13 3
element ASI3D8 3 1 2 3 4 5 6 7 8
element AV3D4 4 5 6 7 8 3
element VS3D4 5 1 2 3 4 100 40 2 8 1.2 0.65
timeSeries Linear 1
pattern Plain 1 1 {load 3 0 0 5; load 7 2}
recorder Node -precision 16 -file motion.out -node 3 -dof 3 disp
recorder Node -precision 16 -file pressure.out -node 7 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 10
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 4 0.1
"""
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    for name, expected in [
        ("motion", 0.01365015106515027),
        ("pressure", 4.09036976966108),
    ]:
        rows = (output / f"{name}.out").read_text().splitlines()
        assert len(rows) == 4
        assert float(rows[-1]) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("kind", "force", "beta"),
    [
        ("Truss2", [-21, -15, -9.6, -5.4], [0.6, 0.5, 0.4, 0.3]),
        (
            "CorotTruss2",
            [-21.0, -13.13362661010295, -7.2, -5.4],
            [0.5844086136859044, 0.4377875536700986, 0.3, 0.3],
        ),
    ],
)
def test_truss2_concrete_beta_uses_auxiliary_chord_strain(tmp_path, kind, force, beta):
    entry = tmp_path / "truss_auxiliary.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 1 0
node 3 0 0
node 4 0 1
node 5 2 0
node 6 3 0
fix 1 1 1
fix 2 0 1
fix 3 1 1
fix 5 1 1
fix 6 0 1
uniaxialMaterial ConcretewBeta 1 -30 -.002 -18 -.004 -7 -.009 3.0 1.2 .001 0.2 .006 -beta .65 .001 .3 .008 -lambda .42 -alpha .7 -E 27000
uniaxialMaterial Elastic 2 100
element TRUSS_CMD 1 1 2 3 4 1 1
element truss 2 5 6 1 2
timeSeries Linear 1
pattern Plain 1 1 {
    sp 2 1 -0.004
    sp 4 1 0.1
    sp 4 2 0.008
    load 6 1 0
}
recorder Element -precision 16 -file force.out -ele 1 axialForce
recorder Element -precision 16 -file beta.out -ele 1 material beta
constraints Transformation
numberer Plain
system BandGeneral
test NormDispIncr 1e-10 15
algorithm Newton
integrator LoadControl 0.25
analysis Static
analyze 4
""".replace("TRUSS_CMD", kind)
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    assert [
        float(x) for x in (output / "force.out").read_text().split()
    ] == pytest.approx(force)
    assert [
        float(x) for x in (output / "beta.out").read_text().split()
    ] == pytest.approx(beta)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (
            "Truss2",
            [
                -0.0004705882352941177,
                -0.00271280276816609,
                -0.008081416649704866,
                -0.0171955795548425,
            ],
        ),
        ("CorotTruss2", [0.0, 0.0, 0.0, 0.0]),
    ],
)
def test_truss2_variants_follow_distinct_uniform_excitation_mass_rules(
    tmp_path, kind, expected
):
    entry = tmp_path / "truss_excitation.tcl"
    entry.write_text(
        """model basic -ndm 2 -ndf 2
node 1 0 0
node 2 2 0
node 3 0 0
node 4 0 1
fix 1 1 1
fix 2 0 1
fix 3 1 1
fix 4 1 1
uniaxialMaterial Elastic 1 100
element TRUSS_CMD 1 1 2 3 4 1 1 -rho 2
timeSeries Linear 1 -factor 2
pattern UniformExcitation 1 1 -accel 1
recorder Node -precision 16 -file disp.out -node 2 -dof 1 disp
constraints Plain
numberer Plain
system BandGeneral
test NormDispIncr 1e-12 12
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
analyze 4 .10
""".replace("TRUSS_CMD", kind)
    )
    output = tmp_path / "out"
    subprocess.run(
        [find_solver(ROOT), "--input-tcl", entry, "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    assert [
        float(x) for x in (output / "disp.out").read_text().split()
    ] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("algorithm", "ties", "update_density", "expected"),
    [
        ("Linear", "", False, -1.778631905125892e-5),
        ("Newton", "", False, -1.778631905125892e-5),
        (
            "Newton",
            "foreach n {6 7 8} {equalDOF 5 $n 1 2 3}",
            False,
            -1.772891566265061e-5,
        ),
        (
            "Newton",
            "foreach n {6 7 8} {equalDOF 5 $n 1 2 3}",
            True,
            -1.772891566265061e-5,
        ),
    ],
)
def test_stdbrick_uniform_excitation_includes_restrained_mass_columns(
    tmp_path, algorithm, ties, update_density, expected
):
    entry = tmp_path / "brick_excitation.tcl"
    material = (
        "PressureDependentElastic3D 1 10000 0.25 0 0 100 10"
        if update_density
        else "ElasticIsotropic 1 10000 0.25 2"
    )
    entry.write_text(
        f"""model BasicBuilder -ndm 3 -ndf 3
nDMaterial {material}
node 1 0 0 0
node 2 1 0 0
node 3 1 1 0
node 4 0 1 0
node 5 0 0 1
node 6 1 0 1
node 7 1 1 1
node 8 0 1 1
fix 1 1 1 1
fix 2 1 1 1
fix 3 1 1 1
fix 4 1 1 1
element stdBrick 1 1 2 3 4 5 6 7 8 1
{ties}
timeSeries Path 1 -dt 0.0025 -values {{0 0.1 0.2 0.3}} -factor 9.81
pattern UniformExcitation 2 1 -accel 1
constraints Transformation
numberer RCM
system UmfPack
test NormDispIncr 1e-4 30
algorithm {algorithm}
integrator Newmark 0.5 0.25
analysis Transient
recorder Node -precision 16 -file rx.out -node 1 5 6 -dof 1 reaction
recorder Element -precision 16 -file el.out -ele 1 forces
{"setParameter -value 2 -ele 1 rho" if update_density else ""}
analyze 1 0.005
reactions
puts "X [nodeDisp 5 1] [eleForce 1 1] [eleForce 1 13] [nodeReaction 1 1] [nodeReaction 5 1] [nodeReaction 6 1]"
"""
    )
    output = tmp_path / "out"
    result = subprocess.run(
        [find_solver(ROOT), "--interactive-tcl", entry, "--output", output],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    # OpenSees 3.8.0 multiplies the full brick mass by the base acceleration.
    base, top = (
        (0.5082289156626504, 0.4727710843373492)
        if ties
        else (0.506698158633095, 0.4743018413669047)
    )
    values = [float(x) for x in result.stdout.split("X ")[-1].split()]
    assert values == pytest.approx([expected, base, top, base, top, top])
    reactions = [float(x) for x in (output / "rx.out").read_text().split()]
    forces = [float(x) for x in (output / "el.out").read_text().split()]
    assert reactions == pytest.approx([base, top, top])
    assert [forces[0], forces[12]] == pytest.approx([base, top])
