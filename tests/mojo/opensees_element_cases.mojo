from std.testing import TestSuite, assert_equal, assert_true

from frontends.opensees.session import OpenSeesSession
from opensees_builder_helpers import ModelCommands, run_session
from strut_io import CaseSourceInfo


def test_elastic_beam_transforms_and_mass() raises:
    # OPS_LinearCrdTransf2d and ElasticBeam2d: planar orientation is implicit,
    # and the mass starts at zero with lumped mass unless -cMass is supplied.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 2 -ndf 3",
        "node 1 0 0",
        "node 2 3 1",
        "geomTransf Linear 1",
        "geomTransf PDelta 2",
        "element elasticBeamColumn 11 1 2 8 30000 24 1",
        "element elasticBeamColumn 12 1 2 8 30000 24 2 -mass 2.5 -cMass",
    ]:
        _ = model.run_words(line)
    ref elements = model.builder.input.elements
    assert_equal(len(elements), 2)
    assert_equal(elements[0].type, "elasticBeamColumn2d")
    assert_equal(elements[0].geom_transf, "Linear")
    assert_equal(elements[0].has_geom_vecxz, False)
    assert_equal(elements[0].rho, 0.0)
    assert_equal(elements[0].use_cmass, False)
    assert_equal(elements[1].geom_transf, "PDelta")
    assert_equal(elements[1].rho, 2.5)
    assert_equal(elements[1].use_cmass, True)

    # OPS_LinearCrdTransf3d reads the three components of vecxz. Using a
    # section tag is a distinct ElasticBeam3d form.
    var spatial = ModelCommands()
    for line in [
        "model basic -ndm 3 -ndf 6",
        "node 1 0 0 0",
        "node 2 3 0 0",
        "section Elastic 7 30000 8 24 15 11000 6",
        "geomTransf Linear 4 0 1 2",
        "element elasticBeamColumn 9 1 2 7 4",
    ]:
        _ = spatial.run_words(line)
    assert_equal(len(spatial.builder.input.elements), 1)
    ref beam = spatial.builder.input.elements[0]
    assert_equal(beam.type, "elasticBeamColumn3d")
    assert_equal(beam.section, 7)
    assert_true(beam.has_geom_vecxz)
    assert_equal(beam.geom_vecxz_1, 0.0)
    assert_equal(beam.geom_vecxz_2, 1.0)
    assert_equal(beam.geom_vecxz_3, 2.0)


def test_tcl_newto_cotes_integration_alias() raises:
    # TclModelBuilder registers NewtoCotes. The tagged mixed-beam fixture
    # uses that spelling and five uniform section points.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 2 -ndf 3",
        "node 1 0 0",
        "node 2 3 1",
        "geomTransf PDelta 1",
        "section Elastic 3 29000 12 400",
        "beamIntegration NewtoCotes 9 3 5",
        "element mixedBeamColumn 1 1 2 1 9",
    ]:
        _ = model.run_words(line)
    assert_equal(len(model.builder.input.elements), 1)
    ref beam = model.builder.input.elements[0]
    assert_equal(beam.integration, "NewtonCotes")
    assert_equal(beam.num_int_pts, 5)
    assert_equal(beam.geom_transf, "PDelta")


def test_beam_integration_user_defined_points() raises:
    # OPS_UserDefinedBeamIntegration reads the section tags, then locations,
    # then weights as separate groups. A mixed beam keeps all three.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 2 -ndf 3",
        "node 1 0 0",
        "node 2 3 1",
        "geomTransf Linear 1",
        "section Elastic 3 29000 12 400",
        "section Elastic 4 30000 16 500",
        "beamIntegration UserDefined 9 2 3 4 0.125 0.75 0.375 0.625",
        "element mixedBeamColumn 1 1 2 1 9 -doRayleigh 0 -geomNonlinear",
    ]:
        _ = model.run_words(line)
    ref input = model.builder.input
    assert_equal(len(input.elements), 1)
    ref beam = input.elements[0]
    assert_equal(beam.num_int_pts, 2)
    assert_equal(beam.do_rayleigh, False)
    assert_equal(len(input.sections), 3)
    ref section = input.sections[2]
    assert_equal(beam.section, section.id)
    assert_equal(section.mixed_point_count, 2)
    assert_equal(section.mixed_sections[0], 3)
    assert_equal(section.mixed_sections[1], 4)
    assert_true(section.mixed_geom_nonlinear)
    assert_equal(section.mixed_quadrature.locations[0], 0.125)
    assert_equal(section.mixed_quadrature.locations[1], 0.75)
    assert_equal(section.mixed_quadrature.weights[0], 0.375)
    assert_equal(section.mixed_quadrature.weights[1], 0.625)


def test_elastic_force_beam_ignores_consistent_mass() raises:
    # ElasticForceBeamColumn2d accepts -cmass but its factory only reads
    # -mass, as used together in elem_elastic_force_beam_column_mass.tcl.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 2 -ndf 3",
        "node 1 0 0",
        "node 2 2.4 1",
        "geomTransf Linear 1",
        "section Elastic 1 30000 0.38 0.021 4500 0.316",
        "element elasticForceBeamColumn 1 1 2 2 1 1 -mass 2.1 -cmass",
    ]:
        _ = model.run_words(line)
    assert_equal(len(model.builder.input.elements), 1)
    ref beam = model.builder.input.elements[0]
    assert_equal(beam.rho, 2.1)
    assert_equal(beam.use_cmass, False)


def test_force_beam_cbdi_dimension_selects_formulation() raises:
    # TclForceBeamColumnCommand creates CBDI in 2D and regular forceBeamColumn
    # in 3D. Only the planar branch records CBDI iteration settings.
    var planar = ModelCommands()
    for line in [
        "model basic -ndm 2 -ndf 3",
        "node 1 0 0",
        "node 2 0 180",
        "geomTransf Corotational 1",
        "section Elastic 1 29000 12 400",
        "element forceBeamColumnCBDI 1 1 2 5 1 1 -iter 30 1e-15",
    ]:
        _ = planar.run_words(line)
    assert_equal(len(planar.builder.input.elements), 1)
    ref planar_beam = planar.builder.input.elements[0]
    assert_equal(planar_beam.type, "forceBeamColumn2d")
    assert_equal(planar_beam.cbdi.max_iters, 30)
    assert_equal(planar_beam.cbdi.tolerance, 1.0e-15)
    assert_equal(planar_beam.integration, "Lobatto")

    var spatial = ModelCommands()
    for line in [
        "model basic -ndm 3 -ndf 6",
        "node 1 0 0 0",
        "node 2 0 3 0",
        "geomTransf Corotational 1 0 0 1",
        "section Elastic 1 29000 12 400 200 11000 8",
        "element forceBeamColumnCBDI 1 1 2 5 1 1 -iter 30 1e-15",
    ]:
        _ = spatial.run_words(line)
    assert_equal(len(spatial.builder.input.elements), 1)
    ref spatial_beam = spatial.builder.input.elements[0]
    assert_equal(spatial_beam.type, "forceBeamColumn3d")
    assert_equal(spatial_beam.cbdi.max_iters, 0)
    assert_equal(spatial_beam.num_int_pts, 5)


def test_ssp_quad_up_optional_groups() raises:
    # OPS_SSPquadUP reads exactly two or six trailing arguments and leaves
    # the initialized zeros alone for every other optional count.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 2 -ndf 3",
        "node 1 0 0",
        "node 2 1 0",
        "node 3 1.1 1",
        "node 4 0 1",
        "nDMaterial ElasticIsotropic 1 30000 0.25 1.8",
        "element SSPquadUP 1 1 2 3 4 1 1 2e5 1 0.001 0.002 0.7 1e-5",
        "element SSPquadUP 2 1 2 3 4 1 1 2e5 1 0.001 0.002 0.7 1e-5 unused",
        "element SSPquadUP 3 1 2 3 4 1 1 2e5 1 0.001 0.002 0.7 1e-5 0.5 -9.81",
        "element SSPquadUP 4 1 2 3 4 1 1 2e5 1 0.001 0.002 0.7 1e-5 0.5 -9.81 3 4 5 6",
    ]:
        _ = model.run_words(line)
    ref elements = model.builder.input.elements
    assert_equal(len(elements), 4)
    for i in range(4):
        ref quad = elements[i]
        assert_equal(quad.up_bulk, 200000.0)
        assert_equal(quad.up_perm_y, 0.002)
        assert_equal(quad.quad_body_x, 0.0 if i < 2 else 0.5)
        assert_equal(quad.quad_body_y, 0.0 if i < 2 else -9.81)
        if i < 3:
            for side in range(4):
                assert_equal(quad.up_side_pressure[side], 0.0)
    # Case input stores lower, right, upper, left rather than the factory order.
    ref pressures = elements[3].up_side_pressure
    assert_equal(pressures[0], 4.0)
    assert_equal(pressures[1], 6.0)
    assert_equal(pressures[2], 3.0)
    assert_equal(pressures[3], 5.0)


def test_joint2d_short_damage_is_dropped() raises:
    # Joint2D.cpp shadows the short-form panel damage pointer. The long
    # syntax in elem_joint2d_hysteretic_energy.tcl retains its damage tags.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 2 -ndf 3",
        "node 1 0 -0.8",
        "node 2 0.5 0",
        "node 3 0 0.8",
        "node 4 -0.5 0",
        "uniaxialMaterial Steel01 1 2.5 200 0.48",
        "uniaxialMaterial Steel01 2 0.2 40 0.49",
        "damageModel NormalizedPeak 20 0.10 -0.10 deformation",
        "damageModel HystereticEnergy 21 30 1",
        "element Joint2D 1 1 2 3 4 90 1 0 -damage 20",
        "element Joint2D 2 1 2 3 4 91 0 0 2 0 1 0 -damage 0 0 21 0 21",
    ]:
        _ = model.run_words(line)
    ref elements = model.builder.input.elements
    assert_equal(len(elements), 2)
    assert_equal(elements[0].joint_center, 90)
    assert_equal(elements[0].joint_materials[4], 1)
    assert_equal(len(elements[0].joint_damage), 0)
    assert_equal(elements[1].joint_center, 91)
    assert_equal(elements[1].joint_materials[2], 2)
    assert_equal(len(elements[1].joint_damage), 5)
    assert_true(Bool(elements[1].joint_damage[2]))
    assert_true(Bool(elements[1].joint_damage[4]))
    ref panel = elements[1].joint_damage[4].value()
    assert_equal(panel.model, "HystereticEnergy")
    assert_equal(len(panel.parameters), 2)
    assert_equal(panel.parameters[0], 30.0)
    assert_equal(panel.parameters[1], 1.0)


def test_contact_3d_origins_and_planar_implex_orientation() raises:
    # OPS_ZeroLengthContact3D reads the optional origin only in radial mode.
    var spatial = ModelCommands()
    for line in [
        "model basic -ndm 3 -ndf 3",
        "node 1 3 1 0",
        "node 2 3 1 0",
        "element zeroLengthContact3D 1 2 1 10000 4000 0.35 2 3",
        "element zeroLengthContact3D 2 2 1 10000 4000 0.35 2 0 1 2",
    ]:
        _ = spatial.run_words(line)
    ref contacts = spatial.builder.input.elements
    assert_equal(len(contacts), 2)
    assert_equal(contacts[0].contact_direction, 3)
    assert_equal(contacts[0].contact_cohesion, 2.0)
    assert_equal(contacts[0].contact_origin_x, 0.0)
    assert_equal(contacts[0].contact_origin_y, 0.0)
    assert_equal(contacts[1].contact_direction, 0)
    assert_equal(contacts[1].contact_origin_x, 1.0)
    assert_equal(contacts[1].contact_origin_y, 2.0)

    # OPS_ZeroLengthContactASDimplex requests three components in 2D as well.
    var planar = ModelCommands()
    for line in [
        "model basic -ndm 2 -ndf 2",
        "node 1 0 0",
        "node 2 0 0",
        "element zeroLengthContactASDimplex 1 1 2 10000 4000 0.35 -orient 0 1 0 -intType 1",
    ]:
        _ = planar.run_words(line)
    assert_equal(len(planar.builder.input.elements), 1)
    ref contact = planar.builder.input.elements[0]
    assert_equal(contact.contact_normal_stiffness, 10000.0)
    assert_equal(contact.contact_tangential_stiffness, 4000.0)
    assert_equal(contact.contact_friction_ratio, 0.35)
    assert_equal(contact.contact_normal_x, 0.0)
    assert_equal(contact.contact_normal_y, 1.0)
    assert_equal(contact.contact_normal_z, 0.0)
    assert_true(contact.contact_implex)


def test_planar_single_fp_bearing_defaults_to_zero_shear_distance() raises:
    # SingleFPSimple2d initializes shearDist to zero. The nondefault form
    # is rejected by Strut, so use the omission in elem_single_fp_2d.tcl.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 2 -ndf 3",
        "node 1 0 0",
        "node 2 0 0.55",
        "uniaxialMaterial Elastic 1 40000",
        "uniaxialMaterial Elastic 2 7000",
        "frictionModel Coulomb 1 0.065",
        "element singleFPBearing 1 1 2 1 2.6 1700 -P 1 -Mz 2",
    ]:
        _ = model.run_words(line)
    assert_equal(len(model.builder.input.elements), 1)
    ref bearing = model.builder.input.elements[0]
    assert_equal(bearing.shear_dist_1, 0.0)
    assert_equal(bearing.bearing.radius, 2.6)
    assert_equal(bearing.bearing.stiffness, 1700.0)
    assert_equal(bearing.bearing.iterations, 25)
    assert_equal(bearing.bearing.tolerance, 1.0e-12)


def test_pml_3d_alias_and_zero_center_box() raises:
    # TclElementCommand selects OPS_PML3DVISCOUS for both names in 3D.
    # It passes the zero center to the Box classifier even with nodes
    # above and to the right of the box.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 3 -ndf 9",
        "node 1 11 11 11",
        "node 2 12 11 11",
        "node 3 12 12 11",
        "node 4 11 12 11",
        "node 5 11 11 12",
        "node 6 12 11 12",
        "node 7 12 12 12",
        "node 8 11 12 12",
        "nDMaterial ElasticIsotropic 2 30000 0.25 1.8",
        "element PML 1 1 2 3 4 5 6 7 8 2 1 General 0 0 -1 1 1 -1 -alphabeta 0.5 6",
        "element PMLVISCOUS 2 1 2 3 4 5 6 7 8 2 1 Box 4 5 6 2 4 2",
    ]:
        _ = model.run_words(line)
    ref elements = model.builder.input.elements
    assert_equal(len(elements), 2)
    assert_equal(elements[0].type, "PML3DVISCOUS")
    assert_equal(elements[1].type, "PML3DVISCOUS")
    assert_true(Bool(elements[0].pml_3d_properties))
    assert_true(Bool(elements[1].pml_3d_properties))
    ref general = elements[0].pml_3d_properties.value()
    assert_true(general.explicit_stretch)
    assert_equal(general.alpha, 0.5)
    assert_equal(general.beta, 6.0)
    ref box = elements[1].pml_3d_properties.value()
    assert_equal(box.exponent, 2.0)
    assert_equal(box.reflection, 1.0e-8)
    assert_equal(box.history[1], 0.25)
    assert_equal(box.history[2], 0.5)
    assert_equal(box.explicit_stretch, False)
    assert_equal(box.reference[0], 3.0)
    assert_equal(box.reference[1], 3.0)
    assert_equal(box.reference[2], 4.0)
    for axis in range(3):
        assert_equal(box.normal[axis], -1.0)


def test_lysmer_triangle_defaults_and_velocity_load_noop() raises:
    # OPS_LysmerTriangle defaults to length 0 and damping stage 0. The
    # pinned Tcl velocity load leaves the pattern unchanged.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 3 -ndf 3",
        "node 1 0 0 0",
        "node 2 1 0 0",
        "node 3 1 1 0",
        "element LysmerTriangle 1 1 2 3 0.2 40 20",
        "element LysmerTriangle 2 1 2 3 0.2 40 20 1 2",
        "timeSeries Linear 1",
        "pattern Plain 1 1",
        "eleLoad -ele 2 -type -LysmerVelocityLoader 1",
    ]:
        _ = model.run_words(line)
    ref elements = model.builder.input.elements
    assert_equal(len(elements), 2)
    assert_equal(elements[0].lysmer_triangle.value().density, 0.2)
    assert_equal(elements[0].lysmer_triangle.value().length, 0.0)
    assert_equal(elements[0].lysmer_triangle.value().stage, 0)
    assert_equal(elements[1].lysmer_triangle.value().length, 1.0)
    assert_equal(elements[1].lysmer_triangle.value().stage, 2)
    assert_equal(len(model.builder.input.element_loads), 0)


def test_session_fiber_section_truss() raises:
    # OPS_TrussSectionElement uses the section's axial response. Two fibers
    # of the same material contribute their combined area to that response.
    var session = OpenSeesSession(CaseSourceInfo(), ".", live=False)
    for line in [
        "model basic -ndm 2 -ndf 2",
        "node 1 0 0",
        "node 2 3 0",
        "uniaxialMaterial Elastic 1 200",
        "section Fiber 2",
        "fiber -0.5 0 2 1",
        "fiber 0.5 0 2 1",
        "element truss 3 1 2 2",
    ]:
        _ = run_session(session, line)
    assert_equal(len(session.builder.input.elements), 1)
    ref truss = session.builder.input.elements[0]
    assert_equal(truss.type, "truss")
    assert_equal(truss.material, 1)
    assert_equal(truss.area, 4.0)


def test_timoshenko_beam_3d_uses_factory_inertia_order() raises:
    # ElasticTimoshenkoBeam3d's constructor takes Iy then Iz, although
    # the factory diagnostic lists them in the reverse order.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 3 -ndf 6",
        "node 1 0 0 0",
        "node 2 3 1 0.5",
        "geomTransf Linear 1 0 0 1",
        (
            "element ElasticTimoshenkoBeam 1 1 2 30000 4500 0.38 0.011 0.014 0.021 0.12 0.16 1"
            " -geomNonlinear"
        ),
    ]:
        _ = model.run_words(line)
    assert_equal(len(model.builder.input.elements), 1)
    assert_equal(len(model.builder.input.sections), 1)
    ref beam = model.builder.input.elements[0]
    ref section = model.builder.input.sections[0]
    assert_equal(beam.section, section.id)
    assert_true(section.timoshenko)
    assert_true(section.timoshenko_geom_nonlinear)
    assert_equal(section.Iy, 0.014)
    assert_equal(section.Iz, 0.021)
    assert_equal(section.shear_rigidity_y, 540.0)
    assert_equal(section.shear_rigidity_z, 720.0)


def test_six_node_triangle_load_forms() raises:
    # OPS_SixNodeTri initializes pressure, density, and body loads to
    # zero. The full optional group follows the order used by elem_tri6n_cyclic.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 2 -ndf 2",
        "node 1 0 0",
        "node 2 1 0",
        "node 3 0.2 1",
        "node 4 0.5 0",
        "node 5 0.62 0.52",
        "node 6 0.08 0.52",
        "nDMaterial ElasticIsotropic 1 30000 0.25 1.8",
        "element tri6n 1 1 2 3 4 5 6 0.7 PlaneStrain 1",
        "element tri6n 2 1 2 3 4 5 6 0.7 PlaneStrain 1 0.35 2.4 0 -4",
    ]:
        _ = model.run_words(line)
    ref elements = model.builder.input.elements
    assert_equal(len(elements), 2)
    assert_equal(elements[0].node_count, 6)
    assert_equal(elements[0].thickness, 0.7)
    assert_equal(elements[0].quad_pressure, 0.0)
    assert_equal(elements[0].quad_density, 0.0)
    assert_equal(elements[0].quad_body_y, 0.0)
    assert_equal(elements[1].quad_pressure, 0.35)
    assert_equal(elements[1].quad_density, 2.4)
    assert_equal(elements[1].quad_body_y, -4.0)


def test_catenary_cable_preserves_mass_request() raises:
    # The factory stores massType. The lumped fallback for massType 1
    # occurs during mass assembly, after the model is built.
    var model = ModelCommands()
    for line in [
        "model basic -ndm 3 -ndf 3",
        "node 1 0 0 0",
        "node 2 25 0 0",
        "element CatenaryCable 1 1 2 -0.15 2e7 0.02 27.5 1.2e-5 35 0.015 1e-9 20 0",
        "element CatenaryCable 2 1 2 -0.15 2e7 0.02 27.5 1.2e-5 35 0.015 1e-9 20 1",
    ]:
        _ = model.run_words(line)
    ref elements = model.builder.input.elements
    assert_equal(len(elements), 2)
    assert_equal(elements[0].cable.mass_type, 0)
    assert_equal(elements[1].cable.mass_type, 1)
    assert_equal(elements[1].cable.length, 27.5)
    assert_equal(elements[1].cable.density, 0.015)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
