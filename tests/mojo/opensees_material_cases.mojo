from std.testing import TestSuite, assert_equal, assert_true

from opensees_builder_helpers import ModelCommands


def test_uniaxial_elastic_forms() raises:
    # ElasticMaterial.cpp and ElasticPPMaterial.cpp supply symmetric defaults.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("uniaxialMaterial Elastic 1 180")
    _ = model.run_words("uniaxialMaterial Elastic 2 190 0.25 140")
    _ = model.run_words("uniaxialMaterial ElasticPP 3 200 0.02")
    _ = model.run_words("uniaxialMaterial ElasticPP 4 210 0.03 -0.015 0.001")
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 4)
    assert_equal(materials[0].E, 180.0)
    assert_equal(materials[0].viscous_coefficient, 0.0)
    assert_equal(materials[0].elastic_negative_modulus.or_else(materials[0].E), 180.0)
    assert_equal(materials[1].viscous_coefficient, 0.25)
    assert_equal(materials[1].elastic_negative_modulus.value(), 140.0)
    ref symmetric = materials[2].direct_uniaxial_def
    assert_equal(symmetric.p0, 200.0)
    assert_equal(symmetric.p1, 0.02)
    assert_equal(symmetric.p2, -0.02)
    assert_equal(symmetric.p3, 0.0)
    ref asymmetric = materials[3].direct_uniaxial_def
    assert_equal(asymmetric.p1, 0.03)
    assert_equal(asymmetric.p2, -0.015)
    assert_equal(asymmetric.p3, 0.001)


def test_uniaxial_steel_and_concrete_forms() raises:
    # Steel01.cpp, Steel02.cpp and Concrete02.cpp describe the positional groups.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("uniaxialMaterial Steel01 1 45 18000 0.02")
    _ = model.run_words("uniaxialMaterial Steel01 2 45 18000 0.02 0.1 2 0.3 4")
    _ = model.run_words("uniaxialMaterial Steel02 3 45 18000 0.02")
    _ = model.run_words("uniaxialMaterial Steel02 4 45 18000 0.02 21 0.9 0.2")
    _ = model.run_words("uniaxialMaterial Steel02 5 45 18000 0.02 21 0.9 0.2 0.1 2 0.3 4 3")
    _ = model.run_words("uniaxialMaterial Concrete01 6 -40 -0.002 -8 -0.006")
    _ = model.run_words("uniaxialMaterial Concrete02 7 -40 -0.002 -8 -0.006 0.1 4 160")
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 7)
    assert_equal(materials[0].Fy, 45.0)
    assert_equal(materials[0].E0, 18000.0)
    assert_equal(materials[0].b, 0.02)
    assert_equal(materials[0].has_a1, False)
    assert_equal(materials[1].has_a1, True)
    assert_equal(materials[1].a1, 0.1)
    assert_equal(materials[1].a2, 2.0)
    assert_equal(materials[1].a3, 0.3)
    assert_equal(materials[1].a4, 4.0)
    assert_equal(materials[2].has_r0, False)
    assert_equal(materials[3].has_r0, True)
    assert_equal(materials[3].R0, 21.0)
    assert_equal(materials[3].cR1, 0.9)
    assert_equal(materials[3].cR2, 0.2)
    assert_equal(materials[3].has_a1, False)
    assert_equal(materials[3].has_siginit, False)
    assert_equal(materials[4].a4, 4.0)
    assert_equal(materials[4].has_siginit, True)
    assert_equal(materials[4].sigInit, 3.0)
    assert_equal(materials[5].fpc, -40.0)
    assert_equal(materials[5].epsc0, -0.002)
    assert_equal(materials[5].fpcu, -8.0)
    assert_equal(materials[5].epscu, -0.006)
    assert_equal(materials[6].rat, 0.1)
    assert_equal(materials[6].ft, 4.0)
    assert_equal(materials[6].Ets, 160.0)


def test_uniaxial_wrappers_and_composites() raises:
    # ParallelMaterial.cpp, SeriesMaterial.cpp and FatigueMaterial.cpp.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("uniaxialMaterial Elastic 1 100")
    _ = model.run_words("uniaxialMaterial Elastic 2 200")
    _ = model.run_words("uniaxialMaterial Parallel 3 2 1 -factors 0.25 0.75")
    _ = model.run_words("uniaxialMaterial Parallel 4 1 2")
    _ = model.run_words("uniaxialMaterial Series 5 1 2 -iter 8 1e-8")
    _ = model.run_words("uniaxialMaterial Series 6 2 1")
    _ = model.run_words("uniaxialMaterial MinMax 7 1 -max 0.03 -min -0.02")
    _ = model.run_words("uniaxialMaterial Fatigue 8 2")
    _ = model.run_words("uniaxialMaterial Fatigue 9 2 -E0 0.21 -m -0.5 -Dmax 0.9")
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 9)
    ref weighted = materials[2].parallel_components.value()
    assert_equal(len(weighted), 2)
    assert_equal(weighted[0].material, 2)
    assert_equal(weighted[0].factor, 0.25)
    assert_equal(weighted[1].material, 1)
    assert_equal(weighted[1].factor, 0.75)
    ref unweighted = materials[3].parallel_components.value()
    assert_equal(len(unweighted), 2)
    assert_equal(unweighted[0].factor, 1.0)
    assert_equal(unweighted[1].factor, 1.0)
    assert_equal(materials[4].series_iterations, 8)
    assert_equal(materials[4].series_tolerance, 1e-8)
    assert_equal(materials[5].series_iterations, 1)
    assert_equal(materials[5].series_tolerance, 1e-10)
    assert_equal(materials[6].base_material, 1)
    assert_equal(materials[6].strain_min, -0.02)
    assert_equal(materials[6].strain_max, 0.03)
    assert_equal(materials[7].E0, 0.191)
    assert_equal(materials[7].fatigue_slope, -0.458)
    assert_equal(materials[7].fatigue_dmax, 1.0)
    assert_equal(materials[8].E0, 0.21)
    assert_equal(materials[8].fatigue_slope, -0.5)
    assert_equal(materials[8].fatigue_dmax, 0.9)


def test_uniaxial_damper_optional_arguments() raises:
    # ViscousDamper.cpp sets the default gap, method, tolerances and step halvings.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("uniaxialMaterial ViscousDamper 1 240 32 0.5")
    _ = model.run_words("uniaxialMaterial ViscousDamper 2 240 32 0.5 0.1")
    _ = model.run_words("uniaxialMaterial ViscousDamper 3 240 32 0.5 0.1 2 1e-5 1e-9 12")
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 3)
    assert_equal(materials[0].K, 240.0)
    assert_equal(materials[0].C, 32.0)
    assert_equal(materials[0].alpha, 0.5)
    assert_equal(materials[0].LGap, 0.0)
    assert_equal(materials[0].NM, 1.0)
    assert_equal(materials[0].RelTol, 1e-6)
    assert_equal(materials[0].AbsTol, 1e-10)
    assert_equal(materials[0].MaxHalf, 15.0)
    assert_equal(materials[1].LGap, 0.1)
    assert_equal(materials[1].NM, 1.0)
    assert_equal(materials[2].LGap, 0.1)
    assert_equal(materials[2].NM, 2.0)
    assert_equal(materials[2].RelTol, 1e-5)
    assert_equal(materials[2].AbsTol, 1e-9)
    assert_equal(materials[2].MaxHalf, 12.0)


def test_nd_elastic_j2_and_plate_wrappers() raises:
    # ElasticIsotropicMaterial.cpp and J2Plasticity.cpp default rho and eta to zero.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 3 -ndf 6")
    _ = model.run_words("nDMaterial ElasticIsotropic 1 30000 0.25")
    _ = model.run_words("nDMaterial ElasticIsotropic 2 32000 0.3 2.5")
    _ = model.run_words("nDMaterial J2Plasticity 3 24000 13000 40 70 5 210")
    _ = model.run_words("nDMaterial J2Plasticity 4 24000 13000 40 70 5 210 0.025")
    _ = model.run_words("nDMaterial PlaneStress 5 2")
    _ = model.run_words("nDMaterial PlateFromPlaneStress 6 5 4500")
    _ = model.run_words("uniaxialMaterial Steel01 7 40 18000 0.01")
    _ = model.run_words("nDMaterial PlateRebar 8 7 90")
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 8)
    assert_equal(materials[0].E, 30000.0)
    assert_equal(materials[0].nu, 0.25)
    assert_equal(materials[0].rho, 0.0)
    assert_equal(materials[1].rho, 2.5)
    assert_equal(materials[2].K, 24000.0)
    assert_equal(materials[2].j2.value().eta, 0.0)
    assert_equal(materials[3].j2.value().eta, 0.025)
    assert_equal(materials[4].base_material, 2)
    assert_equal(materials[5].base_material, 5)
    assert_equal(materials[5].gmod, 4500.0)
    assert_equal(materials[7].base_material, 7)
    assert_equal(materials[7].angle, 90.0)


def test_fluid_solid_porous_shared_atmospheric_pressure() raises:
    # FluidSolidPorousMaterial.cpp stores the last wrapper's pressure in a static.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("nDMaterial PressureIndependMultiYield 1 2 1.8 40000 120000 35 0.1")
    _ = model.run_words("nDMaterial FluidSolidPorous 2 2 1 40000")
    assert_equal(model.builder.input.materials[1].porous_atmospheric, 101.0)
    _ = model.run_words("nDMaterial FluidSolidPorous 3 2 1 45000 120")
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 3)
    assert_equal(materials[1].base_material, 1)
    assert_equal(materials[1].porous_bulk, 40000.0)
    assert_equal(materials[1].porous_atmospheric, 120.0)
    assert_equal(materials[2].porous_bulk, 45000.0)
    assert_equal(materials[2].porous_atmospheric, 120.0)


def test_multi_yield_surface_clay_defaults() raises:
    # MultiYieldSurfaceClay.cpp reads only the required inputs.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("nDMaterial MultiYieldSurfaceClay 1 2 1.8 40000 120000 35 0.1")
    _ = model.run_words("nDMaterial MultiYieldSurfaceClay 2 2 1.8 40000 120000 35 0.1 0 100 0 20")
    ref definitions = model.builder.input.pimy_definitions
    assert_equal(len(definitions), 2)
    for i in range(2):
        assert_equal(definitions[i].clay, True)
        assert_equal(definitions[i].shear, 40000.0)
        assert_equal(definitions[i].bulk, 120000.0)
        assert_equal(definitions[i].friction_angle, 0.0)
        assert_equal(definitions[i].reference_pressure, 100.0)
        assert_equal(definitions[i].pressure_exponent, 0.0)
        # The typed pool includes an extra surface at index zero.
        assert_equal(len(definitions[i].surfaces), 21)


def test_sanisand_ms_tolerance_argument_counts() raises:
    # SAniSandMS.cpp reads TolF only with the full optional group and skips TolR.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    var values = (
        " 125 0.05 0.8 1.25 0.712 0.019 0.934 0.7 100 0.01 7.05 0.968 1.1 0.704 3.5 0.0005 1 1 1.8"
    )
    _ = model.run_words("nDMaterial SAniSandMS 1" + values)
    _ = model.run_words("nDMaterial SAniSandMS 2" + values + " 3 2 1 2e-6")
    _ = model.run_words("nDMaterial SAniSandMS 3" + values + " 3 2 1 2e-6 4e-6")
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 3)
    assert_equal(materials[0].manzari.value().yield_tolerance, 1e-7)
    assert_equal(materials[1].manzari.value().yield_tolerance, 1e-7)
    assert_equal(materials[2].manzari.value().yield_tolerance, 2e-6)
    for i in range(3):
        assert_equal(materials[i].manzari.value().residual_tolerance, 1e-7)


def test_j2_cyclic_bounding_surface_retains_initial_hardening() raises:
    # The J2CyclicBoundingSurface.cpp factory retains k_in in the material.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 2")
    _ = model.run_words(
        "nDMaterial J2CyclicBoundingSurface 1 40000 120000 35 1.8 20000 1 7000 0.02 0.5"
    )
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 1)
    var soil = materials[0].j2_cyclic_bounding_surface.value()
    assert_equal(soil.hardening, 20000.0)
    assert_equal(soil.initial_hardening, 7000.0)
    assert_equal(soil.viscosity, 0.02)


def test_fiber_section_torsion_patches_and_layers() raises:
    # FiberSection3d.cpp and the Tcl patch/layer factories define these forms.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 3 -ndf 6")
    _ = model.run_words("uniaxialMaterial Elastic 1 1000")
    _ = model.run_words("uniaxialMaterial Elastic 2 480")
    _ = model.run_words("section Fiber 10 -GJ 420")
    _ = model.run_words("patch rect 1 2 3 -2 -1 2 1")
    _ = model.run_words("patch circ 1 8 2 0 0 0.5 1.5 0 360")
    _ = model.run_words("layer straight 1 3 0.1 -2 -1 -2 1")
    _ = model.run_words("layer circ 1 4 0.2 0 0 1")
    _ = model.run_words("fiber 0.25 -0.5 0.125 1")
    _ = model.run_words("section Fiber 11 -torsion 2")
    _ = model.run_words("patch circ 1 6 2 0 0 0.25 0.75 30 150")
    _ = model.run_words("layer circ 1 3 0.125 0 0 1 0 180")
    ref input = model.builder.input
    assert_equal(len(input.sections), 2)
    ref first = input.sections[0]
    ref second = input.sections[1]
    assert_equal(first.type, "FiberSection3d")
    assert_equal(first.G * first.J, 420.0)
    assert_equal(second.G * second.J, 480.0)
    assert_equal(first.fiber_patch_count, 2)
    assert_equal(second.fiber_patch_count, 1)
    ref rect = input.fiber_patches[first.fiber_patch_offset]
    assert_equal(rect.material, 1)
    assert_equal(rect.num_subdiv_y, 2)
    assert_equal(rect.num_subdiv_z, 3)
    assert_equal(rect.y_i, -2.0)
    assert_equal(rect.z_j, 1.0)
    ref circle = input.fiber_patches[first.fiber_patch_offset + 1]
    assert_equal(circle.int_rad, 0.5)
    assert_equal(circle.ext_rad, 1.5)
    assert_equal(circle.start_ang, 0.0)
    assert_equal(circle.end_ang, 360.0)
    ref sector = input.fiber_patches[second.fiber_patch_offset]
    assert_equal(sector.start_ang, 30.0)
    assert_equal(sector.end_ang, 150.0)
    assert_equal(first.fiber_layer_count, 2)
    assert_equal(second.fiber_layer_count, 1)
    ref straight = input.fiber_layers[first.fiber_layer_offset]
    assert_equal(straight.num_bars, 3)
    assert_equal(straight.bar_area, 0.1)
    assert_equal(straight.z_start, -1.0)
    assert_equal(straight.z_end, 1.0)
    assert_equal(input.fiber_layers[first.fiber_layer_offset + 1].has_angles, False)
    ref arc = input.fiber_layers[second.fiber_layer_offset]
    assert_equal(arc.has_angles, True)
    assert_equal(arc.end_ang, 180.0)
    assert_equal(first.fiber_count, 1)
    assert_equal(second.fiber_count, 0)
    ref fiber = input.fibers[first.fiber_offset]
    assert_equal(fiber.y, 0.25)
    assert_equal(fiber.z, -0.5)
    assert_equal(fiber.area, 0.125)
    assert_equal(fiber.material, 1)


def test_aggregator_and_shell_section_forms() raises:
    # SectionAggregator.cpp and LayeredShellFiberSection.cpp define these forms.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 3 -ndf 6")
    _ = model.run_words("uniaxialMaterial Elastic 1 100")
    _ = model.run_words("uniaxialMaterial Elastic 2 200")
    _ = model.run_words("section Elastic 10 300 2 3 4 120 5")
    _ = model.run_words("section Aggregator 11 1 P 2 Vy")
    _ = model.run_words("section Aggregator 12 2 Vy -section 10")
    _ = model.run_words("nDMaterial ElasticIsotropic 20 30000 0.25")
    _ = model.run_words("section LayeredShell 21 3 20 0.75")
    _ = model.run_words("section LayeredShell 22 3 20 0.125 20 0.5 20 0.125")
    _ = model.run_words("section ElasticMembranePlateSection 23 30000 0.25 0.125")
    _ = model.run_words("section ElasticMembranePlateSection 24 30000 0.25 0.125 2.5 1.2")
    ref input = model.builder.input
    assert_equal(len(input.sections), 7)
    assert_equal(input.sections[0].Iz, 3.0)
    assert_equal(input.sections[0].Iy, 4.0)
    assert_equal(input.sections[1].axial_material, 1)
    assert_equal(input.sections[1].shear_y_material, 2)
    assert_equal(input.sections[2].shear_y_material, 2)
    assert_equal(input.sections[2].base_section, 10)
    ref constant = input.sections[3]
    ref explicit = input.sections[4]
    assert_equal(constant.shell_layer_count, 3)
    assert_equal(explicit.shell_layer_count, 3)
    for i in range(3):
        ref layer = input.shell_layers[constant.shell_layer_offset + i]
        assert_equal(layer.material, 20)
        assert_equal(layer.thickness, 0.25)
    assert_equal(input.shell_layers[explicit.shell_layer_offset].thickness, 0.125)
    assert_equal(input.shell_layers[explicit.shell_layer_offset + 1].thickness, 0.5)
    assert_equal(input.sections[5].rho, 0.0)
    assert_equal(input.sections[5].plate_mod, 1.0)
    assert_equal(input.sections[6].rho, 2.5)
    assert_equal(input.sections[6].plate_mod, 1.2)


def test_friction_models_attached_to_bearings() raises:
    # These friction forms are exercised in elem_flat_slider_2d_uniform.tcl.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("node 1 0 0")
    _ = model.run_words("node 2 0 0.4")
    _ = model.run_words("uniaxialMaterial Elastic 1 20000")
    _ = model.run_words("uniaxialMaterial Elastic 2 2800")
    _ = model.run_words("frictionModel Coulomb 1 0.055")
    _ = model.run_words("frictionModel VelDependent 2 0.03 0.1 6")
    _ = model.run_words("frictionModel VelPressureDep 3 0.035 0.12 0.07 0.045 0.0002 8")
    _ = model.run_words("frictionModel VelNormalFrcDep 4 0.06 0.9 0.18 0.9 6 0.004 0 2")
    _ = model.run_words(
        "frictionModel VelDepMultiLinear 5 -vel 0 0.08 0.3 1.5 -frn 0.025 0.07 0.08 0.095"
    )
    for i in range(1, 6):
        var tag = String(i)
        _ = model.run_words("element flatSliderBearing " + tag + " 1 2 " + tag + " 1200 -P 1 -Mz 2")
    ref elements = model.builder.input.elements
    assert_equal(len(elements), 5)
    assert_equal(elements[0].friction.parameters[0], 0.055)
    assert_equal(elements[1].friction.parameters[0], 0.03)
    assert_equal(elements[1].friction.parameters[1], 0.1)
    assert_equal(elements[1].friction.parameters[2], 6.0)
    assert_equal(elements[2].friction.parameters[2], 0.07)
    assert_equal(elements[2].friction.parameters[5], 8.0)
    assert_equal(elements[3].friction.parameters[5], 0.004)
    assert_equal(elements[3].friction.parameters[7], 2.0)
    ref multilinear = elements[4].friction
    assert_equal(len(multilinear.velocities), 4)
    assert_equal(len(multilinear.coefficients), 4)
    assert_equal(multilinear.velocities[0], 0.0)
    assert_equal(multilinear.velocities[1], 0.08)
    assert_equal(multilinear.velocities[3], 1.5)
    assert_equal(multilinear.coefficients[0], 0.025)
    assert_equal(multilinear.coefficients[1], 0.07)
    assert_equal(multilinear.coefficients[3], 0.095)


def test_hysteretic_positional_backbones() raises:
    # HystereticMaterial.cpp inserts midpoint pairs in the two-point constructor.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words(
        "uniaxialMaterial Hysteretic 1 100 0.125 140 0.375 -90 -0.125 -110 -0.375 0.6 0.4 0.02 0.01"
    )
    _ = model.run_words(
        "uniaxialMaterial Hysteretic 2 100 0.125 130 0.25 140 0.375"
        " -90 -0.125 -95 -0.25 -110 -0.375 0.6 0.4 0.02 0.01 0.3"
    )
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 2)
    ref interpolated = materials[0].uniaxial_values
    assert_equal(interpolated[2], 120.0)
    assert_equal(interpolated[3], 0.25)
    assert_equal(interpolated[8], -100.0)
    assert_equal(interpolated[9], -0.25)
    assert_equal(interpolated[12], 0.6)
    assert_equal(interpolated[13], 0.4)
    assert_equal(interpolated[14], 0.02)
    assert_equal(interpolated[15], 0.01)
    assert_equal(interpolated[16], 0.0)
    ref explicit = materials[1].uniaxial_values
    assert_equal(explicit[2], 130.0)
    assert_equal(explicit[8], -95.0)
    assert_equal(explicit[16], 0.3)


def test_uniaxial_multilinear_curves() raises:
    # MultiLinear.cpp reads pairs. ElasticMultiLinear.cpp reads separate lists.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("uniaxialMaterial MultiLinear 1 0.009 12 0.025 16 0.055 18 0.1 20")
    _ = model.run_words(
        "uniaxialMaterial ElasticMultiLinear 2 -strain -0.08 0 0.008 -stress -26 0 12"
    )
    _ = model.run_words(
        "uniaxialMaterial ElasticMultiLinear 3 0.25 -strain -0.08 0 0.008 -stress -26 0 12"
    )
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 3)
    ref paired = materials[0].direct_uniaxial_def.points.value()[]
    assert_equal(len(paired), 4)
    assert_equal(paired[0].strain, 0.009)
    assert_equal(paired[0].stress, 12.0)
    assert_equal(paired[3].strain, 0.1)
    assert_equal(paired[3].stress, 20.0)
    ref listed = materials[1].direct_uniaxial_def.points.value()[]
    assert_equal(len(listed), 3)
    assert_equal(listed[0].strain, -0.08)
    assert_equal(listed[0].stress, -26.0)
    assert_equal(listed[2].strain, 0.008)
    assert_equal(listed[2].stress, 12.0)
    assert_equal(materials[1].viscous_coefficient, 0.0)
    assert_equal(materials[2].viscous_coefficient, 0.25)


def test_uniaxial_soil_spring_optional_arguments() raises:
    # PySimple1/2, TzSimple1 and QzSimple1 factories distinguish drag and dashpot.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("uniaxialMaterial PySimple1 1 1 80 0.015 0.15")
    _ = model.run_words("uniaxialMaterial PySimple2 2 2 100 0.02 0.1 4.5")
    _ = model.run_words("uniaxialMaterial TzSimple1 3 2 120 0.025 6.5")
    _ = model.run_words("uniaxialMaterial QzSimple1 4 1 300 0.03 0.05 7.5")
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 4)
    assert_equal(materials[0].soil_type, 1)
    assert_equal(materials[0].soil_ultimate, 80.0)
    assert_equal(materials[0].soil_disp50, 0.015)
    assert_equal(materials[0].soil_drag_or_suction, 0.15)
    assert_equal(materials[0].soil_dashpot, 0.0)
    assert_equal(materials[1].type, "PySimple2")
    assert_equal(materials[1].soil_type, 2)
    assert_equal(materials[1].soil_dashpot, 4.5)
    assert_equal(materials[2].soil_drag_or_suction, 0.0)
    assert_equal(materials[2].soil_dashpot, 6.5)
    assert_equal(materials[3].soil_drag_or_suction, 0.05)
    assert_equal(materials[3].soil_dashpot, 7.5)


def test_steel02_fatigue_argument_groups() raises:
    # Constructor overloads in Steel02Fatigue.cpp place optional Steel02 groups
    # before the fatigue values and optional initial stress after them.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words(
        "uniaxialMaterial Steel02Fatigue 1 45 18000 0.04 0.24 0.16 0.44 0.55 -0.15 0.15"
    )
    _ = model.run_words(
        "uniaxialMaterial Steel02Fatigue 2 45 18000 0.04 22 0.9 0.2 0.1 2 0.3 4"
        " 0.24 0.16 0.44 0.55 -0.15 0.15 5"
    )
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 2)
    ref defaults = materials[0].direct_uniaxial_def
    ref explicit = materials[1].direct_uniaxial_def
    assert_equal(defaults.p3, 15.0)
    assert_equal(defaults.p4, 0.925)
    assert_equal(defaults.p5, 0.15)
    assert_equal(defaults.p6, 0.0)
    assert_equal(defaults.p7, 1.0)
    assert_equal(defaults.p8, 0.0)
    assert_equal(defaults.p9, 1.0)
    assert_equal(defaults.p10, 0.0)
    assert_equal(explicit.p3, 22.0)
    assert_equal(explicit.p4, 0.9)
    assert_equal(explicit.p5, 0.2)
    assert_equal(explicit.p6, 0.1)
    assert_equal(explicit.p7, 2.0)
    assert_equal(explicit.p8, 0.3)
    assert_equal(explicit.p9, 4.0)
    assert_equal(explicit.p10, 5.0)
    for i in range(2):
        ref fatigue = materials[i].direct_uniaxial_def.parameters.value()[]
        assert_equal(len(fatigue), 5)
        assert_equal(fatigue[0], 0.24)
        assert_equal(fatigue[1], 0.16)
        assert_equal(fatigue[2], 0.44)
        assert_equal(fatigue[3], -0.15)
        assert_equal(fatigue[4], 0.15)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()


def test_bar_slip_overwrites_strength_damage_limit() raises:
    # BarSlipMaterial.cpp sets gammaFLimit = 1 - frP / eP(2,1) after selecting damage mode.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words(
        "uniaxialMaterial BarSlip 1 36 400 200000 600 12000 19 450 4 300 450 strong column"
        " NoDamage MPa"
    )
    _ = model.run_words(
        "uniaxialMaterial BarSlip 2 36 400 200000 600 12000 19 450 4 300 450 strong column"
        " damage2 MPa"
    )
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 2)
    var residual_bond = 0.15 * 6.0
    var expected = 1.0 - 4.0 * residual_bond * 450.0 / (19.0 * 600.0)
    for i in range(2):
        ref parameters = materials[i].direct_uniaxial_def.parameters.value()[]
        assert_equal(len(parameters), 38)
        assert_true(abs(parameters[36] - expected) < 1e-12)
