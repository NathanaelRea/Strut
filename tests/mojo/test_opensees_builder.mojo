from std.testing import TestSuite, assert_equal, assert_true

from opensees_builder_helpers import ModelCommands
from opensees_command_cases import main as run_command_tests
from opensees_topology_cases import main as run_topology_tests
from opensees_configuration_cases import main as run_configuration_tests
from opensees_material_cases import main as run_materials_tests
from opensees_element_cases import main as run_elements_tests


def test_steel_mp_optional_arguments() raises:
    # OPS_SteelMP reads the optional group only when more than two values follow b.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 2")
    _ = model.run_words("uniaxialMaterial SteelMP 1 50 20000 0.02")
    _ = model.run_words("uniaxialMaterial SteelMP 2 50 20000 0.02 10")
    _ = model.run_words("uniaxialMaterial SteelMP 3 50 20000 0.02 10 0.5")
    _ = model.run_words("uniaxialMaterial SteelMP 4 50 20000 0.02 10 0.5 0.1 0.25 4")

    ref materials = model.builder.input.materials
    assert_equal(len(materials), 4)
    for i in range(3):
        ref material = materials[i]
        assert_equal(material.id, i + 1)
        assert_equal(material.type, "SteelMP")
        ref definition = material.direct_uniaxial_def
        assert_equal(definition.p0, 50.0)
        assert_equal(definition.p1, 20000.0)
        assert_equal(definition.p2, 0.02)
        assert_equal(definition.p3, 20.0)
        assert_equal(definition.p4, 18.5)
        assert_equal(definition.p5, 0.15)
        assert_equal(definition.p6, 0.0)
        assert_equal(definition.p7, 0.0)
    ref explicit = materials[3].direct_uniaxial_def
    assert_equal(explicit.p3, 10.0)
    assert_equal(explicit.p4, 0.5)
    assert_equal(explicit.p5, 0.1)
    assert_equal(explicit.p6, 0.25)
    assert_equal(explicit.p7, 4.0)


def test_hysteretic_sm_negative_xy_alias() raises:
    # OPS_HystereticSMMaterial sets XY ordering globally via -posEnvXY.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 2")
    _ = model.run_words("uniaxialMaterial HystereticSM 1 -posEnv 10 1 20 2 -negEnvXY -3 -1 -6 -2")
    _ = model.run_words("uniaxialMaterial HystereticSM 2 -posEnvXY 1 10 2 20 -negEnvXY -3 -1 -6 -2")

    ref materials = model.builder.input.materials
    assert_equal(len(materials), 2)
    assert_true(Bool(materials[0].direct_uniaxial_def.parameters))
    assert_true(Bool(materials[1].direct_uniaxial_def.parameters))
    ref force_first = materials[0].direct_uniaxial_def.parameters.value()[]
    ref deformation_first = materials[1].direct_uniaxial_def.parameters.value()[]
    assert_equal(len(force_first), 37)
    assert_equal(len(deformation_first), 37)
    # The case-input definition stores the negative envelope as magnitudes.
    assert_equal(force_first[14], 3.0)
    assert_equal(force_first[15], 1.0)
    assert_equal(deformation_first[14], 1.0)
    assert_equal(deformation_first[15], 3.0)


def test_elastic_section_forms() raises:
    # OPS_ElasticSection selects the shear section when G and alpha are given.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 2")
    _ = model.run_words("section Elastic 10 200 3 5")
    _ = model.run_words("section Elastic 11 200 3 5 80 0.5")

    ref sections = model.builder.input.sections
    assert_equal(len(sections), 2)
    assert_equal(sections[0].id, 10)
    assert_equal(sections[0].E, 200.0)
    assert_equal(sections[0].A, 3.0)
    assert_equal(sections[0].I, 5.0)
    assert_equal(sections[0].shear_rigidity_y, 0.0)
    assert_equal(sections[1].id, 11)
    assert_equal(sections[1].G, 80.0)
    assert_equal(sections[1].shear_rigidity_y, 120.0)


def test_truss_material_and_section_forms() raises:
    # Truss uses A and a uniaxial material. TrussSection uses the section axial response.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 2")
    _ = model.run_words("node 7 0 0")
    _ = model.run_words("node 9 4 0")
    _ = model.run_words("uniaxialMaterial Elastic 12 100")
    _ = model.run_words("section Elastic 21 200 3 5")
    _ = model.run_words("element truss 30 7 9 2 12")
    _ = model.run_words("element truss 31 9 7 21")

    ref elements = model.builder.input.elements
    assert_equal(len(elements), 2)
    assert_equal(elements[0].id, 30)
    assert_equal(elements[0].node_1, 7)
    assert_equal(elements[0].node_2, 9)
    assert_equal(elements[0].area, 2.0)
    assert_equal(elements[0].material, 12)
    assert_equal(elements[0].rho, 0.0)
    assert_equal(elements[0].use_cmass, False)
    assert_equal(elements[1].id, 31)
    assert_equal(elements[1].node_1, 9)
    assert_equal(elements[1].node_2, 7)
    assert_equal(elements[1].area, 3.0)
    ref materials = model.builder.input.materials
    assert_equal(len(materials), 2)
    assert_equal(elements[1].material, materials[1].id)
    assert_equal(materials[1].E, 200.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
    run_topology_tests()
    run_configuration_tests()
    run_materials_tests()
    run_elements_tests()
    run_command_tests()
