from std.testing import TestSuite, assert_equal, assert_true

from engine_api.case_builder import CaseBuilder
from frontends.opensees.dispatch import dispatch_builder
from frontends.opensees.host import DefaultHost
from frontends.opensees.state import CommandState
from frontends.opensees.value_args import CommandValue, ValueArgs


struct ModelCommands:
    var builder: CaseBuilder
    var state: CommandState

    def __init__(out self):
        self.builder = CaseBuilder()
        self.state = CommandState()

    def run(mut self, var values: List[CommandValue]) raises:
        var args = ValueArgs(values^)
        var command = args.word(0)
        try:
            _ = dispatch_builder(self.builder, self.state, command, args, DefaultHost())
        except e:
            var invocation = command
            for i in range(1, args.count()):
                invocation += " " + args.token(i)
            raise Error(invocation + ": " + String(e))


def test_steel_mp_optional_arguments() raises:
    # OPS_SteelMP reads the optional group only when more than two values follow b.
    var model = ModelCommands()
    model.run(
        [
            CommandValue("model"),
            CommandValue("basic"),
            CommandValue("-ndm"),
            CommandValue(2),
            CommandValue("-ndf"),
            CommandValue(2),
        ]
    )
    model.run(
        [
            CommandValue("uniaxialMaterial"),
            CommandValue("SteelMP"),
            CommandValue(1),
            CommandValue(50),
            CommandValue(20000),
            CommandValue(0.02),
        ]
    )
    model.run(
        [
            CommandValue("uniaxialMaterial"),
            CommandValue("SteelMP"),
            CommandValue(2),
            CommandValue(50),
            CommandValue(20000),
            CommandValue(0.02),
            CommandValue(10),
        ]
    )
    model.run(
        [
            CommandValue("uniaxialMaterial"),
            CommandValue("SteelMP"),
            CommandValue(3),
            CommandValue(50),
            CommandValue(20000),
            CommandValue(0.02),
            CommandValue(10),
            CommandValue(0.5),
        ]
    )
    model.run(
        [
            CommandValue("uniaxialMaterial"),
            CommandValue("SteelMP"),
            CommandValue(4),
            CommandValue(50),
            CommandValue(20000),
            CommandValue(0.02),
            CommandValue(10),
            CommandValue(0.5),
            CommandValue(0.1),
            CommandValue(0.25),
            CommandValue(4),
        ]
    )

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
    model.run(
        [
            CommandValue("model"),
            CommandValue("basic"),
            CommandValue("-ndm"),
            CommandValue(2),
            CommandValue("-ndf"),
            CommandValue(2),
        ]
    )
    model.run(
        [
            CommandValue("uniaxialMaterial"),
            CommandValue("HystereticSM"),
            CommandValue(1),
            CommandValue("-posEnv"),
            CommandValue(10),
            CommandValue(1),
            CommandValue(20),
            CommandValue(2),
            CommandValue("-negEnvXY"),
            CommandValue(-3),
            CommandValue(-1),
            CommandValue(-6),
            CommandValue(-2),
        ]
    )
    model.run(
        [
            CommandValue("uniaxialMaterial"),
            CommandValue("HystereticSM"),
            CommandValue(2),
            CommandValue("-posEnvXY"),
            CommandValue(1),
            CommandValue(10),
            CommandValue(2),
            CommandValue(20),
            CommandValue("-negEnvXY"),
            CommandValue(-3),
            CommandValue(-1),
            CommandValue(-6),
            CommandValue(-2),
        ]
    )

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
    model.run(
        [
            CommandValue("model"),
            CommandValue("basic"),
            CommandValue("-ndm"),
            CommandValue(2),
            CommandValue("-ndf"),
            CommandValue(2),
        ]
    )
    model.run(
        [
            CommandValue("section"),
            CommandValue("Elastic"),
            CommandValue(10),
            CommandValue(200),
            CommandValue(3),
            CommandValue(5),
        ]
    )
    model.run(
        [
            CommandValue("section"),
            CommandValue("Elastic"),
            CommandValue(11),
            CommandValue(200),
            CommandValue(3),
            CommandValue(5),
            CommandValue(80),
            CommandValue(0.5),
        ]
    )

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
    model.run(
        [
            CommandValue("model"),
            CommandValue("basic"),
            CommandValue("-ndm"),
            CommandValue(2),
            CommandValue("-ndf"),
            CommandValue(2),
        ]
    )
    model.run([CommandValue("node"), CommandValue(7), CommandValue(0), CommandValue(0)])
    model.run([CommandValue("node"), CommandValue(9), CommandValue(4), CommandValue(0)])
    model.run(
        [
            CommandValue("uniaxialMaterial"),
            CommandValue("Elastic"),
            CommandValue(12),
            CommandValue(100),
        ]
    )
    model.run(
        [
            CommandValue("section"),
            CommandValue("Elastic"),
            CommandValue(21),
            CommandValue(200),
            CommandValue(3),
            CommandValue(5),
        ]
    )
    model.run(
        [
            CommandValue("element"),
            CommandValue("truss"),
            CommandValue(30),
            CommandValue(7),
            CommandValue(9),
            CommandValue(2),
            CommandValue(12),
        ]
    )
    model.run(
        [
            CommandValue("element"),
            CommandValue("truss"),
            CommandValue(31),
            CommandValue(9),
            CommandValue(7),
            CommandValue(21),
        ]
    )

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
