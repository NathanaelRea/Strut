from std.testing import TestSuite, assert_almost_equal, assert_equal, assert_true

from engine_api.builder.model import declare_model
from engine_api.case_builder import CaseBuilder
from frontends.opensees.dispatch import dispatch_builder
from frontends.opensees.host import DefaultHost
from frontends.opensees.state import CommandState
from frontends.opensees.value_args import CommandValue, ValueArgs
from json_native import parse_json_native
from materials.uniaxial.catalogue import lower_sand_cpt, lower_steel02, lower_steel02_fatigue
from materials.uniaxial.core import UniMaterialDef
from solver.run_case.input_types import parse_case_input_native
from solver.run_case.steel02_input import lower_steel02_input
from tag_types import UniMaterialTypeTag


def steel_values(definition: UniMaterialDef) -> List[Float64]:
    return [
        definition.p0,
        definition.p1,
        definition.p2,
        definition.p3,
        definition.p4,
        definition.p5,
        definition.p6,
        definition.p7,
        definition.p8,
        definition.p9,
        definition.p10,
    ]


def test_steel02_definition() raises:
    # Steel02.cpp supplies the transition and isotropic defaults.
    var definition = lower_steel02[True](45.0, 18000.0, 0.04, None, None, None)
    assert_true(definition.mat_type == UniMaterialTypeTag.Steel02)
    var expected: List[Float64] = [45.0, 18000.0, 0.04, 15.0, 0.925, 0.15, 0.0, 1.0, 0.0, 1.0, 0.0]
    var actual = steel_values(definition)
    for i in range(len(expected)):
        assert_equal(actual[i], expected[i])


def test_steel02_command_and_json_definitions() raises:
    var builder = CaseBuilder()
    declare_model(builder, 2, 3)
    var state = CommandState()
    var args = ValueArgs(
        [
            CommandValue("uniaxialMaterial"),
            CommandValue("Steel02"),
            CommandValue(1),
            CommandValue(45.0),
            CommandValue(18000.0),
            CommandValue(0.04),
            CommandValue(20.0),
            CommandValue(0.9),
            CommandValue(0.12),
        ]
    )
    _ = dispatch_builder(builder, state, "uniaxialMaterial", args, DefaultHost())
    var doc = parse_json_native(
        '{"model":{"ndm":2,"ndf":3},"nodes":[],"elements":[],"analysis":{"type":"static_linear"},'
        + '"materials":[{"id":1,"type":"Steel02","params":{"Fy":45,"E0":18000,"b":0.04,"R0":20,"cR1":0.9,"cR2":0.12}}]}'
    )
    var json_case = parse_case_input_native(doc)
    var command_def = lower_steel02_input[True, True](builder.input.materials[0])
    var json_def = lower_steel02_input[True, True](json_case.materials[0])
    assert_true(command_def.mat_type == json_def.mat_type)
    var command_values = steel_values(command_def)
    var json_values = steel_values(json_def)
    for i in range(len(command_values)):
        assert_equal(command_values[i], json_values[i])


def test_steel02_fatigue_definitions() raises:
    # The short constructors in Steel02Fatigue.cpp default the transition and
    # isotropic terms. The fatigue payload stores Cd, Cf, Alpha, min and max.
    var inputs: List[List[Float64]] = [
        [45.0, 18000.0, 0.04, 0.24, 0.16, 0.44, 0.55, -0.15, 0.15],
        [
            45.0,
            18000.0,
            0.04,
            20.0,
            0.9,
            0.12,
            0.1,
            2.0,
            0.3,
            4.0,
            0.24,
            0.16,
            0.44,
            0.55,
            -0.15,
            0.15,
            5.0,
        ],
    ]
    var expected: List[List[Float64]] = [
        [45.0, 18000.0, 0.04, 15.0, 0.925, 0.15, 0.0, 1.0, 0.0, 1.0, 0.0],
        [45.0, 18000.0, 0.04, 20.0, 0.9, 0.12, 0.1, 2.0, 0.3, 4.0, 5.0],
    ]
    var expected_fatigue: List[Float64] = [0.24, 0.16, 0.44, -0.15, 0.15]
    for row in range(len(inputs)):
        var definition = lower_steel02_fatigue(inputs[row])
        assert_true(definition.mat_type == UniMaterialTypeTag.Steel02Fatigue)
        var actual = steel_values(definition)
        for i in range(len(expected[row])):
            assert_equal(actual[i], expected[row][i])
        var fatigue = definition.parameters.value()
        assert_equal(len(fatigue[]), len(expected_fatigue))
        for i in range(len(expected_fatigue)):
            assert_equal(fatigue[][i], expected_fatigue[i])


def test_sand_cpt_definitions() raises:
    # A solid pile has area ratio 1.0 in QbSandCPT.cpp, so capacity is
    # (0.12 + 0.38) qp times the cross-sectional area.
    var qb = lower_sand_cpt("QbSandCPT", [9500.0, 1.0, 0.0, 0.0357])
    assert_true(qb.mat_type == UniMaterialTypeTag.QbSandCPT)
    var qb_points = qb.points.value()
    assert_equal(len(qb_points[]), 10)
    assert_almost_equal(qb_points[][0].strain, 0.001 / 0.91, atol=1e-15)
    assert_almost_equal(qb_points[][0].stress, 118.75 * 3.141592653589793, atol=1e-12)

    # TzSandCPT.h gives IFA_DEFAULT as 29 degrees.
    var values: List[Float64] = [10000.0, 100.0, 1.0, 0.04, 1.6, 0.5, 0.0357, 101.0]
    var default_angle = lower_sand_cpt("TzSandCPT", values)
    values.append(29.0)
    var explicit_angle = lower_sand_cpt("TzSandCPT", values)
    assert_true(default_angle.mat_type == UniMaterialTypeTag.TzSandCPT)
    var default_points = default_angle.points.value()
    var explicit_points = explicit_angle.points.value()
    assert_equal(len(default_points[]), 20)
    for i in range(len(default_points[])):
        assert_equal(default_points[][i].strain, explicit_points[][i].strain)
        assert_equal(default_points[][i].stress, explicit_points[][i].stress)


def test_qb_sand_cpt_command_and_json_definitions() raises:
    var builder = CaseBuilder()
    declare_model(builder, 2, 3)
    var state = CommandState()
    var args = ValueArgs(
        [
            CommandValue("uniaxialMaterial"),
            CommandValue("QbSandCPT"),
            CommandValue(1),
            CommandValue(9500.0),
            CommandValue(1.0),
            CommandValue(0.04),
            CommandValue(0.0357),
        ]
    )
    _ = dispatch_builder(builder, state, "uniaxialMaterial", args, DefaultHost())
    var doc = parse_json_native(
        '{"model":{"ndm":2,"ndf":3},"nodes":[],"elements":[],"analysis":{"type":"static_linear"},'
        + '"materials":[{"id":1,"type":"QbSandCPT","params":{"qp":9500,"D":1,"t":0.04,"dcpt":0.0357}}]}'
    )
    var json_case = parse_case_input_native(doc)
    ref command_def = builder.input.materials[0].direct_uniaxial_def
    ref json_def = json_case.materials[0].direct_uniaxial_def
    assert_true(command_def.mat_type == json_def.mat_type)
    var command_points = command_def.points.value()
    var json_points = json_def.points.value()
    assert_equal(len(command_points[]), len(json_points[]))
    for i in range(len(command_points[])):
        assert_equal(command_points[][i].strain, json_points[][i].strain)
        assert_equal(command_points[][i].stress, json_points[][i].stress)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
