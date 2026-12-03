from std.collections import Array
from std.math import log
from std.testing import TestSuite, assert_almost_equal, assert_equal, assert_true
from engine_api.builder.model import declare_model
from engine_api.case_builder import CaseBuilder
from frontends.opensees.dispatch import dispatch_builder
from frontends.opensees.host import DefaultHost
from frontends.opensees.state import CommandState
from frontends.opensees.value_args import CommandValue, ValueArgs
from json_native import parse_json_native
from materials.uniaxial.catalogue import (
    COULOMB_DEFAULT_METHOD,
    COULOMB_DEFAULT_NUM_FLIPPED,
    COULOMB_DEFAULT_OUT_TANGENT,
    COULOMB_DEFAULT_TOL,
    DAMPER_DEFAULT_ABS_TOL,
    DAMPER_DEFAULT_GAP,
    DAMPER_DEFAULT_MAX_HALF,
    DAMPER_DEFAULT_METHOD,
    DAMPER_DEFAULT_REL_TOL,
    ELASTIC_PP_DEFAULT_OFFSET,
    HERTZDAMP_DEFAULT_EXPONENT,
    OIL_DAMPER_DEFAULT_FR,
    OIL_DAMPER_DEFAULT_P,
    PY_SIMPLE_3_DEFAULT_DASHPOT,
    lower_bilin02,
    lower_concrete,
    lower_coulomb_damper,
    lower_elastic,
    lower_elastic_bilin,
    lower_elastic_pp,
    lower_elastic_pp_gap,
    lower_ent,
    lower_envelope_material,
    lower_hardening,
    lower_hertz,
    lower_hysteretic_sm_envelopes,
    lower_liquefaction,
    lower_maxwell,
    lower_multilinear,
    lower_oil_damper,
    lower_parameterized_material,
    lower_py_simple_3,
    lower_ratchet,
    lower_sand_cpt,
    lower_simple_soil,
    lower_smooth_hysteretic,
    lower_steel01,
    lower_steel02,
    lower_steel02_fatigue,
    lower_steel_mp,
    lower_viscoelastic_gap,
    lower_viscous,
    lower_viscous_damper,
    pack_hysteretic_values,
    planar_initial_modulus,
    steel4_default_values,
)
from materials.uniaxial.core import UniMaterialDef
from materials.uniaxial.multilinear import StressStrainPoint
from solver.run_case.input_types import (
    parse_case_input_native,
    read_small_material_def,
    read_wall_material_def,
)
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


def test_damper_defaults_and_signs() raises:
    # ViscousDamper.cpp defaults the integration controls and replaces negative alpha.
    var vis = lower_viscous_damper(
        100.0,
        8.0,
        -0.5,
        DAMPER_DEFAULT_GAP,
        DAMPER_DEFAULT_METHOD,
        DAMPER_DEFAULT_REL_TOL,
        DAMPER_DEFAULT_ABS_TOL,
        DAMPER_DEFAULT_MAX_HALF,
    )
    assert_equal(vis.p0, 100.0)
    assert_equal(vis.p1, 8.0)
    assert_equal(vis.p2, 1.0)
    assert_equal(vis.p3, 0.0)
    assert_equal(vis.p4, 1.0)
    assert_equal(vis.p5, 1.0e-6)
    assert_equal(vis.p6, 1.0e-10)
    assert_equal(vis.p7, 15.0)
    var oil = lower_oil_damper[True](
        100.0,
        8.0,
        OIL_DAMPER_DEFAULT_FR,
        OIL_DAMPER_DEFAULT_P,
        DAMPER_DEFAULT_GAP,
        DAMPER_DEFAULT_METHOD,
        DAMPER_DEFAULT_REL_TOL,
        DAMPER_DEFAULT_ABS_TOL,
        DAMPER_DEFAULT_MAX_HALF,
    )
    assert_equal(oil.p2, 1.0)
    assert_equal(oil.p3, 1.0)
    assert_equal(oil.p8, 15.0)
    var contact = lower_hertz(100.0, 0.3, 0.05, HERTZDAMP_DEFAULT_EXPONENT)
    assert_equal(contact.p2, -0.05)
    assert_equal(contact.p3, 1.5)
    assert_equal(lower_viscoelastic_gap(100.0, 8.0, 0.05).p2, -0.05)
    assert_equal(lower_maxwell(100.0, 8.0, -1.0, 2.0, True).p4, 1.0)
    var friction = lower_coulomb_damper(
        100.0,
        10.0,
        COULOMB_DEFAULT_TOL,
        COULOMB_DEFAULT_OUT_TANGENT,
        Float64(COULOMB_DEFAULT_METHOD),
        Float64(COULOMB_DEFAULT_NUM_FLIPPED),
    )
    assert_equal(friction.p2, 1.0e-6)
    assert_equal(friction.p3, 1.0)
    assert_equal(friction.p4, 1.0)
    assert_equal(friction.p5, 2.0)


def test_elastic_family_and_hysteretic_midpoints() raises:
    var pp = lower_elastic_pp(200.0, -0.03, 0.04, ELASTIC_PP_DEFAULT_OFFSET)
    assert_equal(pp.p1, 0.03)
    assert_equal(pp.p2, -0.04)
    assert_equal(pp.p3, 0.0)
    # EPPGapMaterial.cpp restores a nonzero E and clears eta >= 1.
    var gap = lower_elastic_pp_gap[True](0.0, -4.0, -0.01, 1.0, True)
    assert_equal(gap.p0, 2000.0)
    assert_equal(gap.p3, 0.0)
    assert_equal(gap.p4, 1.0)
    var bilin = lower_elastic_bilin(200.0, 100.0, -0.03, 180.0, 90.0, 0.02)
    assert_equal(bilin.p2, 0.03)
    assert_equal(bilin.p5, -0.02)
    assert_equal(lower_hardening(200.0, 4.0, 2.0, 3.0, 0.005).p4, 0.005)
    assert_equal(lower_ratchet(200.0, 0.03, 0.01, 1.0).p3, 1.0)
    var points: List[StressStrainPoint] = [
        StressStrainPoint(0.01, 2.0),
        StressStrainPoint(0.02, 3.0),
    ]
    assert_equal(lower_multilinear("MultiLinear", points^, 0.0).p0, 200.0)
    var packed = pack_hysteretic_values(
        "Hysteretic",
        [2.0, 0.01, 8.0, 0.07, -4.0, -0.02, -8.0, -0.08, 1.0, 1.0, 0.0, 0.0],
    )
    assert_equal(packed[2], 5.0)
    assert_almost_equal(packed[3], 0.04)
    assert_equal(packed[8], -6.0)
    assert_almost_equal(packed[9], -0.05)


def test_direct_soil_springs() raises:
    var simple = lower_py_simple_3(4.0, 2.0, 200.0, 8.0, PY_SIMPLE_3_DEFAULT_DASHPOT)
    assert_equal(simple.p0, 4.0)
    assert_equal(simple.p4, 0.0)
    var liquid = lower_liquefaction(True, 2.0, 10.0, 0.03, 0.5, 0.1, 0.2, -1.0, -1.0, 3.0)
    assert_true(liquid.mat_type == UniMaterialTypeTag.PyLiq1)
    assert_equal(liquid.p5, 0.2)
    assert_equal(liquid.p8, 3.0)
    var shaft = lower_liquefaction(False, 2.0, 10.0, 0.03, 0.0, 0.1, 0.0, 3.0, 4.0, -1.0)
    assert_true(shaft.mat_type == UniMaterialTypeTag.TzLiq1)
    assert_equal(shaft.p7, 4.0)


def _assert_params(
    definition: UniMaterialDef,
    tag: Int,
    expected: List[Float64],
) raises:
    assert_equal(definition.mat_type, tag)
    var actual: List[Float64] = [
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
        definition.p11,
    ]
    for i in range(len(expected)):
        assert_equal(actual[i], expected[i])


def _definition(kind: String, json: String) raises -> UniMaterialDef:
    var doc = parse_json_native(json)
    if kind == "ConcreteCM" or kind == "SteelMPF":
        return read_wall_material_def(doc, doc.root_index, kind)
    return read_small_material_def(doc, doc.root_index, kind)


def test_backbone_catalogue_definitions() raises:
    # Concrete04.cpp normalizes the compressive values and the tensile strength.
    # Strut retains beta=0.1 in the zero-tension definition for stable dumps.
    _assert_params(
        _definition("Concrete04", '{"fpc":40,"epsc0":0.002,"epscu":0.005,"Ec":20000,"ft":-1}'),
        UniMaterialTypeTag.Concrete04,
        [-40.0, -0.002, -0.005, 20000.0, 0.0, 0.0, 0.1],
    )
    _assert_params(
        _definition(
            "Concrete06",
            '{"fc":40,"eo":0.002,"r":2,"k":3,"alphaC":4,"fcr":5,"ecr":0.001,"b":6,"alphaT":7}',
        ),
        UniMaterialTypeTag.Concrete06,
        [-40.0, -0.002, 2.0, 3.0, 4.0, 5.0, 0.001, 6.0, 7.0],
    )
    _assert_params(
        _definition(
            "Concrete07",
            '{"fpc":-40,"epsc0":-0.002,"Ec":20000,"fpt":4,"epst0":0.0002,"xcrp":5,"xcrn":6,"r":7}',
        ),
        UniMaterialTypeTag.Concrete07,
        [-40.0, -0.002, 20000.0, 4.0, 0.0002, 5.0, 6.0, 7.0],
    )
    # ConcreteCM.cpp initializes both flags to zero.
    _assert_params(
        _definition(
            "ConcreteCM",
            '{"fpcc":-40,"epcc":-0.002,"Ec":20000,"rc":2,"xcrn":3,"ft":4,"et":0.0002,"rt":5,"xcrp":6}',
        ),
        UniMaterialTypeTag.ConcreteCM,
        [-40.0, -0.002, 20000.0, 2.0, 3.0, 4.0, 0.0002, 5.0, 6.0, 0.0, 0.0],
    )
    # The SteelMPF.cpp factory populates the four optional isotropic terms.
    _assert_params(
        _definition(
            "SteelMPF",
            '{"fyp":50,"fyn":48,"E0":20000,"bp":0.01,"bn":0.02,"R0":20,"cR1":0.9,"cR2":0.1}',
        ),
        UniMaterialTypeTag.SteelMPF,
        [50.0, 48.0, 20000.0, 0.01, 0.02, 20.0, 0.9, 0.1, 0.0, 1.0, 0.0, 1.0],
    )
    # SteelBRB.cpp defaults Tol to 1e-14.
    _assert_params(
        _definition(
            "SteelBRB",
            '{"E":20000,"sigmaY0":50,"sigmaY_T":51,"alpha_T":1,"beta_T":2,"delta_T":3,"sigmaY_C":52,"alpha_C":4,"beta_C":5,"delta_C":6}',
        ),
        UniMaterialTypeTag.SteelBRB,
        [20000.0, 50.0, 51.0, 1.0, 2.0, 3.0, 52.0, 4.0, 5.0, 6.0, 1.0e-14],
    )
    # SelfCenteringMaterial.cpp omits slip and bearing by default.
    _assert_params(
        _definition("SelfCentering", '{"k1":1000,"k2":100,"ActF":50,"beta":0.2}'),
        UniMaterialTypeTag.SelfCentering,
        [1000.0, 100.0, 50.0, 0.2, 0.0, 0.0, 0.0],
    )
    # BoucWenMaterial.cpp defaults the tolerance and iteration limit.
    _assert_params(
        _definition(
            "BoucWen",
            '{"alpha":0.1,"k0":100,"n":2,"gamma":0.3,"beta":0.4,"A0":1,"deltaA":0.01,"deltaNu":0.02,"deltaEta":0.03}',
        ),
        UniMaterialTypeTag.BoucWen,
        [0.1, 100.0, 2.0, 0.3, 0.4, 1.0, 0.01, 0.02, 0.03, 1.0e-8, 20.0],
    )
    var reinforcing = _definition("ReinforcingSteel", '{"values":[40,60,20000,1000,0.01,0.12]}')
    # ReinforcingSteel.cpp computes Esp in natural coordinates.
    assert_equal(reinforcing.mat_type, UniMaterialTypeTag.ReinforcingSteel)
    var stretch: Float64 = 1.0 + 40.0 / 20000.0
    assert_almost_equal(reinforcing.p0, 40.0 * stretch / log(stretch), atol=1.0e-9)
    var packed = reinforcing.parameters.value()
    var expected: List[Float64] = [
        0.0,
        0.0,
        1.0,
        1.0,
        0.5,
        0.0,
        -4.46,
        0.0,
        1.0 / 3.0,
        18.0,
        4.0,
        0.0,
        0.01,
    ]
    assert_equal(len(packed[]), 19)
    for i in range(len(expected)):
        assert_equal(packed[][6 + i], expected[i])

    var bar_slip = _definition(
        "BarSlip",
        '{"values":[30,400,200000,600,12000,19,450,4,300,450],"bond":"strong","location":"beamtop"}',
    )
    assert_equal(bar_slip.mat_type, UniMaterialTypeTag.BarSlip)
    assert_equal(bar_slip.p2, 1.0)
    var envelope = bar_slip.parameters.value()
    assert_equal(len(envelope[]), 38)

    var confined = _definition(
        "ConfinedConcrete01",
        '{"args":["S1",35,30000,"-epscu",0.02,"-varub",300,10,90,420,200000,0.01,12,20]}',
    )
    assert_equal(confined.mat_type, UniMaterialTypeTag.ConfinedConcrete01)
    assert_equal(confined.p2, -0.02)


def _expect_packed_definition[
    kind: Int
](var values: List[Float64], initial_stiffness: Float64, output_count: Int) raises:
    var definition = lower_parameterized_material[kind](values^)
    assert_equal(definition.mat_type, kind)
    assert_equal(definition.p0, initial_stiffness)
    var parameters = definition.parameters.value()
    assert_equal(len(parameters[]), output_count)


def test_parameterized_definitions() raises:
    # These two constructors take the initial stiffness as their first value.
    var imk_bilin = List[Float64](length=21, fill=0.0)
    imk_bilin[0] = 250.0
    _expect_packed_definition[UniMaterialTypeTag.IMKBilin](imk_bilin^, 250.0, 21)
    var imk_pinching = List[Float64](length=25, fill=0.0)
    imk_pinching[0] = 250.0
    _expect_packed_definition[UniMaterialTypeTag.IMKPinching](imk_pinching^, 250.0, 25)

    # ModIMKPinching.cpp defaults nFactor to zero and sets Ke = Ke0 * (1 + nFactor).
    var modified = List[Float64](length=26, fill=0.0)
    modified[0] = 250.0
    _expect_packed_definition[UniMaterialTypeTag.ModIMKPinching](modified.copy(), 250.0, 27)
    modified.append(0.5)
    _expect_packed_definition[UniMaterialTypeTag.ModIMKPinching](modified^, 375.0, 27)

    # Bilin02.cpp also defaults nFactor to zero.
    var bilin = List[Float64](length=23, fill=0.0)
    bilin[0] = 250.0
    var bilin_def = lower_bilin02(bilin)
    assert_equal(bilin_def.mat_type, UniMaterialTypeTag.Bilin)
    assert_equal(bilin_def.bilin.Ke0, 250.0)
    assert_equal(bilin_def.bilin.nFactor, 0.0)
    assert_true(not bilin_def.bilin.update_capping_slope)

    # HystereticSMMaterial.cpp uses E1p = mom1p / rot1p and defaults pinch to 1.
    var symmetric = lower_hysteretic_sm_envelopes(
        [4.0, 0.125, 6.0, 0.25], [], [], [], 0.0, [], [], False
    )
    assert_equal(symmetric.mat_type, UniMaterialTypeTag.HystereticSM)
    assert_equal(symmetric.p0, 32.0)
    var envelope = symmetric.parameters.value()
    assert_equal(len(envelope[]), 37)
    for i in range(14):
        assert_equal(envelope[][i], envelope[][14 + i])
    assert_equal(envelope[][28], 1.0)
    assert_equal(envelope[][29], 1.0)
    assert_equal(envelope[][30], 0.0)
    assert_equal(envelope[][31], 0.0)

    # Pinching4Material.cpp uses the ratio at the first positive envelope point.
    var pinching: List[Float64] = [
        4.0,
        0.125,
        6.0,
        0.25,
        7.0,
        0.375,
        8.0,
        0.5,
        0.5,
        0.5,
        0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        10.0,
    ]
    var pinching_def = lower_parameterized_material[UniMaterialTypeTag.Pinching4](pinching^, True)
    assert_equal(pinching_def.mat_type, UniMaterialTypeTag.Pinching4)
    assert_equal(pinching_def.p0, 32.0)
    assert_equal(pinching_def.p1, 1.0)

    # Steel4.cpp defaults to no hardening, a large strength limit, and memory of 50 cycles.
    var steel = steel4_default_values(4.0, 200.0)
    var expected: List[Float64] = [
        4.0,
        200.0,
        0.0,
        50.0,
        0.1,
        0.15,
        0.0,
        50.0,
        0.1,
        0.15,
        0.0,
        1.0,
        0.0,
        50.0,
        0.0,
        0.0,
        1.0,
        0.0,
        50.0,
        4.0e8,
        50.0,
        4.0e8,
        50.0,
        50.0,
        0.0,
    ]
    assert_equal(len(steel), len(expected))
    for i in range(len(steel)):
        assert_equal(steel[i], expected[i])
    _expect_packed_definition[UniMaterialTypeTag.Steel4](steel^, 200.0, 25)

    # SteelMP.cpp supplies five optional parameters.
    var steel_mp = lower_steel_mp(4.0, 200.0, 0.05)
    assert_equal(steel_mp.mat_type, UniMaterialTypeTag.SteelMP)
    assert_equal(steel_mp.p0, 4.0)
    assert_equal(steel_mp.p1, 200.0)
    assert_equal(steel_mp.p2, 0.05)
    assert_equal(steel_mp.p3, 20.0)
    assert_equal(steel_mp.p4, 18.5)
    assert_equal(steel_mp.p5, 0.15)
    assert_equal(steel_mp.p6, 0.0)
    assert_equal(steel_mp.p7, 0.0)


def test_raw_steel_and_concrete() raises:
    var steel = lower_steel01[True](False, 50.0, 20000.0, 0.02, 0.0, None, 0.0, None)
    assert_equal(steel.mat_type, UniMaterialTypeTag.Steel01)
    assert_equal(steel.p0, 50.0)
    assert_equal(steel.p1, 20000.0)
    assert_equal(steel.p2, 0.02)
    assert_equal(steel.p3, 0.0)
    # Steel01.h uses 55 for a2 and a4, with a1 and a3 both zero. Strut's
    # typed loader has always stored 1 for absent isotropic scales.
    assert_equal(steel.p4, 1.0)
    assert_equal(steel.p5, 0.0)
    assert_equal(steel.p6, 1.0)
    var thermal = lower_steel01[True](
        True, 50.0, 20000.0, 0.02, 0.1, Optional(Float64(2.0)), 0.3, Optional(Float64(4.0))
    )
    assert_equal(thermal.mat_type, UniMaterialTypeTag.Steel01Thermal)
    assert_equal(thermal.p3, 0.1)
    assert_equal(thermal.p4, 2.0)
    assert_equal(thermal.p5, 0.3)
    assert_equal(thermal.p6, 4.0)

    var concrete01 = lower_concrete[False, True](40.0, 0.002, 8.0, 0.006)
    var concrete02 = lower_concrete[True, True](40.0, 0.002, 8.0, 0.006)
    assert_equal(concrete01.mat_type, UniMaterialTypeTag.Concrete01)
    assert_equal(concrete02.mat_type, UniMaterialTypeTag.Concrete02)
    for defn in [concrete01, concrete02]:
        assert_equal(defn.p0, -40.0)
        assert_equal(defn.p1, -0.002)
        assert_equal(defn.p2, -8.0)
        assert_equal(defn.p3, -0.006)
    # Concrete02.cpp supplies these defaults after normalizing the signs.
    assert_equal(concrete02.p4, 0.1)
    assert_equal(concrete02.p5, 4.0)
    assert_equal(concrete02.p6, 2000.0)


def test_raw_elastic_and_soil() raises:
    var elastic = lower_elastic(120.0, 4.0, 45.0, True)
    assert_equal(elastic.mat_type, UniMaterialTypeTag.Elastic)
    assert_equal(elastic.p0, 120.0)
    assert_equal(elastic.p1, 4.0)
    assert_equal(elastic.p2, 45.0)
    assert_equal(elastic.p3, 1.0)
    var ent = lower_ent(100.0, 0.1, 0.2)
    assert_equal(ent.mat_type, UniMaterialTypeTag.ENT)
    assert_equal(ent.p1, 0.1)
    assert_equal(ent.p2, 0.2)
    var viscous = lower_viscous(120.0, 1.0)
    assert_equal(viscous.mat_type, UniMaterialTypeTag.Viscous)
    assert_equal(viscous.p0, 120.0)

    var names: List[String] = ["PySimple1", "PySimple2", "TzSimple1", "QzSimple1"]
    var tags: List[Int] = [
        UniMaterialTypeTag.PySimple1,
        UniMaterialTypeTag.PySimple2,
        UniMaterialTypeTag.TzSimple1,
        UniMaterialTypeTag.QzSimple1,
    ]
    for index in range(len(names)):
        var soil = lower_simple_soil(names[index], 2, 110.0, 0.02, 0.07, 5.5)
        assert_equal(soil.mat_type, tags[index])
        assert_equal(soil.p0, 2.0)
        assert_equal(soil.p1, 110.0)
        assert_equal(soil.p2, 0.02)
        if names[index] == "TzSimple1":
            assert_equal(soil.p3, 5.5)
            assert_equal(soil.p4, 0.0)
        else:
            assert_equal(soil.p3, 0.07)
            assert_equal(soil.p4, 5.5)


def test_raw_hysteretic_and_modal() raises:
    var smooth = lower_smooth_hysteretic("HystereticSmooth", 200.0, 20.0, 10.0, 1.0, 2.0, 3.0)
    var asym = lower_smooth_hysteretic("HystereticAsym", 200.0, 20.0, 10.0, 1.0, 2.0, 3.0)
    assert_equal(smooth.mat_type, UniMaterialTypeTag.HystereticSmooth)
    assert_equal(asym.mat_type, UniMaterialTypeTag.HystereticAsym)
    for definition in [smooth, asym]:
        assert_equal(definition.p0, 200.0)
        assert_equal(definition.p4, 2.0)
        assert_equal(definition.p5, 3.0)

    var envelope = Array[Float64, 24](fill=0.0)
    envelope[0] = 100.0
    envelope[1] = 0.125
    envelope[3] = 0.25
    envelope[5] = 0.5
    envelope[7] = -0.125
    envelope[9] = -0.25
    envelope[11] = -0.5
    envelope[23] = 0.5
    var bilin = lower_envelope_material[UniMaterialTypeTag.Bilin](envelope)
    var imk = lower_envelope_material[UniMaterialTypeTag.ModIMKPeakOriented](envelope)
    var hysteretic = lower_envelope_material[UniMaterialTypeTag.Hysteretic](envelope)
    assert_equal(bilin.bilin.Ke0, 100.0)
    assert_true(bilin.bilin.update_capping_slope)
    assert_equal(imk.mat_type, UniMaterialTypeTag.ModIMKPeakOriented)
    assert_equal(hysteretic.hysteretic.positive.strain1, 0.125)
    assert_equal(planar_initial_modulus("Bilin", 0.0, 0.0, 0.0, 0.0, envelope, 0.0), 150.0)
    assert_equal(planar_initial_modulus("Hysteretic", 0.0, 0.0, 0.0, 0.0, envelope, 0.0), 800.0)
    assert_equal(planar_initial_modulus("Steel02", 0.0, 1000.0, 0.0, 0.0, envelope, 0.0), 1000.0)
    assert_equal(planar_initial_modulus("ElasticBilin", 0.0, 0.0, 0.0, 0.0, envelope, 300.0), 300.0)
