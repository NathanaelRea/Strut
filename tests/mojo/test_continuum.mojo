from elements.rocking_bc import RockingBC, RockingBCParameters, RockingTrialScratch, _rocking_trial
from elements.rocking_bc_distribution import (
    ELASTIC,
    OPEN,
    YIELD,
    RockingDistribution,
    RockingDistributionTrial,
    RockingSample,
    redistribute_rocking_interval,
)
from std.collections import Array
from std.math import sqrt
from materials.drucker_prager import (
    DruckerPragerDefinition,
    DruckerPragerHistory,
    DruckerPragerVector,
    drucker_prager_trial,
)
from elements.continuum import (
    BRICK_R,
    BRICK_S,
    BRICK_T,
    QUAD_R,
    QUAD_S,
    ContinuumVector,
    continuum_dimension,
    continuum_nodes,
    isotropic_continuum_tangent,
    prepare_continuum,
)
from materials.multi_yield import SoilTangent, SoilTensor, SoilVector
from materials.pm4sand import pm4sand_definition
from materials.pressure_depend_multi_yield import (
    PressureDependMultiYieldDef,
    PressureDependMultiYieldState,
)
from materials.pressure_depend_multi_yield_02 import PressureDependMultiYield02Parameters
from elements.quad4 import QuadPoint, QuadVector, quad4_plane_tangent
from std.testing import assert_almost_equal, assert_equal, assert_false, assert_true
from elements.quad_up import QuadUPVector
from elements.ssp_brick_up import BrickCoordinates, SpatialVector, SSPBrickUPGeometry
from solver.assembly.quad_up_cache import QuadUPAssemblyEntry
from solver.run_case.input_types import ElementInput, MaterialInput, NodeInput


def test_quad4_plane_response() raises:
    var point = QuadPoint(0.0, 0.0, 1.0, [0.0, 2.0, 2.0, 0.0], [0.0, 0.0, 2.0, 2.0])
    # u_x = 2x + 3y, u_y = 5x + 7y.
    var strain = point.strain(QuadVector(0.0, 0.0, 4.0, 10.0, 10.0, 24.0, 6.0, 14.0))
    assert_equal(strain[0], 2.0)
    assert_equal(strain[1], 7.0)
    assert_equal(strain[3], 8.0)

    var tangent = SoilTangent(fill=0.0)
    for i in range(36):
        tangent[i] = Float64(i)
    var plane = quad4_plane_tangent(tangent)
    var expected = [0.0, 1.0, 3.0, 6.0, 7.0, 9.0, 18.0, 19.0, 21.0]
    for i in range(9):
        assert_equal(plane[i], expected[i])


def test_continuum(kind: String) raises:
    var ndf = continuum_dimension(kind)
    var count = continuum_nodes(kind)
    var brick = ndf == 3 and kind != "quad3d"
    var coords: List[ContinuumVector] = []
    for a in range(count):
        var r = materialize[BRICK_R]()[a] if brick else materialize[QUAD_R]()[a]
        var s = materialize[BRICK_S]()[a] if brick else materialize[QUAD_S]()[a]
        var t = materialize[BRICK_T]()[a] if brick else -1
        coords.append(ContinuumVector(Float64(r + 1), Float64(s + 1), Float64(t + 1), 0.0))
    if kind == "quad3d":
        for a in range(count):
            coords[a] = ContinuumVector(coords[a][0], 3.0, coords[a][1], 0.0)

    var components = 6 if brick or kind == "bbarQuad" else 3
    var constitutive = isotropic_continuum_tangent(100.0, 0.25, components, True)
    var element = prepare_continuum(
        kind, coords, 0.5, 2.0, ContinuumVector(3.0, 5.0, 7.0, 0.0), 0.0, constitutive
    )
    var u: List[Float64] = []
    u.resize(ndf * count, 0.0)
    for a in range(count):
        u[ndf * a] = 0.01 * coords[a][0]
    for point in range(len(element.strains)):
        var strain = element.response(u, point, False)
        var stress = element.response(u, point, True)
        assert_almost_equal(strain[0], 0.01, atol=1.0e-12)
        assert_almost_equal(stress[0], 1.2, atol=1.0e-12)
        for i in range(1, components):
            assert_almost_equal(strain[i], 0.0, atol=1.0e-12)
    var force = element.resisting_force(u)
    var measure = 8.0 if brick else 2.0
    var resultant = 0.0
    var mass = 0.0
    var work = 0.0
    for a in range(count):
        var row = a * ndf
        resultant += force[row]
        work += u[row] * (force[row] + element.body_force[row])
        mass += element.lumped_mass[row]
        for b in range(count):
            var col = b * ndf
            assert_almost_equal(
                element.stiffness[row * element.dofs + col],
                element.stiffness[col * element.dofs + row],
                atol=1.0e-12,
            )
            if len(element.mass) > 0:
                mass += element.mass[row * element.dofs + col]
    assert_almost_equal(resultant, -3.0 * measure, atol=1.0e-12)
    assert_almost_equal(mass, 2.0 * measure, atol=1.0e-12)
    assert_almost_equal(work, 0.012 * measure, atol=1.0e-12)
    if kind == "quad3d":
        for i in range(1, element.dofs, 3):
            assert_equal(force[i], 0.0)
            assert_equal(element.lumped_mass[i], 0.0)
    if kind == "stdBrick" or kind == "bbarBrick":
        assert_almost_equal(element.mass[0], 16.0 / 27.0, atol=1.0e-12)
        assert_almost_equal(element.mass[3], 8.0 / 27.0, atol=1.0e-12)
    if kind == "quad8n":
        assert_almost_equal(element.lumped_mass[0], -1.0 / 3.0, atol=1.0e-12)
        assert_almost_equal(element.lumped_mass[8], 4.0 / 3.0, atol=1.0e-12)
    if kind == "SSPquad" or kind == "SSPbrick":
        for a in range(count):
            u[ndf * a] = Float64(materialize[QUAD_R]()[a % 4] * materialize[QUAD_S]()[a % 4])
        force = element.resisting_force(u)
        work = 0.0
        for i in range(element.dofs):
            work += u[i] * (force[i] + element.body_force[i])
        assert_true(work > 0.0)


def main() raises:
    test_rocking_retry_after_restored_state_probe()
    test_rocking_open_interval_preserves_committed_toe_offset()
    test_rocking_two_knot_open_fit_updates_shared_endpoint()
    test_rocking_sliding_force_and_width_gradient()
    test_quad4_plane_response()
    test_drucker_prager_history()
    test_sspbrick_warped_mass()
    test_sspbrick_up_warped_stabilization()
    test_pdmy02_stationary_stage_entry()
    test_pdmy02_rejected_trial_preserves_damage()
    test_ssp_quad_up_pm4sand_response()
    test_nine_four_quad_up_body_force_accumulation()
    for kind in [
        "stdBrick",
        "bbarBrick",
        "SSPbrick",
        "SSPquad",
        "enhancedQuad",
        "bbarQuad",
        "quad8n",
        "quad9n",
        "quad3d",
    ]:
        test_continuum(kind)


def test_drucker_prager_history() raises:
    var material = DruckerPragerDefinition(
        27777.78, 9259.26, 5.0, 0.398, 0.398, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0
    )
    var strain = DruckerPragerVector(fill=0.0)
    strain[3] = 0.002
    var virgin = DruckerPragerHistory()
    var trial = drucker_prager_trial(material, virgin, strain)
    var gamma = (
        sqrt(2.0) * material.shear * strain[3] - sqrt(2.0 / 3.0) * material.yield_stress
    ) / (2.0 * material.shear + 9.0 * material.bulk * material.friction * material.dilation)
    assert_almost_equal(trial.history.plastic[3], sqrt(2.0) * gamma, atol=1.0e-12)
    assert_almost_equal(
        trial.stress[3], material.shear * (strain[3] - sqrt(2.0) * gamma), atol=1.0e-12
    )
    var perturbation = strain.copy()
    perturbation[3] -= 1.0e-7
    var unloaded = drucker_prager_trial(material, trial.history, perturbation)
    var retried = drucker_prager_trial(material, virgin, perturbation)
    assert_equal(unloaded.history.plastic[3], trial.history.plastic[3])
    assert_true(retried.history.plastic[3] < unloaded.history.plastic[3])
    assert_almost_equal(
        unloaded.stress[3] - trial.stress[3], -material.shear * 1.0e-7, atol=1.0e-10
    )

    for fraction in [0.0, 0.6]:
        material.hardening = 4400.0
        material.isotropic_fraction = fraction
        var hardening = (1.0 - fraction) * material.hardening
        var return_map_modulus = (
            2.0 * material.shear
            + 2.0 / 3.0 * material.hardening
            + 9.0 * material.bulk * material.friction * material.dilation
        )
        var shear_trial_norm = sqrt(2.0) * material.shear * strain[3]
        var gamma_h = (
            shear_trial_norm - sqrt(2.0 / 3.0) * material.yield_stress
        ) / return_map_modulus
        var norm = shear_trial_norm - (2.0 * material.shear - 2.0 / 3.0 * hardening) * gamma_h
        var hardened = drucker_prager_trial(material, virgin, strain)
        assert_almost_equal(hardened.shifted_deviator_norm, norm, atol=1.0e-12)
        assert_almost_equal(
            hardened.stress[3],
            material.shear * (strain[3] - sqrt(2.0) * gamma_h),
            atol=1.0e-12,
        )
        assert_almost_equal(
            hardened.tangent[28],
            material.shear - 2.0 * material.shear * material.shear * gamma_h / norm,
            atol=1.0e-10,
        )


def test_sspbrick_warped_mass() raises:
    var coords: List[ContinuumVector] = []
    for a in range(8):
        var r = Float64(materialize[BRICK_R]()[a])
        var s = Float64(materialize[BRICK_S]()[a])
        var t = Float64(materialize[BRICK_T]()[a])
        coords.append(ContinuumVector(r * (2.0 + 0.2 * t), s * (1.0 + 0.3 * t), t, 0.0))
    # J = 2 + 0.8t + 0.06t². OpenSees omits the linear term and
    # weights the even term by the center determinant.
    var tangent = isotropic_continuum_tangent(100.0, 0.25, 6, True)
    var element = prepare_continuum(
        "SSPbrick", coords, 1.0, 2.0, ContinuumVector(3.0, 0.0, 0.0, 0.0), 0.0, tangent
    )
    for a in range(8):
        assert_almost_equal(element.lumped_mass[3 * a], 4.08, atol=1.0e-12)
        assert_almost_equal(element.body_force[3 * a], 6.12, atol=1.0e-12)


def test_sspbrick_up_warped_stabilization() raises:
    # A distorted brick exercises the coupled hourglass and enhanced modes.
    var coordinates = BrickCoordinates(
        SpatialVector(0.11, 0.22, 0.33),
        SpatialVector(1.13, 0.27, 0.25),
        SpatialVector(1.23, 1.17, 0.27),
        SpatialVector(-0.07, 1.19, 0.35),
        SpatialVector(0.21, 0.15, 1.57),
        SpatialVector(1.25, 0.20, 1.25),
        SpatialVector(1.03, 1.19, 1.31),
        SpatialVector(-0.25, 1.19, 1.22),
    )
    var tangent = SoilTangent(fill=0.0)
    var shear = 1.3e5
    var lame = 2.6e5 - 2.0 * shear / 3.0
    tangent[0] = 2.0 * shear + lame
    tangent[1] = lame
    tangent[21] = shear
    var geometry = SSPBrickUPGeometry(coordinates, tangent)
    # OpenSees 3.8.0 SSPbrickUP::GetStab, including the u-p DOF stride here.
    assert_almost_equal(geometry.volume, 1.1725228333333333, atol=1.0e-15)
    assert_almost_equal(geometry.gradient[4][1], -0.28221198819582327, atol=1.0e-15)
    assert_almost_equal(geometry.stabilization[0], 24658.84834854977, atol=2.0e-11)
    assert_almost_equal(geometry.stabilization[2 * 32 + 13], 2569.8875333019273, atol=4.0e-12)
    assert_almost_equal(geometry.stabilization[17 * 32 + 2], 158.33333894926227, atol=4.0e-12)


def _pdmy02_test_material() -> PressureDependMultiYieldDef:
    return PressureDependMultiYieldDef(
        60000.0,
        160000.0,
        31.0,
        0.1,
        101.0,
        0.5,
        26.0,
        0.087,
        0.06,
        3.0,
        0.0,
        0.0,
        0.0,
        20,
        [],
        0.85,
        0.9,
        0.02,
        0.7,
        101.0,
        0.1,
        0.0,
        1.0,
        PressureDependMultiYield02Parameters(True, 5.0, 0.0, 0.27, 1.0, 0.0),
    )


def test_pdmy02_stationary_stage_entry() raises:
    var material = _pdmy02_test_material()
    var state = PressureDependMultiYieldState(material)
    # The committed tensors come from element 8, integration point 2,
    # at the end of elastic gravity in the compliant 9_4_QuadUP column.
    state.stress_c = SoilTensor(
        SoilVector(
            -14.38332517300047,
            -28.76665040799517,
            -14.383325193665215,
            1.1944650997464112e-08,
            0.0,
            0.0,
        )
    )
    var strain = SoilVector(
        1.7220617724819e-13, -0.00011986104345274961, 0.0, 1.9907751662440188e-13, 0.0, 0.0
    )
    var committed_strain = strain
    committed_strain[3] *= 0.5
    state.strain_c = SoilTensor(committed_strain)

    state.set_trial_strain(material, 1, strain)
    var tangent = state.tangent(material, 1, 2)
    assert_equal(state._active_c, 11)
    assert_equal(state._active_t, 0)
    assert_almost_equal(tangent[0], 9569.398272598639, atol=1.0e-9)
    assert_almost_equal(tangent[21], 2392.3495681496597, atol=1.0e-9)


def test_pdmy02_rejected_trial_preserves_damage() raises:
    var material = _pdmy02_test_material()
    var state = PressureDependMultiYieldState(material)
    var confined = SoilVector(-0.0001, -0.0001, -0.0001, 0.0, 0.0, 0.0)
    state.set_trial_strain(material, 0, confined)
    state.commit(0)

    # Seed the values written by a rejected contraction trial. The next
    # trial restores the committed phase-zone strain and keeps the damage.
    state._history02_t.damage = 0.75
    state._history02_t.max_dilative_strain = 0.01
    state.set_trial_strain(material, 1, confined)
    assert_equal(state._history02_t.damage, 0.75)
    assert_equal(state._history02_t.max_dilative_strain, 0.0)

    state._history02_t.damage = 0.5
    state._history02_t.max_dilative_strain = 0.02
    state.revert()
    assert_equal(state._history02_t.damage, 0.5)
    assert_equal(state._history02_t.max_dilative_strain, 0.0)


def test_rocking_open_interval_preserves_committed_toe_offset() raises:
    # Toe distribution measured from pinned OpenSees 3.8.0 immediately before
    # the first differing commit. The final stress sample supplies the span.
    var stresses: List[RockingSample] = [
        RockingSample(-1.0, -7.086209167190326e-10),
        RockingSample(-0.9999208600536257, -2.676399164609687e-07),
        RockingSample(-0.9998979095835284, -5.181686065012691e-06),
        RockingSample(-0.9998951337899221, -5.7760258681809056e-06),
        RockingSample(-0.9998949061417771, -5.856294852557891e-06),
        RockingSample(-0.8571428571428572, -0.0),
    ]
    var offsets: List[RockingSample] = [
        RockingSample(-1.0, -0.0009776465438435381),
        RockingSample(-0.9999208600536257, -0.0009697399379782833),
        RockingSample(-0.9998979095835284, -0.0009674470337018124),
        RockingSample(-0.9998951337899221, -0.0009671697138035888),
        RockingSample(-0.9998949061417771, -0.0009671469702708084),
        RockingSample(-0.8571428571428572, 0.0),
    ]
    var opening: List[Float64] = [
        1.440691939073417e-06,
        1.6741799373606128e-07,
        1.8105989463591803e-08,
        4.743527664309475e-11,
        8.867376166568457e-19,
        0.0,
    ]
    var categories: List[Int] = [OPEN, OPEN, OPEN, OPEN, ELASTIC]
    var trial = RockingDistributionTrial(
        RockingDistribution(stresses^, offsets^), opening^, categories^
    )
    var fitted = redistribute_rocking_interval(trial, -0.001)
    assert_equal(fitted.offsets[1].coordinate, -0.9998978887885553)
    assert_equal(fitted.offsets[1].value, -0.0009674449561459867)


def test_rocking_two_knot_open_fit_updates_shared_endpoint() raises:
    var stress: List[RockingSample] = [
        RockingSample(-1.0, -0.03),
        RockingSample(-0.5, -0.03),
        RockingSample(0.0, -0.02),
    ]
    var offsets: List[RockingSample] = [
        RockingSample(-1.0, -0.1),
        RockingSample(-0.5, -0.1),
        RockingSample(0.0, -0.1),
    ]
    var trial = RockingDistributionTrial(
        RockingDistribution(stress^, offsets^), [0.0, 0.0, 1.0], [YIELD, OPEN]
    )
    var fitted = redistribute_rocking_interval(trial, -0.03)
    assert_equal(len(fitted.stresses), 3)
    assert_equal(fitted.stresses[0].value, -0.03)
    # The open fit round-trips its endpoint through the stress normalization.
    assert_equal(fitted.stresses[1].value, -0.029999999999999995)
    assert_equal(fitted.offsets[1].value, -0.1)


def test_rocking_sliding_force_and_width_gradient() raises:
    var parameters = RockingBCParameters(
        3,
        500000.0,
        0.0,
        -4000.0,
        0.7,
        1.0,
        0.0,
        1.0e-13,
        50,
        1,
        1.0,
        0.4,
        1.0,
        0.001,
        1.0,
        1.0e-8,
        False,
    )
    var element = RockingBC(parameters, 2.0, 0.0)
    var contact_widths: List[Float64] = [0.00011, 0.00006, -0.00018]
    var contact_displacement: List[Float64] = [0.0, 0.003, -0.0002, -0.000015, -0.00003, -0.01]
    # Values from the pinned contact integration and sliding derivative formulas.
    var trial = _rocking_trial(parameters.points)
    var scratch = RockingTrialScratch(parameters.points - 1)
    element.trial_state(contact_widths, contact_displacement, 77.32277236788602, 2, trial, scratch)
    assert_equal(trial.slip_width_gradient[1], 1.0863920813804044)
    assert_equal(trial.slip_width_gradient[2], 1.2406346655978773)

    var committed_shear_damping = 0.001
    element.committed.raw_damping_force[2] = committed_shear_damping
    var widths: List[Float64] = [0.001, 0.001, 0.001]
    var local = List[Float64](length=6, fill=0.0)
    # update() uses beta_Dt = -1 for a dynamic update at the committed time.
    element.trial_state(widths, local, -1.0, -1, trial, scratch)
    assert_equal(trial.sliding_mode, 2)
    assert_equal(trial.slip, committed_shear_damping / element.k1)
    assert_almost_equal(trial.local_force[2], 0.0, atol=1.0e-12)


def test_rocking_retry_after_restored_state_probe() raises:
    var parameters = RockingBCParameters(
        15,
        24197124.66475371,
        0.0,
        -24197.12466475371,
        1.0,
        1.0,
        0.0,
        1.0e-15,
        50,
        1,
        1.0,
        0.4,
        1.0,
        0.001,
        1.0,
        1.0e-8,
        False,
    )
    var element = RockingBC(parameters, 0.0, -2.4665774377934467)
    var stiffness = List[Float64](length=36, fill=0.0)
    var static_displacement: List[Float64] = [0.0, -0.00002, 0.0, 0.0, 0.0, 0.0]
    _ = element.evaluate(static_displacement, True, stiffness)
    assert_false(element.failed)
    element.commit()

    element.dynamic = True
    element.stiffness_damping = 0.0007732277236781
    element.trial_time = 0.00001
    var committed_displacement: List[Float64] = [0.00068, -0.000015, -0.00029, 0.0, 0.0, 0.0]
    var force = element.evaluate(committed_displacement, True, stiffness)
    assert_false(element.failed)
    element.commit()
    var widths = element.trial_width.copy()
    var committed_stiffness = stiffness.copy()

    var after_commit = element.copy()
    _ = after_commit.evaluate(committed_displacement, True, stiffness)
    assert_true(stiffness[0] != committed_stiffness[0])

    element.parameters.limit_errors = True
    element.trial_time = 0.00002
    var rejected_displacement: List[Float64] = [0.001, -0.0001, -0.0003, 0.0, 0.0, 0.0]
    _ = element.evaluate(rejected_displacement, True, stiffness)
    assert_true(element.failed)
    element.revert()
    var no_probe = element.copy()
    var restored_force = element.evaluate(committed_displacement, True, stiffness)
    assert_false(element.failed)
    for i in range(len(force)):
        assert_equal(restored_force[i], force[i])
    for i in range(len(widths)):
        assert_equal(element.trial_width[i], widths[i])
    for i in range(len(stiffness)):
        assert_equal(stiffness[i], committed_stiffness[i])

    element.trial_time = 0.00001001
    no_probe.trial_time = element.trial_time
    var retry_displacement: List[Float64] = [0.000680001, -0.000015, -0.00029, 0.0, 0.0, 0.0]
    var unprobed_stiffness: List[Float64] = []
    var unprobed_force = no_probe.evaluate(retry_displacement, True, unprobed_stiffness)
    var retry_force = element.evaluate(retry_displacement, True, stiffness)
    assert_false(element.failed)
    for i in range(len(force)):
        assert_equal(retry_force[i], unprobed_force[i])
    for i in range(len(widths)):
        assert_equal(element.trial_width[i], no_probe.trial_width[i])
    for i in range(len(stiffness)):
        assert_equal(stiffness[i], unprobed_stiffness[i])


def test_ssp_quad_up_pm4sand_response() raises:
    var nodes: List[NodeInput] = [
        NodeInput(1, 0.0, 0.0, 0.0, False),
        NodeInput(2, 1.0, 0.0, 0.0, False),
        NodeInput(3, 1.0, 1.0, 0.0, False),
        NodeInput(4, 0.0, 1.0, 0.0, False),
    ]
    var element = ElementInput()
    element.type = "SSPquadUP"
    element.node_count = 4
    element.dof_count = 12
    element.thickness = 1.0
    element.up_bulk = 2.2e6
    var material = MaterialInput()
    material.type = "PM4Sand"
    material.rho = 1.42
    var parameters = Array[Float64, 28](fill=-1.0)
    parameters[0] = 0.5
    parameters[1] = 476.0
    parameters[2] = 0.53
    parameters[3] = material.rho
    parameters[4] = 101.325
    parameters[15] = 1.0 / 3.0
    parameters[24] = 5.0
    parameters[25] = 0.0
    parameters[26] = 1.0e-8
    parameters[27] = 1.0e-8
    material.pm4sand = pm4sand_definition(parameters)
    var cache = QuadUPAssemblyEntry(0, element, nodes, [0, 1, 2, 3], 0, material, [], [])
    var u = QuadUPVector(fill=0.0)
    var force = QuadUPVector(fill=0.0)
    var tangent: List[Float64] = []
    cache.evaluate([], [], u, True, force, tangent)
    # OpenSees uses the material's initial tangent in the hourglass matrix.
    assert_equal(tangent[0], 64307.6)

    u[6] = 7.0000000000001e-05
    u[7] = -0.0010503369663932064
    u[9] = 7.5000000000001e-05
    u[10] = u[7]

    # OpenSees 3.8.0 at step 164 of the PM4Sand cyclic calibration.
    # Grouping contributions by node changes this shear strain.
    assert_equal(cache.point_strain(0, u)[3], 7.2500000000001e-05)


def test_nine_four_quad_up_body_force_accumulation() raises:
    var nodes: List[NodeInput] = [
        NodeInput(1, 0.0, 0.0, 0.0, False),
        NodeInput(2, 1.0, 0.0, 0.0, False),
        NodeInput(3, 1.0, 2.0, 0.0, False),
        NodeInput(4, 0.0, 2.0, 0.0, False),
        NodeInput(5, 0.5, 0.0, 0.0, False),
        NodeInput(6, 1.0, 1.0, 0.0, False),
        NodeInput(7, 0.5, 2.0, 0.0, False),
        NodeInput(8, 0.0, 1.0, 0.0, False),
        NodeInput(9, 0.5, 1.0, 0.0, False),
    ]
    var element = ElementInput()
    element.type = "9_4_QuadUP"
    element.node_count = 9
    element.dof_count = 22
    element.thickness = 1.0
    element.up_bulk = 5.5e6
    element.quad_body_x = 9.81 * 0.02
    element.quad_body_y = -9.81 * sqrt(1.0 - 0.02 * 0.02)
    var material = MaterialInput()
    material.type = "ElasticIsotropic"
    material.E = 1.0e4
    material.nu = 0.25
    material.rho = 2.0

    var cache = QuadUPAssemblyEntry(
        0, element, nodes, [0, 1, 2, 3, 4, 5, 6, 7, 8], 0, material, [], []
    )
    var force = QuadUPVector(fill=0.0)
    var matrix: List[Float64] = []
    cache.evaluate([], [], QuadUPVector(fill=0.0), False, force, matrix)

    # OpenSees 3.8.0 eleResponse force for the undeformed loose-gravity geometry.
    # A separate body-force sum changes the rounding that seeds the plastic stage.
    assert_equal(force[1], 1.0897819781956395)
    assert_equal(force[3], -0.021800000000000003)
