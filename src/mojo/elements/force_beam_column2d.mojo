from elements.elastic_force_beam_sections import (
    elastic_force_section_flexibilities,
    elastic_force_update_basic,
    elastic_force_point_deformation,
)
from elements.mixed_beam_column import (
    MixedBeamLinearization,
    MixedBeamState,
    MixedSectionState,
    mixed_section_shape,
    read_mixed_beam_history,
    write_mixed_beam_history,
)
from elements.mixed_beam_column_geometry import mixed_elastic_geometric_response
from elements.mixed_beam_column_elastic import mixed_elastic_bending
from std.collections import Array, List
from std.ffi import external_call
from std.math import atan2, hypot, sqrt
from std.os import abort
from std.time import perf_counter_ns
from std.utils import StaticTuple

from elements.beam_loads import (
    beam2d_basic_fixed_end_and_reactions,
    beam2d_section_load_response,
    beam2d_thermal_load,
)
from elements.beam_integration import (
    BeamIntegrationCache,
    beam_integration_cache_ensure,
    tabulated_lobatto_cache_ensure,
    tabulated_legendre_cache_ensure,
)
from elements.nd_beam_column import (
    nd_force_beam_response,
    nd_initial_basic_stiffness,
    planar_integrated_elastic_basic,
)
from sections.nd_fiber import NDSectionResponse, SectionVector
from tag_types import ElementTypeTag
from elements.hinge_radau2d import HingeRadau2d
from elements.force_beam_column_cbdi import cbdi_elastic_basic_state, cbdi_elastic_2d_update
from elements.utils import (
    _beam2d_transform_force_local_to_global_in_place,
    _beam2d_transform_stiffness_local_to_global_in_place,
    _beam2d_transform_u_global_to_local,
    _ensure_zero_matrix,
    _ensure_zero_vector,
    _invert_3x3_values,
    _zero_matrix,
)
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_set_trial_strain,
)
from solver.profile import RuntimeProfileMetrics
from solver.rocking_numeric import use_frame_lapack, invert_small_lapack, solve_small_lapack
from solver.run_case.input_types import ElementLoadInput, SectionInput
from sections.thermal_profile2d import ThermalProfile2d
from sections import (
    FIBER_SECTION2D_BATCH_FLAG_CORRECTOR,
    FIBER_SECTION2D_BATCH_FLAG_PREDICTOR,
    FiberSection2dBatchPoint,
    FiberSection2dBatchProfile,
    FiberSection2dBatchResult,
    FiberCell,
    FiberSection2dDef,
    FiberSection2dResponse,
    fiber_section2d_batch_eval_same_def,
    fiber_section2d_batch_profile_note_definition,
    fiber_section2d_batch_profile_reset,
    fiber_section2d_set_trial_from_offset,
)


struct ForceBeamColumn2dScratch(Copyable, Movable):
    var reuse_trial_state: Bool
    var pending_displacement_increment: List[Float64]
    var element_displacement_increment: Optional[Array[Float64, 6]]
    var read_committed_tangent: Bool
    var update_after_revert: Bool
    var compatibility_failed: Bool
    var mixed_end_force: StaticTuple[Float64, 3]
    var integration_cache: BeamIntegrationCache
    var section_load_axial: List[Float64]
    var section_load_moment: List[Float64]
    var u_local: List[Float64]
    var geometry_valid: List[Bool]
    var load_valid: List[Bool]
    var cached_length: List[Float64]
    var cached_inv_length: List[Float64]
    var cached_cos: List[Float64]
    var cached_sin: List[Float64]
    var basic_map_cache: List[List[Float64]]
    var section_load_axial_cache: List[List[Float64]]
    var section_load_moment_cache: List[List[Float64]]
    var fixed_end_cache: List[List[Float64]]
    var section_batch_points: List[FiberSection2dBatchPoint]
    var section_batch_results: List[FiberSection2dBatchResult]
    var section_batch_profile: FiberSection2dBatchProfile
    var newmark_force: List[Float64]
    var newmark_tangent: List[Float64]
    var recorder_force_slots: List[Int]
    var recorder_forces: List[Array[Float64, 6]]

    @inline(.never)
    def __deinit__(deinit self):
        # Share workspace cleanup across the assembly callers' error paths.
        pass

    def __init__(out self):
        self.reuse_trial_state = False
        self.pending_displacement_increment = []
        self.element_displacement_increment = None
        self.read_committed_tangent = False
        self.update_after_revert = False
        self.compatibility_failed = False
        self.mixed_end_force = StaticTuple[Float64, 3](fill=0.0)
        self.integration_cache = BeamIntegrationCache()
        self.section_load_axial = []
        self.section_load_moment = []
        self.u_local = []
        self.geometry_valid = []
        self.load_valid = []
        self.cached_length = []
        self.cached_inv_length = []
        self.cached_cos = []
        self.cached_sin = []
        self.basic_map_cache = []
        self.section_load_axial_cache = []
        self.section_load_moment_cache = []
        self.fixed_end_cache = []
        self.section_batch_points = []
        self.section_batch_results = []
        self.section_batch_profile = FiberSection2dBatchProfile()
        self.newmark_force = []
        self.newmark_tangent = []
        self.recorder_force_slots = []
        self.recorder_forces = []

    def set_static_increment(
        mut self,
        free: List[Int],
        solution: List[Float64],
        total_dofs: Int,
        scale: Float64 = 1.0,
    ):
        # Static integrators call Node::incrTrialDisp, preserving the solved
        # correction separately from its rounded sum with trial displacement.
        self.pending_displacement_increment.resize(total_dofs, 0.0)
        for i in range(len(free)):
            self.pending_displacement_increment[free[i]] = scale * solution[i]


def reset_force_beam_column2d_scratch(mut scratch: ForceBeamColumn2dScratch):
    scratch.integration_cache.is_valid = False
    scratch.pending_displacement_increment.clear()
    scratch.element_displacement_increment = None
    scratch.newmark_force.clear()
    scratch.newmark_tangent.clear()
    scratch.recorder_force_slots.clear()
    scratch.recorder_forces.clear()
    scratch.geometry_valid = []
    scratch.load_valid = []
    scratch.cached_length = []
    scratch.cached_inv_length = []
    scratch.cached_cos = []
    scratch.cached_sin = []
    scratch.basic_map_cache = []
    scratch.section_load_axial_cache = []
    scratch.section_load_moment_cache = []
    scratch.fixed_end_cache = []
    scratch.section_batch_points = []
    scratch.section_batch_results = []
    fiber_section2d_batch_profile_reset(scratch.section_batch_profile)


def invalidate_force_beam_column2d_load_cache(mut scratch: ForceBeamColumn2dScratch):
    for i in range(len(scratch.load_valid)):
        scratch.load_valid[i] = False


def _evaluate_force_beam_column2d_section_batch(
    mut sec_def: FiberSection2dDef,
    hinges: HingeRadau2d,
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_state_ids: List[Int],
    elem_state_offset: Int,
    mut scratch: ForceBeamColumn2dScratch,
    thermal: ThermalProfile2d,
) -> Bool:
    if hinges.is_defined():
        scratch.section_batch_results.clear()
        for ip in range(len(scratch.section_batch_points)):
            ref point = scratch.section_batch_points[ip]
            var ea = hinges.elastic_ea
            var ei = hinges.elastic_ei
            var axial_force = ea * point.eps0
            var bending_moment = ei * point.kappa
            if ip == 0 or ip == 5:
                var material = hinges.material_indices(ip)
                var offset = elem_state_offset + (0 if ip == 0 else 2)
                var yield_index = sec_def.hinge_yield_indices.get(offset, -1)
                if yield_index >= 0:
                    var response = sec_def.yield_points[yield_index].evaluate(
                        point.eps0, point.kappa
                    )
                    var valid, f00, f01, f11 = _fiber_section2d_response_flexibility(response)
                    if not valid:
                        return False
                    scratch.section_batch_results.append(
                        FiberSection2dBatchResult(response, True, f00, f01, f11)
                    )
                    continue
                ref axial = uniaxial_states[elem_state_ids[offset]]
                ref flexural = uniaxial_states[elem_state_ids[offset + 1]]
                uniaxial_set_trial_strain(uniaxial_defs[material[0]], axial, point.eps0)
                uniaxial_set_trial_strain(uniaxial_defs[material[1]], flexural, point.kappa)
                axial_force = axial.sig_t
                bending_moment = flexural.sig_t
                ea = axial.tangent_t
                ei = flexural.tangent_t
            if ea == 0.0 or ei == 0.0:
                return False
            scratch.section_batch_results.append(
                FiberSection2dBatchResult(
                    FiberSection2dResponse(axial_force, bending_moment, ea, 0.0, ei),
                    True,
                    1.0 / ea,
                    0.0,
                    1.0 / ei,
                )
            )
        return True
    return fiber_section2d_batch_eval_same_def(
        sec_def,
        uniaxial_states,
        scratch.section_batch_points,
        scratch.section_batch_results,
        scratch.section_batch_profile,
        thermal,
        allow_zero_tangent=not sec_def.yield_section,
    )


@always_inline
def _beam2d_local_basic_map(col: Int, inv_L: Float64) -> Tuple[Float64, Float64, Float64]:
    if col == 0:
        return (-1.0, 0.0, 0.0)
    if col == 1:
        return (0.0, inv_L, inv_L)
    if col == 2:
        return (0.0, 1.0, 0.0)
    if col == 3:
        return (1.0, 0.0, 0.0)
    if col == 4:
        return (0.0, -inv_L, -inv_L)
    return (0.0, 0.0, 1.0)


@always_inline
def _basic_displacement_norm(a: Float64, b: Float64, c: Float64) -> Float64:
    return sqrt(a * a + b * b + c * c)


comptime BASIC_DISPLACEMENT_EPSILON = 2.220446049250313e-16


def _ensure_force_beam_column2d_integration(
    mut cache: BeamIntegrationCache, integration: String, points: Int, section: FiberSection2dDef
):
    if (
        integration == "Lobatto"
        and 2 <= points <= 10
        and not section.mixed
        and not section.elastic_force_points
        and not section.nd_section
    ):
        tabulated_lobatto_cache_ensure(cache, points)
    else:
        beam_integration_cache_ensure(cache, integration, points)


def _fiber_section2d_set_trial_from_offset(
    mut sec_def: FiberSection2dDef,
    mut uniaxial_states: List[UniMaterialState],
    section_state_offset: Int,
    section_state_count: Int,
    eps0: Float64,
    kappa: Float64,
    thermal: ThermalProfile2d = ThermalProfile2d(),
) -> FiberSection2dResponse:
    return fiber_section2d_set_trial_from_offset(
        sec_def,
        uniaxial_states,
        section_state_offset,
        section_state_count,
        eps0,
        kappa,
        thermal,
    )


def _fiber_section2d_initial_flexibility(
    sec_def: FiberSection2dDef,
) -> Tuple[Bool, Float64, Float64, Float64]:
    if not sec_def.initial_flex_valid:
        return (False, 0.0, 0.0, 0.0)
    return (
        True,
        sec_def.initial_f00,
        sec_def.initial_f01,
        sec_def.initial_f11,
    )


def _fiber_section2d_response_flexibility(
    resp: FiberSection2dResponse,
) -> Tuple[Bool, Float64, Float64, Float64]:
    var det = resp.k11 * resp.k22 - resp.k12 * resp.k12
    if abs(det) <= 1.0e-40:
        return (False, 0.0, 0.0, 0.0)
    var inv_det = 1.0 / det
    return (True, resp.k22 * inv_det, -resp.k12 * inv_det, resp.k11 * inv_det)


def _fiber_section2d_all_materials_elastic(sec_def: FiberSection2dDef) -> Bool:
    return not sec_def.yield_section and sec_def.nonlinear_count == 0


@always_inline
def _set_force_beam_column2d_trial_basic_deformation(
    mut force_basic_q_state: List[Float64],
    basic_state_offset: Int,
    v0: Float64,
    v1: Float64,
    v2: Float64,
):
    force_basic_q_state[basic_state_offset] = v0
    force_basic_q_state[basic_state_offset + 1] = v1
    force_basic_q_state[basic_state_offset + 2] = v2


def _ensure_force_beam_column2d_cache_slot(mut scratch: ForceBeamColumn2dScratch, elem_index: Int):
    if elem_index < 0:
        return
    var needed = elem_index + 1
    if len(scratch.geometry_valid) < needed:
        scratch.geometry_valid.resize(needed, False)
        scratch.load_valid.resize(needed, False)
        scratch.cached_length.resize(needed, 0.0)
        scratch.cached_inv_length.resize(needed, 0.0)
        scratch.cached_cos.resize(needed, 0.0)
        scratch.cached_sin.resize(needed, 0.0)
        while len(scratch.basic_map_cache) < needed:
            scratch.basic_map_cache.append(List[Float64]())
        while len(scratch.section_load_axial_cache) < needed:
            scratch.section_load_axial_cache.append(List[Float64]())
        while len(scratch.section_load_moment_cache) < needed:
            scratch.section_load_moment_cache.append(List[Float64]())
        while len(scratch.fixed_end_cache) < needed:
            scratch.fixed_end_cache.append(List[Float64]())


def _ensure_force_beam_column2d_geometry_cache(
    elem_index: Int,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    mut scratch: ForceBeamColumn2dScratch,
):
    if elem_index < 0:
        return
    _ensure_force_beam_column2d_cache_slot(scratch, elem_index)
    if scratch.geometry_valid[elem_index]:
        return
    var dx = x2 - x1
    var dy = y2 - y1
    var L = sqrt(dx * dx + dy * dy)
    if L == 0.0:
        abort("zero-length element")
    var inv_L = 1.0 / L
    scratch.cached_length[elem_index] = L
    scratch.cached_inv_length[elem_index] = inv_L
    scratch.cached_cos[elem_index] = dx / L
    scratch.cached_sin[elem_index] = dy / L

    var basic_map = scratch.basic_map_cache[elem_index].copy()
    basic_map.resize(18, 0.0)
    for a in range(6):
        var a0: Float64
        var a1: Float64
        var a2: Float64
        (a0, a1, a2) = _beam2d_local_basic_map(a, inv_L)
        var offset = 3 * a
        basic_map[offset] = a0
        basic_map[offset + 1] = a1
        basic_map[offset + 2] = a2
    scratch.basic_map_cache[elem_index] = basic_map^
    scratch.geometry_valid[elem_index] = True


def _ensure_force_beam_column2d_load_cache(
    elem_index: Int,
    num_int_pts: Int,
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    mut scratch: ForceBeamColumn2dScratch,
):
    if elem_index < 0:
        return
    _ensure_force_beam_column2d_cache_slot(scratch, elem_index)
    if scratch.load_valid[elem_index]:
        return
    var L = scratch.cached_length[elem_index]
    var axial = scratch.section_load_axial_cache[elem_index].copy()
    var moment = scratch.section_load_moment_cache[elem_index].copy()
    axial.resize(num_int_pts, 0.0)
    moment.resize(num_int_pts, 0.0)
    for ip in range(num_int_pts):
        var loads = beam2d_section_load_response(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            elem_index,
            load_scale,
            scratch.integration_cache.xis[ip] * L,
            L,
        )
        axial[ip] = loads[0]
        moment[ip] = loads[1]
    scratch.section_load_axial_cache[elem_index] = axial^
    scratch.section_load_moment_cache[elem_index] = moment^

    var fixed_end = scratch.fixed_end_cache[elem_index].copy()
    fixed_end.resize(6, 0.0)
    var fixed = beam2d_basic_fixed_end_and_reactions(
        element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale, L
    )
    fixed_end[0] = fixed[0]
    fixed_end[1] = fixed[1]
    fixed_end[2] = fixed[2]
    fixed_end[3] = fixed[3]
    fixed_end[4] = fixed[4]
    fixed_end[5] = fixed[5]
    scratch.fixed_end_cache[elem_index] = fixed_end^
    scratch.load_valid[elem_index] = True


def _force_beam_column2d_corotational_basic_to_global(
    L: Float64,
    c: Float64,
    s: Float64,
    u_local: List[Float64],
    q0: Float64,
    q1: Float64,
    q2: Float64,
    k00: Float64,
    k01: Float64,
    k02: Float64,
    k10: Float64,
    k11: Float64,
    k12: Float64,
    k20: Float64,
    k21: Float64,
    k22: Float64,
    fixed_end: Tuple[Float64, Float64, Float64, Float64, Float64, Float64],
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
    thermal_load: Tuple[Float64, Float64, Float64] = (0.0, 0.0, 0.0),
):
    var dulx = u_local[3] - u_local[0]
    var duly = u_local[4] - u_local[1]
    var Lx = L + dulx
    var Ly = duly
    var Ln = sqrt(Lx * Lx + Ly * Ly)
    if Ln == 0.0:
        abort("zero-length element")

    var cos_alpha = Lx / Ln
    var sin_alpha = Ly / Ln
    var Tbl: List[List[Float64]] = [
        [-cos_alpha, -sin_alpha, 0.0, cos_alpha, sin_alpha, 0.0],
        [
            -sin_alpha / Ln,
            cos_alpha / Ln,
            1.0,
            sin_alpha / Ln,
            -cos_alpha / Ln,
            0.0,
        ],
        [
            -sin_alpha / Ln,
            cos_alpha / Ln,
            0.0,
            sin_alpha / Ln,
            -cos_alpha / Ln,
            1.0,
        ],
    ]

    _ensure_zero_matrix(k_global_out, 6, 6)
    var basic = StaticTuple[Float64, 9](k00, k01, k02, k10, k11, k12, k20, k21, k22)
    # Match Matrix::addMatrixTripleProduct by forming Kb * Tbl before Tblᵀ.
    for j in range(6):
        var mapped = StaticTuple[Float64, 3](fill=0.0)
        for i in range(3):
            for k in range(3):
                mapped[i] += basic[3 * i + k] * Tbl[k][j]
        for i in range(6):
            var value = 0.0
            for k in range(3):
                value += Tbl[k][i] * mapped[k]
            k_global_out[i][j] = value

    var s2 = sin_alpha * sin_alpha
    var c2 = cos_alpha * cos_alpha
    var cs = sin_alpha * cos_alpha

    var kg0: List[List[Float64]] = []
    _ensure_zero_matrix(kg0, 6, 6)
    kg0[0][0] = s2
    kg0[3][3] = s2
    kg0[0][1] = -cs
    kg0[3][4] = -cs
    kg0[1][0] = -cs
    kg0[4][3] = -cs
    kg0[1][1] = c2
    kg0[4][4] = c2
    kg0[0][3] = -s2
    kg0[3][0] = -s2
    kg0[0][4] = cs
    kg0[3][1] = cs
    kg0[1][3] = cs
    kg0[4][0] = cs
    kg0[1][4] = -c2
    kg0[4][1] = -c2

    var kg12: List[List[Float64]] = []
    _ensure_zero_matrix(kg12, 6, 6)
    kg12[0][0] = -2.0 * cs
    kg12[3][3] = -2.0 * cs
    kg12[0][1] = c2 - s2
    kg12[3][4] = c2 - s2
    kg12[1][0] = c2 - s2
    kg12[4][3] = c2 - s2
    kg12[1][1] = 2.0 * cs
    kg12[4][4] = 2.0 * cs
    kg12[0][3] = 2.0 * cs
    kg12[3][0] = 2.0 * cs
    kg12[0][4] = -c2 + s2
    kg12[3][1] = -c2 + s2
    kg12[1][3] = -c2 + s2
    kg12[4][0] = -c2 + s2
    kg12[1][4] = -2.0 * cs
    kg12[4][1] = -2.0 * cs

    var scale0 = q0 / Ln
    var scale12 = (q1 + q2) / (Ln * Ln)
    for i in range(6):
        for j in range(6):
            k_global_out[i][j] += kg0[i][j] * scale0 + kg12[i][j] * scale12

    _ensure_zero_vector(f_global_out, 6)
    for i in range(6):
        f_global_out[i] = (
            Tbl[0][i] * (q0 - thermal_load[0])
            + Tbl[1][i] * (q1 - thermal_load[1])
            + Tbl[2][i] * (q2 - thermal_load[2])
        )

    # Distributed-load basic reactions are already folded into q*, but the
    # extra local shear/end-force terms still need to be carried through.
    f_global_out[0] += fixed_end[3]
    f_global_out[1] += fixed_end[4]
    f_global_out[4] += fixed_end[5]

    # CorotCrdTransf2d rotates each local 3-by-3 block in one expression.
    var sin_sq = s * s
    var cos_sq = c * c
    var sin_cos = s * c
    for i in range(0, 6, 3):
        for j in range(0, 6, 3):
            var k11 = k_global_out[i][j]
            var k12 = k_global_out[i][j + 1]
            var k13 = k_global_out[i][j + 2]
            var k21 = k_global_out[i + 1][j]
            var k22 = k_global_out[i + 1][j + 1]
            var k23 = k_global_out[i + 1][j + 2]
            var k31 = k_global_out[i + 2][j]
            var k32 = k_global_out[i + 2][j + 1]
            k_global_out[i][j] = cos_sq * k11 + sin_sq * k22 - sin_cos * (k21 + k12)
            k_global_out[i + 1][j] = cos_sq * k21 - sin_sq * k12 + sin_cos * (k11 - k22)
            k_global_out[i + 2][j] = c * k31 - s * k32
            k_global_out[i][j + 1] = cos_sq * k12 - sin_sq * k21 + sin_cos * (k11 - k22)
            k_global_out[i + 1][j + 1] = cos_sq * k22 + sin_sq * k11 + sin_cos * (k21 + k12)
            k_global_out[i + 2][j + 1] = s * k31 + c * k32
            k_global_out[i][j + 2] = c * k13 - s * k23
            k_global_out[i + 1][j + 2] = s * k13 + c * k23
    _beam2d_transform_force_local_to_global_in_place(f_global_out, c, s)


def _force_beam_column2d_exact_elastic_state(
    L: Float64,
    xis: List[Float64],
    weights: List[Float64],
    section_load_axial: List[Float64],
    section_load_moment: List[Float64],
    mut sec_def: FiberSection2dDef,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_state_ids: List[Int],
    elem_state_offset: Int,
    fibers_per_section: Int,
    num_int_pts: Int,
    mut force_basic_q_state: List[Float64],
    force_basic_q_offset: Int,
    target_v0: Float64,
    target_v1: Float64,
    target_v2: Float64,
) -> Tuple[
    Bool,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
]:
    var init_flex = _fiber_section2d_initial_flexibility(sec_def)
    if not init_flex[0]:
        return (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    var sec_f00 = init_flex[1]
    var sec_f01 = init_flex[2]
    var sec_f10 = sec_def.initial_f10 if sec_def.reference_order else sec_f01
    var sec_f11 = init_flex[3]
    var f00 = 0.0
    var f01 = 0.0
    var f02 = 0.0
    var f10 = 0.0
    var f11 = 0.0
    var f12 = 0.0
    var f20 = 0.0
    var f21 = 0.0
    var f22 = 0.0
    var v_load0 = 0.0
    var v_load1 = 0.0
    var v_load2 = 0.0

    for ip in range(num_int_pts):
        var xi = xis[ip]
        var weight = weights[ip]
        var wL = weight * L
        var b_mi = xi - 1.0
        var b_mj = xi

        f00 += wL * sec_f00
        f01 += wL * sec_f01 * b_mi
        f02 += wL * sec_f01 * b_mj
        f10 += wL * b_mi * sec_f10
        f11 += wL * b_mi * sec_f11 * b_mi
        f12 += wL * b_mi * sec_f11 * b_mj
        f20 += wL * b_mj * sec_f10
        f21 += wL * b_mj * sec_f11 * b_mi
        f22 += wL * b_mj * sec_f11 * b_mj
        var load_axial = section_load_axial[ip]
        var load_moment = section_load_moment[ip]
        v_load0 += wL * (sec_f00 * load_axial + sec_f01 * load_moment)
        v_load1 += wL * b_mi * (sec_f10 * load_axial + sec_f11 * load_moment)
        v_load2 += wL * b_mj * (sec_f10 * load_axial + sec_f11 * load_moment)

    var k_inv = _invert_3x3_values(f00, f01, f02, f10, f11, f12, f20, f21, f22)
    if not k_inv[0]:
        return (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    var rhs0 = target_v0 - v_load0
    var rhs1 = target_v1 - v_load1
    var rhs2 = target_v2 - v_load2
    var q0 = k_inv[1] * rhs0 + k_inv[2] * rhs1 + k_inv[3] * rhs2
    var q1 = k_inv[4] * rhs0 + k_inv[5] * rhs1 + k_inv[6] * rhs2
    var q2 = k_inv[7] * rhs0 + k_inv[8] * rhs1 + k_inv[9] * rhs2
    var eps0_offset = force_basic_q_offset + 3
    var kappa_offset = eps0_offset + num_int_pts
    var section_history_offset = force_basic_q_offset + _force_beam_column2d_section_history_offset(
        num_int_pts
    )

    for ip in range(num_int_pts):
        var xi = xis[ip]
        var b_mi = xi - 1.0
        var b_mj = xi
        var axial = q0 + section_load_axial[ip]
        var moment = b_mi * q1 + b_mj * q2 + section_load_moment[ip]
        var eps0 = sec_f00 * axial + sec_f01 * moment
        var kappa = sec_f10 * axial + sec_f11 * moment
        force_basic_q_state[eps0_offset + ip] = eps0
        force_basic_q_state[kappa_offset + ip] = kappa

        var ip_state_offset = elem_state_offset + ip * fibers_per_section
        var response = _fiber_section2d_set_trial_from_offset(
            sec_def,
            uniaxial_states,
            ip_state_offset,
            fibers_per_section,
            eps0,
            kappa,
        )
        var section_result = FiberSection2dBatchResult(response, True, sec_f00, sec_f01, sec_f11)
        section_result.f10 = sec_f10
        _save_force_beam_column2d_section_response(
            force_basic_q_state, section_history_offset + 6 * ip, section_result
        )

    force_basic_q_state[force_basic_q_offset] = q0
    force_basic_q_state[force_basic_q_offset + 1] = q1
    force_basic_q_state[force_basic_q_offset + 2] = q2
    var tangent_offset = kappa_offset + num_int_pts + 3
    force_basic_q_state[tangent_offset + 7] = k_inv[7]
    force_basic_q_state[tangent_offset + 8] = k_inv[8]
    return (
        True,
        q0,
        q1,
        q2,
        k_inv[1],
        k_inv[2],
        k_inv[3],
        k_inv[4],
        k_inv[5],
        k_inv[6],
        k_inv[9],
    )


def _force_beam_column2d_initial_basic_tangent(
    L: Float64,
    xis: List[Float64],
    weights: List[Float64],
    mut sec_def: FiberSection2dDef,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
) -> Tuple[Bool, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64]:
    var init_flex = _fiber_section2d_initial_flexibility(sec_def)
    if not init_flex[0]:
        return (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    var sec_f00 = init_flex[1]
    var sec_f01 = init_flex[2]
    var sec_f10 = sec_def.initial_f10 if sec_def.reference_order else sec_f01
    var sec_f11 = init_flex[3]
    var f00 = 0.0
    var f01 = 0.0
    var f02 = 0.0
    var f10 = 0.0
    var f11 = 0.0
    var f12 = 0.0
    var f20 = 0.0
    var f21 = 0.0
    var f22 = 0.0

    for ip in range(len(xis)):
        var xi = xis[ip]
        var weight = weights[ip]
        var wL = weight * L
        var b_mi = xi - 1.0
        var b_mj = xi

        var moment_flex = sec_f11 * wL
        var moment_i_flex = b_mi * moment_flex
        var moment_j_flex = b_mj * moment_flex
        f00 += sec_f00 * wL
        f01 += b_mi * (sec_f01 * wL)
        f02 += b_mj * (sec_f01 * wL)
        f10 += b_mi * (sec_f10 * wL)
        f11 += b_mi * moment_i_flex
        f12 += b_mi * moment_j_flex
        f20 += b_mj * (sec_f10 * wL)
        f21 += b_mj * moment_i_flex
        f22 += b_mj * moment_j_flex

    return _force_beam_column2d_solve_flexibility[initial=True](
        f00, f01, f02, f10, f11, f12, f20, f21, f22
    )


def _force_beam_column2d_solve_flexibility[
    initial: Bool = False
](
    f00: Float64,
    f01: Float64,
    f02: Float64,
    f10: Float64,
    f11: Float64,
    f12: Float64,
    f20: Float64,
    f21: Float64,
    f22: Float64,
) -> Tuple[Bool, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64]:
    # OpenSees inverts the initial flexibility and solves the trial
    # flexibility against an identity matrix. Their LAPACK arithmetic differs.
    if not use_frame_lapack():
        return _invert_3x3_values(f00, f01, f02, f10, f11, f12, f20, f21, f22)
    var flexibility = Array[Float64, 9](uninitialized=True)
    flexibility[0] = f00
    flexibility[1] = f10
    flexibility[2] = f20
    flexibility[3] = f01
    flexibility[4] = f11
    flexibility[5] = f21
    flexibility[6] = f02
    flexibility[7] = f12
    flexibility[8] = f22
    var stiffness = Array[Float64, 9](fill=0.0)
    try:
        var valid: Bool
        comptime if initial:
            valid = invert_small_lapack[3](flexibility)
            stiffness = flexibility^
        else:
            stiffness[0] = 1.0
            stiffness[4] = 1.0
            stiffness[8] = 1.0
            valid = solve_small_lapack[3](flexibility, stiffness)
        return (
            valid,
            stiffness[0],
            stiffness[3],
            stiffness[6],
            stiffness[1],
            stiffness[4],
            stiffness[7],
            stiffness[2],
            stiffness[5],
            stiffness[8],
        )
    except:
        return _invert_3x3_values(f00, f01, f02, f10, f11, f12, f20, f21, f22)


def force_beam_column2d_fiber_state_count(num_points: Int) -> Int:
    return _force_beam_column2d_nodal_history_offset(num_points) + 6


def _force_beam_column2d_section_history_offset(num_points: Int) -> Int:
    # Basic force, section deformations, basic displacement, tangent and initialization flag.
    return 3 + 2 * num_points + 3 + 9 + 1


def _force_beam_column2d_nodal_history_offset(num_points: Int) -> Int:
    return _force_beam_column2d_section_history_offset(num_points) + 6 * num_points


@always_inline
def _save_force_beam_column2d_section_response(
    mut history: List[Float64], offset: Int, result: FiberSection2dBatchResult
):
    history[offset] = result.response.axial_force
    history[offset + 1] = result.response.moment_z
    history[offset + 2] = result.f00
    history[offset + 3] = result.f01
    history[offset + 4] = result.f11
    history[offset + 5] = result.f10


def force_beam_column2d_basic_displacement(
    length: Float64, local_u: List[Float64], corotational: Bool
) -> Tuple[Float64, Float64, Float64]:
    var axial = local_u[3] - local_u[0]
    var transverse = local_u[4] - local_u[1]
    var rotation = transverse / length
    if corotational:
        var chord_x = length + axial
        var chord_length = sqrt(chord_x * chord_x + transverse * transverse)
        axial = chord_length - length
        rotation = external_call["atan2", Float64](
            transverse / chord_length, chord_x / chord_length
        )
    return (axial, local_u[2] - rotation, local_u[5] - rotation)


@always_inline
def _force_beam_column2d_linear_basic_displacement(
    inv_L: Float64, c: Float64, s: Float64, u: Array[Float64, 6]
) -> Tuple[Float64, Float64, Float64]:
    var sl = s * inv_L
    var cl = c * inv_L
    var axial = -c * u[0] - s * u[1] + c * u[3] + s * u[4]
    var rot_i = -sl * u[0] + cl * u[1] + u[2] + sl * u[3] - cl * u[4]
    var rot_j = rot_i + u[5] - u[2]
    return (axial, rot_i, rot_j)


def _mixed_beam_2d_initial_state(
    length: Float64, integration: BeamIntegrationCache, definition: FiberSection2dDef
) -> MixedBeamState:
    var state = MixedBeamState(3)
    if definition.elastic_force_points:
        for _ in range(integration.num_int_pts):
            state.sections.append(MixedSectionState(2, _zero_matrix(2, 2)))
        elastic_force_section_flexibilities(definition.mixed_points, integration, length, state)
        return state^
    var initial = MixedBeamLinearization(3)
    var zero: List[Float64] = [0.0, 0.0, 0.0]
    for point in range(integration.num_int_pts):
        var section = MixedSectionState(
            2,
            [
                [definition.initial_f00, definition.initial_f01],
                [definition.initial_f01, definition.initial_f11],
            ],
        )
        if len(definition.mixed_points) != 0:
            section.set_response([0.0, 0.0], definition.mixed_points[point].initial_tangent.copy())
        var shape = mixed_section_shape(
            integration.xis[point], length, zero, 0.0, definition.mixed_geom_nonlinear
        )
        initial.add_section(
            shape,
            section,
            length * integration.weights[point],
            length,
            definition.mixed_geom_nonlinear,
        )
        state.sections.append(section^)
    initial.finish(state)
    return state^


def force_beam_column2d_initial_global_stiffness(
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    integration: String,
    num_points: Int,
    mut section: FiberSection2dDef,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
    mut scratch: ForceBeamColumn2dScratch,
    mut stiffness: List[List[Float64]],
):
    var dx = x2 - x1
    var dy = y2 - y1
    var length = sqrt(dx * dx + dy * dy)
    if section.mixed_quadrature.count != 0:
        section.mixed_quadrature.fill_cache(scratch.integration_cache)
    _ensure_force_beam_column2d_integration(
        scratch.integration_cache, integration, num_points, section
    )
    if section.nd_section:
        var basic = NDSectionResponse()
        basic.tangent = nd_initial_basic_stiffness(
            section.nd_section.value(),
            length,
            scratch.integration_cache.xis,
            scratch.integration_cache.weights,
        )
        var zero: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        var force: List[Float64] = []
        nd_beam2d_basic_to_global(
            length,
            (x2 - x1) / length,
            (y2 - y1) / length,
            zero,
            "Linear",
            basic,
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            stiffness,
            force,
        )
        return
    if section.mixed or section.elastic_force_points:
        var state = _mixed_beam_2d_initial_state(length, scratch.integration_cache, section)
        var zero: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        var force: List[Float64] = []
        _force_beam_column2d_corotational_basic_to_global(
            length,
            (x2 - x1) / length,
            (y2 - y1) / length,
            zero,
            0.0,
            0.0,
            0.0,
            state.tangent[0][0],
            state.tangent[0][1],
            state.tangent[0][2],
            state.tangent[1][0],
            state.tangent[1][1],
            state.tangent[1][2],
            state.tangent[0][2],
            state.tangent[1][2],
            state.tangent[2][2],
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            stiffness,
            force,
        )
        return
    var basic = _force_beam_column2d_initial_basic_tangent(
        length,
        scratch.integration_cache.xis,
        scratch.integration_cache.weights,
        section,
        fibers,
        uniaxial_defs,
    )
    if not basic[0]:
        abort("forceBeamColumn2d initial flexibility is singular")
    var zero: List[_] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var force: List[Float64] = []
    _force_beam_column2d_basic_to_global(
        -1,
        length,
        dx / length,
        dy / length,
        zero,
        "Linear",
        0.0,
        0.0,
        0.0,
        basic[1],
        basic[2],
        basic[3],
        basic[4],
        basic[5],
        basic[6],
        basic[7],
        basic[8],
        basic[9],
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        scratch.basic_map_cache,
        stiffness,
        force,
    )


def _force_beam_column2d_try_increment(
    L: Float64,
    mut sec_def: FiberSection2dDef,
    hinges: HingeRadau2d,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_state_ids: List[Int],
    elem_state_offset: Int,
    fibers_per_section: Int,
    num_int_pts: Int,
    mut force_basic_q_state: List[Float64],
    force_basic_q_offset: Int,
    mut scratch: ForceBeamColumn2dScratch,
    base_v0: Float64,
    base_v1: Float64,
    base_v2: Float64,
    dv_trial0: Float64,
    dv_trial1: Float64,
    dv_trial2: Float64,
    use_initial_section_flexibility: Int,
    iterations: Tuple[Int, Float64],
    thermal: ThermalProfile2d,
    read_accepted_sections: Bool,
    mut runtime_metrics: RuntimeProfileMetrics,
) -> Tuple[
    Bool,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
]:
    var q0 = force_basic_q_state[force_basic_q_offset]
    var q1 = force_basic_q_state[force_basic_q_offset + 1]
    var q2 = force_basic_q_state[force_basic_q_offset + 2]
    var eps0_offset = force_basic_q_offset + 3
    var kappa_offset = eps0_offset + num_int_pts
    var section_history_offset = force_basic_q_offset + _force_beam_column2d_section_history_offset(
        num_int_pts
    )
    ref xis = scratch.integration_cache.xis
    ref weights = scratch.integration_cache.weights
    ref section_load_axial = scratch.section_load_axial
    ref section_load_moment = scratch.section_load_moment

    var elem_tol = hinges.tolerance if hinges.is_defined() else iterations[1]
    var max_elem_iters = hinges.max_iters if hinges.is_defined() else iterations[0]

    var target_v0 = base_v0 + dv_trial0
    var target_v1 = base_v1 + dv_trial1
    var target_v2 = base_v2 + dv_trial2

    var k00: Float64
    var k01: Float64
    var k02: Float64
    var k10: Float64
    var k11: Float64
    var k12: Float64
    var k20: Float64
    var k21: Float64
    var k22: Float64

    var initial_sec_flex = _fiber_section2d_initial_flexibility(sec_def)
    if not initial_sec_flex[0] and not hinges.is_defined():
        return (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    fiber_section2d_batch_profile_note_definition(
        sec_def,
        num_int_pts,
        scratch.section_batch_profile,
    )

    scratch.section_batch_points.resize(num_int_pts, FiberSection2dBatchPoint())
    scratch.section_batch_results.resize(num_int_pts, FiberSection2dBatchResult())
    for ip in range(num_int_pts):
        ref point = scratch.section_batch_points[ip]
        point.section_state_offset = elem_state_offset + ip * fibers_per_section
        point.section_state_count = fibers_per_section
        point.eps0 = force_basic_q_state[eps0_offset + ip]
        point.kappa = force_basic_q_state[kappa_offset + ip]
        point.flags = FIBER_SECTION2D_BATCH_FLAG_PREDICTOR
        if read_accepted_sections:
            var offset = section_history_offset + 6 * ip
            ref result = scratch.section_batch_results[ip]
            result.response.axial_force = force_basic_q_state[offset]
            result.response.moment_z = force_basic_q_state[offset + 1]
            result.f00 = force_basic_q_state[offset + 2]
            result.f01 = force_basic_q_state[offset + 3]
            result.f11 = force_basic_q_state[offset + 4]
            result.f10 = force_basic_q_state[offset + 5]
            result.flexibility_valid = True
    # OpenSees copies the accepted response into each scheme. Reapplying the
    # accepted deformation can give different stresses after a failed trial.
    if not read_accepted_sections:
        var t_predictor_eval_start = 0
        if runtime_metrics.enabled:
            t_predictor_eval_start = Int(perf_counter_ns())
        if not _evaluate_force_beam_column2d_section_batch(
            sec_def,
            hinges,
            uniaxial_defs,
            uniaxial_states,
            elem_state_ids,
            elem_state_offset,
            scratch,
            thermal,
        ):
            return (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if runtime_metrics.enabled:
            runtime_metrics.predictor_section_eval_ns += (
                Int(perf_counter_ns()) - t_predictor_eval_start
            )
            runtime_metrics.section_evaluations += len(scratch.section_batch_points)
    # Use the basic tangent from the last accepted element update for
    # SeTrial = Se + kv * dvTrial, including between local subdivisions.
    var tangent_offset = kappa_offset + num_int_pts + 3
    var kv00 = force_basic_q_state[tangent_offset]
    var kv01 = force_basic_q_state[tangent_offset + 1]
    var kv02 = force_basic_q_state[tangent_offset + 2]
    var kv10 = force_basic_q_state[tangent_offset + 3]
    var kv11 = force_basic_q_state[tangent_offset + 4]
    var kv12 = force_basic_q_state[tangent_offset + 5]
    var kv22 = force_basic_q_state[tangent_offset + 6]
    var kv20 = force_basic_q_state[tangent_offset + 7]
    var kv21 = force_basic_q_state[tangent_offset + 8]
    q0 += kv00 * dv_trial0 + kv01 * dv_trial1 + kv02 * dv_trial2
    q1 += kv10 * dv_trial0 + kv11 * dv_trial1 + kv12 * dv_trial2
    q2 += kv20 * dv_trial0 + kv21 * dv_trial1 + kv22 * dv_trial2

    var num_elem_iters = max_elem_iters
    if use_initial_section_flexibility == 1:
        # OpenSees gives the all-initial-tangent scheme a 10x iteration budget.
        num_elem_iters = 10 * max_elem_iters

    for elem_iter in range(num_elem_iters):
        if runtime_metrics.enabled:
            runtime_metrics.local_force_beam_column_iterations += 1
        var f00 = 0.0
        var f01 = 0.0
        var f02 = 0.0
        var f10 = 0.0
        var f11 = 0.0
        var f12 = 0.0
        var f20 = 0.0
        var f21 = 0.0
        var f22 = 0.0

        var vr0 = 0.0
        var vr1 = 0.0
        var vr2 = 0.0

        var use_initial_flex = use_initial_section_flexibility == 1 or (
            use_initial_section_flexibility == 2 and elem_iter == 0
        )
        # Each point keeps its deformation and previous response until its
        # next deformation is ready. The batch then overwrites the responses.
        for ip in range(num_int_pts):
            ref point = scratch.section_batch_points[ip]
            ref response = scratch.section_batch_results[ip]
            var xi = xis[ip]
            var b_mi = xi - 1.0
            var b_mj = xi
            var ss0 = q0 + section_load_axial[ip]
            var ss1 = b_mi * q1 + b_mj * q2 + section_load_moment[ip]
            var dss0 = ss0 - response.response.axial_force
            var dss1 = ss1 - response.response.moment_z

            var solve_f00: Float64
            var solve_f01: Float64
            var solve_f10: Float64
            var solve_f11: Float64
            if use_initial_flex and hinges.is_defined():
                var ea = hinges.elastic_ea
                var ei = hinges.elastic_ei
                if ip == 0 or ip == 5:
                    var material = hinges.material_indices(ip)
                    ea = uni_mat_initial_tangent(uniaxial_defs[material[0]])
                    ei = uni_mat_initial_tangent(uniaxial_defs[material[1]])
                solve_f00 = 1.0 / ea
                solve_f01 = 0.0
                solve_f10 = 0.0
                solve_f11 = 1.0 / ei
            elif use_initial_flex:
                solve_f00 = initial_sec_flex[1]
                solve_f01 = initial_sec_flex[2]
                solve_f10 = sec_def.initial_f10 if sec_def.reference_order else solve_f01
                solve_f11 = initial_sec_flex[3]
            else:
                solve_f00 = response.f00
                solve_f01 = response.f01
                solve_f10 = response.f10
                solve_f11 = response.f11
            var dvs0 = solve_f00 * dss0 + solve_f01 * dss1
            var dvs1 = solve_f10 * dss0 + solve_f11 * dss1

            # ForceBeamColumn2d clears initialFlag on revert, keeping the
            # committed section deformation for the whole first update.
            if not scratch.update_after_revert:
                point.eps0 += dvs0
                point.kappa += dvs1
            point.flags = FIBER_SECTION2D_BATCH_FLAG_CORRECTOR
        var t_corrector_eval_start = 0
        if runtime_metrics.enabled:
            t_corrector_eval_start = Int(perf_counter_ns())
        if not _evaluate_force_beam_column2d_section_batch(
            sec_def,
            hinges,
            uniaxial_defs,
            uniaxial_states,
            elem_state_ids,
            elem_state_offset,
            scratch,
            thermal,
        ):
            return (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if runtime_metrics.enabled:
            runtime_metrics.corrector_section_eval_ns += (
                Int(perf_counter_ns()) - t_corrector_eval_start
            )
            runtime_metrics.section_evaluations += len(scratch.section_batch_points)
        var t_flex_start = 0
        if runtime_metrics.enabled:
            t_flex_start = Int(perf_counter_ns())
        for ip in range(num_int_pts):
            var xi = xis[ip]
            var weight = weights[ip]
            var wL = weight * L
            var b_mi = xi - 1.0
            var b_mj = xi
            var ss0 = q0 + section_load_axial[ip]
            var ss1 = b_mi * q1 + b_mj * q2 + section_load_moment[ip]
            ref point = scratch.section_batch_points[ip]
            ref resp_trial = scratch.section_batch_results[ip]

            if not resp_trial.flexibility_valid:
                return (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            var sec_f00 = resp_trial.f00
            var sec_f01 = resp_trial.f01
            var sec_f10 = resp_trial.f10
            var sec_f11 = resp_trial.f11

            var dss_res0 = ss0 - resp_trial.response.axial_force
            var dss_res1 = ss1 - resp_trial.response.moment_z
            var dvs_res0 = sec_f00 * dss_res0 + sec_f01 * dss_res1
            var dvs_res1 = sec_f10 * dss_res0 + sec_f11 * dss_res1

            # OpenSees first forms (fSec * wtL) * b, then multiplies by b^T.
            var axial_flex = sec_f00 * wL
            var axial_moment_flex = sec_f01 * wL
            var moment_axial_flex = sec_f10 * wL
            var moment_flex = sec_f11 * wL
            var moment_i_flex = b_mi * moment_flex
            var moment_j_flex = b_mj * moment_flex
            f00 += axial_flex
            f01 += b_mi * axial_moment_flex
            f02 += b_mj * axial_moment_flex
            f10 += b_mi * moment_axial_flex
            f11 += b_mi * moment_i_flex
            f12 += b_mi * moment_j_flex
            f20 += b_mj * moment_axial_flex
            f21 += b_mj * moment_i_flex
            f22 += b_mj * moment_j_flex

            var axial_deformation = (dvs_res0 + point.eps0) * wL
            var bending_deformation = (dvs_res1 + point.kappa) * wL
            vr0 += axial_deformation
            vr1 += b_mi * bending_deformation
            vr2 += b_mj * bending_deformation
        if runtime_metrics.enabled:
            runtime_metrics.local_flexibility_accumulation_ns += (
                Int(perf_counter_ns()) - t_flex_start
            )
        var t_solve3_start = 0
        if runtime_metrics.enabled:
            t_solve3_start = Int(perf_counter_ns())
        var k_inv = _force_beam_column2d_solve_flexibility(
            f00, f01, f02, f10, f11, f12, f20, f21, f22
        )
        if not k_inv[0] and (hinges.is_defined() or sec_def.yield_section):
            return (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if runtime_metrics.enabled:
            runtime_metrics.local_3x3_solve_ns += Int(perf_counter_ns()) - t_solve3_start
        # Matrix::Solve copies the identity into kvTrial before DGESV.
        # A singular factorization leaves the right-hand side in place.
        k00 = k_inv[1] if k_inv[0] else 1.0
        k01 = k_inv[2]
        k02 = k_inv[3]
        k10 = k_inv[4]
        k11 = k_inv[5] if k_inv[0] else 1.0
        k12 = k_inv[6]
        k20 = k_inv[7]
        k21 = k_inv[8]
        k22 = k_inv[9] if k_inv[0] else 1.0

        var residual_0 = target_v0 - vr0
        var residual_1 = target_v1 - vr1
        var residual_2 = target_v2 - vr2
        var dq0 = k00 * residual_0 + k01 * residual_1 + k02 * residual_2
        var dq1 = k10 * residual_0 + k11 * residual_1 + k12 * residual_2
        var dq2 = k20 * residual_0 + k21 * residual_1 + k22 * residual_2
        var work_norm = abs(residual_0 * dq0 + residual_1 * dq1 + residual_2 * dq2)

        q0 += dq0
        q1 += dq1
        q2 += dq2

        if work_norm < elem_tol:
            scratch.section_batch_profile.converged_points += num_int_pts
            var t_commit_start = 0
            if runtime_metrics.enabled:
                t_commit_start = Int(perf_counter_ns())
            force_basic_q_state[force_basic_q_offset] = q0
            force_basic_q_state[force_basic_q_offset + 1] = q1
            force_basic_q_state[force_basic_q_offset + 2] = q2
            force_basic_q_state[tangent_offset] = k00
            force_basic_q_state[tangent_offset + 1] = k01
            force_basic_q_state[tangent_offset + 2] = k02
            force_basic_q_state[tangent_offset + 3] = k10
            force_basic_q_state[tangent_offset + 4] = k11
            force_basic_q_state[tangent_offset + 5] = k12
            force_basic_q_state[tangent_offset + 6] = k22
            force_basic_q_state[tangent_offset + 7] = k20
            force_basic_q_state[tangent_offset + 8] = k21
            # Failed schemes leave the accepted basic and section
            # deformation state in force_basic_q_state.
            for ip in range(num_int_pts):
                ref point = scratch.section_batch_points[ip]
                force_basic_q_state[eps0_offset + ip] = point.eps0
                force_basic_q_state[kappa_offset + ip] = point.kappa
                _save_force_beam_column2d_section_response(
                    force_basic_q_state,
                    section_history_offset + 6 * ip,
                    scratch.section_batch_results[ip],
                )
            if runtime_metrics.enabled:
                runtime_metrics.local_commit_revert_ns += Int(perf_counter_ns()) - t_commit_start
            return (True, q0, q1, q2, k00, k01, k02, k10, k11, k12, k22)

    return (False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def force_beam_column2d_global_tangent_and_internal(
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    mut sec_def: FiberSection2dDef,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_state_ids: List[Int],
    elem_state_offset: Int,
    elem_state_count: Int,
    geom_transf: String,
    integration: String,
    num_int_pts: Int,
    mut force_basic_q_state: List[Float64],
    force_basic_q_offset: Int,
    force_basic_q_count: Int,
    mut scratch: ForceBeamColumn2dScratch,
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
):
    var empty_element_loads: List[ElementLoadInput] = []
    var empty_elem_load_offsets: List[Int] = []
    var empty_elem_load_pool: List[Int] = []
    var runtime_metrics = RuntimeProfileMetrics()
    force_beam_column2d_global_tangent_and_internal(
        0,
        x1,
        y1,
        x2,
        y2,
        u_elem_global,
        empty_element_loads,
        empty_elem_load_offsets,
        empty_elem_load_pool,
        0.0,
        sec_def,
        fibers,
        uniaxial_defs,
        uniaxial_states,
        elem_state_ids,
        elem_state_offset,
        elem_state_count,
        geom_transf,
        integration,
        num_int_pts,
        force_basic_q_state,
        force_basic_q_offset,
        force_basic_q_count,
        runtime_metrics,
        scratch,
        k_global_out,
        f_global_out,
    )


def force_beam_column2d_global_tangent_and_internal(
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    mut sec_def: FiberSection2dDef,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_state_ids: List[Int],
    elem_state_offset: Int,
    elem_state_count: Int,
    geom_transf: String,
    integration: String,
    num_int_pts: Int,
    mut force_basic_q_state: List[Float64],
    force_basic_q_offset: Int,
    force_basic_q_count: Int,
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
):
    var scratch = ForceBeamColumn2dScratch()
    force_beam_column2d_global_tangent_and_internal(
        x1,
        y1,
        x2,
        y2,
        u_elem_global,
        sec_def,
        fibers,
        uniaxial_defs,
        uniaxial_states,
        elem_state_ids,
        elem_state_offset,
        elem_state_count,
        geom_transf,
        integration,
        num_int_pts,
        force_basic_q_state,
        force_basic_q_offset,
        force_basic_q_count,
        scratch,
        k_global_out,
        f_global_out,
    )


def force_beam_column2d_global_tangent_and_internal(
    elem_index: Int,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    mut sec_def: FiberSection2dDef,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_state_ids: List[Int],
    elem_state_offset: Int,
    elem_state_count: Int,
    geom_transf: String,
    integration: String,
    num_int_pts: Int,
    mut force_basic_q_state: List[Float64],
    force_basic_q_offset: Int,
    force_basic_q_count: Int,
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
    hinges: HingeRadau2d = HingeRadau2d(),
    iterations: Tuple[Int, Float64] = (10, 1.0e-12),
):
    var scratch = ForceBeamColumn2dScratch()
    var runtime_metrics = RuntimeProfileMetrics()
    force_beam_column2d_global_tangent_and_internal(
        elem_index,
        x1,
        y1,
        x2,
        y2,
        u_elem_global,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        load_scale,
        sec_def,
        fibers,
        uniaxial_defs,
        uniaxial_states,
        elem_state_ids,
        elem_state_offset,
        elem_state_count,
        geom_transf,
        integration,
        num_int_pts,
        force_basic_q_state,
        force_basic_q_offset,
        force_basic_q_count,
        runtime_metrics,
        scratch,
        k_global_out,
        f_global_out,
        hinges,
        iterations,
    )


def force_beam_column2d_global_tangent_and_internal(
    elem_index: Int,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    mut sec_def: FiberSection2dDef,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_state_ids: List[Int],
    elem_state_offset: Int,
    elem_state_count: Int,
    geom_transf: String,
    integration: String,
    num_int_pts: Int,
    mut force_basic_q_state: List[Float64],
    force_basic_q_offset: Int,
    force_basic_q_count: Int,
    mut scratch: ForceBeamColumn2dScratch,
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
    hinges: HingeRadau2d = HingeRadau2d(),
    iterations: Tuple[Int, Float64] = (10, 1.0e-12),
):
    var runtime_metrics = RuntimeProfileMetrics()
    force_beam_column2d_global_tangent_and_internal(
        elem_index,
        x1,
        y1,
        x2,
        y2,
        u_elem_global,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        load_scale,
        sec_def,
        fibers,
        uniaxial_defs,
        uniaxial_states,
        elem_state_ids,
        elem_state_offset,
        elem_state_count,
        geom_transf,
        integration,
        num_int_pts,
        force_basic_q_state,
        force_basic_q_offset,
        force_basic_q_count,
        runtime_metrics,
        scratch,
        k_global_out,
        f_global_out,
        hinges,
        iterations,
    )


def force_beam_column2d_global_tangent_and_internal(
    elem_index: Int,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_elem_global: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    mut sec_def: FiberSection2dDef,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_state_ids: List[Int],
    elem_state_offset: Int,
    elem_state_count: Int,
    geom_transf: String,
    integration: String,
    num_int_pts: Int,
    mut force_basic_q_state: List[Float64],
    force_basic_q_offset: Int,
    force_basic_q_count: Int,
    mut runtime_metrics: RuntimeProfileMetrics,
    mut scratch: ForceBeamColumn2dScratch,
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
    hinges: HingeRadau2d = HingeRadau2d(),
    iterations: Tuple[Int, Float64] = (10, 1.0e-12),
):
    _ensure_force_beam_column2d_geometry_cache(elem_index, x1, y1, x2, y2, scratch)
    var dx = x2 - x1
    var dy = y2 - y1
    var L = sqrt(dx * dx + dy * dy)
    if elem_index >= 0 and elem_index < len(scratch.cached_length):
        L = scratch.cached_length[elem_index]
    if L == 0.0:
        abort("zero-length element")

    var fibers_per_section = sec_def.fiber_count
    var required_state_count = 4 if hinges.is_defined() else num_int_pts * fibers_per_section
    var has_mixed_points = len(sec_def.mixed_points) != 0
    if not has_mixed_points and elem_state_count != required_state_count:
        abort("forceBeamColumn2d element state count mismatch")
    if hinges.is_defined():
        scratch.integration_cache.is_valid = False
        scratch.integration_cache.xis.resize(6, 0.0)
        scratch.integration_cache.weights.resize(6, 0.0)
        for ip in range(6):
            var point = hinges.xi_weight(ip, L)
            scratch.integration_cache.xis[ip] = point[0]
            scratch.integration_cache.weights[ip] = point[1]
    else:
        if sec_def.mixed_quadrature.count != 0:
            sec_def.mixed_quadrature.fill_cache(scratch.integration_cache)
        _ensure_force_beam_column2d_integration(
            scratch.integration_cache, integration, num_int_pts, sec_def
        )
    _ensure_force_beam_column2d_load_cache(
        elem_index,
        num_int_pts,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        load_scale,
        scratch,
    )
    scratch.section_load_axial.resize(num_int_pts, 0.0)
    scratch.section_load_moment.resize(num_int_pts, 0.0)
    if elem_index >= 0 and elem_index < len(scratch.section_load_axial_cache):
        for ip in range(num_int_pts):
            scratch.section_load_axial[ip] = scratch.section_load_axial_cache[elem_index][ip]
            scratch.section_load_moment[ip] = scratch.section_load_moment_cache[elem_index][ip]
    else:
        for ip in range(num_int_pts):
            scratch.section_load_axial[ip] = 0.0
            scratch.section_load_moment[ip] = 0.0
    var fixed_end = beam2d_basic_fixed_end_and_reactions(
        element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale, L
    )
    if elem_index >= 0 and elem_index < len(scratch.fixed_end_cache):
        fixed_end = (
            scratch.fixed_end_cache[elem_index][0],
            scratch.fixed_end_cache[elem_index][1],
            scratch.fixed_end_cache[elem_index][2],
            scratch.fixed_end_cache[elem_index][3],
            scratch.fixed_end_cache[elem_index][4],
            scratch.fixed_end_cache[elem_index][5],
        )

    var c = dx / L
    var s = dy / L
    if elem_index >= 0 and elem_index < len(scratch.cached_cos):
        c = scratch.cached_cos[elem_index]
        s = scratch.cached_sin[elem_index]
    _beam2d_transform_u_global_to_local(c, s, u_elem_global, scratch.u_local)

    if sec_def.nd_section:
        var displacement = force_beam_column2d_basic_displacement(
            L,
            scratch.u_local,
            geom_transf == "Corotational",
        )
        var basic: SectionVector = [
            displacement[0],
            displacement[1],
            displacement[2],
            0.0,
            0.0,
            0.0,
        ]
        var loads: List[SectionVector] = []
        for ip in range(num_int_pts):
            var load = beam2d_section_load_response(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                elem_index,
                load_scale,
                scratch.integration_cache.xis[ip] * L,
                L,
            )
            loads.append([load[0], load[1], load[2], 0.0, 0.0, 0.0])
        var result = nd_force_beam_response(
            sec_def.nd_section.value(),
            elem_state_offset,
            L,
            scratch.integration_cache.xis,
            scratch.integration_cache.weights,
            basic,
            loads,
        )
        for j in range(3):
            force_basic_q_state[force_basic_q_offset + j] = result.force[j]
        nd_beam2d_basic_to_global(
            L, c, s, scratch.u_local, geom_transf, result, fixed_end, k_global_out, f_global_out
        )
        return

    var predictor_state_count = 3 + 2 * num_int_pts
    var active_basic_count = force_beam_column2d_fiber_state_count(num_int_pts)
    if force_basic_q_count < active_basic_count:
        abort("forceBeamColumn2d basic force state count mismatch")
    if force_basic_q_offset < 0 or force_basic_q_offset + active_basic_count > len(
        force_basic_q_state
    ):
        abort("forceBeamColumn2d basic force state out of range")
    var eps0_offset = force_basic_q_offset + 3
    var kappa_offset = eps0_offset + num_int_pts
    var basic_state_offset = force_basic_q_offset + predictor_state_count
    var tangent_offset = basic_state_offset + 3
    var initialized_offset = tangent_offset + 9

    var basic = force_beam_column2d_basic_displacement(
        L, scratch.u_local, geom_transf == "Corotational"
    )
    var v_basic_0 = basic[0]
    var v_basic_1 = basic[1]
    var v_basic_2 = basic[2]
    var basic_prev_0 = force_basic_q_state[basic_state_offset]
    var basic_prev_1 = force_basic_q_state[basic_state_offset + 1]
    var basic_prev_2 = force_basic_q_state[basic_state_offset + 2]

    if sec_def.mixed or sec_def.elastic_force_points:
        var history_offset = force_basic_q_offset + active_basic_count
        var initialized = force_basic_q_state[history_offset] != 0.0
        var state = read_mixed_beam_history(
            force_basic_q_state, history_offset, 3, num_int_pts
        ) if initialized else _mixed_beam_2d_initial_state(L, scratch.integration_cache, sec_def)
        var displacement: List[Float64] = [v_basic_0, v_basic_1, v_basic_2]
        var current_length = L
        if sec_def.mixed_geom_nonlinear and geom_transf == "Corotational":
            current_length += v_basic_0
        var previous_axial_force = state.force[0]
        if not initialized or not scratch.reuse_trial_state or displacement != state.basic:
            if sec_def.elastic_force_points:
                elastic_force_update_basic(displacement, state)
            else:
                state.predict(displacement)
            var linearization = MixedBeamLinearization(3)
            for point in range(num_int_pts):
                ref section = state.sections[point]
                var xi = sec_def.mixed_quadrature.station(
                    point, L, current_length, scratch.integration_cache
                )
                var shape = mixed_section_shape(
                    xi,
                    current_length,
                    displacement,
                    previous_axial_force,
                    sec_def.mixed_geom_nonlinear,
                )
                var load: List[Float64] = [
                    scratch.section_load_axial[point],
                    scratch.section_load_moment[point],
                ]
                if sec_def.elastic_force_points:
                    elastic_force_point_deformation(state.force, xi, load, section)
                else:
                    section.predict(shape, state.natural, load)
                if has_mixed_points:
                    var response = sec_def.mixed_points[point].set_trial(
                        section.deformation,
                        uniaxial_defs,
                        uniaxial_states,
                        elem_state_ids,
                        elem_state_offset,
                    )
                    if sec_def.elastic_force_points:
                        section.stress = response[0].copy()
                    else:
                        section.set_response(response[0].copy(), response[1].copy())
                else:
                    var response = _fiber_section2d_set_trial_from_offset(
                        sec_def,
                        uniaxial_states,
                        elem_state_offset + point * fibers_per_section,
                        fibers_per_section,
                        section.deformation[0],
                        section.deformation[1],
                    )
                    section.set_response(
                        [response.axial_force, response.moment_z],
                        [[response.k11, response.k12], [response.k12, response.k22]],
                    )
                if sec_def.mixed:
                    linearization.add_section(
                        shape,
                        section,
                        L * scratch.integration_cache.weights[point],
                        current_length,
                        sec_def.mixed_geom_nonlinear,
                    )
                force_basic_q_state[eps0_offset + point] = section.deformation[0]
                force_basic_q_state[kappa_offset + point] = section.deformation[1]
            if sec_def.mixed:
                linearization.finish(state)
            for i in range(3):
                force_basic_q_state[force_basic_q_offset + i] = state.force[i]
            write_mixed_beam_history(force_basic_q_state, history_offset, state)
        _force_beam_column2d_basic_to_global(
            elem_index,
            L,
            c,
            s,
            scratch.u_local,
            geom_transf,
            state.force[0],
            state.force[1],
            state.force[2],
            state.tangent[0][0],
            state.tangent[0][1],
            state.tangent[0][2],
            state.tangent[1][0],
            state.tangent[1][1],
            state.tangent[1][2],
            state.tangent[2][0],
            state.tangent[2][1],
            state.tangent[2][2],
            fixed_end,
            scratch.basic_map_cache,
            k_global_out,
            f_global_out,
        )
        return

    var accepted_basic_0 = basic_prev_0
    var accepted_basic_1 = basic_prev_1
    var accepted_basic_2 = basic_prev_2
    var accepted_q0 = force_basic_q_state[force_basic_q_offset]
    var accepted_q1 = force_basic_q_state[force_basic_q_offset + 1]
    var accepted_q2 = force_basic_q_state[force_basic_q_offset + 2]

    var thermal = beam2d_thermal_load(
        element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale
    )
    var nodal_history_offset = force_basic_q_offset + _force_beam_column2d_nodal_history_offset(
        num_int_pts
    )
    var remaining_0 = v_basic_0 - accepted_basic_0
    var remaining_1 = v_basic_1 - accepted_basic_1
    var remaining_2 = v_basic_2 - accepted_basic_2
    if geom_transf != "Corotational" and thermal.count == 0:
        var trial_displacement = Array[Float64, 6](uninitialized=True)
        var trial_increment = Array[Float64, 6](uninitialized=True)
        for i in range(6):
            trial_displacement[i] = u_elem_global[i]
            if scratch.element_displacement_increment:
                trial_increment[i] = scratch.element_displacement_increment.value()[i]
            else:
                trial_increment[i] = (
                    u_elem_global[i] - force_basic_q_state[nodal_history_offset + i]
                )
        var inv_L = 1.0 / L
        var basic_trial = _force_beam_column2d_linear_basic_displacement(
            inv_L, c, s, trial_displacement
        )
        var basic_increment = _force_beam_column2d_linear_basic_displacement(
            inv_L, c, s, trial_increment
        )
        v_basic_0 = basic_trial[0]
        v_basic_1 = basic_trial[1]
        v_basic_2 = basic_trial[2]
        remaining_0 = basic_increment[0]
        remaining_1 = basic_increment[1]
        remaining_2 = basic_increment[2]
        accepted_basic_0 = v_basic_0 - remaining_0
        accepted_basic_1 = v_basic_1 - remaining_1
        accepted_basic_2 = v_basic_2 - remaining_2
    var attempt_0 = remaining_0
    var attempt_1 = remaining_1
    var attempt_2 = remaining_2
    var all_materials_elastic = (
        thermal.count == 0
        and not hinges.is_defined()
        and not sec_def.elastic_rigidity
        and _fiber_section2d_all_materials_elastic(sec_def)
    )
    var best_solved = (
        False,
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
    )

    var has_element_loads = (
        elem_index >= 0
        and elem_index + 1 < len(elem_load_offsets)
        and elem_load_offsets[elem_index] < elem_load_offsets[elem_index + 1]
    )
    var converged = (
        not scratch.update_after_revert
        and thermal.count == 0
        and not hinges.is_defined()
        and force_basic_q_state[initialized_offset] != 0.0
        and (
            (
                not scratch.element_displacement_increment
                and (scratch.reuse_trial_state or scratch.read_committed_tangent)
            )
            or (not has_element_loads and force_basic_q_state[initialized_offset] == 1.0)
        )
        and _basic_displacement_norm(remaining_0, remaining_1, remaining_2)
        <= BASIC_DISPLACEMENT_EPSILON
    )
    if converged:
        best_solved = (
            True,
            accepted_q0,
            accepted_q1,
            accepted_q2,
            force_basic_q_state[tangent_offset],
            force_basic_q_state[tangent_offset + 1],
            force_basic_q_state[tangent_offset + 2],
            force_basic_q_state[tangent_offset + 3],
            force_basic_q_state[tangent_offset + 4],
            force_basic_q_state[tangent_offset + 5],
            force_basic_q_state[tangent_offset + 6],
        )

    if (
        has_element_loads
        and scratch.reuse_trial_state
        and force_basic_q_state[initialized_offset] == 0.0
    ):
        for ip in range(num_int_pts):
            scratch.section_load_axial[ip] = 0.0
            scratch.section_load_moment[ip] = 0.0

    var max_subdivisions = 4
    var num_subdivide = 1
    var cutback_factor = 10.0
    var read_accepted_sections = (
        force_basic_q_state[initialized_offset] != 0.0
        and not scratch.update_after_revert
        and thermal.count == 0
    )

    if all_materials_elastic and not converged and not scratch.update_after_revert:
        var solved = _force_beam_column2d_exact_elastic_state(
            L,
            scratch.integration_cache.xis,
            scratch.integration_cache.weights,
            scratch.section_load_axial,
            scratch.section_load_moment,
            sec_def,
            fibers,
            uniaxial_defs,
            uniaxial_states,
            elem_state_ids,
            elem_state_offset,
            fibers_per_section,
            num_int_pts,
            force_basic_q_state,
            force_basic_q_offset,
            v_basic_0,
            v_basic_1,
            v_basic_2,
        )
        if solved[0]:
            converged = True
            best_solved = solved

    # OpenSees tracks the remaining increment separately from the basic
    # displacement, including when a loaded element updates at zero increment.
    while not converged and num_subdivide <= max_subdivisions:
        var accepted_subdivision = False
        for use_initial in range(3):
            var solved = _force_beam_column2d_try_increment(
                L,
                sec_def,
                hinges,
                fibers,
                uniaxial_defs,
                uniaxial_states,
                elem_state_ids,
                elem_state_offset,
                fibers_per_section,
                num_int_pts,
                force_basic_q_state,
                force_basic_q_offset,
                scratch,
                accepted_basic_0,
                accepted_basic_1,
                accepted_basic_2,
                attempt_0,
                attempt_1,
                attempt_2,
                use_initial,
                iterations,
                thermal,
                read_accepted_sections,
                runtime_metrics,
            )
            if not solved[0]:
                continue

            read_accepted_sections = thermal.count == 0
            accepted_basic_0 += attempt_0
            accepted_basic_1 += attempt_1
            accepted_basic_2 += attempt_2
            best_solved = solved
            remaining_0 -= attempt_0
            remaining_1 -= attempt_1
            remaining_2 -= attempt_2
            converged = (
                _basic_displacement_norm(remaining_0, remaining_1, remaining_2)
                <= BASIC_DISPLACEMENT_EPSILON
            )
            attempt_0 = remaining_0
            attempt_1 = remaining_1
            attempt_2 = remaining_2
            num_subdivide = 1
            accepted_subdivision = True
            break

        if not accepted_subdivision:
            attempt_0 /= cutback_factor
            attempt_1 /= cutback_factor
            attempt_2 /= cutback_factor
            num_subdivide += 1
            if runtime_metrics.enabled:
                runtime_metrics.subdivision_fallback_iterations += 1

    if not converged:
        scratch.compatibility_failed = True
        var t_revert_start = 0
        if runtime_metrics.enabled:
            t_revert_start = Int(perf_counter_ns())
        if best_solved[0]:
            # An accepted subdivision can advance the basic state. If none
            # converged, keep the previous deformation without re-subtracting it.
            _set_force_beam_column2d_trial_basic_deformation(
                force_basic_q_state,
                basic_state_offset,
                accepted_basic_0,
                accepted_basic_1,
                accepted_basic_2,
            )
        for ip in range(num_int_pts):
            var ip_state_offset = elem_state_offset + ip * fibers_per_section
            _ = _fiber_section2d_set_trial_from_offset(
                sec_def,
                uniaxial_states,
                ip_state_offset,
                fibers_per_section,
                force_basic_q_state[eps0_offset + ip],
                force_basic_q_state[kappa_offset + ip],
                thermal,
            )
        if runtime_metrics.enabled:
            runtime_metrics.local_commit_revert_ns += Int(perf_counter_ns()) - t_revert_start
    if not best_solved[0]:
        if runtime_metrics.enabled:
            runtime_metrics.subdivision_fallback_iterations += 1
        var fallback_tangent = _force_beam_column2d_initial_basic_tangent(
            L,
            scratch.integration_cache.xis,
            scratch.integration_cache.weights,
            sec_def,
            fibers,
            uniaxial_defs,
        )
        if not fallback_tangent[0]:
            abort("forceBeamColumn2d final tangent recovery did not converge")
        best_solved = (
            True,
            force_basic_q_state[force_basic_q_offset],
            force_basic_q_state[force_basic_q_offset + 1],
            force_basic_q_state[force_basic_q_offset + 2],
            fallback_tangent[1],
            fallback_tangent[2],
            fallback_tangent[3],
            fallback_tangent[4],
            fallback_tangent[5],
            fallback_tangent[6],
            fallback_tangent[9],
        )
    if converged:
        _set_force_beam_column2d_trial_basic_deformation(
            force_basic_q_state, basic_state_offset, v_basic_0, v_basic_1, v_basic_2
        )
        for i in range(6):
            force_basic_q_state[nodal_history_offset + i] = u_elem_global[i]
        force_basic_q_state[tangent_offset] = best_solved[4]
        force_basic_q_state[tangent_offset + 1] = best_solved[5]
        force_basic_q_state[tangent_offset + 2] = best_solved[6]
        force_basic_q_state[tangent_offset + 3] = best_solved[7]
        force_basic_q_state[tangent_offset + 4] = best_solved[8]
        force_basic_q_state[tangent_offset + 5] = best_solved[9]
        force_basic_q_state[tangent_offset + 6] = best_solved[10]
        force_basic_q_state[initialized_offset] = -1.0 if has_element_loads else 1.0
    var q0 = best_solved[1]
    var q1 = best_solved[2]
    var q2 = best_solved[3]
    var k00 = best_solved[4]
    var k01 = best_solved[5]
    var k02 = best_solved[6]
    var k10 = best_solved[7]
    var k11 = best_solved[8]
    var k12 = best_solved[9]
    var k20 = force_basic_q_state[tangent_offset + 7] if converged else k02
    var k21 = force_basic_q_state[tangent_offset + 8] if converged else k12
    var k22 = best_solved[10]

    _force_beam_column2d_basic_to_global(
        elem_index,
        L,
        c,
        s,
        scratch.u_local,
        geom_transf,
        q0,
        q1,
        q2,
        k00,
        k01,
        k02,
        k10,
        k11,
        k12,
        k20,
        k21,
        k22,
        fixed_end,
        scratch.basic_map_cache,
        k_global_out,
        f_global_out,
        nonsymmetric=geom_transf == "Corotational",
    )


@always_inline
def _force_beam_column2d_linear_stiffness_row(
    c: Float64, s: Float64, sl: Float64, cl: Float64, a: Float64, b: Float64, d: Float64
) -> StaticTuple[Float64, 6]:
    var x = -c * a - sl * (b + d)
    var y = -s * a + cl * (b + d)
    return StaticTuple[Float64, 6](x, y, b, -x, -y, d)


def _force_beam_column2d_basic_to_global(
    elem_index: Int,
    L: Float64,
    c: Float64,
    s: Float64,
    u_local: List[Float64],
    geom_transf: String,
    q0: Float64,
    q1: Float64,
    q2: Float64,
    k00: Float64,
    k01: Float64,
    k02: Float64,
    k10: Float64,
    k11: Float64,
    k12: Float64,
    k20: Float64,
    k21: Float64,
    k22: Float64,
    fixed_end: Tuple[Float64, Float64, Float64, Float64, Float64, Float64],
    basic_map_cache: List[List[Float64]],
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
    nonsymmetric: Bool = False,
    thermal_load: Tuple[Float64, Float64, Float64] = (0.0, 0.0, 0.0),
):
    if geom_transf == "Corotational":
        _force_beam_column2d_corotational_basic_to_global(
            L,
            c,
            s,
            u_local,
            q0,
            q1,
            q2,
            k00,
            k01,
            k02,
            k10,
            k11,
            k12,
            k20 if nonsymmetric else k02,
            k21 if nonsymmetric else k12,
            k22,
            fixed_end,
            k_global_out,
            f_global_out,
            thermal_load=thermal_load,
        )
        return

    var inv_L = 1.0 / L
    _ensure_zero_matrix(k_global_out, 6, 6)
    if geom_transf == "Linear":
        # LinearCrdTransf2d::getGlobalStiffMatrix forms kb * T in global axes.
        var sl = s * inv_L
        var cl = c * inv_L
        var row0 = _force_beam_column2d_linear_stiffness_row(c, s, sl, cl, k00, k01, k02)
        var row1 = _force_beam_column2d_linear_stiffness_row(c, s, sl, cl, k10, k11, k12)
        var row2 = _force_beam_column2d_linear_stiffness_row(c, s, sl, cl, k20, k21, k22)
        for j in range(6):
            var bending = row1[j] + row2[j]
            var x = -c * row0[j] - sl * bending
            var y = -s * row0[j] + cl * bending
            k_global_out[0][j] = x
            k_global_out[1][j] = y
            k_global_out[2][j] = row1[j]
            k_global_out[3][j] = -x
            k_global_out[4][j] = -y
            k_global_out[5][j] = row2[j]
    else:
        var use_cached_basic_map = (
            elem_index >= 0
            and elem_index < len(basic_map_cache)
            and len(basic_map_cache[elem_index]) == 18
        )
        for a in range(6):
            var a_offset = 3 * a
            var a0: Float64
            var a1: Float64
            var a2: Float64
            if use_cached_basic_map:
                a0 = basic_map_cache[elem_index][a_offset]
                a1 = basic_map_cache[elem_index][a_offset + 1]
                a2 = basic_map_cache[elem_index][a_offset + 2]
            else:
                (a0, a1, a2) = _beam2d_local_basic_map(a, inv_L)
            for b in range(6):
                var b_offset = 3 * b
                var b0: Float64
                var b1: Float64
                var b2: Float64
                if use_cached_basic_map:
                    b0 = basic_map_cache[elem_index][b_offset]
                    b1 = basic_map_cache[elem_index][b_offset + 1]
                    b2 = basic_map_cache[elem_index][b_offset + 2]
                else:
                    (b0, b1, b2) = _beam2d_local_basic_map(b, inv_L)
                k_global_out[a][b] = (
                    a0 * (k00 * b0 + k01 * b1 + k02 * b2)
                    + a1 * (k10 * b0 + k11 * b1 + k12 * b2)
                    + a2 * (k20 * b0 + k21 * b1 + k22 * b2)
                )
        if geom_transf == "PDelta":
            var q0_over_l = q0 * inv_L
            k_global_out[1][1] += q0_over_l
            k_global_out[4][4] += q0_over_l
            k_global_out[1][4] -= q0_over_l
            k_global_out[4][1] -= q0_over_l
        _beam2d_transform_stiffness_local_to_global_in_place(k_global_out, c, s)

    _ensure_zero_vector(f_global_out, 6)
    f_global_out[0] = -q0
    f_global_out[1] = (q1 + q2) * inv_L
    f_global_out[2] = q1
    f_global_out[3] = q0
    f_global_out[4] = -(q1 + q2) * inv_L
    f_global_out[5] = q2
    f_global_out[0] += fixed_end[3]
    f_global_out[1] += fixed_end[4]
    f_global_out[4] += fixed_end[5]
    if geom_transf == "PDelta":
        var pdelta_shear = (u_local[1] - u_local[4]) * q0 * inv_L
        f_global_out[1] += pdelta_shear
        f_global_out[4] -= pdelta_shear

    _beam2d_transform_force_local_to_global_in_place(f_global_out, c, s)


def nd_beam2d_basic_to_global(
    length: Float64,
    c: Float64,
    s: Float64,
    u_local: List[Float64],
    geom_transf: String,
    result: NDSectionResponse,
    fixed_end: Tuple[Float64, Float64, Float64, Float64, Float64, Float64],
    mut stiffness: List[List[Float64]],
    mut force: List[Float64],
    thermal_load: Tuple[Float64, Float64, Float64] = (0.0, 0.0, 0.0),
):
    ref q = result.force
    ref k = result.tangent
    var empty: List[List[Float64]] = []
    _force_beam_column2d_basic_to_global(
        -1,
        length,
        c,
        s,
        u_local,
        geom_transf,
        q[0],
        q[1],
        q[2],
        k[0],
        k[1],
        k[2],
        k[6],
        k[7],
        k[8],
        k[12],
        k[13],
        k[14],
        fixed_end,
        empty,
        stiffness,
        force,
        nonsymmetric=geom_transf == "Corotational",
        thermal_load=thermal_load,
    )


def force_beam_column2d_has_element_load(
    element: Int, type_tag: Int, load_offsets: List[Int]
) -> Bool:
    # Force-based elements integrate the particular section forces at their quadrature points.
    return (
        type_tag == ElementTypeTag.ForceBeamColumn2d
        and 0 <= element < len(load_offsets) - 1
        and load_offsets[element] < load_offsets[element + 1]
    )


def elastic_beam_column2d_global_tangent_and_internal[
    origin: Origin[mut=True]
](
    elem_index: Int,
    x1: Float64,
    y1: Float64,
    x2: Float64,
    y2: Float64,
    u_global: List[Float64],
    geom_transf: String,
    integration: String,
    num_int_pts: Int,
    sec: SectionInput,
    force_based: Bool,
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    mut scratch: ForceBeamColumn2dScratch,
    mut k_global: List[List[Float64]],
    mut f_global: List[Float64],
    cbdi_state: Span[Float64, origin] = Span[Float64, MutAnyOrigin](),
    update_cbdi: Bool = True,
) -> Tuple[Float64, Float64, Float64]:
    var dx = x2 - x1
    var dy = y2 - y1
    var length = hypot(dx, dy)
    if length == 0.0:
        abort("zero-length element")
    var inv_length = 1.0 / length
    var c = dx * inv_length
    var s = dy * inv_length
    _beam2d_transform_u_global_to_local(c, s, u_global, scratch.u_local)
    var axial = scratch.u_local[3] - scratch.u_local[0]
    var transverse = scratch.u_local[4] - scratch.u_local[1]
    var chord_rotation = transverse * inv_length
    if geom_transf == "Corotational":
        axial = hypot(length + axial, transverse) - length
        chord_rotation = atan2(transverse, length + scratch.u_local[3] - scratch.u_local[0])
    var v1 = scratch.u_local[2] - chord_rotation
    var v2 = scratch.u_local[5] - chord_rotation
    var fixed = beam2d_basic_fixed_end_and_reactions(
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        elem_index,
        load_scale,
        length,
        include_point_loads=not sec.mixed_elastic,
        thermal=sec.modified_beam_temperature(),
    )
    var ea = sec.E * sec.A
    var ei = sec.E * sec.I
    if sec.integrated_shear or sec.integrated_nonlinear:
        beam_integration_cache_ensure(scratch.integration_cache, integration, num_int_pts)
        var basic: SectionVector = [axial, v1, v2, 0.0, 0.0, 0.0]
        var result = planar_integrated_elastic_basic(
            length,
            scratch.integration_cache.xis,
            scratch.integration_cache.weights,
            ea,
            ei,
            sec.shear_rigidity_y,
            basic,
            sec.integrated_nonlinear,
        )
        result.force[0] += fixed[0]
        result.force[1] += fixed[1]
        result.force[2] += fixed[2]
        nd_beam2d_basic_to_global(
            length, c, s, scratch.u_local, geom_transf, result, fixed, k_global, f_global
        )
        return (result.force[0], result.force[1], result.force[2])
    if sec.mixed_elastic and sec.mixed_geom_nonlinear:
        beam_integration_cache_ensure(scratch.integration_cache, integration, num_int_pts)
        var loads: List[List[Float64]] = []
        for ip in range(num_int_pts):
            var load = beam2d_section_load_response(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                elem_index,
                load_scale,
                scratch.integration_cache.xis[ip] * length,
                length,
                include_point_loads=False,
            )
            loads.append([load[0], load[1]])
        var current_length = length + axial if geom_transf == "Corotational" else length
        var q: List[Float64] = []
        var force: List[Float64] = []
        var tangent: List[List[Float64]] = []
        mixed_elastic_geometric_response(
            length,
            current_length,
            scratch.integration_cache,
            [axial, v1, v2],
            [ea, ei],
            loads,
            q,
            force,
            tangent,
        )
        _force_beam_column2d_basic_to_global(
            -1,
            length,
            c,
            s,
            scratch.u_local,
            geom_transf,
            force[0],
            force[1],
            force[2],
            tangent[0][0],
            tangent[0][1],
            tangent[0][2],
            tangent[1][0],
            tangent[1][1],
            tangent[1][2],
            tangent[2][0],
            tangent[2][1],
            tangent[2][2],
            fixed,
            scratch.basic_map_cache,
            k_global,
            f_global,
        )
        if len(cbdi_state) >= 6:
            cbdi_state[3] = v1
            cbdi_state[4] = v2
            cbdi_state[5] = current_length
        scratch.mixed_end_force = StaticTuple[Float64, 3](force[0], force[1], force[2])
        return (q[0], -q[1], q[2])
    if sec.cbdi.enabled():
        beam_integration_cache_ensure(scratch.integration_cache, integration, num_int_pts)
        # OpenSees CBDI2d includes fixed-end reactions in the transform,
        # while its section equilibrium omits the applied element load.
        var shear = sec.shear_rigidity_y if sec.cbdi.include_shear else 0.0
        var q: List[Float64] = []
        var k: List[List[Float64]] = []
        if len(cbdi_state) != 0:
            var has_element_loads = (
                elem_index + 1 < len(elem_load_offsets)
                and elem_load_offsets[elem_index + 1] > elem_load_offsets[elem_index]
            )
            cbdi_elastic_2d_update(
                length,
                ea,
                ei,
                shear,
                scratch.integration_cache,
                [axial, v1, v2],
                sec.cbdi,
                cbdi_state,
                update_cbdi,
                has_element_loads,
                q,
                k,
            )
        else:
            var loads: List[List[Float64]] = []
            _ensure_zero_matrix(loads, 2, num_int_pts)
            cbdi_elastic_basic_state(
                length,
                ea,
                [ei],
                scratch.integration_cache,
                loads,
                [axial, v1, v2],
                sec.cbdi,
                q,
                k,
                shear_rigidity=shear,
            )
        _force_beam_column2d_basic_to_global(
            -1,
            length,
            c,
            s,
            scratch.u_local,
            geom_transf,
            q[0],
            q[1],
            q[2],
            k[0][0],
            k[0][1],
            k[0][2],
            k[1][0],
            k[1][1],
            k[1][2],
            k[2][0],
            k[2][1],
            k[2][2],
            fixed,
            scratch.basic_map_cache,
            k_global,
            f_global,
            nonsymmetric=sec.cbdi.include_shear,
        )
        return (q[0], q[1], q[2])
    if (
        not force_based
        and geom_transf == "Linear"
        and integration == "Legendre"
        and 1 <= num_int_pts <= 10
        and not sec.bending_z
        and sec.shear_rigidity_y == 0.0
    ):
        tabulated_legendre_cache_ensure(scratch.integration_cache, num_int_pts)
        var result = NDSectionResponse()
        var cartesian = Array[Float64, 6](fill=0.0)
        comptime for i in range(6):
            cartesian[i] = u_global[i]
        var (basic_axial, rotation_i, rotation_j) = _force_beam_column2d_linear_basic_displacement(
            inv_length, c, s, cartesian
        )
        var axial_force = ea * (inv_length * basic_axial)
        for i in range(num_int_pts):
            var xi6 = 6.0 * scratch.integration_cache.xis[i]
            var b1 = xi6 - 4.0
            var b2 = xi6 - 2.0
            var weight = scratch.integration_cache.weights[i]
            var weighted_inverse_length = weight * inv_length
            var bending = ei * weighted_inverse_length
            result.tangent[0] += ea * weighted_inverse_length
            result.tangent[7] += b1 * (b1 * bending)
            result.tangent[8] += b1 * (b2 * bending)
            result.tangent[13] += b2 * (b1 * bending)
            result.tangent[14] += b2 * (b2 * bending)
            var curvature = inv_length * (b1 * rotation_i + b2 * rotation_j)
            var weighted_moment = (ei * curvature) * weight
            result.force[0] += axial_force * weight
            result.force[1] += b1 * weighted_moment
            result.force[2] += b2 * weighted_moment
        comptime for i in range(3):
            result.force[i] += fixed[i]
        nd_beam2d_basic_to_global(
            length, c, s, scratch.u_local, geom_transf, result, fixed, k_global, f_global
        )
        return (result.force[0], result.force[1], result.force[2])
    var ka = ea * inv_length
    var k11 = 4.0 * ei * inv_length
    var k12 = 2.0 * ei * inv_length
    var k22 = k11
    if sec.bending_z:
        var f = sec.bending_z.value()
        k11 = f[0] * ei * inv_length
        k22 = f[1] * ei * inv_length
        k12 = f[2] * ei * inv_length
    var q0 = fixed[0]
    var q1 = fixed[1]
    var q2 = fixed[2]
    var natural1 = 0.0
    var natural2 = 0.0
    if sec.mixed_elastic:
        beam_integration_cache_ensure(scratch.integration_cache, integration, num_int_pts)
        var moments: List[Float64] = []
        var axial_load = 0.0
        for ip in range(num_int_pts):
            var load = beam2d_section_load_response(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                elem_index,
                load_scale,
                scratch.integration_cache.xis[ip] * length,
                length,
                include_point_loads=False,
            )
            axial_load += scratch.integration_cache.weights[ip] * load[0]
            moments.append(load[1])
        var mixed = mixed_elastic_bending(length, ei, scratch.integration_cache, moments, v1, v2)
        q0 = -axial_load
        q1 = mixed.end1
        q2 = mixed.end2
        k11 = mixed.k11
        k12 = mixed.k12
        k22 = mixed.k22
        natural1 = mixed.natural1
        natural2 = mixed.natural2
    elif force_based:
        var f00 = 0.0
        var f11 = 0.0
        var f12 = 0.0
        var f22 = 0.0
        var v0_load = 0.0
        var v1_load = 0.0
        var v2_load = 0.0
        var hinge = sec.hinge_radau
        if not hinge.is_defined():
            beam_integration_cache_ensure(scratch.integration_cache, integration, num_int_pts)
        for ip in range(num_int_pts):
            var xi: Float64
            var weight: Float64
            var point_ea = ea
            var point_ei = ei
            var point_ga = sec.shear_rigidity_y
            if hinge.is_defined():
                (xi, weight) = hinge.xi_weight(ip, length)
                if ip == 0 or ip == num_int_pts - 1:
                    var end = hinge.elastic_end_i if ip == 0 else hinge.elastic_end_j
                    point_ea = end[0]
                    point_ei = end[1]
                    point_ga = end[2]
            else:
                xi = scratch.integration_cache.xis[ip]
                weight = scratch.integration_cache.weights[ip]
            var wL = weight * length
            var b1 = xi - 1.0
            var b2 = xi
            var flexibility_a = wL / point_ea
            var flexibility_m = wL / point_ei
            var flexibility_v = 0.0 if point_ga == 0.0 else wL / point_ga
            var shear_term = flexibility_v * inv_length * inv_length
            f00 += flexibility_a
            f11 += flexibility_m * b1 * b1 + shear_term
            f12 += flexibility_m * b1 * b2 + shear_term
            f22 += flexibility_m * b2 * b2 + shear_term
            if not sec.elastic_force:
                var load = beam2d_section_load_response(
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    elem_index,
                    load_scale,
                    xi * length,
                    length,
                )
                v0_load += flexibility_a * load[0]
                v1_load += flexibility_m * b1 * load[1] + flexibility_v * inv_length * load[2]
                v2_load += flexibility_m * b2 * load[1] + flexibility_v * inv_length * load[2]
        var det = f11 * f22 - f12 * f12
        if f00 == 0.0 or det == 0.0:
            abort("elastic forceBeamColumn2d flexibility is singular")
        ka = 1.0 / f00
        k11 = f22 / det
        k12 = -f12 / det
        k22 = f11 / det
        q0 = -ka * v0_load
        q1 = -k11 * v1_load - k12 * v2_load
        q2 = -k12 * v1_load - k22 * v2_load

    q0 += ka * axial
    if not sec.mixed_elastic:
        q1 += k11 * v1 + k12 * v2
        q2 += k12 * v1 + k22 * v2
    _force_beam_column2d_basic_to_global(
        -1,
        length,
        c,
        s,
        scratch.u_local,
        geom_transf,
        q0,
        q1,
        q2,
        ka,
        0.0,
        0.0,
        0.0,
        k11,
        k12,
        0.0,
        k12,
        k22,
        fixed,
        scratch.basic_map_cache,
        k_global,
        f_global,
    )
    if sec.mixed_elastic:
        scratch.mixed_end_force = StaticTuple[Float64, 3](q0, q1, q2)
        return (q0, natural1, natural2)
    return (q0, q1, q2)
