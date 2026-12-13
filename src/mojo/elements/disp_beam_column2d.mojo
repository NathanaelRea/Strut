from std.collections import List
from std.math import hypot
from std.os import abort

from elements.axial_equilibrium import axial_equilibrium_beam, axial_equilibrium_section_base
from elements.beam_loads import beam2d_basic_fixed_end_and_reactions, beam2d_thermal_load
from elements.beam_integration import beam_integration_rule
from elements.nd_beam_column import (
    nd_disp_beam_response,
    integrate_planar_beam_section,
    planar_section_kinematics,
)
from elements.force_beam_column2d import (
    force_beam_column2d_basic_displacement,
    nd_beam2d_basic_to_global,
)
from sections.nd_fiber import NDSectionResponse, SectionMatrix, SectionVector
from elements.utils import (
    _beam2d_transform_force_local_to_global_in_place,
    _beam2d_transform_stiffness_local_to_global_in_place,
    _beam2d_transform_u_global_to_local,
    _ensure_zero_matrix,
    _ensure_zero_vector,
)
from materials import UniMaterialDef, UniMaterialState
from solver.run_case.input_types import ElementLoadInput
from sections.thermal_profile2d import ThermalProfile2d
from sections.fiber2d import fiber_section2d_trial_resultants
from sections import (
    FiberCell,
    FiberSection2dDef,
    FiberSection2dResponse,
    fiber_section2d_set_trial_from_offset,
)


@always_inline
def _beam2d_axial_shape(idx: Int, inv_L: Float64) -> Float64:
    if idx == 0:
        return -inv_L
    if idx == 3:
        return inv_L
    return 0.0


@always_inline
def _beam2d_curvature_shape(idx: Int, inv_L: Float64, inv_L_sq: Float64, xi: Float64) -> Float64:
    if idx == 1:
        return (-6.0 + 12.0 * xi) * inv_L_sq
    if idx == 2:
        return (-4.0 + 6.0 * xi) * inv_L
    if idx == 4:
        return (6.0 - 12.0 * xi) * inv_L_sq
    if idx == 5:
        return (-2.0 + 6.0 * xi) * inv_L
    return 0.0


def _fiber_section2d_set_trial_from_offset(
    mut sec_def: FiberSection2dDef,
    mut uniaxial_states: List[UniMaterialState],
    section_state_offset: Int,
    section_state_count: Int,
    eps0: Float64,
    kappa: Float64,
    thermal: ThermalProfile2d,
    cooling_predictor: Bool = False,
) -> FiberSection2dResponse:
    return fiber_section2d_set_trial_from_offset(
        sec_def,
        uniaxial_states,
        section_state_offset,
        section_state_count,
        eps0,
        kappa,
        thermal,
        cooling_predictor=cooling_predictor,
    )


def planar_integrated_fiber_basic(
    mut section: FiberSection2dDef,
    mut uniaxial_states: List[UniMaterialState],
    offset: Int,
    length: Float64,
    xi: List[Float64],
    weights: List[Float64],
    basic: SectionVector,
    initial: Bool = False,
    geometric: Bool = False,
    thermal: ThermalProfile2d = ThermalProfile2d(),
    cooling_predictor: Bool = False,
    record_committed: Bool = False,
) -> NDSectionResponse:
    if section.nd_section:
        return nd_disp_beam_response(
            section.nd_section.value(), offset, length, xi, weights, basic, True, initial, geometric
        )
    var result = NDSectionResponse()
    var count = section.fiber_count
    for i in range(len(xi)):
        var kin = planar_section_kinematics(xi[i], length, 0.0, 0.0, basic, geometric)
        ref e = kin[1]
        var stiffness = SectionMatrix(fill=0.0)
        var force = SectionVector(fill=0.0)
        if initial:
            var inv_det = 1.0 / (
                section.initial_f00 * section.initial_f11
                - section.initial_f01 * section.initial_f01
            )
            stiffness[0] = section.initial_f11 * inv_det
            stiffness[1] = -section.initial_f01 * inv_det
            stiffness[7] = section.initial_f00 * inv_det
        elif record_committed:
            var resultants = fiber_section2d_trial_resultants(
                section, offset + i * count, e[0], e[1], committed=True
            )
            force[0] = resultants[0]
            force[1] = resultants[1]
        else:
            var point = fiber_section2d_set_trial_from_offset(
                section,
                uniaxial_states,
                offset + i * count,
                count,
                e[0],
                e[1],
                thermal,
                cooling_predictor=cooling_predictor,
            )
            force[0] = point.axial_force
            force[1] = point.moment_z
            stiffness[0] = point.k11
            stiffness[1] = point.k12
            stiffness[7] = point.k22
        stiffness[6] = stiffness[1]
        integrate_planar_beam_section(
            result, kin[0], force, stiffness, 2, length * weights[i], xi[i], geometric
        )
    return result^


def disp_beam_column2d_global_tangent_and_internal(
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
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
):
    var empty_element_loads: List[ElementLoadInput] = []
    var empty_elem_load_offsets: List[Int] = []
    var empty_elem_load_pool: List[Int] = []
    disp_beam_column2d_global_tangent_and_internal(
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
        k_global_out,
        f_global_out,
    )


def disp_beam_column2d_global_tangent_and_internal(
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
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
    record_committed: Bool = False,
    cooling_predictor: Bool = False,
    integrated_shear: Bool = False,
    initial: Bool = False,
    geometric: Bool = False,
):
    var dx = x2 - x1
    var dy = y2 - y1
    var L = hypot(dx, dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L
    var inv_L = 1.0 / L
    var inv_L_sq = inv_L * inv_L
    var u_local: List[Float64] = []
    _beam2d_transform_u_global_to_local(c, s, u_elem_global, u_local)

    var fibers_per_section = sec_def.fiber_count
    var required_state_count = num_int_pts * fibers_per_section
    if elem_state_count != required_state_count:
        abort("dispBeamColumn2d element state count mismatch")
    var xis: List[Float64] = []
    var weights: List[Float64] = []
    beam_integration_rule(integration, num_int_pts, xis, weights)
    if len(sec_def.axial_equilibrium) != 0:
        var instance = axial_equilibrium_section_base(sec_def, elem_state_offset)
        if (
            instance < len(sec_def.axial_equilibrium)
            and sec_def.axial_equilibrium[instance].iterations > 0
        ):
            var fixed = beam2d_basic_fixed_end_and_reactions(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                elem_index,
                load_scale,
                L,
            )
            axial_equilibrium_beam(
                L,
                c,
                s,
                u_local,
                geom_transf,
                sec_def,
                uniaxial_states,
                elem_state_offset,
                xis,
                weights,
                fixed,
                record_committed,
                k_global_out,
                f_global_out,
            )
            return
    var thermal = beam2d_thermal_load(
        element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale
    )
    if integrated_shear or geometric or sec_def.nd_section or geom_transf == "Corotational":
        var displacement = force_beam_column2d_basic_displacement(
            L, u_local, geom_transf == "Corotational"
        )
        var basic: SectionVector = [
            displacement[0],
            displacement[1],
            displacement[2],
            0.0,
            0.0,
            0.0,
        ]
        var result = (
            planar_integrated_fiber_basic(
                sec_def,
                uniaxial_states,
                elem_state_offset,
                L,
                xis,
                weights,
                basic,
                initial,
                geometric,
                thermal=thermal,
                cooling_predictor=cooling_predictor,
                record_committed=record_committed,
            ) if integrated_shear
            or geometric
            or not sec_def.nd_section else nd_disp_beam_response(
                sec_def.nd_section.value(), elem_state_offset, L, xis, weights, basic
            )
        )
        var fixed_end = beam2d_basic_fixed_end_and_reactions(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            elem_index,
            load_scale,
            L,
        )
        comptime for j in range(3):
            result.force[j] += fixed_end[j]
        nd_beam2d_basic_to_global(
            L, c, s, u_local, geom_transf, result, fixed_end, k_global_out, f_global_out
        )
        return
    var has_element_loads = (
        load_scale != 0.0
        and elem_index + 1 < len(elem_load_offsets)
        and elem_load_offsets[elem_index] < elem_load_offsets[elem_index + 1]
    )

    _ensure_zero_matrix(k_global_out, 6, 6)
    _ensure_zero_vector(f_global_out, 6)
    var axial_force_avg = 0.0
    var q_basic_0 = 0.0
    var q_basic_1 = 0.0
    var q_basic_2 = 0.0

    for ip in range(num_int_pts):
        var xi = xis[ip]
        var weight = weights[ip]
        var b1 = _beam2d_curvature_shape(1, inv_L, inv_L_sq, xi)
        var b2 = _beam2d_curvature_shape(2, inv_L, inv_L_sq, xi)
        var b4 = _beam2d_curvature_shape(4, inv_L, inv_L_sq, xi)
        var b5 = _beam2d_curvature_shape(5, inv_L, inv_L_sq, xi)
        var eps0 = (-inv_L) * u_local[0] + inv_L * u_local[3]
        var kappa = b1 * u_local[1] + b2 * u_local[2] + b4 * u_local[4] + b5 * u_local[5]

        var ip_state_offset = elem_state_offset + ip * fibers_per_section
        var resp: FiberSection2dResponse
        if record_committed:
            var resultants = fiber_section2d_trial_resultants(
                sec_def, ip_state_offset, eps0, kappa, committed=True
            )
            resp = FiberSection2dResponse(resultants[0], resultants[1], 0.0, 0.0, 0.0)
        else:
            resp = _fiber_section2d_set_trial_from_offset(
                sec_def,
                uniaxial_states,
                ip_state_offset,
                fibers_per_section,
                eps0,
                kappa,
                thermal,
                cooling_predictor=cooling_predictor,
            )
        var wL = weight * L
        if has_element_loads:
            var basic_weight = weight if thermal.count > 0 else wL
            q_basic_0 += basic_weight * resp.axial_force
            var xi6 = 6.0 * xi
            q_basic_1 += (xi6 - 4.0) * basic_weight * resp.moment_z
            q_basic_2 += (xi6 - 2.0) * basic_weight * resp.moment_z
        else:
            axial_force_avg += weight * resp.axial_force

        for a in range(6):
            var Ba_n = _beam2d_axial_shape(a, inv_L)
            var Ba_m = _beam2d_curvature_shape(a, inv_L, inv_L_sq, xi)
            if not has_element_loads:
                f_global_out[a] += wL * (Ba_n * resp.axial_force + Ba_m * resp.moment_z)
            for b in range(6):
                var Bb_n = _beam2d_axial_shape(b, inv_L)
                var Bb_m = _beam2d_curvature_shape(b, inv_L, inv_L_sq, xi)
                var dN = resp.k11 * Bb_n + resp.k12 * Bb_m
                var dM = resp.k12 * Bb_n + resp.k22 * Bb_m
                k_global_out[a][b] += wL * (Ba_n * dN + Ba_m * dM)

    if not has_element_loads:
        if geom_transf == "PDelta":
            var axial_over_l = axial_force_avg / L
            k_global_out[1][1] += axial_over_l
            k_global_out[4][4] += axial_over_l
            k_global_out[1][4] -= axial_over_l
            k_global_out[4][1] -= axial_over_l

            var pdelta_shear = (u_local[1] - u_local[4]) * axial_over_l
            f_global_out[1] += pdelta_shear
            f_global_out[4] -= pdelta_shear

        _beam2d_transform_stiffness_local_to_global_in_place(k_global_out, c, s)
        _beam2d_transform_force_local_to_global_in_place(f_global_out, c, s)
        return

    var fixed_end = beam2d_basic_fixed_end_and_reactions(
        element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale, L
    )
    q_basic_0 += fixed_end[0]
    q_basic_1 += fixed_end[1]
    q_basic_2 += fixed_end[2]

    if geom_transf == "PDelta":
        var axial_over_l = q_basic_0 / L
        k_global_out[1][1] += axial_over_l
        k_global_out[4][4] += axial_over_l
        k_global_out[1][4] -= axial_over_l
        k_global_out[4][1] -= axial_over_l

    var shear = (q_basic_1 + q_basic_2) / L
    _ensure_zero_vector(f_global_out, 6)
    f_global_out[0] = -q_basic_0 + fixed_end[3]
    f_global_out[1] = shear + fixed_end[4]
    f_global_out[2] = q_basic_1
    f_global_out[3] = q_basic_0
    f_global_out[4] = -shear + fixed_end[5]
    f_global_out[5] = q_basic_2
    if geom_transf == "PDelta":
        var pdelta_shear = (u_local[1] - u_local[4]) * q_basic_0 / L
        f_global_out[1] += pdelta_shear
        f_global_out[4] -= pdelta_shear

    _beam2d_transform_stiffness_local_to_global_in_place(k_global_out, c, s)
    _beam2d_transform_force_local_to_global_in_place(f_global_out, c, s)
