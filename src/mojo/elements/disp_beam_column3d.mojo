from std.math import sqrt
from elements.beam_loads import beam3d_basic_fixed_end_and_reactions
from elements.beam_integration import beam_integration_cache_ensure
from elements.nd_beam_column import spatial_integrated_elastic_basic
from elements.corotational3d import Corotational3dTrial
from sections.nd_fiber import SectionVector
from std.collections import List

from solver.run_case.input_types import ElementLoadInput

from elements.force_beam_column3d import (
    ForceBeamColumn3dScratch,
    _element_rotation_into_static,
    _beam3d_transform_u_global_to_local_static,
    _force_beam_column3d_basic_state,
    nd_beam3d_basic_to_global,
    force_beam_column3d_global_tangent_and_internal,
)


def disp_beam_column3d_global_tangent_and_internal(
    x1: Float64,
    y1: Float64,
    z1: Float64,
    x2: Float64,
    y2: Float64,
    z2: Float64,
    u_elem_global: List[Float64],
    geom_transf: String,
    E: Float64,
    A: Float64,
    Iy: Float64,
    Iz: Float64,
    G: Float64,
    J: Float64,
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
):
    disp_beam_column3d_global_tangent_and_internal(
        x1,
        y1,
        z1,
        x2,
        y2,
        z2,
        u_elem_global,
        geom_transf,
        False,
        0.0,
        0.0,
        0.0,
        E,
        A,
        Iy,
        Iz,
        G,
        J,
        k_global_out,
        f_global_out,
    )


def disp_beam_column3d_global_tangent_and_internal(
    x1: Float64,
    y1: Float64,
    z1: Float64,
    x2: Float64,
    y2: Float64,
    z2: Float64,
    u_elem_global: List[Float64],
    geom_transf: String,
    has_vecxz: Bool,
    vecxz_x: Float64,
    vecxz_y: Float64,
    vecxz_z: Float64,
    E: Float64,
    A: Float64,
    Iy: Float64,
    Iz: Float64,
    G: Float64,
    J: Float64,
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
):
    var empty_element_loads: List[ElementLoadInput] = []
    var empty_elem_load_offsets: List[Int] = []
    var empty_elem_load_pool: List[Int] = []
    disp_beam_column3d_global_tangent_and_internal(
        0,
        x1,
        y1,
        z1,
        x2,
        y2,
        z2,
        u_elem_global,
        geom_transf,
        has_vecxz,
        vecxz_x,
        vecxz_y,
        vecxz_z,
        empty_element_loads,
        empty_elem_load_offsets,
        empty_elem_load_pool,
        0.0,
        E,
        A,
        Iy,
        Iz,
        G,
        J,
        k_global_out,
        f_global_out,
    )


def disp_beam_column3d_global_tangent_and_internal(
    elem_index: Int,
    x1: Float64,
    y1: Float64,
    z1: Float64,
    x2: Float64,
    y2: Float64,
    z2: Float64,
    u_elem_global: List[Float64],
    geom_transf: String,
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    E: Float64,
    A: Float64,
    Iy: Float64,
    Iz: Float64,
    G: Float64,
    J: Float64,
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
):
    disp_beam_column3d_global_tangent_and_internal(
        elem_index,
        x1,
        y1,
        z1,
        x2,
        y2,
        z2,
        u_elem_global,
        geom_transf,
        False,
        0.0,
        0.0,
        0.0,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        load_scale,
        E,
        A,
        Iy,
        Iz,
        G,
        J,
        k_global_out,
        f_global_out,
    )


def disp_beam_column3d_global_tangent_and_internal(
    elem_index: Int,
    x1: Float64,
    y1: Float64,
    z1: Float64,
    x2: Float64,
    y2: Float64,
    z2: Float64,
    u_elem_global: List[Float64],
    geom_transf: String,
    has_vecxz: Bool,
    vecxz_x: Float64,
    vecxz_y: Float64,
    vecxz_z: Float64,
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    E: Float64,
    A: Float64,
    Iy: Float64,
    Iz: Float64,
    G: Float64,
    J: Float64,
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
):
    force_beam_column3d_global_tangent_and_internal(
        elem_index,
        x1,
        y1,
        z1,
        x2,
        y2,
        z2,
        u_elem_global,
        geom_transf,
        has_vecxz,
        vecxz_x,
        vecxz_y,
        vecxz_z,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        load_scale,
        E,
        A,
        Iy,
        Iz,
        G,
        J,
        k_global_out,
        f_global_out,
    )


def disp_beam_column3d_global_tangent_and_internal(
    elem_index: Int,
    x1: Float64,
    y1: Float64,
    z1: Float64,
    x2: Float64,
    y2: Float64,
    z2: Float64,
    u_elem_global: List[Float64],
    geom_transf: String,
    has_vecxz: Bool,
    vecxz_x: Float64,
    vecxz_y: Float64,
    vecxz_z: Float64,
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    E: Float64,
    A: Float64,
    Iy: Float64,
    Iz: Float64,
    G: Float64,
    J: Float64,
    mut scratch: ForceBeamColumn3dScratch,
    mut k_global_out: List[List[Float64]],
    mut f_global_out: List[Float64],
    integrated_shear: Bool = False,
    shear_y: Float64 = 0.0,
    shear_z: Float64 = 0.0,
    integration: String = "Lobatto",
    points: Int = 3,
    geometric: Bool = False,
):
    if integrated_shear or geometric:
        var dx = x2 - x1
        var dy = y2 - y1
        var dz = z2 - z1
        var length = sqrt(dx * dx + dy * dy + dz * dz)
        var inv_length = 1.0 / length
        _element_rotation_into_static(
            x1,
            y1,
            z1,
            x2,
            y2,
            z2,
            u_elem_global,
            "Linear",
            has_vecxz,
            vecxz_x,
            vecxz_y,
            vecxz_z,
            scratch.R,
        )
        _beam3d_transform_u_global_to_local_static(scratch.R, u_elem_global, scratch.u_local)
        var v = _force_beam_column3d_basic_state(scratch.u_local, inv_length)
        var basic: SectionVector = [v[0], v[1], v[2], v[3], v[4], v[5]]
        var stiffness: SectionVector = [E * A, E * Iz, E * Iy, shear_y, shear_z, G * J]
        beam_integration_cache_ensure(scratch.integration_cache, integration, points)
        var result = spatial_integrated_elastic_basic(
            length,
            scratch.integration_cache.xis,
            scratch.integration_cache.weights,
            stiffness,
            basic,
            geometric,
        )
        var fixed_end = beam3d_basic_fixed_end_and_reactions(
            element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale, length
        )
        comptime for i in range(5):
            result.force[i] += fixed_end[i]
        nd_beam3d_basic_to_global(
            inv_length,
            geom_transf,
            result,
            Optional[Corotational3dTrial](),
            fixed_end[5],
            fixed_end[6],
            fixed_end[7],
            fixed_end[8],
            fixed_end[9],
            scratch,
            k_global_out,
            f_global_out,
        )
        return
    force_beam_column3d_global_tangent_and_internal(
        elem_index,
        x1,
        y1,
        z1,
        x2,
        y2,
        z2,
        u_elem_global,
        geom_transf,
        has_vecxz,
        vecxz_x,
        vecxz_y,
        vecxz_z,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        load_scale,
        E,
        A,
        Iy,
        Iz,
        G,
        J,
        scratch,
        k_global_out,
        f_global_out,
    )
