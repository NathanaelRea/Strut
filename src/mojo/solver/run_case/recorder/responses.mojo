from .beam_displacement import beam_section_displacements
from .beam_geometry import beam_geometry_values, beam_local_values, beam_spatial_deformation
from .beam_matrices import (
    beam_length,
    beam_section_codes,
    elastic_section_tangent,
    integrate_beam_tangents,
    pack_beam_matrix,
    planar_aggregator_basic_stiffness,
    planar_aggregator_codes,
    uniform_elastic_beam_matrix,
)
from dense_linalg import invert_section_matrix
from sections.nd_fiber import SectionMatrix
from solver.assembly.pipe_loads import pipe_member_loads
from solver.assembly.context import AssemblyModel, AssemblyState
from solver.run_case.recorder.beam_matrices import elastic_section_tangent, flatten_beam_matrix
from elements.pipe_kernel import pipe_update, pipe_basic_force, pipe_local_force
from materials.uniaxial.hysteretic_sm import hysteretic_sm_response_name
from elements.tfp_kernel import tfp_response
from elements.fp_ptv_state import fp_ptv_response
from dense_linalg import gaussian_elimination, invert_section_matrix
from elements.beam_integration import beam_integration_rule
from elements.disp_beam_column2d import planar_integrated_fiber_basic
from elements.masonry_panel import masonry_material_response, masonry_response
from std.math import nan
from elements.axial_equilibrium import axial_equilibrium_section_base, axial_equilibrium_response
from elements.component_beam import ComponentBasic, component_tangent
from solver.assembly.stiffness_internal_links import component_element_kinematics
from elements.quad4 import QuadMatrix, QuadVector
from solver.assembly.section_link import section_link_response, section_link_directions
from solver.assembly.n4_biaxial_trial import n4_biaxial_response
from solver.assembly.stiffness_internal_links import multiple_spring_response
from materials.uniaxial.core import uni_mat_initial_tangent, uni_mat_needs_trial_rate
from solver.assembly.coupled_section_cache import CoupledSectionCache
from elements.nd_beam_column import (
    nd_section_record,
    section_matvec,
    planar_section_kinematics,
    planar_integrated_elastic_basic,
    spatial_section_kinematics,
)
from sections.nd_fiber import SectionMatrix, SectionVector
from elements.mixed_beam_column import read_mixed_beam_history
from elements.force_beam_column2d import (
    force_beam_column2d_fiber_state_count,
    force_beam_column2d_basic_displacement,
)
from elements.force_beam_column3d import force_beam_column3d_fiber_state_count
from elements.mixed_beam_column_geometry import mixed_moment_lever
from solver.assembly.frame_mass import add_frame_recorded_excitation
from elements.elastic_timoshenko import add_timoshenko_uniform_load
from elements.elastic_timoshenko import elastic_timoshenko_2d, elastic_timoshenko_3d
from elements.sfi_mvlem_3d import sfi_mvlem_3d_in_plane, sfi_mvlem_3d_recorded_force
from elements.mvlem_3d import mvlem_3d_recorded_response, mvlem_3d_response
from elements.beam_loads import beam2d_thermal_load
from sections.fiber2d import (
    fiber_section2d_fiber_stress_strain,
    planar_fallback_section_energy,
    planar_fiber_section_data,
    planar_fiber_section_tangent,
)
from solver.run_case.recorder.beam_matrices import (
    section_matrix_values,
    beam_length,
    beam_section_at_location,
)
from sections.thermal_profile2d import ThermalProfile2d
from sections.fiber3d import (
    fiber_section3d_stress_strain,
    fiber_section3d_set_trial_from_offset,
    spatial_fallback_section_energy,
    spatial_fiber_section_data,
    spatial_fiber_section_tangent,
)
from elements.tpb1d import tpb1d_response
from elements.force_beam_column2d import (
    elastic_beam_column2d_global_tangent_and_internal,
    force_beam_column2d_has_pdelta_load,
)
from elements.force_beam_column3d import (
    _force_beam_column3d_basic_state,
    Beam3dVec12,
    ForceBeamColumn3dScratch,
    _beam3d_assemble_local_force_from_basic,
)
from solver.assembly.frame3d_scratch import Frame3dAssemblyScratch
from elements.force_beam_column_cbdi import cbdi_elastic_curvature, cbdi_elastic_shear_section
from solver.assembly.surface_cache import SurfaceAssemblyCache
from elements.coupled_zero_length import evaluate_coupled_zero_length
from solver.assembly.stiffness_internal_bearings import (
    BearingGeometry,
    bearing_force_for_recorder,
    bearing_vector_to_list,
)
from solver.assembly.stiffness_internal_links import (
    matrix_link_response,
    _catenary_response,
    _two_node_link_tgl,
    _two_node_link_tlb,
    _two_node_link_add_pdelta_forces,
    _LinkVector,
)
from solver.assembly.stiffness_internal_surface import record_shell_resisting_force
from elements.sfi_mvlem import (
    sfi_mvlem_panel_response,
    sfi_mvlem_recorded_force,
    sfi_mvlem_shear_deformation,
)
from elements.mvlem import mvlem_response
from elements.link import LinkOrientation
from elements.asd_absorbing_boundary import BoundaryVector
from elements.lysmer_triangle import LysmerTriangleVector
from std.collections import List
from std.math import atan2, sqrt
from std.os import abort

from elements import (
    beam2d_basic_fixed_end_and_reactions,
    beam2d_element_load_global,
    beam2d_section_load_response,
    beam_column3d_fiber_global_tangent_and_internal,
    beam_column3d_fiber_section_response,
    beam_integration_validate_or_abort,
    beam_integration_xi_weight,
    beam2d_pdelta_global_stiffness,
    beam2d_pdelta_global_internal_force,
    beam3d_section_load_response,
    beam3d_basic_fixed_end_and_reactions,
    beam_global_stiffness,
    beam_uniform_load_global_2d,
    disp_beam_column2d_global_tangent_and_internal,
    disp_beam_column3d_global_tangent_and_internal,
    ForceBeamColumn2dScratch,
    force_beam_column2d_global_tangent_and_internal,
    force_beam_column3d_fiber_global_tangent_and_internal,
    force_beam_column3d_global_tangent_and_internal,
    link_orientation_matrix,
)
from elements.beam3d import (
    _beam3d_rotation,
    _beam3d_transform_matrix,
    _beam3d_transform_u_global_to_local,
)
from solver.assembly.truss_trial import set_truss2_trial
from elements.corot_truss import CorotTrussChord, TrussVector
from elements.inertia_truss import inertia_truss_direction
from elements.utils import (
    _beam2d_transform_force_local_to_global_in_place,
    _beam2d_transform_u_global_to_local,
    _ensure_zero_vector,
)
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_set_trial_strain_rate,
)
from solver.dof import node_dof_index, require_dof_in_range
from solver.run_case.input_types import (
    ElementLoadInput,
    ElementInput,
    NodeInput,
    RecorderInput,
    SectionInput,
)
from sections import (
    LayeredShellSectionDef,
    FiberCell,
    FiberSection2dDef,
    FiberSection3dDef,
    fiber_section2d_set_trial_from_offset,
    fiber_section2d_trial_resultants,
)
from tag_types import ElementTypeTag, GeomTransfTag, RecorderTypeTag, UniMaterialTypeTag
from solver.run_case.helpers import eval_zero_length_section2d, eval_zero_length_section3d


def _elem_dir(elem: ElementInput, idx: Int) -> Int:
    if idx == 0:
        return elem.dir_1
    if idx == 1:
        return elem.dir_2
    if idx == 2:
        return elem.dir_3
    if idx == 3:
        return elem.dir_4
    if idx == 4:
        return elem.dir_5
    return elem.dir_6


def _elem_dof(elem: ElementInput, idx: Int) -> Int:
    if elem.type_tag == ElementTypeTag.SFIMVLEM3D and idx >= 24:
        return 6 * (elem.wall_internal_node_start + idx - 24)
    if elem.pml_dofs:
        return elem.pml_dofs.value()[idx]
    if elem.variable_dofs:
        return elem.variable_dofs.value()[idx]
    if elem.type_tag == ElementTypeTag.SFIMVLEM and idx >= 6:
        return 3 * (elem.wall_internal_node_start + idx - 6)
    if idx == 0:
        return elem.dof_1
    if idx == 1:
        return elem.dof_2
    if idx == 2:
        return elem.dof_3
    if idx == 3:
        return elem.dof_4
    if idx == 4:
        return elem.dof_5
    if idx == 5:
        return elem.dof_6
    if idx == 6:
        return elem.dof_7
    if idx == 7:
        return elem.dof_8
    if idx == 8:
        return elem.dof_9
    if idx == 9:
        return elem.dof_10
    if idx == 10:
        return elem.dof_11
    if idx == 11:
        return elem.dof_12
    if idx == 12:
        return elem.dof_13
    if idx == 13:
        return elem.dof_14
    if idx == 14:
        return elem.dof_15
    if idx == 15:
        return elem.dof_16
    if idx == 16:
        return elem.dof_17
    if idx == 17:
        return elem.dof_18
    if idx == 18:
        return elem.dof_19
    if idx == 19:
        return elem.dof_20
    if idx == 20:
        return elem.dof_21
    if idx == 21:
        return elem.dof_22
    if idx == 22:
        return elem.dof_23
    return elem.dof_24


def _elem_dof_map(elem: ElementInput) -> List[Int]:
    var dof_map: List[Int] = []
    dof_map.resize(elem.dof_count, -1)
    for i in range(elem.dof_count):
        dof_map[i] = _elem_dof(elem, i)
    return dof_map^


def _gather_element_u(dof_map: List[Int], u: List[Float64]) -> List[Float64]:
    var out: List[Float64] = []
    out.resize(len(dof_map), 0.0)
    for i in range(len(dof_map)):
        out[i] = u[dof_map[i]]
    return out^


def _zero_length_row(dir: Int, ndm: Int, ndf: Int, trans: LinkOrientation) -> List[Float64]:
    var row: List[Float64] = []
    row.resize(2 * ndf, 0.0)
    if ndm == 1 and ndf == 1:
        return [-trans[0][0], trans[0][0]]
    if ndm == 2 and ndf == 2:
        var axis = dir - 1
        row[0] = -trans[axis][0]
        row[1] = -trans[axis][1]
        row[2] = trans[axis][0]
        row[3] = trans[axis][1]
        return row^
    if ndm == 2 and ndf == 3:
        if dir == 1 or dir == 2:
            var axis = dir - 1
            row[0] = -trans[axis][0]
            row[1] = -trans[axis][1]
            row[3] = trans[axis][0]
            row[4] = trans[axis][1]
        else:
            row[2] = -trans[2][2]
            row[5] = trans[2][2]
        return row^
    if ndm == 3 and ndf == 3:
        var axis = dir - 1
        row[0] = -trans[axis][0]
        row[1] = -trans[axis][1]
        row[2] = -trans[axis][2]
        row[3] = trans[axis][0]
        row[4] = trans[axis][1]
        row[5] = trans[axis][2]
        return row^
    if dir <= 3:
        var axis = dir - 1
        row[0] = -trans[axis][0]
        row[1] = -trans[axis][1]
        row[2] = -trans[axis][2]
        row[6] = trans[axis][0]
        row[7] = trans[axis][1]
        row[8] = trans[axis][2]
    else:
        var axis = dir - 4
        row[3] = -trans[axis][0]
        row[4] = -trans[axis][1]
        row[5] = -trans[axis][2]
        row[9] = trans[axis][0]
        row[10] = trans[axis][1]
        row[11] = trans[axis][2]
    return row^


def _beam_uniform_load_for_element_global(
    node1: NodeInput, node2: NodeInput, wy: Float64, wx: Float64
) -> List[Float64]:
    return beam_uniform_load_global_2d(node1.x, node1.y, node2.x, node2.y, wy, wx)


def _beam2d_element_force_global(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    ndf: Int,
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    local: Bool = False,
) raises -> List[Float64]:
    if ndf != 3:
        abort("elasticBeamColumn2d requires ndf=3")
    var i1 = elem.node_index_1
    var i2 = elem.node_index_2
    var node1 = nodes[i1]
    var node2 = nodes[i2]

    var sec_id = elem.section
    if sec_id >= len(sections_by_id):
        abort("section not found")
    var sec = sections_by_id[sec_id]
    if sec.id < 0:
        abort("section not found")
    if sec.type == "FiberSection2d":
        abort(
            "element_force for elasticBeamColumn2d with FiberSection2d requires "
            "forceBeamColumn2d or dispBeamColumn2d"
        )

    var E = sec.E
    var A = sec.A
    var I = sec.I

    var dof_map: List[_] = [
        node_dof_index(i1, 1, ndf),
        node_dof_index(i1, 2, ndf),
        node_dof_index(i1, 3, ndf),
        node_dof_index(i2, 1, ndf),
        node_dof_index(i2, 2, ndf),
        node_dof_index(i2, 3, ndf),
    ]
    var u_elem: List[Float64] = []
    u_elem.resize(6, 0.0)
    for i in range(6):
        u_elem[i] = u[dof_map[i]]

    var geom = elem.geom_tag
    var f_elem: List[Float64] = []
    if sec.timoshenko:
        var tangent: List[List[Float64]] = []
        elastic_timoshenko_2d(sec, node2.x - node1.x, node2.y - node1.y, u_elem, tangent, f_elem)
        add_timoshenko_uniform_load(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            elem_index,
            load_scale,
            node2.x - node1.x,
            node2.y - node1.y,
            0.0,
            f_elem,
        )
        if local:
            return _beam2d_force_global_to_local(node1, node2, f_elem)
        return f_elem^
    if geom == GeomTransfTag.Corotational:
        var scratch = ForceBeamColumn2dScratch()
        var tangent: List[List[Float64]] = []
        var q = elastic_beam_column2d_global_tangent_and_internal(
            elem_index,
            node1.x,
            node1.y,
            node2.x,
            node2.y,
            u_elem,
            elem.geom_transf,
            elem.integration,
            elem.num_int_pts,
            sec,
            False,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            scratch,
            tangent,
            f_elem,
        )
        if local:
            var dx = node2.x - node1.x
            var dy = node2.y - node1.y
            var length = sqrt(dx * dx + dy * dy)
            var fixed = beam2d_basic_fixed_end_and_reactions(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                elem_index,
                load_scale,
                length,
                thermal=sec.modified_beam_temperature(),
            )
            var shear = (q[1] + q[2]) / length
            return [-q[0] + fixed[3], shear + fixed[4], q[1], q[0], -shear + fixed[5], q[2]]
        return f_elem^
    elif geom == GeomTransfTag.PDelta:
        f_elem = beam2d_pdelta_global_internal_force(
            E, A, I, node1.x, node1.y, node2.x, node2.y, u_elem, sec.bending_z
        )
    else:
        var k_global: List[List[Float64]] = []
        if geom == GeomTransfTag.Linear:
            k_global = beam_global_stiffness(
                E, A, I, node1.x, node1.y, node2.x, node2.y, sec.bending_z
            )
        else:
            abort("unsupported geomTransf: " + elem.geom_transf)

        f_elem.resize(6, 0.0)
        for i in range(6):
            var sum = 0.0
            for j in range(6):
                sum += k_global[i][j] * u_elem[j]
            f_elem[i] = sum

    var f_load = beam2d_element_load_global(
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        elem_index,
        load_scale,
        node1.x,
        node1.y,
        node2.x,
        node2.y,
        thermal=sec.modified_beam_temperature(),
    )
    for i in range(6):
        f_elem[i] -= f_load[i]
    return f_elem^


def _elastic_beam2d_basic_force_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    ndf: Int,
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
) raises -> List[Float64]:
    var force = _beam2d_element_force_global(
        elem_index,
        elem,
        nodes,
        sections_by_id,
        ndf,
        u,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        1.0,
        local=True,
    )
    if elem.geom_tag != GeomTransfTag.Corotational:
        force = _beam2d_force_global_to_local(
            nodes[elem.node_index_1], nodes[elem.node_index_2], force
        )
    # At end J, the local axial force is N. The two local end moments
    # already include the fixed-end contributions to the basic force.
    return [force[3], force[2], force[5]]


def _corotational_elastic_beam3d_force(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    sec: SectionInput,
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    mut scratch: ForceBeamColumn3dScratch,
    local: Bool,
) -> List[Float64]:
    var node1 = nodes[elem.node_index_1]
    var node2 = nodes[elem.node_index_2]
    var u_elem: List[Float64] = []
    u_elem.resize(12, 0.0)
    for i in range(6):
        u_elem[i] = u[6 * elem.node_index_1 + i]
        u_elem[6 + i] = u[6 * elem.node_index_2 + i]
    var tangent: List[List[Float64]] = []
    var force: List[Float64] = []
    force_beam_column3d_global_tangent_and_internal(
        elem_index,
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        u_elem,
        elem.geom_transf,
        elem.has_geom_vecxz,
        elem.geom_vecxz_1,
        elem.geom_vecxz_2,
        elem.geom_vecxz_3,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        load_scale,
        sec.E,
        sec.A,
        sec.Iy,
        sec.Iz,
        sec.beam_shear_modulus(elem.type_tag),
        sec.J,
        scratch,
        tangent,
        force,
        bending_y=sec.bending_y,
        bending_z=sec.bending_z,
    )
    if local:
        var dx = node2.x - node1.x
        var dy = node2.y - node1.y
        var dz = node2.z - node1.z
        var length = sqrt(dx * dx + dy * dy + dz * dz)
        var q = scratch.elastic_basic_force
        var fixed = beam3d_basic_fixed_end_and_reactions(
            element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale, length
        )
        var local_force = Beam3dVec12(fill=0.0)
        _beam3d_assemble_local_force_from_basic(
            q[0], q[1], q[2], q[3], q[4], q[5], 1.0 / length, local_force
        )
        local_force[0] += fixed[5]
        local_force[1] += fixed[6]
        local_force[7] += fixed[7]
        local_force[2] += fixed[8]
        local_force[8] += fixed[9]
        for i in range(12):
            force[i] = local_force[i]
    return force^


def _beam_column3d_element_force_global(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    ndf: Int,
    u: List[Float64],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    local_elastic_force: Bool = False,
) raises -> List[Float64]:
    var beam_col_type = elem.type
    if ndf != 6:
        abort(beam_col_type + " requires ndf=6")
    var geom = elem.geom_tag
    if (
        geom != GeomTransfTag.Linear
        and geom != GeomTransfTag.PDelta
        and geom != GeomTransfTag.Corotational
    ):
        abort(beam_col_type + " supports geomTransf Linear, PDelta, or Corotational")
    if (
        elem.type_tag == ElementTypeTag.ForceBeamColumn3d
        or elem.type_tag == ElementTypeTag.DispBeamColumn3d
    ):
        beam_integration_validate_or_abort(beam_col_type, elem.integration, elem.num_int_pts)

    var i1 = elem.node_index_1
    var i2 = elem.node_index_2
    var node1 = nodes[i1]
    var node2 = nodes[i2]

    var sec_id = elem.section
    if sec_id >= len(sections_by_id):
        abort("section not found")
    var sec = sections_by_id[sec_id]
    if sec.id < 0:
        abort("section not found")

    var dof_map: List[_] = [
        node_dof_index(i1, 1, ndf),
        node_dof_index(i1, 2, ndf),
        node_dof_index(i1, 3, ndf),
        node_dof_index(i1, 4, ndf),
        node_dof_index(i1, 5, ndf),
        node_dof_index(i1, 6, ndf),
        node_dof_index(i2, 1, ndf),
        node_dof_index(i2, 2, ndf),
        node_dof_index(i2, 3, ndf),
        node_dof_index(i2, 4, ndf),
        node_dof_index(i2, 5, ndf),
        node_dof_index(i2, 6, ndf),
    ]
    var u_elem: List[Float64] = []
    u_elem.resize(12, 0.0)
    for i in range(12):
        u_elem[i] = u[dof_map[i]]

    var k_global: List[List[Float64]] = []
    var f_elem: List[Float64] = []
    if elem.pipe:
        pipe_update(elem.pipe.value(), u_elem, k_global, f_elem)
        _ = pipe_member_loads(
            elem.pipe.value(),
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            elem_index,
            load_scale,
            f_elem,
        )
        return f_elem^
    if elem.type_tag == ElementTypeTag.ElasticBeamColumn3d and sec.timoshenko:
        elastic_timoshenko_3d(
            sec,
            node2.x - node1.x,
            node2.y - node1.y,
            node2.z - node1.z,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
            u_elem,
            k_global,
            f_elem,
        )
        add_timoshenko_uniform_load(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            elem_index,
            load_scale,
            node2.x - node1.x,
            node2.y - node1.y,
            node2.z - node1.z,
            f_elem,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
        )
        return f_elem^
    if sec.type == "ElasticSection3d":
        if elem.type_tag == ElementTypeTag.ForceBeamColumn3d:
            var scratch = ForceBeamColumn3dScratch()
            force_beam_column3d_global_tangent_and_internal(
                elem_index,
                node1.x,
                node1.y,
                node1.z,
                node2.x,
                node2.y,
                node2.z,
                u_elem,
                elem.geom_transf,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                sec.E,
                sec.A,
                sec.Iy,
                sec.Iz,
                sec.beam_shear_modulus(elem.type_tag),
                sec.J,
                scratch,
                k_global,
                f_elem,
                sec.shear_rigidity_y,
                sec.shear_rigidity_z,
                elem.integration,
                elem.num_int_pts,
                elem.cbdi,
                sec.elastic_force,
                sec.mixed_elastic,
                sec.mixed_geom_nonlinear,
                bending_y=sec.bending_y,
                bending_z=sec.bending_z,
            )
            if local_elastic_force:
                var q = scratch.elastic_basic_force
                var dx = node2.x - node1.x
                var dy = node2.y - node1.y
                var dz = node2.z - node1.z
                var length = sqrt(dx * dx + dy * dy + dz * dz)
                var vy = (q[1] + q[2]) / length
                var vz = (q[3] + q[4]) / length
                if sec.mixed_elastic:
                    var fixed = beam3d_basic_fixed_end_and_reactions(
                        element_loads,
                        elem_load_offsets,
                        elem_load_pool,
                        elem_index,
                        load_scale,
                        length,
                    )
                    return [
                        -q[0] + fixed[5],
                        vy + fixed[6],
                        -vz + fixed[8],
                        -q[5],
                        q[3],
                        q[1],
                        q[0],
                        -vy + fixed[7],
                        vz + fixed[9],
                        q[5],
                        q[4],
                        q[2],
                    ]
                return [-q[0], vy, -vz, -q[5], q[3], q[1], q[0], -vy, vz, q[5], q[4], q[2]]
        elif elem.type_tag == ElementTypeTag.DispBeamColumn3d:
            var scratch = ForceBeamColumn3dScratch()
            disp_beam_column3d_global_tangent_and_internal(
                elem_index,
                node1.x,
                node1.y,
                node1.z,
                node2.x,
                node2.y,
                node2.z,
                u_elem,
                elem.geom_transf,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                sec.E,
                sec.A,
                sec.Iy,
                sec.Iz,
                sec.beam_shear_modulus(elem.type_tag),
                sec.J,
                scratch,
                k_global,
                f_elem,
                integrated_shear=elem.type == "timoshenkoBeamColumn3d",
                geometric=elem.type == "dispBeamColumnNL3d",
                shear_y=sec.shear_rigidity_y,
                shear_z=sec.shear_rigidity_z,
                integration=elem.integration,
                points=elem.num_int_pts,
            )
        else:
            force_beam_column3d_global_tangent_and_internal(
                elem_index,
                node1.x,
                node1.y,
                node1.z,
                node2.x,
                node2.y,
                node2.z,
                u_elem,
                elem.geom_transf,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                sec.E,
                sec.A,
                sec.Iy,
                sec.Iz,
                sec.beam_shear_modulus(elem.type_tag),
                sec.J,
                k_global,
                f_elem,
            )
    elif sec.type == "FiberSection3d":
        var sec_index = fiber_section3d_index_by_id[sec_id]
        if sec_index < 0 or sec_index >= len(fiber_section3d_defs):
            abort(beam_col_type + " fiber section not found")
        if elem.type_tag == ElementTypeTag.ForceBeamColumn3d:
            var scratch = ForceBeamColumn3dScratch()
            if sec.mixed_fiber or sec.elastic_force:
                scratch.reuse_trial_state = True
            force_beam_column3d_fiber_global_tangent_and_internal(
                elem_index,
                node1.x,
                node1.y,
                node1.z,
                node2.x,
                node2.y,
                node2.z,
                u_elem,
                elem.geom_transf,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                fiber_section3d_defs[sec_index],
                fiber_section3d_cells,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_uniaxial_offsets[elem_index],
                elem_uniaxial_counts[elem_index],
                elem.integration,
                elem.num_int_pts,
                sec.beam_shear_modulus(elem.type_tag),
                sec.J,
                force_basic_q,
                force_basic_offsets[elem_index],
                force_basic_counts[elem_index],
                scratch,
                k_global,
                f_elem,
                record_thermal_state=elem.thermal_beam,
            )
            if local_elastic_force and (sec.mixed_fiber or sec.elastic_force):
                var q = scratch.elastic_basic_force
                var dx = node2.x - node1.x
                var dy = node2.y - node1.y
                var dz = node2.z - node1.z
                var length = sqrt(dx * dx + dy * dy + dz * dz)
                var fixed = beam3d_basic_fixed_end_and_reactions(
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    elem_index,
                    load_scale,
                    length,
                )
                var vy = (q[1] + q[2]) / length
                var vz = (q[3] + q[4]) / length
                if sec.elastic_force:
                    return [-q[0], vy, -vz, -q[5], q[3], q[1], q[0], -vy, vz, q[5], q[4], q[2]]
                return [
                    -q[0] + fixed[5],
                    vy + fixed[6],
                    -vz + fixed[8],
                    -q[5],
                    q[3],
                    q[1],
                    q[0],
                    -vy + fixed[7],
                    vz + fixed[9],
                    q[5],
                    q[4],
                    q[2],
                ]
        else:
            var scratch = ForceBeamColumn3dScratch()
            if elem.type == "mixedBeamColumnAsym3d":
                scratch.reuse_trial_state = True
            beam_column3d_fiber_global_tangent_and_internal(
                elem_index,
                node1.x,
                node1.y,
                node1.z,
                node2.x,
                node2.y,
                node2.z,
                u_elem,
                elem.geom_transf,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                fiber_section3d_defs[sec_index],
                fiber_section3d_cells,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_uniaxial_offsets[elem_index],
                elem_uniaxial_counts[elem_index],
                elem.integration,
                elem.num_int_pts,
                sec.beam_shear_modulus(elem.type_tag),
                sec.J,
                scratch,
                k_global,
                f_elem,
                integrated_shear=elem.type == "timoshenkoBeamColumn3d",
                geometric=elem.type == "dispBeamColumnNL3d",
                disp_asym_center=elem.disp_asym_center,
                mixed_asymmetric=elem.type == "mixedBeamColumnAsym3d",
            )
    else:
        abort(beam_col_type + " requires ElasticSection3d or FiberSection3d")
    return f_elem^


def _evaluate_uniaxial_for_recorder(
    material: UniMaterialDef,
    mut state: UniMaterialState,
    strain: Float64,
    rate: Float64,
    dt: Float64,
):
    # Record the response evaluated at the accepted trial time, before
    # commit changes the starting state for a subsequent trial.
    if material.mat_type in [
        UniMaterialTypeTag.Steel02Fatigue,
        UniMaterialTypeTag.GNG,
        UniMaterialTypeTag.BWBN,
        UniMaterialTypeTag.SPSW02,
        UniMaterialTypeTag.ASDConcrete1D,
        UniMaterialTypeTag.LimitState,
        UniMaterialTypeTag.PinchingLimitState,
        UniMaterialTypeTag.ASDSteel1D,
        UniMaterialTypeTag.GMGCyclicReinforcedConcrete,
        UniMaterialTypeTag.OOHysteretic,
        UniMaterialTypeTag.SLModel,
        UniMaterialTypeTag.Masonry,
        UniMaterialTypeTag.DowelType,
        UniMaterialTypeTag.ShearPanel,
        UniMaterialTypeTag.FRPConfinedConcrete02,
        UniMaterialTypeTag.DoddRestr,
        UniMaterialTypeTag.SteelDRC,
        UniMaterialTypeTag.DoddRestrepo,
        UniMaterialTypeTag.SnapBilinear,
        UniMaterialTypeTag.SnapCyclic,
        UniMaterialTypeTag.DuctileFracture,
        UniMaterialTypeTag.PyUCLA,
        UniMaterialTypeTag.SAWS,
        UniMaterialTypeTag.BoucWenInfill,
        UniMaterialTypeTag.TDConcrete,
        UniMaterialTypeTag.CreepWrapper,
        UniMaterialTypeTag.ConcreteZBH,
        UniMaterialTypeTag.DegradingPinchedBW,
        UniMaterialTypeTag.AxialSpring,
        UniMaterialTypeTag.UVCUniaxial,
        UniMaterialTypeTag.SteelFractureDI,
        UniMaterialTypeTag.ConcretewBeta,
    ]:
        return
    if material.components:
        for child in material.components.value()[]:
            if child.definition.mat_type in [
                UniMaterialTypeTag.BWBN,
                UniMaterialTypeTag.SPSW02,
                UniMaterialTypeTag.ASDConcrete1D,
                UniMaterialTypeTag.LimitState,
                UniMaterialTypeTag.PinchingLimitState,
                UniMaterialTypeTag.ASDSteel1D,
                UniMaterialTypeTag.GMGCyclicReinforcedConcrete,
                UniMaterialTypeTag.OOHysteretic,
                UniMaterialTypeTag.SLModel,
                UniMaterialTypeTag.Masonry,
                UniMaterialTypeTag.DowelType,
                UniMaterialTypeTag.ShearPanel,
                UniMaterialTypeTag.FRPConfinedConcrete02,
                UniMaterialTypeTag.DoddRestr,
                UniMaterialTypeTag.SteelDRC,
                UniMaterialTypeTag.DoddRestrepo,
                UniMaterialTypeTag.SnapBilinear,
                UniMaterialTypeTag.SnapCyclic,
                UniMaterialTypeTag.DuctileFracture,
                UniMaterialTypeTag.PyUCLA,
                UniMaterialTypeTag.SAWS,
                UniMaterialTypeTag.BoucWenInfill,
                UniMaterialTypeTag.TDConcrete,
                UniMaterialTypeTag.CreepWrapper,
                UniMaterialTypeTag.ConcreteZBH,
                UniMaterialTypeTag.DegradingPinchedBW,
                UniMaterialTypeTag.AxialSpring,
                UniMaterialTypeTag.UVCUniaxial,
                UniMaterialTypeTag.SteelFractureDI,
                UniMaterialTypeTag.ConcretewBeta,
            ]:
                return
    if (
        not uni_mat_needs_trial_rate(material)
        or material.mat_type == UniMaterialTypeTag.ViscoelasticGap
    ):
        uniaxial_set_trial_strain_rate(material, state, strain, rate, dt)


def _truss_axial_response(
    material: UniMaterialDef,
    state: UniMaterialState,
    force: Float64,
    material_stress: Bool,
    response: String,
) -> List[Float64]:
    if len(state.asd_concrete_1d):
        var values = state.asd_concrete_1d[0].response(response)
        if len(values):
            return values^
    if response == "tangent":
        return [state.tangent_t]
    if response == "strain":
        return [state.eps_t]
    if response == "plasticStrain":
        return [state.eps_t - state.sig_t / uni_mat_initial_tangent(material)]
    if response in ["stressStrain", "stressANDstrain", "stressAndStrain"]:
        return [state.sig_t, state.eps_t]
    if response in ["stressStrainTangent", "stressANDstrainANDtangent"]:
        return [state.sig_t, state.eps_t, state.tangent_t]
    if response == "CreepStressStrainTangent" and len(state.td_concrete):
        ref history = state.td_concrete[0]
        ref trial = history.trial
        if material.p1 != 0.0:
            return [
                state.sig_t,
                state.eps_t,
                state.tangent_t,
                trial.basic_creep,
                trial.drying_creep,
                history.trial_mechanical_strain,
                trial.basic_shrinkage,
                trial.drying_shrinkage,
            ]
        return [
            state.sig_t,
            state.eps_t,
            state.tangent_t,
            trial.basic_creep,
            history.trial_mechanical_strain,
            trial.basic_shrinkage,
        ]
    return [state.sig_t if material_stress or response == "stress" else force]


def _truss_element_force_global(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    axial_response: Bool = False,
    material_stress: Bool = False,
    material_response: String = "",
    velocity: List[Float64] = List[Float64](),
) raises -> List[Float64]:
    if ndf != 2 and ndf != 3 and ndf != 6:
        abort("truss element_force requires ndf=2, ndf=3, or ndf=6")
    var i1 = elem.node_index_1
    var i2 = elem.node_index_2
    var node1 = nodes[i1]
    var node2 = nodes[i2]

    var offset = elem_uniaxial_offsets[elem_index]
    var count = elem_uniaxial_counts[elem_index]
    if count != 1:
        abort("truss requires one uniaxial material")
    var state_index = elem_uniaxial_state_ids[offset]
    var def_index = uniaxial_state_defs[state_index]
    var mat_def = uniaxial_defs[def_index]
    ref state = uniaxial_states[state_index]
    var A = elem.area

    if elem.type == "corotTruss":
        var ndm = 3 if node1.has_z else 2
        var reference = TrussVector(node2.x - node1.x, node2.y - node1.y, node2.z - node1.z, 0.0)
        var relative_disp = TrussVector(0.0)
        var relative_velocity = TrussVector(0.0)
        for i in range(ndm):
            var j = node_dof_index(i2, i + 1, ndf)
            var k = node_dof_index(i1, i + 1, ndf)
            relative_disp[i] = u[j] - u[k]
            if len(velocity) == len(u):
                relative_velocity[i] = velocity[j] - velocity[k]
        var chord = CorotTrussChord(reference, relative_disp)
        if elem.truss_aux and mat_def.mat_type == UniMaterialTypeTag.ConcretewBeta:
            set_truss2_trial(
                elem,
                nodes,
                ndm,
                ndf,
                u,
                mat_def,
                state,
                chord.strain(),
                chord.strain_rate(relative_velocity),
            )
        elif mat_def.mat_type != UniMaterialTypeTag.ViscousDamper:
            _evaluate_uniaxial_for_recorder(
                mat_def, state, chord.strain(), chord.strain_rate(relative_velocity), 0.0
            )
        var force = A * state.sig_t
        if axial_response:
            return _truss_axial_response(mat_def, state, force, material_stress, material_response)
        if elem.link_reduced_1d:
            return [-force * chord.direction[0], force * chord.direction[0]]
        var out: List[Float64] = []
        out.resize(2 * ndf, 0.0)
        for i in range(ndm):
            out[i] = -force * chord.direction[i]
            out[ndf + i] = -out[i]
        return out^

    var initial = elem.truss_initial_displacement
    var shift = elem.truss_reference_shift
    if ndf == 2:
        var dx = node2.x - node1.x + shift[0]
        var dy = node2.y - node1.y + shift[1]
        var L = sqrt(dx * dx + dy * dy)
        if L == 0.0:
            abort("zero-length element")
        var c = dx / L
        var s = dy / L
        var dof_map: List[_] = [
            node_dof_index(i1, 1, ndf),
            node_dof_index(i1, 2, ndf),
            node_dof_index(i2, 1, ndf),
            node_dof_index(i2, 2, ndf),
        ]
        var du = (u[dof_map[2]] - u[dof_map[0]] - initial[0]) * c + (
            u[dof_map[3]] - u[dof_map[1]] - initial[1]
        ) * s
        var eps = du / L
        var rate = 0.0
        if len(velocity) == len(u):
            rate = (
                (velocity[dof_map[2]] - velocity[dof_map[0]]) * c
                + (velocity[dof_map[3]] - velocity[dof_map[1]]) * s
            ) / L
        if elem.truss_aux and mat_def.mat_type == UniMaterialTypeTag.ConcretewBeta:
            set_truss2_trial(elem, nodes, 2, ndf, u, mat_def, state, eps, rate)
        elif not elem.truss_geometry_refreshed:
            _evaluate_uniaxial_for_recorder(mat_def, state, eps, rate, 0.0)
        var N = state.sig_t * A
        if axial_response:
            return _truss_axial_response(mat_def, state, N, material_stress, material_response)
        if elem.link_reduced_1d:
            return [-N * c, N * c]
        return [-N * c, -N * s, N * c, N * s]

    var dx = node2.x - node1.x + shift[0]
    var dy = node2.y - node1.y + shift[1]
    var dz = node2.z - node1.z + shift[2]
    var L = sqrt(dx * dx + dy * dy + dz * dz)
    if L == 0.0:
        abort("zero-length element")
    var l = dx / L
    var m = dy / L
    var n = dz / L
    var dof_map: List[_] = [
        node_dof_index(i1, 1, ndf),
        node_dof_index(i1, 2, ndf),
        node_dof_index(i1, 3, ndf),
        node_dof_index(i2, 1, ndf),
        node_dof_index(i2, 2, ndf),
        node_dof_index(i2, 3, ndf),
    ]
    var du = (
        (u[dof_map[3]] - u[dof_map[0]] - initial[0]) * l
        + (u[dof_map[4]] - u[dof_map[1]] - initial[1]) * m
        + (u[dof_map[5]] - u[dof_map[2]] - initial[2]) * n
    )
    var eps = du / L
    var rate = 0.0
    if len(velocity) == len(u):
        rate = (
            (velocity[dof_map[3]] - velocity[dof_map[0]]) * l
            + (velocity[dof_map[4]] - velocity[dof_map[1]]) * m
            + (velocity[dof_map[5]] - velocity[dof_map[2]]) * n
        ) / L
    if elem.truss_aux and mat_def.mat_type == UniMaterialTypeTag.ConcretewBeta:
        var ndm = 3 if node1.has_z else 2
        set_truss2_trial(elem, nodes, ndm, ndf, u, mat_def, state, eps, rate)
    elif not elem.truss_geometry_refreshed:
        _evaluate_uniaxial_for_recorder(mat_def, state, eps, rate, 0.0)
    var N = state.sig_t * A
    if axial_response:
        return _truss_axial_response(mat_def, state, N, material_stress, material_response)
    return [-N * l, -N * m, -N * n, N * l, N * m, N * n]


def truss_section_values(
    model: AssemblyModel,
    mut assembly: AssemblyState,
    elem_index: Int,
    name: String,
    u: List[Float64],
    velocity: List[Float64],
) raises -> List[Float64]:
    ref elem = model.typed_elements[elem_index]
    ref section = model.typed_sections_by_id[elem.section]
    var offset = model.elem_uniaxial_offsets[elem_index]
    var force = _truss_element_force_global(
        elem_index,
        elem,
        model.typed_nodes,
        model.ndf,
        u,
        model.uniaxial_defs,
        model.uniaxial_state_defs,
        assembly.uniaxial_states,
        model.elem_uniaxial_offsets,
        model.elem_uniaxial_counts,
        model.elem_uniaxial_state_ids,
        axial_response=True,
        velocity=velocity,
    )
    ref state = assembly.uniaxial_states[model.elem_uniaxial_state_ids[offset]]
    var axial_tangent = elem.area * state.tangent_t
    if name == "basicStiffness":
        ref a = model.typed_nodes[elem.node_index_1]
        ref b = model.typed_nodes[elem.node_index_2]
        var shift = elem.truss_reference_shift
        var dx = b.x - a.x + shift[0]
        var dy = b.y - a.y + shift[1]
        var dz = b.z - a.z + shift[2]
        return [axial_tangent / sqrt(dx * dx + dy * dy + dz * dz)]

    var codes: List[Int] = [0]
    if section.type == "ElasticSection2d":
        codes = [0, 1]
        if section.shear_rigidity_y != 0.0:
            codes.append(2)
    elif section.type == "ElasticSection3d":
        if section.shear_rigidity_y != 0.0 or section.shear_rigidity_z != 0.0:
            codes = [0, 1, 2, 3, 4, 5]
        else:
            codes = [0, 1, 3, 5]
    if name == "code":
        var response_types = [2.0, 1.0, 3.0, 4.0, 5.0, 6.0]
        var values: List[Float64] = []
        for code in codes:
            values.append(response_types[code])
        return values^
    if name in ["stiffness", "flexibility"]:
        var matrix = elastic_section_tangent(section, codes)
        matrix[0] = axial_tangent
        if name == "flexibility":
            for i in range(len(codes)):
                matrix[7 * i] = 1.0 / matrix[7 * i]
        return flatten_beam_matrix(matrix, len(codes))
    var deformation = List[Float64](length=len(codes), fill=0.0)
    deformation[0] = state.eps_t
    if name == "deformation":
        return deformation^
    force.resize(len(codes), 0.0)
    if name == "force":
        return force^
    for value in force:
        deformation.append(value)
    return deformation^


def _zero_length_element_force_global(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    velocity: List[Float64] = List[Float64](),
    use_bilin_trial: Bool = False,
) raises -> List[Float64]:
    var node1 = nodes[elem.node_index_1]
    var node2 = nodes[elem.node_index_2]
    var trans = link_orientation_matrix(
        ndm,
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        False,
    )
    var dof_map = _elem_dof_map(elem)
    var ug: List[Float64] = []
    if not use_bilin_trial:
        ug = _gather_element_u(dof_map, u)
    var f_elem: List[Float64] = []
    f_elem.resize(elem.dof_count, 0.0)
    var offset = elem_uniaxial_offsets[elem_index]
    var count = elem_uniaxial_counts[elem_index]
    if elem.vertical_gate:
        var gate, tolerance = elem.vertical_gate.value()
        if u[dof_map[4]] - u[gate] < tolerance:
            for m in range(count):
                var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
                var force = uniaxial_states[elem_uniaxial_state_ids[offset + m]].sig_t
                for i in range(elem.dof_count):
                    f_elem[i] += row[i] * force
        return f_elem^
    if elem.type == "CoupledZeroLength":
        var first = _elem_dir(elem, 0) - 1
        var second = _elem_dir(elem, 1) - 1
        var index = elem_uniaxial_state_ids[offset]
        var force = evaluate_coupled_zero_length(
            uniaxial_defs[uniaxial_state_defs[index]],
            uniaxial_states[index],
            ug[first + ndf] - ug[first],
            ug[second + ndf] - ug[second],
        )
        f_elem[first] = -force[0]
        f_elem[first + ndf] = force[0]
        f_elem[second] = -force[1]
        f_elem[second + ndf] = force[1]
        return f_elem^
    for m in range(count):
        var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
        var state_index = elem_uniaxial_state_ids[offset + m]
        ref state = uniaxial_states[state_index]
        var mat_def = uniaxial_defs[uniaxial_state_defs[state_index]]
        var rate = 0.0
        if len(velocity) == len(u):
            for i in range(elem.dof_count):
                rate += row[i] * velocity[dof_map[i]]
        var force = state.sig_t
        if len(state.liquefied_spring) > 0:
            force = state.liquefied_spring[0].reported_stress(
                mat_def.mat_type,
                state.py_tz_qz,
                mat_def.p1,
                mat_def.p4,
                rate,
                mat_def.p5,
            )
        elif mat_def.mat_type == UniMaterialTypeTag.Viscous:
            # Viscous assemblies apply this force through the damping matrix.
            force = mat_def.p0 * rate
        elif not use_bilin_trial and mat_def.mat_type != UniMaterialTypeTag.PySimple3:
            var strain = 0.0
            for i in range(elem.dof_count):
                strain += row[i] * ug[i]
            if mat_def.mat_type == UniMaterialTypeTag.PySimple2:
                uniaxial_set_trial_strain_rate(mat_def, state, strain, rate, 0.0)
            else:
                _evaluate_uniaxial_for_recorder(mat_def, state, strain, rate, 0.0)
            force = state.sig_t
        for i in range(elem.dof_count):
            f_elem[i] += row[i] * force
    if elem.link_reduced_1d:
        return [f_elem[0], f_elem[ndf]]
    return f_elem^


def _zero_length_basic_force_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    velocity: List[Float64] = List[Float64](),
) raises -> List[Float64]:
    if elem.vertical_gate:
        var output: List[Float64] = []
        for m in range(elem.dir_count):
            output.append(
                uniaxial_states[
                    elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index] + m]
                ].sig_t
            )
        return output^
    var node1 = nodes[elem.node_index_1]
    var node2 = nodes[elem.node_index_2]
    var trans = link_orientation_matrix(
        ndm,
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        False,
    )
    var dof_map = _elem_dof_map(elem)
    var ug = _gather_element_u(dof_map, u)
    var q_basic: List[Float64] = []
    var count = elem_uniaxial_counts[elem_index]
    q_basic.resize(count, 0.0)
    var offset = elem_uniaxial_offsets[elem_index]
    for m in range(count):
        var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
        var strain = 0.0
        var rate = 0.0
        for i in range(elem.dof_count):
            strain += row[i] * ug[i]
            if len(velocity) == len(u):
                rate += row[i] * velocity[dof_map[i]]
        var state_index = elem_uniaxial_state_ids[offset + m]
        var def_index = uniaxial_state_defs[state_index]
        var mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        var force = state.sig_t
        if len(state.liquefied_spring) > 0:
            force = state.liquefied_spring[0].reported_stress(
                mat_def.mat_type,
                state.py_tz_qz,
                mat_def.p1,
                mat_def.p4,
                rate,
                mat_def.p5,
            )
        elif mat_def.mat_type != UniMaterialTypeTag.PySimple3:
            if mat_def.mat_type == UniMaterialTypeTag.PySimple2:
                uniaxial_set_trial_strain_rate(mat_def, state, strain, rate, 0.0)
            else:
                _evaluate_uniaxial_for_recorder(mat_def, state, strain, rate, 0.0)
            force = state.sig_t
        q_basic[m] = force
    return q_basic^


def _zero_length_deformation_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_state_ids: List[Int],
) raises -> List[Float64]:
    if elem.vertical_gate:
        var output: List[Float64] = []
        for m in range(elem.dir_count):
            output.append(
                uniaxial_states[
                    elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index] + m]
                ].eps_t
            )
        return output^
    var node1 = nodes[elem.node_index_1]
    var node2 = nodes[elem.node_index_2]
    var trans = link_orientation_matrix(
        ndm,
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        False,
    )
    var dof_map = _elem_dof_map(elem)
    var ug = _gather_element_u(dof_map, u)
    var deformation: List[Float64] = []
    deformation.resize(elem.dir_count, 0.0)
    for m in range(elem.dir_count):
        var state_index = elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index] + m]
        ref state = uniaxial_states[state_index]
        ref material = uniaxial_defs[uniaxial_state_defs[state_index]]
        # These materials can report a strain different from the spring displacement.
        if state.min_max or (
            (
                material.mat_type == UniMaterialTypeTag.Steel02
                or material.mat_type == UniMaterialTypeTag.Steel02Fatigue
            )
            and material.p10 != 0.0
        ):
            deformation[m] = state.eps_t
            continue
        var row = _zero_length_row(_elem_dir(elem, m), ndm, ndf, trans)
        for i in range(elem.dof_count):
            deformation[m] += row[i] * ug[i]
    return deformation^


def _two_node_link_element_force_global(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    velocity: List[Float64] = List[Float64](),
) raises -> List[Float64]:
    var node1 = nodes[elem.node_index_1]
    var node2 = nodes[elem.node_index_2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var dz = node2.z - node1.z
    var length: Float64
    if ndm == 2:
        length = sqrt(dx * dx + dy * dy)
    else:
        length = sqrt(dx * dx + dy * dy + dz * dz)
    var trans = link_orientation_matrix(
        ndm,
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        True,
    )
    var tgl = _two_node_link_tgl(ndm, ndf, trans)
    var tlb = _two_node_link_tlb(ndm, ndf, elem, length)
    var dof_map = _elem_dof_map(elem)
    var ug = _gather_element_u(dof_map, u)
    var vl = Array[Float64, 12](fill=0.0)
    if len(velocity) == len(u):
        for i in range(elem.dof_count):
            for j in range(elem.dof_count):
                vl[i] += tgl[i][j] * velocity[dof_map[j]]
    var ul = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            ul[i] += tgl[i][j] * ug[j]
    var q_basic = _LinkVector(fill=0.0)
    var offset = elem_uniaxial_offsets[elem_index]
    for m in range(elem.dir_count):
        var ub = 0.0
        for j in range(elem.dof_count):
            ub += tlb[m][j] * ul[j]
        var state_index = elem_uniaxial_state_ids[offset + m]
        var def_index = uniaxial_state_defs[state_index]
        var mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        if mat_def.mat_type == UniMaterialTypeTag.ViscousDamper:
            q_basic[m] = state.sig_c
        else:
            var rate = 0.0
            for j in range(elem.dof_count):
                rate += tlb[m][j] * vl[j]
            _evaluate_uniaxial_for_recorder(mat_def, state, ub, rate, 0.0)
            q_basic[m] = state.sig_t
    var p_local = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        for m in range(elem.dir_count):
            p_local[i] += tlb[m][i] * q_basic[m]
    _two_node_link_add_pdelta_forces(ndm, ndf, elem, length, ul, q_basic, p_local)
    var p_global: List[Float64] = []
    p_global.resize(elem.dof_count, 0.0)
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            p_global[i] += tgl[j][i] * p_local[j]
    return p_global^


def _two_node_link_local_force_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    velocity: List[Float64] = List[Float64](),
) raises -> List[Float64]:
    var node1 = nodes[elem.node_index_1]
    var node2 = nodes[elem.node_index_2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var dz = node2.z - node1.z
    var length: Float64
    if ndm == 2:
        length = sqrt(dx * dx + dy * dy)
    else:
        length = sqrt(dx * dx + dy * dy + dz * dz)
    var trans = link_orientation_matrix(
        ndm,
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        True,
    )
    var tgl = _two_node_link_tgl(ndm, ndf, trans)
    var tlb = _two_node_link_tlb(ndm, ndf, elem, length)
    var dof_map = _elem_dof_map(elem)
    var ug = _gather_element_u(dof_map, u)
    var vl = Array[Float64, 12](fill=0.0)
    if len(velocity) == len(u):
        for i in range(elem.dof_count):
            for j in range(elem.dof_count):
                vl[i] += tgl[i][j] * velocity[dof_map[j]]
    var ul = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            ul[i] += tgl[i][j] * ug[j]
    var q_basic = _LinkVector(fill=0.0)
    var offset = elem_uniaxial_offsets[elem_index]
    for m in range(elem.dir_count):
        var ub = 0.0
        for j in range(elem.dof_count):
            ub += tlb[m][j] * ul[j]
        var state_index = elem_uniaxial_state_ids[offset + m]
        var def_index = uniaxial_state_defs[state_index]
        var mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        if mat_def.mat_type == UniMaterialTypeTag.ViscousDamper:
            q_basic[m] = state.sig_c
        else:
            var rate = 0.0
            for j in range(elem.dof_count):
                rate += tlb[m][j] * vl[j]
            _evaluate_uniaxial_for_recorder(mat_def, state, ub, rate, 0.0)
            q_basic[m] = state.sig_t
    var p_local = _LinkVector(fill=0.0)
    for i in range(elem.dof_count):
        for m in range(elem.dir_count):
            p_local[i] += tlb[m][i] * q_basic[m]
    _two_node_link_add_pdelta_forces(ndm, ndf, elem, length, ul, q_basic, p_local)
    var values = List[Float64](capacity=elem.dof_count)
    for i in range(elem.dof_count):
        values.append(p_local[i])
    return values^


def _two_node_link_basic_force_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    velocity: List[Float64] = List[Float64](),
) raises -> List[Float64]:
    var node1 = nodes[elem.node_index_1]
    var node2 = nodes[elem.node_index_2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var dz = node2.z - node1.z
    var length: Float64
    if ndm == 2:
        length = sqrt(dx * dx + dy * dy)
    else:
        length = sqrt(dx * dx + dy * dy + dz * dz)
    var trans = link_orientation_matrix(
        ndm,
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        True,
    )
    var tgl = _two_node_link_tgl(ndm, ndf, trans)
    var tlb = _two_node_link_tlb(ndm, ndf, elem, length)
    var dof_map = _elem_dof_map(elem)
    var ug = _gather_element_u(dof_map, u)
    var vl = Array[Float64, 12](fill=0.0)
    if len(velocity) == len(u):
        for i in range(elem.dof_count):
            for j in range(elem.dof_count):
                vl[i] += tgl[i][j] * velocity[dof_map[j]]
    var ul: List[Float64] = []
    ul.resize(elem.dof_count, 0.0)
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            ul[i] += tgl[i][j] * ug[j]
    var q_basic: List[Float64] = []
    q_basic.resize(elem.dir_count, 0.0)
    var offset = elem_uniaxial_offsets[elem_index]
    for m in range(elem.dir_count):
        var ub = 0.0
        for j in range(elem.dof_count):
            ub += tlb[m][j] * ul[j]
        var state_index = elem_uniaxial_state_ids[offset + m]
        var def_index = uniaxial_state_defs[state_index]
        var mat_def = uniaxial_defs[def_index]
        ref state = uniaxial_states[state_index]
        if mat_def.mat_type == UniMaterialTypeTag.ViscousDamper:
            q_basic[m] = state.sig_c
        else:
            var rate = 0.0
            for j in range(elem.dof_count):
                rate += tlb[m][j] * vl[j]
            _evaluate_uniaxial_for_recorder(mat_def, state, ub, rate, 0.0)
            q_basic[m] = state.sig_t
    return q_basic^


def _select_element_recorder_dofs(
    values: List[Float64], rec: RecorderInput, recorder_dofs_pool: List[Int]
) -> List[Float64]:
    if rec.dof_count <= 0:
        return values.copy()
    var filtered: List[Float64] = []
    filtered.resize(rec.dof_count, 0.0)
    for j in range(rec.dof_count):
        var idx = recorder_dofs_pool[rec.dof_offset + j] - 1
        if idx >= 0 and idx < len(values):
            filtered[j] = values[idx]
    return filtered^


def _two_node_link_deformation_for_recorder(
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    ndm: Int,
    u: List[Float64],
    local: Bool = False,
) raises -> List[Float64]:
    var node1 = nodes[elem.node_index_1]
    var node2 = nodes[elem.node_index_2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var dz = node2.z - node1.z
    var length: Float64
    if ndm == 2:
        length = sqrt(dx * dx + dy * dy)
    else:
        length = sqrt(dx * dx + dy * dy + dz * dz)
    var trans = link_orientation_matrix(
        ndm,
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        True,
    )
    var tgl = _two_node_link_tgl(ndm, ndf, trans)
    var tlb = _two_node_link_tlb(ndm, ndf, elem, length)
    var dof_map = _elem_dof_map(elem)
    var ug = _gather_element_u(dof_map, u)
    var ul: List[Float64] = []
    ul.resize(elem.dof_count, 0.0)
    for i in range(elem.dof_count):
        for j in range(elem.dof_count):
            ul[i] += tgl[i][j] * ug[j]
    if local:
        if elem.link_reduced_1d:
            return [ul[0], ul[ndf]]
        return ul^
    var ub: List[Float64] = []
    ub.resize(elem.dir_count, 0.0)
    for m in range(elem.dir_count):
        for j in range(elem.dof_count):
            ub[m] += tlb[m][j] * ul[j]
    return ub^


def _beam2d_force_global_to_local(
    node1: NodeInput, node2: NodeInput, f_global: List[Float64]
) raises -> List[Float64]:
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var L = sqrt(dx * dx + dy * dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L
    var f_local: List[Float64] = []
    f_local.resize(6, 0.0)
    _beam2d_transform_u_global_to_local(c, s, f_global, f_local)
    return f_local^


def _beam3d_force_global_to_local(
    elem: ElementInput, node1: NodeInput, node2: NodeInput, f_global: List[Float64]
) -> List[Float64]:
    var R = _beam3d_rotation(
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_geom_vecxz,
        elem.geom_vecxz_1,
        elem.geom_vecxz_2,
        elem.geom_vecxz_3,
    )
    var T = _beam3d_transform_matrix(R)
    return _beam3d_transform_u_global_to_local(T, f_global)


def _force_beam_column2d_element_force_global(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    ndf: Int,
    u: List[Float64],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
) raises -> List[Float64]:
    var empty_element_loads: List[ElementLoadInput] = []
    var empty_elem_load_offsets: List[Int] = []
    var empty_elem_load_pool: List[Int] = []
    return _force_beam_column2d_element_force_global(
        elem_index,
        elem,
        nodes,
        sections_by_id,
        ndf,
        u,
        fiber_section_defs,
        fiber_section_cells,
        fiber_section_index_by_id,
        uniaxial_defs,
        uniaxial_states,
        elem_uniaxial_offsets,
        elem_uniaxial_counts,
        elem_uniaxial_state_ids,
        force_basic_offsets,
        force_basic_counts,
        force_basic_q,
        empty_element_loads,
        empty_elem_load_offsets,
        empty_elem_load_pool,
        0.0,
    )


def _force_beam_column2d_element_force_global(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    ndf: Int,
    u: List[Float64],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    local_elastic_force: Bool = False,
) raises -> List[Float64]:
    if elem.thermal_beam:
        return _force_beam_column2d_end_forces_from_basic_state(
            elem_index,
            elem,
            nodes,
            ndf,
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
        )
    var beam_col_type = elem.type
    if ndf != 3:
        abort(beam_col_type + " requires ndf=3")
    var geom = elem.geom_tag
    if (
        geom != GeomTransfTag.Linear
        and geom != GeomTransfTag.PDelta
        and geom != GeomTransfTag.Corotational
    ):
        abort(beam_col_type + " supports geomTransf Linear, PDelta, or Corotational")
    var integration = elem.integration
    var num_int_pts = elem.num_int_pts
    if integration != "HingeRadau":
        beam_integration_validate_or_abort(beam_col_type, integration, num_int_pts)

    var i1 = elem.node_index_1
    var i2 = elem.node_index_2
    var node1 = nodes[i1]
    var node2 = nodes[i2]
    var dof_map: List[_] = [
        node_dof_index(i1, 1, ndf),
        node_dof_index(i1, 2, ndf),
        node_dof_index(i1, 3, ndf),
        node_dof_index(i2, 1, ndf),
        node_dof_index(i2, 2, ndf),
        node_dof_index(i2, 3, ndf),
    ]
    var u_elem: List[Float64] = []
    u_elem.resize(6, 0.0)
    for i in range(6):
        u_elem[i] = u[dof_map[i]]
    ref sec = sections_by_id[elem.section]

    if sec.type == "ElasticSection2d":
        if (
            sec.cbdi.enabled()
            or sec.elastic_force
            or sec.mixed_elastic
            or sec.shear_rigidity_y != 0.0
            or sec.hinge_radau.is_defined()
            or geom == GeomTransfTag.Corotational
            or force_beam_column2d_has_pdelta_load(
                elem_index, elem.type_tag, geom, elem_load_offsets
            )
        ):
            var scratch = ForceBeamColumn2dScratch()
            var stiffness: List[List[Float64]] = []
            var force: List[Float64] = []
            var q_offset = force_basic_offsets[elem_index]
            var state_offset = max(0, q_offset)
            var q = elastic_beam_column2d_global_tangent_and_internal(
                elem_index,
                node1.x,
                node1.y,
                node2.x,
                node2.y,
                u_elem,
                elem.geom_transf,
                integration,
                num_int_pts,
                sec,
                True,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                scratch,
                stiffness,
                force,
                Span(force_basic_q)[state_offset : state_offset + force_basic_counts[elem_index]],
                update_cbdi=False,
            )
            if q_offset >= 0 and q_offset + 2 < len(force_basic_q):
                force_basic_q[q_offset] = q[0]
                force_basic_q[q_offset + 1] = q[1]
                force_basic_q[q_offset + 2] = q[2]
            if local_elastic_force:
                var dx = node2.x - node1.x
                var dy = node2.y - node1.y
                var length = sqrt(dx * dx + dy * dy)
                var fixed = beam2d_basic_fixed_end_and_reactions(
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    elem_index,
                    load_scale,
                    length,
                    include_point_loads=not sec.mixed_elastic,
                )
                var moment_i = scratch.mixed_end_force[1] if sec.mixed_elastic else q[1]
                var moment_j = scratch.mixed_end_force[2] if sec.mixed_elastic else q[2]
                var normal = scratch.mixed_end_force[0] if sec.mixed_elastic else q[0]
                var shear = (moment_i + moment_j) / length
                return [
                    -normal + fixed[3],
                    shear + fixed[4],
                    moment_i,
                    normal,
                    -shear + fixed[5],
                    moment_j,
                ]
            return force^
        var k_global: List[List[Float64]] = []
        if geom == GeomTransfTag.Linear:
            k_global = beam_global_stiffness(
                sec.E, sec.A, sec.I, node1.x, node1.y, node2.x, node2.y, sec.bending_z
            )
        elif geom == GeomTransfTag.PDelta:
            k_global = beam2d_pdelta_global_stiffness(
                sec.E, sec.A, sec.I, node1.x, node1.y, node2.x, node2.y, u_elem, sec.bending_z
            )
        else:
            abort(beam_col_type + " supports geomTransf Linear, PDelta, or Corotational")
        var f_global_elastic: List[Float64] = []
        f_global_elastic.resize(6, 0.0)
        for a in range(6):
            var sum = 0.0
            for b in range(6):
                sum += k_global[a][b] * u_elem[b]
            f_global_elastic[a] = sum
        var f_load = beam2d_element_load_global(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            elem_index,
            load_scale,
            node1.x,
            node1.y,
            node2.x,
            node2.y,
            thermal=sec.modified_beam_temperature(),
        )
        for a in range(6):
            f_global_elastic[a] -= f_load[a]
        if elem.uniform_load_wy != 0.0 or elem.uniform_load_wx != 0.0:
            var f_embedded = _beam_uniform_load_for_element_global(
                node1, node2, elem.uniform_load_wy, elem.uniform_load_wx
            )
            for a in range(6):
                f_global_elastic[a] -= f_embedded[a]
        var q_offset = force_basic_offsets[elem_index]
        if q_offset >= 0 and q_offset + 2 < len(force_basic_q):
            var f_local = _beam2d_force_global_to_local(node1, node2, f_global_elastic)
            # The local axial end force at node J is the basic axial force.
            # Node I also carries the element-load reaction.
            force_basic_q[q_offset] = f_local[3]
            force_basic_q[q_offset + 1] = f_local[2]
            force_basic_q[q_offset + 2] = f_local[5]
        return f_global_elastic^

    var sec_id = elem.section
    if sec_id >= len(fiber_section_index_by_id):
        abort(beam_col_type + " section not found")
    var sec_index = fiber_section_index_by_id[sec_id]
    if sec_index < 0 or sec_index >= len(fiber_section_defs):
        abort(beam_col_type + " fiber section not found")
    ref sec_def = fiber_section_defs[sec_index]

    var elem_offset = elem_uniaxial_offsets[elem_index]
    var elem_state_count = elem_uniaxial_counts[elem_index]
    var k_dummy: List[List[Float64]] = []
    var f_global: List[Float64] = []
    force_beam_column2d_global_tangent_and_internal(
        elem_index,
        node1.x,
        node1.y,
        node2.x,
        node2.y,
        u_elem,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        load_scale,
        sec_def,
        fiber_section_cells,
        uniaxial_defs,
        uniaxial_states,
        elem_uniaxial_state_ids,
        elem_offset,
        elem_state_count,
        elem.geom_transf,
        integration,
        num_int_pts,
        force_basic_q,
        force_basic_offsets[elem_index],
        force_basic_counts[elem_index],
        k_dummy,
        f_global,
        sec.hinge_radau,
    )
    return f_global^


def _force_beam_column2d_end_forces_from_basic_state(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    ndf: Int,
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    force_basic_q: List[Float64],
    local_coordinates: Bool = False,
) raises -> List[Float64]:
    if ndf != 3:
        abort(elem.type + " requires ndf=3")
    if elem_index < 0 or elem_index >= len(force_basic_offsets):
        abort("forceBeamColumn2d basic state mapping missing")
    if elem_index >= len(force_basic_counts):
        abort("forceBeamColumn2d basic state count missing")

    var q_offset = force_basic_offsets[elem_index]
    if force_basic_counts[elem_index] < 3:
        abort("forceBeamColumn2d basic force state count mismatch")
    if q_offset < 0 or q_offset + 2 >= len(force_basic_q):
        abort("forceBeamColumn2d basic force state out of range")

    var i1 = elem.node_index_1
    var i2 = elem.node_index_2
    var node1 = nodes[i1]
    var node2 = nodes[i2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var L = sqrt(dx * dx + dy * dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L
    var inv_L = 1.0 / L

    var q0 = force_basic_q[q_offset]
    var q1 = force_basic_q[q_offset + 1]
    var q2 = force_basic_q[q_offset + 2]
    var fixed_end = beam2d_basic_fixed_end_and_reactions(
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        elem_index,
        load_scale,
        L,
    )
    var shear = (q1 + q2) * inv_L

    var f_local: List[Float64] = []
    f_local.resize(6, 0.0)
    f_local[0] = -q0 + fixed_end[3]
    f_local[1] = shear + fixed_end[4]
    f_local[2] = q1
    f_local[3] = q0
    f_local[4] = -shear + fixed_end[5]
    f_local[5] = q2
    if local_coordinates:
        return f_local^

    if elem.geom_tag == GeomTransfTag.PDelta:
        var dof_map: List[_] = [
            node_dof_index(i1, 1, ndf),
            node_dof_index(i1, 2, ndf),
            node_dof_index(i1, 3, ndf),
            node_dof_index(i2, 1, ndf),
            node_dof_index(i2, 2, ndf),
            node_dof_index(i2, 3, ndf),
        ]
        var u_local: List[Float64] = []
        u_local.resize(6, 0.0)
        u_local[0] = c * u[dof_map[0]] + s * u[dof_map[1]]
        u_local[1] = -s * u[dof_map[0]] + c * u[dof_map[1]]
        u_local[2] = u[dof_map[2]]
        u_local[3] = c * u[dof_map[3]] + s * u[dof_map[4]]
        u_local[4] = -s * u[dof_map[3]] + c * u[dof_map[4]]
        u_local[5] = u[dof_map[5]]
        var pdelta_shear = (u_local[1] - u_local[4]) * q0 * inv_L
        f_local[1] += pdelta_shear
        f_local[4] -= pdelta_shear
    elif elem.geom_tag == GeomTransfTag.Corotational:
        var dof_map: List[_] = [
            node_dof_index(i1, 1, ndf),
            node_dof_index(i1, 2, ndf),
            node_dof_index(i1, 3, ndf),
            node_dof_index(i2, 1, ndf),
            node_dof_index(i2, 2, ndf),
            node_dof_index(i2, 3, ndf),
        ]
        var u_local: List[Float64] = []
        u_local.resize(6, 0.0)
        u_local[0] = c * u[dof_map[0]] + s * u[dof_map[1]]
        u_local[1] = -s * u[dof_map[0]] + c * u[dof_map[1]]
        u_local[2] = u[dof_map[2]]
        u_local[3] = c * u[dof_map[3]] + s * u[dof_map[4]]
        u_local[4] = -s * u[dof_map[3]] + c * u[dof_map[4]]
        u_local[5] = u[dof_map[5]]
        var dulx = u_local[3] - u_local[0]
        var duly = u_local[4] - u_local[1]
        var Lx = L + dulx
        var Ly = duly
        var Ln = sqrt(Lx * Lx + Ly * Ly)
        if Ln == 0.0:
            abort("zero-length element")
        var cos_alpha = Lx / Ln
        var sin_alpha = Ly / Ln
        var tbl0: List[_] = [
            -cos_alpha,
            -sin_alpha,
            0.0,
            cos_alpha,
            sin_alpha,
            0.0,
        ]
        var tbl1: List[_] = [
            -sin_alpha / Ln,
            cos_alpha / Ln,
            1.0,
            sin_alpha / Ln,
            -cos_alpha / Ln,
            0.0,
        ]
        var tbl2: List[_] = [
            -sin_alpha / Ln,
            cos_alpha / Ln,
            0.0,
            sin_alpha / Ln,
            -cos_alpha / Ln,
            1.0,
        ]
        _ensure_zero_vector(f_local, 6)
        for idx in range(6):
            f_local[idx] = tbl0[idx] * q0 + tbl1[idx] * q1 + tbl2[idx] * q2
        f_local[0] += fixed_end[3]
        f_local[1] += fixed_end[4]
        f_local[4] += fixed_end[5]
    elif elem.geom_tag != GeomTransfTag.Linear:
        abort(elem.type + " supports geomTransf Linear, PDelta, or Corotational")

    _beam2d_transform_force_local_to_global_in_place(f_local, c, s)
    return f_local^


def _disp_beam_column2d_element_force_global(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    ndf: Int,
    u: List[Float64],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
) raises -> List[Float64]:
    var empty_element_loads: List[ElementLoadInput] = []
    var empty_elem_load_offsets: List[Int] = []
    var empty_elem_load_pool: List[Int] = []
    return _disp_beam_column2d_element_force_global(
        elem_index,
        elem,
        nodes,
        sections_by_id,
        ndf,
        u,
        fiber_section_defs,
        fiber_section_cells,
        fiber_section_index_by_id,
        uniaxial_defs,
        uniaxial_states,
        elem_uniaxial_offsets,
        elem_uniaxial_counts,
        elem_uniaxial_state_ids,
        empty_element_loads,
        empty_elem_load_offsets,
        empty_elem_load_pool,
        0.0,
    )


def _disp_beam_column2d_element_force_global(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    ndf: Int,
    u: List[Float64],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
) raises -> List[Float64]:
    var beam_col_type = elem.type
    if ndf != 3:
        abort(beam_col_type + " requires ndf=3")
    var geom = elem.geom_tag
    var integration = elem.integration
    var num_int_pts = elem.num_int_pts
    beam_integration_validate_or_abort(beam_col_type, integration, num_int_pts)

    var i1 = elem.node_index_1
    var i2 = elem.node_index_2
    var node1 = nodes[i1]
    var node2 = nodes[i2]
    var dof_map: List[_] = [
        node_dof_index(i1, 1, ndf),
        node_dof_index(i1, 2, ndf),
        node_dof_index(i1, 3, ndf),
        node_dof_index(i2, 1, ndf),
        node_dof_index(i2, 2, ndf),
        node_dof_index(i2, 3, ndf),
    ]
    var u_elem: List[Float64] = []
    u_elem.resize(6, 0.0)
    for i in range(6):
        u_elem[i] = u[dof_map[i]]
    ref sec = sections_by_id[elem.section]

    if sec.type == "ElasticSection2d":
        if (
            geom == GeomTransfTag.Corotational
            or sec.shear_rigidity_y != 0.0
            or sec.integrated_shear
            or sec.integrated_nonlinear
        ):
            var scratch = ForceBeamColumn2dScratch()
            var stiffness: List[List[Float64]] = []
            var force: List[Float64] = []
            _ = elastic_beam_column2d_global_tangent_and_internal(
                elem_index,
                node1.x,
                node1.y,
                node2.x,
                node2.y,
                u_elem,
                elem.geom_transf,
                integration,
                num_int_pts,
                sec,
                False,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                scratch,
                stiffness,
                force,
            )
            return force^
        var k_global: List[List[Float64]] = []
        if geom == GeomTransfTag.Linear:
            k_global = beam_global_stiffness(
                sec.E, sec.A, sec.I, node1.x, node1.y, node2.x, node2.y, sec.bending_z
            )
        elif geom == GeomTransfTag.PDelta:
            k_global = beam2d_pdelta_global_stiffness(
                sec.E, sec.A, sec.I, node1.x, node1.y, node2.x, node2.y, u_elem, sec.bending_z
            )
        else:
            abort(beam_col_type + " supports geomTransf Linear or PDelta")
        var f_global_elastic: List[Float64] = []
        f_global_elastic.resize(6, 0.0)
        for a in range(6):
            var sum = 0.0
            for b in range(6):
                sum += k_global[a][b] * u_elem[b]
            f_global_elastic[a] = sum
        var f_load = beam2d_element_load_global(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            elem_index,
            load_scale,
            node1.x,
            node1.y,
            node2.x,
            node2.y,
            thermal=sec.modified_beam_temperature(),
        )
        for a in range(6):
            f_global_elastic[a] -= f_load[a]
        if elem.uniform_load_wy != 0.0 or elem.uniform_load_wx != 0.0:
            var f_load = _beam_uniform_load_for_element_global(
                node1, node2, elem.uniform_load_wy, elem.uniform_load_wx
            )
            for a in range(6):
                f_global_elastic[a] -= f_load[a]
        return f_global_elastic^

    var sec_id = elem.section
    if sec_id >= len(fiber_section_index_by_id):
        abort(beam_col_type + " section not found")
    var sec_index = fiber_section_index_by_id[sec_id]
    if sec_index < 0 or sec_index >= len(fiber_section_defs):
        abort(beam_col_type + " fiber section not found")
    ref sec_def = fiber_section_defs[sec_index]

    var elem_offset = elem_uniaxial_offsets[elem_index]
    var elem_state_count = elem_uniaxial_counts[elem_index]
    var k_dummy: List[List[Float64]] = []
    var f_global: List[Float64] = []
    disp_beam_column2d_global_tangent_and_internal(
        elem_index,
        node1.x,
        node1.y,
        node2.x,
        node2.y,
        u_elem,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        load_scale,
        sec_def,
        fiber_section_cells,
        uniaxial_defs,
        uniaxial_states,
        elem_uniaxial_state_ids,
        elem_offset,
        elem_state_count,
        elem.geom_transf,
        integration,
        num_int_pts,
        k_dummy,
        f_global,
        record_committed=elem.thermal_beam or Bool(elem.axial_equilibrium),
        integrated_shear=sec.integrated_shear,
        geometric=sec.integrated_nonlinear,
    )
    return f_global^


def _beam_integration_xi_for_section(integration: String, num_int_pts: Int, ip: Int) -> Float64:
    return beam_integration_xi_weight(integration, num_int_pts, ip)[0]


def _fiber_section_force_from_offset(
    mut sec_def: FiberSection2dDef,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    state_offset: Int,
    state_count: Int,
    eps0: Float64,
    kappa: Float64,
    thermal: ThermalProfile2d = ThermalProfile2d(),
) raises -> List[Float64]:
    var resp = fiber_section2d_set_trial_from_offset(
        sec_def,
        uniaxial_states,
        state_offset,
        state_count,
        eps0,
        kappa,
        thermal,
    )
    return [resp.axial_force, resp.moment_z]


def _force_beam_column2d_section_response(
    elem_index: Int,
    elem: ElementInput,
    section_no: Int,
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    want_deformation: Bool,
    committed_basic: Bool = False,
) raises -> List[Float64]:
    # Generic recorder path must refresh from the current displacement state
    # because linear analyses do not keep the force-beam cache synchronized
    # with the post-solve displacement vector.
    if not (elem.thermal_beam or committed_basic):
        _ = _force_beam_column2d_element_force_global(
            elem_index,
            elem,
            nodes,
            sections_by_id,
            3,
            u,
            fiber_section_defs,
            fiber_section_cells,
            fiber_section_index_by_id,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
        )
    return _force_beam_column2d_section_response_from_basic_state(
        elem_index,
        elem,
        section_no,
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        load_scale,
        nodes,
        sections_by_id,
        fiber_section_defs,
        fiber_section_index_by_id,
        elem_uniaxial_offsets,
        force_basic_offsets,
        force_basic_counts,
        force_basic_q,
        want_deformation,
    )


def _force_beam_column2d_section_response_from_basic_state(
    elem_index: Int,
    elem: ElementInput,
    section_no: Int,
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    fiber_section_defs: List[FiberSection2dDef],
    fiber_section_index_by_id: List[Int],
    elem_uniaxial_offsets: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    force_basic_q: List[Float64],
    want_deformation: Bool,
) raises -> List[Float64]:
    var num_int_pts = elem.num_int_pts
    if section_no < 1 or section_no > num_int_pts:
        abort("section recorder section index out of range")
    var ip = section_no - 1
    if sections_by_id[elem.section].nd_fiber:
        return nd_section_record(
            fiber_section_defs[fiber_section_index_by_id[elem.section]].nd_section.value(),
            elem_uniaxial_offsets[elem_index],
            ip,
            want_deformation,
        )

    var i1 = elem.node_index_1
    var i2 = elem.node_index_2
    var node1 = nodes[i1]
    var node2 = nodes[i2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var L = sqrt(dx * dx + dy * dy)
    if L == 0.0:
        abort("zero-length element")
    if elem_index < 0 or elem_index >= len(force_basic_offsets):
        abort("section recorder forceBeamColumn2d basic state mapping missing")
    if elem_index >= len(force_basic_counts):
        abort("section recorder forceBeamColumn2d basic state count missing")
    var q_offset = force_basic_offsets[elem_index]
    var q_count = force_basic_counts[elem_index]
    if q_count < 3 or q_offset < 0 or q_offset + 2 >= len(force_basic_q):
        abort("section recorder forceBeamColumn2d basic state missing")
    var q0 = force_basic_q[q_offset]
    var q1 = force_basic_q[q_offset + 1]
    var q2 = force_basic_q[q_offset + 2]
    ref sec = sections_by_id[elem.section]
    if sec.mixed_point_count != 0:
        var history = read_mixed_beam_history(
            force_basic_q,
            q_offset + force_beam_column2d_fiber_state_count(num_int_pts),
            3,
            num_int_pts,
        )
        ref point = fiber_section_defs[fiber_section_index_by_id[elem.section]].mixed_points[ip]
        var values = (
            history.sections[ip]
            .deformation.copy() if want_deformation else history.sections[ip]
            .stress.copy()
        )
        if sec.elastic_force and point.shear_y > 0.0:
            var xi = sec.mixed_quadrature.locations[
                ip
            ] if sec.mixed_quadrature.count != 0 else _beam_integration_xi_for_section(
                elem.integration, num_int_pts, ip
            )
            var load = beam2d_section_load_response(
                element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale, xi * L, L
            )
            var shear = (q1 + q2) / L + load[2]
            values.append(shear / point.shear_y if want_deformation else shear)
        return values^
    if sec.cbdi.include_shear and sec.shear_rigidity_y > 0.0:
        var ei = sec.E * sec.I
        var ga = sec.shear_rigidity_y
        var curvature, shear = cbdi_elastic_shear_section(
            L, ei, ga, elem.integration, num_int_pts, ip, q0, q1, q2
        )
        if want_deformation:
            return [q0 / (sec.E * sec.A), curvature, shear]
        return [q0, ei * curvature, ga * shear]
    if sec.cbdi.enabled():
        var curvature = cbdi_elastic_curvature(
            L, sec.E * sec.I, elem.integration, num_int_pts, ip, q0, q1, q2
        )
        if want_deformation:
            return [q0 / (sec.E * sec.A), curvature]
        return [q0, sec.E * sec.I * curvature]
    var xi = sec.hinge_radau.xi_weight(ip, L)[
        0
    ] if sec.hinge_radau.is_defined() else _beam_integration_xi_for_section(
        elem.integration, num_int_pts, ip
    )
    var load_response = beam2d_section_load_response(
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        elem_index,
        load_scale,
        xi * L,
        L,
        include_point_loads=not sec.mixed_elastic,
    )
    var axial_force = q0 + load_response[0]
    var moment_z = (xi - 1.0) * q1 + xi * q2 + load_response[1]
    if sec.mixed_geom_nonlinear:
        moment_z += q0 * mixed_moment_lever(
            xi,
            force_basic_q[q_offset + 5],
            force_basic_q[q_offset + 3],
            force_basic_q[q_offset + 4],
        )
    if sec.type == "ElasticSection2d" and (
        sec.elastic_force
        or sec.mixed_elastic
        or sec.shear_rigidity_y != 0.0
        or sec.hinge_radau.is_defined()
        or elem.geom_tag == GeomTransfTag.Corotational
    ):
        var ea = sec.E * sec.A
        var ei = sec.E * sec.I
        var ga = sec.shear_rigidity_y
        if sec.hinge_radau.is_defined() and (ip == 0 or ip == num_int_pts - 1):
            var end = sec.hinge_radau.elastic_end_i if ip == 0 else sec.hinge_radau.elastic_end_j
            ea = end[0]
            ei = end[1]
            ga = end[2]
        var values: List[Float64] = [axial_force / ea, moment_z / ei] if want_deformation else [
            axial_force,
            moment_z,
        ]
        if ga != 0.0:
            var shear = (q1 + q2) / L + load_response[2]
            values.append(shear / ga if want_deformation else shear)
        return values^

    var eps0 = 0.0
    var kappa = 0.0
    var has_predictor = q_count >= 3 + 2 * num_int_pts
    if has_predictor:
        eps0 = force_basic_q[q_offset + 3 + ip]
        kappa = force_basic_q[q_offset + 3 + num_int_pts + ip]
    elif sec.type == "ElasticSection2d":
        if sec.E <= 0.0 or sec.A <= 0.0 or sec.I <= 0.0:
            abort("section recorder ElasticSection2d requires positive E/A/I")
        eps0 = axial_force / (sec.E * sec.A)
        kappa = moment_z / (sec.E * sec.I)

    if want_deformation:
        return [eps0, kappa]
    if sec.type == "FiberSection2d" and not sec.hinge_radau.is_defined():
        # The compatibility update can converge before the actual section
        # resultants exactly equal the forces interpolated from the basic state.
        ref definition = fiber_section_defs[fiber_section_index_by_id[elem.section]]
        var offset = elem_uniaxial_offsets[elem_index] + ip * definition.fiber_count
        return fiber_section2d_trial_resultants(
            definition, offset, eps0, kappa, committed=elem.thermal_beam
        )
    return [axial_force, moment_z]


def _disp_beam_column2d_section_response(
    elem_index: Int,
    elem: ElementInput,
    section_no: Int,
    ndf: Int,
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    want_deformation: Bool,
) raises -> List[Float64]:
    if ndf != 3:
        abort("dispBeamColumn2d section recorder requires ndf=3")
    var num_int_pts = elem.num_int_pts
    if section_no < 1 or section_no > num_int_pts:
        abort("section recorder section index out of range")
    var ip = section_no - 1
    if elem.axial_equilibrium:
        ref definition = fiber_section_defs[fiber_section_index_by_id[elem.section]]
        var base = axial_equilibrium_section_base(definition, elem_uniaxial_offsets[elem_index])
        ref point = definition.axial_equilibrium[base + ip]
        if want_deformation:
            return [point.trial_eps, point.trial_curvature]
        return [point.result.axial_force, point.result.moment_z]
    var xi = _beam_integration_xi_for_section(elem.integration, num_int_pts, ip)

    var i1 = elem.node_index_1
    var i2 = elem.node_index_2
    var node1 = nodes[i1]
    var node2 = nodes[i2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var L = sqrt(dx * dx + dy * dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L
    var dof_map: List[_] = [
        node_dof_index(i1, 1, ndf),
        node_dof_index(i1, 2, ndf),
        node_dof_index(i1, 3, ndf),
        node_dof_index(i2, 1, ndf),
        node_dof_index(i2, 2, ndf),
        node_dof_index(i2, 3, ndf),
    ]
    var u_local: List[Float64] = []
    u_local.resize(6, 0.0)
    u_local[0] = c * u[dof_map[0]] + s * u[dof_map[1]]
    u_local[1] = -s * u[dof_map[0]] + c * u[dof_map[1]]
    u_local[2] = u[dof_map[2]]
    u_local[3] = c * u[dof_map[3]] + s * u[dof_map[4]]
    u_local[4] = -s * u[dof_map[3]] + c * u[dof_map[4]]
    u_local[5] = u[dof_map[5]]

    var inv_L = 1.0 / L
    ref sec = sections_by_id[elem.section]
    if sec.integrated_shear or sec.integrated_nonlinear:
        var point = force_beam_column2d_basic_displacement(
            L, u_local, elem.geom_tag == GeomTransfTag.Corotational
        )
        var basic: SectionVector = [point[0], point[1], point[2], 0.0, 0.0, 0.0]
        var ei = sec.E * sec.I
        var ga = sec.shear_rigidity_y
        if sec.nd_fiber:
            ref nd = fiber_section_defs[fiber_section_index_by_id[elem.section]].nd_section.value()
            var offset = elem_uniaxial_offsets[elem_index]
            ei = nd.initial_tangent[7]
            ga = nd.initial_tangent[14]
            var kin = planar_section_kinematics(xi, L, ei, ga, basic, sec.integrated_nonlinear)
            _ = nd.evaluate(offset + ip * nd.stride(), kin[1])
            return nd_section_record(nd, offset, ip, want_deformation)
        var kin = planar_section_kinematics(xi, L, ei, ga, basic, sec.integrated_nonlinear)
        ref deformation = kin[1]
        if sec.type == "FiberSection2d":
            if want_deformation:
                return [deformation[0], deformation[1]]
            ref section = fiber_section_defs[fiber_section_index_by_id[elem.section]]
            var offset = elem_uniaxial_offsets[elem_index] + ip * section.fiber_count
            return _fiber_section_force_from_offset(
                section,
                fiber_section_cells,
                uniaxial_defs,
                uniaxial_states,
                offset,
                section.fiber_count,
                deformation[0],
                deformation[1],
                ThermalProfile2d(),
            )
        var values: List[Float64] = [deformation[0], deformation[1]]
        if ga != 0.0:
            values.append(deformation[2])
        if not want_deformation:
            values[0] *= sec.E * sec.A
            values[1] *= ei
            if ga != 0.0:
                values[2] *= ga
        return values^
    var eps0 = (-inv_L) * u_local[0] + inv_L * u_local[3]
    var kappa = (
        ((-6.0 + 12.0 * xi) / (L * L)) * u_local[1]
        + ((-4.0 + 6.0 * xi) / L) * u_local[2]
        + ((6.0 - 12.0 * xi) / (L * L)) * u_local[4]
        + ((-2.0 + 6.0 * xi) / L) * u_local[5]
    )
    if elem.geom_tag == GeomTransfTag.Corotational:
        var axial = L + u_local[3] - u_local[0]
        var transverse = u_local[4] - u_local[1]
        var angle = atan2(transverse, axial)
        eps0 = (sqrt(axial * axial + transverse * transverse) - L) * inv_L
        kappa = (
            (6.0 * xi - 4.0) * (u_local[2] - angle) + (6.0 * xi - 2.0) * (u_local[5] - angle)
        ) * inv_L
    if sec.shear_rigidity_y != 0.0:
        if want_deformation:
            return [eps0, kappa, 0.0]
        return [sec.E * sec.A * eps0, sec.E * sec.I * kappa, 0.0]
    if want_deformation:
        return [eps0, kappa]

    var load_response = beam2d_section_load_response(
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        elem_index,
        load_scale,
        xi * L,
        L,
    )
    if sec.type == "ElasticSection2d":
        if sec.E <= 0.0 or sec.A <= 0.0 or sec.I <= 0.0:
            abort("section recorder ElasticSection2d requires positive E/A/I")
        return [
            -(sec.E * sec.A * eps0 + load_response[0]),
            sec.E * sec.I * kappa + load_response[1],
        ]

    var sec_id = elem.section
    if sec_id >= len(fiber_section_index_by_id):
        abort("section recorder section not found")
    var sec_index = fiber_section_index_by_id[sec_id]
    if sec_index < 0 or sec_index >= len(fiber_section_defs):
        abort("section recorder fiber section not found")
    ref sec_def = fiber_section_defs[sec_index]
    var elem_offset = elem_uniaxial_offsets[elem_index]
    var fibers_per_section = sec_def.fiber_count
    var ip_offset = elem_offset + ip * fibers_per_section
    if elem.thermal_beam:
        # OpenSees reports the resultants from the last accepted section update.
        # Evaluating a new trial against the committed thermal modulus changes them.
        var resultants = fiber_section2d_trial_resultants(
            sec_def, ip_offset, eps0, kappa, committed=True
        )
        return [resultants[0] + load_response[0], resultants[1] + load_response[1]]
    var section_force = _fiber_section_force_from_offset(
        sec_def,
        fiber_section_cells,
        uniaxial_defs,
        uniaxial_states,
        ip_offset,
        fibers_per_section,
        eps0,
        kappa,
        beam2d_thermal_load(
            element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale
        ),
    )
    section_force[0] += load_response[0]
    section_force[1] += load_response[1]
    return section_force^


def _expand_torsion_response(
    sec: SectionInput, element_type: Int, var values: List[Float64], want_deformation: Bool
) -> List[Float64]:
    var added = sec.added_torsional_rigidity
    if added <= 0.0:
        return values^
    var base = sec.base_torsional_rigidity
    var total = base + added
    var torsion = values[3]
    if element_type == ElementTypeTag.ForceBeamColumn3d:
        if want_deformation:
            values[3] = torsion * added / total
            torsion *= base / total
    elif not want_deformation:
        values[3] = torsion * base / total
        torsion *= added / total
    values.append(torsion)
    return values^


def _beam_column3d_section_response(
    elem_index: Int,
    elem: ElementInput,
    section_no: Int,
    ndf: Int,
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    want_deformation: Bool,
    curvature_interpolation: Bool = False,
) raises -> List[Float64]:
    var beam_col_type = elem.type
    if ndf != 6:
        abort(beam_col_type + " section recorder requires ndf=6")
    var num_int_pts = elem.num_int_pts
    beam_integration_validate_or_abort(beam_col_type, elem.integration, num_int_pts)

    var i1 = elem.node_index_1
    var i2 = elem.node_index_2
    var node1 = nodes[i1]
    var node2 = nodes[i2]
    var dof_map: List[_] = [
        node_dof_index(i1, 1, ndf),
        node_dof_index(i1, 2, ndf),
        node_dof_index(i1, 3, ndf),
        node_dof_index(i1, 4, ndf),
        node_dof_index(i1, 5, ndf),
        node_dof_index(i1, 6, ndf),
        node_dof_index(i2, 1, ndf),
        node_dof_index(i2, 2, ndf),
        node_dof_index(i2, 3, ndf),
        node_dof_index(i2, 4, ndf),
        node_dof_index(i2, 5, ndf),
        node_dof_index(i2, 6, ndf),
    ]
    var u_elem: List[Float64] = []
    u_elem.resize(12, 0.0)
    for i in range(12):
        u_elem[i] = u[dof_map[i]]

    ref sec = sections_by_id[elem.section]
    if elem.disp_asym_center:
        if section_no < 1 or section_no > num_int_pts:
            abort("dispBeamColumnAsym section index out of range")
        ref section = fiber_section3d_defs[
            fiber_section3d_index_by_id[elem.section]
        ].nd_section.value()
        return nd_section_record(
            section, elem_uniaxial_offsets[elem_index], section_no - 1, want_deformation
        )
    if elem.type in ["timoshenkoBeamColumn3d", "dispBeamColumnNL3d"]:
        var geometric = elem.type == "dispBeamColumnNL3d"
        if section_no < 1 or section_no > num_int_pts:
            abort(elem.type + " section index out of range")
        var xi = _beam_integration_xi_for_section(elem.integration, num_int_pts, section_no - 1)
        var dx = node2.x - node1.x
        var dy = node2.y - node1.y
        var dz = node2.z - node1.z
        var length = sqrt(dx * dx + dy * dy + dz * dz)
        var r = _beam3d_rotation(
            node1.x,
            node1.y,
            node1.z,
            node2.x,
            node2.y,
            node2.z,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
        )
        var local = _beam3d_transform_u_global_to_local(_beam3d_transform_matrix(r), u_elem)
        var u_local = Beam3dVec12(
            local[0],
            local[1],
            local[2],
            local[3],
            local[4],
            local[5],
            local[6],
            local[7],
            local[8],
            local[9],
            local[10],
            local[11],
        )
        var v = _force_beam_column3d_basic_state(u_local, 1.0 / length)
        var basic: SectionVector = [v[0], v[1], v[2], v[3], v[4], v[5]]
        if sec.nd_fiber:
            var sec_index = fiber_section3d_index_by_id[elem.section]
            ref nd = fiber_section3d_defs[sec_index].nd_section.value()
            var kin = spatial_section_kinematics(
                xi,
                length,
                nd.initial_tangent[7],
                nd.initial_tangent[14],
                nd.initial_tangent[21],
                nd.initial_tangent[28],
                basic,
                geometric,
            )
            var point = section_no - 1
            var offset = elem_uniaxial_offsets[elem_index]
            _ = nd.evaluate(offset + point * nd.stride(), kin[1])
            return nd_section_record(nd, offset, point, want_deformation)
        var mat: SectionVector = [
            sec.E * sec.A,
            sec.E * sec.Iz,
            sec.E * sec.Iy,
            sec.shear_rigidity_y,
            sec.shear_rigidity_z,
            sec.G * sec.J,
        ]
        var kin = spatial_section_kinematics(
            xi, length, mat[1], mat[2], mat[3], mat[4], basic, geometric
        )
        var response = kin[1].copy()
        if not want_deformation:
            for k in range(6):
                response[k] *= mat[k]
        if sec.base_section >= 0:
            var values: List[Float64] = [response[0], response[1], response[2], response[5]]
            if mat[3] != 0.0:
                values.append(response[3])
            if mat[4] != 0.0:
                values.append(response[4])
            return values^
        if mat[3] != 0.0 or mat[4] != 0.0:
            return [response[0], response[1], response[3], response[2], response[4], response[5]]
        return [response[0], response[1], response[2], response[5]]
    if sec.type == "FiberSection3d":
        var sec_index = fiber_section3d_index_by_id[elem.section]
        if sec_index < 0 or sec_index >= len(fiber_section3d_defs):
            abort(beam_col_type + " fiber section not found")
        if elem.type_tag == ElementTypeTag.ForceBeamColumn3d:
            _ = _beam_column3d_element_force_global(
                elem_index,
                elem,
                nodes,
                sections_by_id,
                ndf,
                u,
                fiber_section3d_defs,
                fiber_section3d_cells,
                fiber_section3d_index_by_id,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                force_basic_offsets,
                force_basic_counts,
                force_basic_q,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
            )
            var xi = sec.mixed_quadrature.locations[
                section_no - 1
            ] if sec.mixed_quadrature.count > 0 else _beam_integration_xi_for_section(
                elem.integration, num_int_pts, section_no - 1
            )
            var q_offset = force_basic_offsets[elem_index]
            var q0 = force_basic_q[q_offset]
            var q1 = force_basic_q[q_offset + 1]
            var q2 = force_basic_q[q_offset + 2]
            var q3 = force_basic_q[q_offset + 3]
            var q4 = force_basic_q[q_offset + 4]
            var eps0_offset = q_offset + 5
            var ky_offset = eps0_offset + num_int_pts
            var kz_offset = ky_offset + num_int_pts
            var dx = node2.x - node1.x
            var dy = node2.y - node1.y
            var dz = node2.z - node1.z
            var L = sqrt(dx * dx + dy * dy + dz * dz)
            if L == 0.0:
                abort("zero-length element")
            var rot_i = (dx * u_elem[3] + dy * u_elem[4] + dz * u_elem[5]) / L
            var rot_j = (dx * u_elem[9] + dy * u_elem[10] + dz * u_elem[11]) / L
            var twist = (rot_j - rot_i) / L
            if sec.elastic_force and sec.mixed_point_count != 0:
                var history = read_mixed_beam_history(
                    force_basic_q,
                    q_offset + force_beam_column3d_fiber_state_count(num_int_pts),
                    5,
                    num_int_pts,
                )
                ref point = fiber_section3d_defs[sec_index].mixed_points[section_no - 1]
                ref section = history.sections[section_no - 1]
                var torsion = force_basic_q[kz_offset + num_int_pts + 5]
                var torsion_value = (
                    torsion / point.torsional_rigidity if want_deformation else torsion
                )
                var response = (
                    section.deformation.copy() if want_deformation else section.stress.copy()
                )
                if point.shear_y > 0.0 or point.shear_z > 0.0:
                    var load = beam3d_section_load_response(
                        element_loads,
                        elem_load_offsets,
                        elem_load_pool,
                        elem_index,
                        load_scale,
                        xi * L,
                        L,
                    )
                    var shear_y = (q1 + q2) / L + load[3]
                    var shear_z = (q3 + q4) / L - load[4]
                    return [
                        response[0],
                        response[1],
                        shear_y / point.shear_y if want_deformation else shear_y,
                        response[2],
                        shear_z / point.shear_z if want_deformation else shear_z,
                        torsion_value,
                    ]
                response.append(torsion_value)
                return response^
            if want_deformation:
                return _expand_torsion_response(
                    sec,
                    elem.type_tag,
                    [
                        force_basic_q[eps0_offset + section_no - 1],
                        force_basic_q[kz_offset + section_no - 1],
                        force_basic_q[ky_offset + section_no - 1],
                        twist,
                    ],
                    True,
                )
            if sec.mixed_fiber:
                var history = read_mixed_beam_history(
                    force_basic_q,
                    q_offset + force_beam_column3d_fiber_state_count(num_int_pts),
                    5,
                    num_int_pts,
                )
                ref stress = history.sections[section_no - 1].stress
                var torsional_rigidity = sec.beam_shear_modulus(elem.type_tag) * sec.J
                if sec.mixed_point_count != 0:
                    torsional_rigidity = (
                        fiber_section3d_defs[sec_index]
                        .mixed_points[section_no - 1]
                        .torsional_rigidity
                    )
                return [stress[0], stress[1], stress[2], torsional_rigidity * twist]
            var load_response = beam3d_section_load_response(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                elem_index,
                load_scale,
                xi * L,
                L,
            )
            return _expand_torsion_response(
                sec,
                elem.type_tag,
                [
                    q0 + load_response[0],
                    (xi - 1.0) * q1 + xi * q2 + load_response[2],
                    (xi - 1.0) * q3 + xi * q4 + load_response[1],
                    sec.beam_shear_modulus(elem.type_tag) * sec.J * twist,
                ],
                False,
            )
        var values = beam_column3d_fiber_section_response(
            node1.x,
            node1.y,
            node1.z,
            node2.x,
            node2.y,
            node2.z,
            u_elem,
            elem.geom_transf,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
            fiber_section3d_defs[sec_index],
            fiber_section3d_cells,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_counts[elem_index],
            elem.integration,
            elem.num_int_pts,
            sec.beam_shear_modulus(elem.type_tag),
            sec.J,
            section_no,
            want_deformation,
        )
        if want_deformation:
            return _expand_torsion_response(sec, elem.type_tag, values^, want_deformation)
        var load_response = beam3d_section_load_response(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            elem_index,
            load_scale,
            _beam_integration_xi_for_section(elem.integration, num_int_pts, section_no - 1)
            * sqrt(
                (node2.x - node1.x) * (node2.x - node1.x)
                + (node2.y - node1.y) * (node2.y - node1.y)
                + (node2.z - node1.z) * (node2.z - node1.z)
            ),
            sqrt(
                (node2.x - node1.x) * (node2.x - node1.x)
                + (node2.y - node1.y) * (node2.y - node1.y)
                + (node2.z - node1.z) * (node2.z - node1.z)
            ),
        )
        values[0] += load_response[0]
        values[1] += load_response[2]
        values[2] -= load_response[1]
        return _expand_torsion_response(sec, elem.type_tag, values^, want_deformation)

    if sec.type != "ElasticSection3d":
        abort(beam_col_type + " requires ElasticSection3d or FiberSection3d")
    var xi = _beam_integration_xi_for_section(elem.integration, num_int_pts, section_no - 1)
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var dz = node2.z - node1.z
    var L = sqrt(dx * dx + dy * dy + dz * dz)
    if L == 0.0:
        abort("zero-length element")

    var shear_y = sec.shear_rigidity_y
    var shear_z = sec.shear_rigidity_z
    var has_shear = shear_y != 0.0 or shear_z != 0.0
    if elem.type_tag == ElementTypeTag.ForceBeamColumn3d and (
        sec.elastic_force
        or sec.mixed_elastic
        or has_shear
        or elem.cbdi.enabled()
        or curvature_interpolation
    ):
        var scratch = ForceBeamColumn3dScratch()
        var stiffness: List[List[Float64]] = []
        var force: List[Float64] = []
        force_beam_column3d_global_tangent_and_internal(
            elem_index,
            node1.x,
            node1.y,
            node1.z,
            node2.x,
            node2.y,
            node2.z,
            u_elem,
            elem.geom_transf,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            sec.E,
            sec.A,
            sec.Iy,
            sec.Iz,
            sec.G,
            sec.J,
            scratch,
            stiffness,
            force,
            shear_y,
            shear_z,
            elem.integration,
            num_int_pts,
            elem.cbdi,
            sec.elastic_force,
            sec.mixed_elastic,
            sec.mixed_geom_nonlinear,
        )
        var q = scratch.mixed_section_force if sec.mixed_elastic else scratch.elastic_basic_force
        var sp = beam3d_section_load_response(
            element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale, xi * L, L
        )
        var axial = q[0] + sp[0]
        var mz = (xi - 1.0) * q[1] + xi * q[2] + sp[2]
        var my = (xi - 1.0) * q[3] + xi * q[4] + sp[1]
        if sec.mixed_geom_nonlinear:
            ref g = scratch.mixed_geometry
            mz += q[0] * mixed_moment_lever(xi, g[0], g[1], g[2])
            my += q[0] * mixed_moment_lever(xi, g[0], g[3], g[4])
        if elem.cbdi.enabled():
            var mz_load: List[Float64] = []
            var my_load: List[Float64] = []
            for i in range(num_int_pts):
                var load = beam3d_section_load_response(
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    elem_index,
                    load_scale,
                    scratch.integration_cache.xis[i] * L,
                    L,
                )
                mz_load.append(load[2])
                my_load.append(load[1])
            mz = (
                sec.E
                * sec.Iz
                * cbdi_elastic_curvature(
                    L,
                    sec.E * sec.Iz,
                    elem.integration,
                    num_int_pts,
                    section_no - 1,
                    q[0],
                    q[1],
                    q[2],
                    mz_load,
                )
            )
            my = (
                sec.E
                * sec.Iy
                * cbdi_elastic_curvature(
                    L,
                    sec.E * sec.Iy,
                    elem.integration,
                    num_int_pts,
                    section_no - 1,
                    q[0],
                    q[3],
                    q[4],
                    my_load,
                )
            )
        var vy = (q[1] + q[2]) / L + sp[3]
        var vz = (q[3] + q[4]) / L + (-sp[4] if sec.elastic_force else sp[4])
        var torsion = q[5]
        if want_deformation:
            axial /= sec.E * sec.A
            mz /= sec.E * sec.Iz
            my /= sec.E * sec.Iy
            torsion /= sec.G * sec.J
            if shear_y != 0.0:
                vy /= shear_y
            if shear_z != 0.0:
                vz /= shear_z
        if sec.base_section >= 0:
            var values: List[_] = [axial, mz, my, torsion]
            if shear_y != 0.0:
                values.append(vy)
            if shear_z != 0.0:
                values.append(vz)
            return values^
        if has_shear:
            return [axial, mz, vy, my, vz, torsion]
        return [axial, mz, my, torsion]

    var rotation = _beam3d_rotation(
        node1.x,
        node1.y,
        node1.z,
        node2.x,
        node2.y,
        node2.z,
        elem.has_geom_vecxz,
        elem.geom_vecxz_1,
        elem.geom_vecxz_2,
        elem.geom_vecxz_3,
    )
    var u_local = _beam3d_transform_u_global_to_local(_beam3d_transform_matrix(rotation), u_elem)

    var eps0 = (-1.0 / L) * u_local[0] + (1.0 / L) * u_local[6]
    var kappa_y = (
        ((-6.0 + 12.0 * xi) / (L * L)) * u_local[2]
        + ((4.0 - 6.0 * xi) / L) * u_local[4]
        + ((6.0 - 12.0 * xi) / (L * L)) * u_local[8]
        + ((2.0 - 6.0 * xi) / L) * u_local[10]
    )
    var kappa_z = (
        ((-6.0 + 12.0 * xi) / (L * L)) * u_local[1]
        + ((-4.0 + 6.0 * xi) / L) * u_local[5]
        + ((6.0 - 12.0 * xi) / (L * L)) * u_local[7]
        + ((-2.0 + 6.0 * xi) / L) * u_local[11]
    )
    var twist = (u_local[9] - u_local[3]) / L
    if has_shear:
        var axial = eps0 if want_deformation else sec.E * sec.A * eps0
        var mz = kappa_z if want_deformation else sec.E * sec.Iz * kappa_z
        var my = -kappa_y if want_deformation else -(sec.E * sec.Iy * kappa_y)
        var torsion = twist if want_deformation else sec.G * sec.J * twist
        if sec.base_section >= 0:
            var values: List[_] = [axial, mz, my, torsion]
            if shear_y != 0.0:
                values.append(0.0)
            if shear_z != 0.0:
                values.append(0.0)
            return values^
        return [axial, mz, 0.0, my, 0.0, torsion]
    if want_deformation:
        return _expand_torsion_response(sec, elem.type_tag, [eps0, kappa_z, -kappa_y, twist], True)
    var load_response = beam3d_section_load_response(
        element_loads,
        elem_load_offsets,
        elem_load_pool,
        elem_index,
        load_scale,
        xi * L,
        L,
    )
    return _expand_torsion_response(
        sec,
        elem.type_tag,
        [
            sec.E * sec.A * eps0 + load_response[0],
            sec.E * sec.Iz * kappa_z + load_response[2],
            -(sec.E * sec.Iy * kappa_y + load_response[1]),
            sec.beam_shear_modulus(elem.type_tag) * sec.J * twist,
        ],
        False,
    )


def _section_response_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    var section_no: Int,
    ndf: Int,
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    var want_deformation: Bool,
    coupled_sections: CoupledSectionCache,
    fiber_material: Int = -1,
    fiber_y: Float64 = 0.0,
    fiber_z: Float64 = 0.0,
    curvature_interpolation: Bool = False,
    var fiber_response: String = "",
    fiber_material_by_tag: List[Int] = [],
    committed_planar_basic: Bool = False,
) raises -> List[Float64]:
    if fiber_response.startswith("sectionX "):
        var words = fiber_response.split(" ")
        ref section = sections_by_id[elem.section]
        section_no = beam_section_at_location(
            elem, section, beam_length(elem, nodes), atof(StringSpan(words[1]))
        )
        if section_no <= 0:
            return []
        var quantity = String(fiber_response[byte = 10 + words[1].byte_length() :])
        if (section.mixed_point_count != 0 or section.hinge_radau.is_defined()) and quantity in [
            "section force",
            "section deformation",
        ]:
            # Integrated sections store each station's force and deformation separately.
            want_deformation = quantity == "section deformation"
            fiber_response = ""
        else:
            fiber_response = quantity^
    if section_no == 0 and fiber_response:
        var point_displacements = fiber_response.startswith("sectionDisplacements")
        if point_displacements and not len(elem.beam_section_tags):
            return []
        if point_displacements and elem.geom_tag == GeomTransfTag.Corotational:
            return List[Float64](length=3 * elem.num_int_pts, fill=0.0)
        var values: List[Float64] = []
        var curvature_z: List[Float64] = []
        var curvature_y: List[Float64] = []
        var spatial = elem.type_tag == ElementTypeTag.ForceBeamColumn3d
        var reordered_shear = False
        if point_displacements and spatial:
            ref section = sections_by_id[elem.section]
            reordered_shear = not section.nd_fiber and section.base_section < 0
        for point in range(1, elem.num_int_pts + 1):
            var section_values = _section_response_for_recorder(
                elem_index,
                elem,
                point,
                ndf,
                u,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                nodes,
                sections_by_id,
                fiber_section_defs,
                fiber_section_cells,
                fiber_section_index_by_id,
                fiber_section3d_defs,
                fiber_section3d_cells,
                fiber_section3d_index_by_id,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                force_basic_offsets,
                force_basic_counts,
                force_basic_q,
                want_deformation,
                coupled_sections,
                fiber_material,
                fiber_y,
                fiber_z,
                curvature_interpolation or point_displacements,
                String("") if point_displacements else fiber_response,
                fiber_material_by_tag,
                committed_planar_basic,
            )
            if point_displacements:
                var y_index = 3 if reordered_shear and len(section_values) == 6 else 2
                curvature_z.append(section_values[1] if len(section_values) > 1 else 0.0)
                curvature_y.append(
                    section_values[y_index] if spatial and len(section_values) > y_index else 0.0
                )
            else:
                for value in section_values:
                    values.append(value)
        if point_displacements:
            var node_i: List[Float64] = []
            var node_j: List[Float64] = []
            for axis in range(3 if spatial else 2):
                node_i.append(u[_elem_dof(elem, axis)])
                node_j.append(u[_elem_dof(elem, ndf + axis)])
            return beam_section_displacements(
                elem,
                nodes[elem.node_index_1],
                nodes[elem.node_index_2],
                sections_by_id[elem.section],
                node_i,
                node_j,
                curvature_z,
                curvature_y,
                fiber_response == "sectionDisplacements local",
            )
        return values^
    var requested_fiber: Optional[Int] = None
    if fiber_response.startswith("index "):
        var words = fiber_response.split(" ")
        var index = Int(atof(StringSpan(words[1])))
        if index < 0:
            return []
        requested_fiber = index
        var quantity = String(words[2])
        fiber_response = quantity^
    if (fiber_material >= 0 or fiber_response) and elem.type_tag in [
        ElementTypeTag.ForceBeamColumn3d,
        ElementTypeTag.DispBeamColumn3d,
    ]:
        if (
            elem.section < 0
            or elem.section >= len(fiber_section3d_index_by_id)
            or fiber_section3d_index_by_id[elem.section] < 0
            or section_no < 1
            or section_no > elem.num_int_pts
        ):
            return []
        var section_index = fiber_section3d_index_by_id[elem.section]
        ref section = fiber_section3d_defs[section_index]
        if section.fiber_count <= 0 or section.nd_section or section.mixed:
            return []
        var local_offset = elem_uniaxial_offsets[elem_index] - section.runtime_state_offset_base
        var point = section_no - 1
        var instance = local_offset // section.fiber_count + point
        var deformation = _beam_column3d_section_response(
            elem_index,
            elem,
            section_no,
            ndf,
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            nodes,
            sections_by_id,
            fiber_section3d_defs,
            fiber_section3d_cells,
            fiber_section3d_index_by_id,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            True,
        )
        if fiber_response.startswith("section "):
            var name = String(fiber_response[byte=8:])
            if name == "deformation":
                return deformation^
            if name in ["force", "forceAndDeformation"]:
                var force = _beam_column3d_section_response(
                    elem_index,
                    elem,
                    section_no,
                    ndf,
                    u,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    load_scale,
                    nodes,
                    sections_by_id,
                    fiber_section3d_defs,
                    fiber_section3d_cells,
                    fiber_section3d_index_by_id,
                    uniaxial_defs,
                    uniaxial_states,
                    elem_uniaxial_offsets,
                    elem_uniaxial_counts,
                    elem_uniaxial_state_ids,
                    force_basic_offsets,
                    force_basic_counts,
                    force_basic_q,
                    False,
                )
                if name == "force":
                    return force^
                for value in force:
                    deformation.append(value)
                return deformation^
            ref current = fiber_section3d_defs[section_index]
            if name in ["stiffness", "flexibility"]:
                ref sec = sections_by_id[elem.section]
                var tangent = spatial_fiber_section_tangent(
                    current,
                    fiber_section3d_cells,
                    uniaxial_defs,
                    instance,
                    deformation,
                    sec.beam_shear_modulus(elem.type_tag) * sec.J,
                )
                return section_matrix_values(tangent, 4, name == "flexibility")
            return spatial_fiber_section_data(
                current,
                fiber_section3d_cells,
                uniaxial_defs,
                instance,
                deformation,
                fiber_material_by_tag,
                name,
            )
        return fiber_section3d_stress_strain(
            fiber_section3d_defs[section_index],
            fiber_section3d_cells,
            uniaxial_defs,
            instance,
            fiber_material,
            fiber_y,
            fiber_z,
            deformation[0],
            deformation[2],
            deformation[1],
            fiber_response,
            requested_fiber,
        )
    if fiber_material >= 0 or fiber_response:
        if (
            elem.type_tag not in [ElementTypeTag.ForceBeamColumn2d, ElementTypeTag.DispBeamColumn2d]
            or elem.section < 0
        ):
            return []
        ref section = sections_by_id[elem.section]
        if (
            section.type != "FiberSection2d"
            or section.nd_fiber
            or section.hinge_radau.is_defined()
            or section.mixed_point_count != 0
        ):
            return []
        var ip = section_no - 1
        if ip < 0 or ip >= elem.num_int_pts:
            return []
        var deformation: List[Float64]
        if elem.type_tag == ElementTypeTag.DispBeamColumn2d:
            deformation = _disp_beam_column2d_section_response(
                elem_index,
                elem,
                section_no,
                ndf,
                u,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                nodes,
                sections_by_id,
                fiber_section_defs,
                fiber_section_cells,
                fiber_section_index_by_id,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                True,
            )
        else:
            var offset = force_basic_offsets[elem_index] + 3 + ip
            deformation = [force_basic_q[offset], force_basic_q[offset + elem.num_int_pts]]
        ref definition = fiber_section_defs[fiber_section_index_by_id[elem.section]]
        var state_offset = elem_uniaxial_offsets[elem_index] + ip * definition.fiber_count
        if fiber_response.startswith("section "):
            var name = String(fiber_response[byte=8:])
            if name == "deformation":
                return deformation^
            if name in ["force", "forceAndDeformation"]:
                var force = fiber_section2d_trial_resultants(
                    definition, state_offset, deformation[0], deformation[1]
                )
                if name == "force":
                    return force^
                return [deformation[0], deformation[1], force[0], force[1]]
            if name in ["stiffness", "flexibility"]:
                var response = planar_fiber_section_tangent(
                    definition, fiber_section_cells, state_offset, deformation, uniaxial_defs
                )
                var tangent = SectionMatrix(fill=0.0)
                tangent[0] = response.k11
                tangent[1] = response.k12
                tangent[6] = response.k12
                tangent[7] = response.k22
                return section_matrix_values(tangent, 2, name == "flexibility")
            return planar_fiber_section_data(
                definition,
                fiber_section_cells,
                state_offset,
                deformation,
                uniaxial_defs,
                fiber_material_by_tag,
                name,
            )
        return fiber_section2d_fiber_stress_strain(
            definition,
            fiber_section_cells,
            state_offset,
            deformation[0],
            deformation[1],
            fiber_y,
            fiber_material,
            uniaxial_defs,
            fiber_response,
            requested_fiber,
        )
    if coupled_sections.contains(elem_index):
        if section_no != 1:
            abort("zeroLengthSection has one section")
        return coupled_sections.record(elem_index, want_deformation)
    if elem.section >= 0 and sections_by_id[elem.section].nd_fiber:
        if section_no < 1 or section_no > elem.num_int_pts:
            abort("NDFiber section recorder index out of range")
        if ndf == 3:
            return nd_section_record(
                fiber_section_defs[fiber_section_index_by_id[elem.section]].nd_section.value(),
                elem_uniaxial_offsets[elem_index],
                section_no - 1,
                want_deformation,
            )
        return nd_section_record(
            fiber_section3d_defs[fiber_section3d_index_by_id[elem.section]].nd_section.value(),
            elem_uniaxial_offsets[elem_index],
            section_no - 1,
            want_deformation,
        )
    if elem.type_tag == ElementTypeTag.ForceBeamColumn2d:
        return _force_beam_column2d_section_response(
            elem_index,
            elem,
            section_no,
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            nodes,
            sections_by_id,
            fiber_section_defs,
            fiber_section_cells,
            fiber_section_index_by_id,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            want_deformation,
            committed_planar_basic,
        )
    if elem.type_tag == ElementTypeTag.DispBeamColumn2d:
        return _disp_beam_column2d_section_response(
            elem_index,
            elem,
            section_no,
            ndf,
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            nodes,
            sections_by_id,
            fiber_section_defs,
            fiber_section_cells,
            fiber_section_index_by_id,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            want_deformation,
        )
    if (
        elem.type_tag == ElementTypeTag.ForceBeamColumn3d
        or elem.type_tag == ElementTypeTag.DispBeamColumn3d
    ):
        return _beam_column3d_section_response(
            elem_index,
            elem,
            section_no,
            ndf,
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            nodes,
            sections_by_id,
            fiber_section3d_defs,
            fiber_section3d_cells,
            fiber_section3d_index_by_id,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            want_deformation,
            curvature_interpolation,
        )
    abort("section recorder supports forceBeamColumn2d/3d or dispBeamColumn2d/3d only")


def _element_force_global_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    ndf: Int,
    u: List[Float64],
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut surface: SurfaceAssemblyCache,
    layered_shell_sections: List[LayeredShellSectionDef],
    mut frame3d: Frame3dAssemblyScratch,
) raises -> List[Float64]:
    var empty_element_loads: List[ElementLoadInput] = []
    var empty_elem_load_offsets: List[Int] = []
    var empty_elem_load_pool: List[Int] = []
    return _element_force_global_for_recorder(
        elem_index,
        elem,
        ndf,
        u,
        empty_element_loads,
        empty_elem_load_offsets,
        empty_elem_load_pool,
        0.0,
        nodes,
        sections_by_id,
        fiber_section_defs,
        fiber_section_cells,
        fiber_section_index_by_id,
        fiber_section3d_defs,
        fiber_section3d_cells,
        fiber_section3d_index_by_id,
        uniaxial_defs,
        uniaxial_state_defs,
        uniaxial_states,
        elem_uniaxial_offsets,
        elem_uniaxial_counts,
        elem_uniaxial_state_ids,
        force_basic_offsets,
        force_basic_counts,
        force_basic_q,
        surface,
        layered_shell_sections,
        frame3d,
    )


def _element_force_global_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    ndf: Int,
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut surface: SurfaceAssemblyCache,
    layered_shell_sections: List[LayeredShellSectionDef],
    mut frame3d: Frame3dAssemblyScratch,
    velocity: List[Float64] = List[Float64](),
    use_bilin_trial: Bool = False,
) raises -> List[Float64]:
    if elem.type_tag == ElementTypeTag.QuadBeamEmbedContact:
        return surface.quad_beam_contacts[surface.quad_beam_contact_index[elem_index]].response(
            "global"
        )
    if elem.masonry_panel:
        return elem.masonry_panel.value().record(
            "global",
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            uniaxial_states,
        )
    if elem.lehigh_joint:
        return elem.lehigh_joint.value().record(
            "globalForces",
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            uniaxial_states,
        )
    if elem.component_stiffness:
        return component_record(
            elem_index,
            elem,
            nodes,
            u,
            uniaxial_states,
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            "globalForce",
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
        )
    if elem.py_macro:
        # The pinned factory requests response ID 3, which returns the allocated scalar unchanged.
        return [0.0]
    if len(elem.n4_biaxial) != 0:
        var result = n4_biaxial_response(
            elem,
            u,
            velocity,
            0.0,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[elem_index],
            False,
            update_materials=False,
        )
        var force = result[0].copy()
        add_frame_recorded_excitation(surface.frame_masses, elem_index, force)
        return force^
    if elem.spring_count > 0:
        var result = multiple_spring_response(
            elem,
            nodes,
            u,
            velocity,
            0.0,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[elem_index],
            update_materials=False,
        )
        return result.global_force.copy()
    if elem.acoustic_matrices:
        var force: List[Float64] = []
        elem.acoustic_matrices.value().assemble_force(_elem_dof_map(elem), u, force)
        add_frame_recorded_excitation(surface.frame_masses, elem_index, force)
        return force^
    if surface.coupled_sections.contains(elem_index):
        ref entry = surface.coupled_sections.elements[
            surface.coupled_sections.index_by_element[elem_index]
        ]
        return entry.evaluate(u, False).force.copy()
    if elem.type == "twoNodeLinkSection":
        var dimension = 1 if ndf == 1 else (3 if nodes[elem.node_index_1].has_z or ndf == 6 else 2)
        var result = section_link_response(
            elem,
            sections_by_id[elem.section],
            nodes,
            dimension,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_counts[elem_index],
            fiber_section_index_by_id,
            fiber_section_defs,
            fiber_section3d_index_by_id,
            fiber_section3d_defs,
        )
        if elem.link_reduced_1d:
            return [result.global_force[0], result.global_force[2]]
        return result.global_force.copy()
    if elem.type_tag == ElementTypeTag.BeamContact3D:
        ref contact = surface.beam_contacts_3d[surface.beam_contact_3d_index[elem_index]]
        var force: List[Float64] = []
        for i in range(elem.dof_count):
            force.append(contact.last_force[i])
        return force^
    if elem.type == "BeamContact2Dp":
        ref contact = surface.contacts[surface.contact_index[elem_index]]
        var force: List[Float64] = []
        for i in range(elem.dof_count):
            force.append(contact.last_force[i])
        return force^
    if elem.type_tag == ElementTypeTag.ZeroLengthSection:
        var dofs = elem.dof_count // 2
        var delta = List[Float64](capacity=dofs)
        for i in range(dofs):
            delta.append(u[_elem_dof(elem, dofs + i)] - u[_elem_dof(elem, i)])
        ref section = sections_by_id[elem.section]
        var offset = elem_uniaxial_offsets[elem_index]
        var count = elem_uniaxial_counts[elem_index]
        var force: List[Float64] = []
        if dofs == 6:
            force.resize(6, 0.0)
            var tangent: List[Float64] = []
            tangent.resize(36, 0.0)
            eval_zero_length_section3d(
                section,
                elem.section,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                offset,
                count,
                fiber_section3d_index_by_id,
                fiber_section3d_defs,
                delta[0],
                delta[1],
                delta[2],
                delta[3],
                delta[4],
                delta[5],
                force,
                tangent,
            )
        else:
            var result = eval_zero_length_section2d(
                section,
                elem.section,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                offset,
                count,
                fiber_section_index_by_id,
                fiber_section_defs,
                delta[0],
                delta[1],
                delta[2],
            )
            force = [result[0], result[1], result[2]]
        var global_force = List[Float64](capacity=2 * dofs)
        for i in range(dofs):
            global_force.append(-force[i])
        for i in range(dofs):
            global_force.append(force[i])
        return global_force^
    if elem.type_tag == ElementTypeTag.PML:
        return surface.pml_elements[surface.pml_index[elem_index]].force(u, _elem_dof_map(elem), 0)
    if elem.type_tag == ElementTypeTag.ASDAbsorbingBoundary:
        ref entry = surface.asd_boundaries[surface.asd_boundary_index[elem_index]]
        var displacement = BoundaryVector(fill=0.0)
        for i in range(entry.dofs):
            displacement[i] = u[_elem_dof(elem, entry.input_dof(i))]
        var force = entry.resisting_force(displacement)
        var response: List[Float64] = []
        response.resize(entry.dofs, 0.0)
        for i in range(entry.dofs):
            response[entry.input_dof(i)] = force[i]
        return response^
    if elem.type_tag == ElementTypeTag.LysmerTriangle:
        var displacement = LysmerTriangleVector(fill=0.0)
        for i in range(9):
            displacement[i] = u[_elem_dof(elem, i)]
        return surface.lysmer_triangles[surface.lysmer_triangle_index[elem_index]].record(
            displacement
        )
    if elem.type_tag == ElementTypeTag.ASDEmbeddedNode or elem.type_tag == ElementTypeTag.Tri31:
        ref stiffness = surface.penalty_matrices[surface.penalty_matrix_index[elem_index]]
        var size = elem.dof_count
        var force = List[Float64](capacity=size)
        for i in range(size):
            var total = 0.0
            for j in range(size):
                total += stiffness[i * size + j] * u[_elem_dof(elem, j)]
            force.append(total)
        return force^
    if elem.type_tag == ElementTypeTag.PileToe3D:
        ref stiffness = surface.penalty_matrices[surface.penalty_matrix_index[elem_index]]
        var reaction = List[Float64](capacity=6)
        for i in range(6):
            reaction.append(-stiffness[i * 6 + i] * u[_elem_dof(elem, i)])
        return reaction^
    if elem.type_tag == ElementTypeTag.ZeroLengthContactASDimplex:
        return surface.committed_asd_contact_force(elem_index)
    if (
        elem.type_tag == ElementTypeTag.ZeroLengthContactNTS2D
        or elem.type_tag == ElementTypeTag.ZeroLengthInterface2D
    ):
        var scratch: List[Float64] = []
        return surface.evaluate_segment_contact(elem_index, u, False, scratch)
    if (
        elem.type_tag == ElementTypeTag.ZeroLengthContact2D
        or elem.type_tag == ElementTypeTag.ZeroLengthContact3D
    ):
        var scratch: List[Float64] = []
        var local_force = surface.evaluate_zero_length_contact(elem_index, u, False, scratch)
        var force = List[Float64](capacity=elem.dof_count)
        for i in range(elem.dof_count):
            force.append(local_force[i])
        return force^
    if elem.type == "quadWithSensitivity" and elem.type_tag == ElementTypeTag.FourNodeQuad:
        var local = QuadVector(fill=0.0)
        for i in range(8):
            local[i] = u[_elem_dof(elem, i)]
        var matrix = QuadMatrix(fill=0.0)
        var force = QuadVector(fill=0.0)
        surface.quads[surface.quad_index[elem_index]].evaluate(
            surface.pimy_definitions,
            surface.pdmy_definitions,
            local,
            False,
            force,
            matrix,
        )
        var values: List[Float64] = []
        for i in range(8):
            values.append(force[i])
        return values^
    if elem.type_tag == ElementTypeTag.Continuum:
        return surface.continuum.resisting_force(elem_index, u)
    if elem.type_tag == ElementTypeTag.Shell and elem.type == "shell":
        return surface.shell.record_mitc4(
            elem_index,
            elem,
            nodes,
            sections_by_id,
            layered_shell_sections,
            uniaxial_defs,
            uniaxial_states,
            u,
            force=True,
        )
    if elem.type_tag == ElementTypeTag.Shell:
        return record_shell_resisting_force(
            elem_index,
            elem,
            surface.shell,
            layered_shell_sections,
            uniaxial_defs,
            uniaxial_states,
            u,
        )
    if elem.type_tag == ElementTypeTag.ElasticBeamColumn2d:
        var force = _beam2d_element_force_global(
            elem_index,
            elem,
            nodes,
            sections_by_id,
            ndf,
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
        )
        if not sections_by_id[elem.section].bending_z:
            add_frame_recorded_excitation(surface.frame_masses, elem_index, force)
        return force^
    if (
        elem.type_tag == ElementTypeTag.ElasticBeamColumn3d
        and elem.geom_tag == GeomTransfTag.Corotational
        and not sections_by_id[elem.section].timoshenko
    ):
        return _corotational_elastic_beam3d_force(
            elem_index,
            elem,
            nodes,
            sections_by_id[elem.section],
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            frame3d.main,
            False,
        )
    if (
        elem.type_tag == ElementTypeTag.ElasticBeamColumn3d
        or elem.type_tag == ElementTypeTag.ForceBeamColumn3d
        or elem.type_tag == ElementTypeTag.DispBeamColumn3d
    ):
        var force = _beam_column3d_element_force_global(
            elem_index,
            elem,
            nodes,
            sections_by_id,
            ndf,
            u,
            fiber_section3d_defs,
            fiber_section3d_cells,
            fiber_section3d_index_by_id,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
        )
        if elem.type_tag == ElementTypeTag.ElasticBeamColumn3d:
            add_frame_recorded_excitation(surface.frame_masses, elem_index, force)
        return force^
    if elem.type_tag == ElementTypeTag.ForceBeamColumn2d:
        return _force_beam_column2d_element_force_global(
            elem_index,
            elem,
            nodes,
            sections_by_id,
            ndf,
            u,
            fiber_section_defs,
            fiber_section_cells,
            fiber_section_index_by_id,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
        )
    if elem.type_tag == ElementTypeTag.DispBeamColumn2d:
        return _disp_beam_column2d_element_force_global(
            elem_index,
            elem,
            nodes,
            sections_by_id,
            ndf,
            u,
            fiber_section_defs,
            fiber_section_cells,
            fiber_section_index_by_id,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
        )
    if elem.type_tag == ElementTypeTag.Truss:
        return _truss_element_force_global(
            elem_index,
            elem,
            nodes,
            ndf,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            velocity=velocity,
        )
    if elem.type_tag == ElementTypeTag.Bearing:
        var id = elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index]]
        ref history = uniaxial_states[id].bearing_history[0]
        return bearing_force_for_recorder(elem, nodes, ndf, u, history, False)
    if elem.type_tag == ElementTypeTag.CatenaryCable:
        return _catenary_response(
            elem_index,
            elem,
            nodes,
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
        ).force()
    if elem.type_tag == ElementTypeTag.SFIMVLEM:
        return sfi_mvlem_recorded_force(
            elem.wall,
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            uniaxial_states,
        )
    if elem.type_tag == ElementTypeTag.SFIMVLEM3D:
        return sfi_mvlem_3d_recorded_force(
            elem.wall3d[0],
            elem.wall,
            _gather_element_u(_elem_dof_map(elem), u),
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            uniaxial_states,
            elem.dof_count,
        )
    if elem.type_tag == ElementTypeTag.MVLEM3D:
        var response = mvlem_3d_response(
            elem.wall3d[0],
            elem.wall,
            _gather_element_u(_elem_dof_map(elem), u),
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            uniaxial_state_defs,
            uniaxial_defs,
            uniaxial_states,
            False,
            False,
            False,
            update_materials=False,
        )
        return response.force.copy()
    if elem.type_tag == ElementTypeTag.MVLEM:
        var response = mvlem_response(
            elem.wall,
            _gather_element_u(_elem_dof_map(elem), u),
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            uniaxial_state_defs,
            uniaxial_defs,
            uniaxial_states,
            form_tangent=False,
        )
        var force = List[Float64](capacity=6)
        for i in range(6):
            force.append(response.force[i])
        return force^
    var elem_ndm = 2
    if ndf >= 6 or nodes[elem.node_index_1].has_z or nodes[elem.node_index_2].has_z:
        elem_ndm = 3
    if elem.type_tag == ElementTypeTag.ZeroLength:
        return _zero_length_element_force_global(
            elem_index,
            elem,
            nodes,
            ndf,
            elem_ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            velocity=velocity,
            use_bilin_trial=use_bilin_trial,
        )
    if elem.type_tag == ElementTypeTag.TwoNodeLink:
        return _two_node_link_element_force_global(
            elem_index,
            elem,
            nodes,
            ndf,
            elem_ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            velocity=velocity,
        )
    abort(
        "element_force recorder supports truss, zeroLength, twoNodeLink, "
        "elasticBeamColumn2d/3d, forceBeamColumn2d/3d, or dispBeamColumn2d/3d only"
    )


def component_record(
    elem_index: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    u: List[Float64],
    states: List[UniMaterialState],
    offset: Int,
    state_ids: List[Int],
    response: String,
    loads: List[ElementLoadInput] = [],
    load_offsets: List[Int] = [],
    load_pool: List[Int] = [],
    load_scale: Float64 = 1.0,
) -> List[Float64]:
    var axes = component_element_kinematics(elem, nodes, u)
    var length = axes.length
    ref first = states[state_ids[offset]]
    ref second = states[state_ids[offset + 1]]
    if response == "hingeDefoAndForce":
        return [first.eps_t, first.sig_t, second.eps_t, second.sig_t]
    if response == "hingeTangent":
        return [first.tangent_t, second.tangent_t]
    if response == "basicStiffness":
        var ea, ei = elem.component_stiffness.value()
        var tangent = component_tangent(first.tangent_t, second.tangent_t, 2.0 * ei / length)
        return [ea / length, 0.0, 0.0, 0.0, tangent[0], tangent[2], 0.0, tangent[2], tangent[1]]
    if response == "deformation":
        return [axes.basic[0], axes.basic[1], axes.basic[2]]
    var q = first.component[2]
    if response == "basicForce":
        return [q[0], q[1], q[2]]
    var p0 = beam2d_basic_fixed_end_and_reactions(
        loads, load_offsets, load_pool, elem_index, load_scale, length
    )
    if response == "globalForce":
        return axes.global_force(
            q,
            ComponentBasic(p0[3], p0[4], p0[5], 0.0),
            elem.component_offsets,
            elem.geom_tag == GeomTransfTag.PDelta,
        )
    var shear = (q[1] + q[2]) / length
    return [-q[0] + p0[3], shear + p0[4], q[1], q[0], -shear + p0[5], q[2]]


def _planar_integrated_beam_record(
    elem_index: Int,
    elem: ElementInput,
    ndf: Int,
    u: List[Float64],
    nodes: List[NodeInput],
    sec: SectionInput,
    mut fiber_sections: List[FiberSection2dDef],
    fiber_section_index_by_id: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    loads: List[ElementLoadInput],
    load_offsets: List[Int],
    load_pool: List[Int],
    response: String,
) raises -> List[Float64]:
    ref i = nodes[elem.node_index_1]
    ref j = nodes[elem.node_index_2]
    var dx = j.x - i.x
    var dy = j.y - i.y
    var length = sqrt(dx * dx + dy * dy)
    var xi: List[Float64] = []
    var weights: List[Float64] = []
    beam_integration_rule(elem.integration, elem.num_int_pts, xi, weights)
    if response == "integrationPoints" or response == "integrationWeights":
        var values = xi^ if response == "integrationPoints" else weights^
        for k in range(len(values)):
            values[k] *= length
        return values^
    var v = _beam2d_deformation_for_recorder(elem, nodes, ndf, u)
    var deformation: SectionVector = [v[0], v[1], v[2], 0.0, 0.0, 0.0]
    var result = planar_integrated_elastic_basic(
        length,
        xi,
        weights,
        sec.E * sec.A,
        sec.E * sec.I,
        sec.shear_rigidity_y,
        deformation,
        sec.integrated_nonlinear,
    ) if sec.type == "ElasticSection2d" else planar_integrated_fiber_basic(
        fiber_sections[fiber_section_index_by_id[elem.section]],
        uniaxial_states,
        elem_uniaxial_offsets[elem_index],
        length,
        xi,
        weights,
        deformation,
        geometric=sec.integrated_nonlinear,
    )
    if response == "basicStiffness":
        var values: List[Float64] = []
        for row in range(3):
            for col in range(3):
                values.append(result.tangent[6 * row + col])
        return values^
    var fixed = beam2d_basic_fixed_end_and_reactions(
        loads, load_offsets, load_pool, elem_index, 1.0, length
    )
    var q: List[Float64] = [
        result.force[0] + fixed[0],
        result.force[1] + fixed[1],
        result.force[2] + fixed[2],
    ]
    if response in ["basicForce", "basicForces"]:
        return q^
    if response in ["plasticRotation", "plasticDeformation"]:
        # The source includes fixed-end force in the elastic-displacement solve.
        var zero = SectionVector(fill=0.0)
        if sec.type == "ElasticSection2d" and sec.integrated_nonlinear:
            result = planar_integrated_elastic_basic(
                length, xi, weights, sec.E * sec.A, sec.E * sec.I, 0.0, zero
            )
        elif sec.type != "ElasticSection2d":
            result = planar_integrated_fiber_basic(
                fiber_sections[fiber_section_index_by_id[elem.section]],
                uniaxial_states,
                elem_uniaxial_offsets[elem_index],
                length,
                xi,
                weights,
                zero,
                initial=True,
                geometric=sec.integrated_nonlinear,
            )
        var matrix: List[List[Float64]] = []
        for row in range(3):
            matrix.append(
                [result.tangent[6 * row], result.tangent[6 * row + 1], result.tangent[6 * row + 2]]
            )
        var elastic = gaussian_elimination(matrix, q)
        return [v[0] - elastic[0], v[1] - elastic[1], v[2] - elastic[2]]
    var shear = (q[1] + q[2]) / length
    return [-q[0] + fixed[3], shear + fixed[4], q[1], q[0], -shear + fixed[5], q[2]]


def zero_length_section_values(
    model: AssemblyModel,
    mut assembly: AssemblyState,
    elem_index: Int,
    name: String,
    u: List[Float64],
) raises -> List[Float64]:
    ref elem = model.typed_elements[elem_index]
    ref section = model.typed_sections_by_id[elem.section]
    var axes = link_orientation_matrix(
        model.ndm,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        False,
    )
    if name in ["xaxis", "yaxis", "zaxis"]:
        var i = 0 if name == "xaxis" else (1 if name == "yaxis" else 2)
        return [axes[i][0], axes[i][1], axes[i][2]]

    var dirs = section_link_directions(section, model.ndm)
    ref coupled = assembly.shell_cache.coupled_sections
    if name == "code":
        if section.elliptical:
            ref definition = section.elliptical.value()
            var codes = [2.0, 3.0, 5.0, 6.0, 4.0, 1.0]
            return [codes[definition.code_1], codes[definition.code_2]]
        if section.hinge:
            return [2.0, 4.0, 1.0, 3.0, 5.0, 6.0]
        if section.orbison:
            return [2.0, 1.0]
        if section.iso2spring or section.soil_footing:
            return [2.0, 3.0, 1.0]
        var by_direction: List[Float64] = [2.0, 3.0, 1.0] if model.ndm == 2 else [
            2.0,
            3.0,
            5.0,
            6.0,
            4.0,
            1.0,
        ]
        var values: List[Float64] = []
        for direction in dirs:
            values.append(by_direction[direction - 1])
        return values^

    var deformation: List[Float64] = []
    var force: List[Float64] = []
    var matrix = SectionMatrix(fill=0.0)
    if coupled.contains(elem_index):
        ref entry = coupled.elements[coupled.index_by_element[elem_index]]
        _ = entry.evaluate(u, False)
        if name == "section deformation":
            return entry.record(True)
        for i in range(entry.order):
            force.append(entry.response.force[i])
            deformation.append(entry.deformation[i])
        matrix = entry.response.tangent.copy()
    else:
        var ndf = model.ndf
        var delta = List[Float64](length=ndf, fill=0.0)
        for i in range(ndf):
            var start = 3 if i >= 3 else 0
            if ndf == 3 and i == 2:
                delta[i] = axes[2][2] * (u[_elem_dof(elem, ndf + i)] - u[_elem_dof(elem, i)])
            else:
                for j in range(model.ndm):
                    delta[i] += axes[i % 3][j] * (
                        u[_elem_dof(elem, ndf + start + j)] - u[_elem_dof(elem, start + j)]
                    )
        var local_force = List[Float64](length=ndf, fill=0.0)
        var local_tangent = List[Float64](length=36, fill=0.0)
        var offset = model.elem_uniaxial_offsets[elem_index]
        var count = model.elem_uniaxial_counts[elem_index]
        if ndf == 6:
            eval_zero_length_section3d(
                section,
                elem.section,
                model.uniaxial_defs,
                model.uniaxial_state_defs,
                assembly.uniaxial_states,
                model.elem_uniaxial_state_ids,
                offset,
                count,
                model.fiber_section3d_index_by_id,
                assembly.fiber_section3d_defs,
                delta[0],
                delta[1],
                delta[2],
                delta[3],
                delta[4],
                delta[5],
                local_force,
                local_tangent,
            )
        else:
            var response = eval_zero_length_section2d(
                section,
                elem.section,
                model.uniaxial_defs,
                model.uniaxial_state_defs,
                assembly.uniaxial_states,
                model.elem_uniaxial_state_ids,
                offset,
                count,
                model.fiber_section_index_by_id,
                assembly.fiber_section_defs,
                delta[0],
                delta[1],
                delta[2],
            )
            local_force = [response[0], response[1], response[2]]
            local_tangent[0] = response[3]
            local_tangent[2] = response[4]
            local_tangent[12] = response[4]
            local_tangent[14] = response[5]
            local_tangent[7] = response[6]
        for i in range(len(dirs)):
            var row = dirs[i] - 1
            force.append(local_force[row])
            deformation.append(delta[row])
            for j in range(len(dirs)):
                matrix[6 * i + j] = local_tangent[6 * row + dirs[j] - 1]

    if name == "force":
        return force^
    if name in ["deformation", "section deformation"]:
        return deformation^
    if name == "forceAndDeformation":
        for value in force:
            deformation.append(value)
        return deformation^
    if name == "flexibility":
        var flexibility = SectionMatrix(fill=0.0)
        if not invert_section_matrix(matrix, len(force), flexibility):
            return []
        return flatten_beam_matrix(flexibility, len(force))
    return flatten_beam_matrix(matrix, len(force))


def two_node_link_kinematic_values(
    model: AssemblyModel,
    mut assembly: AssemblyState,
    index: Int,
    u: List[Float64],
    v: List[Float64],
    name: String,
) raises -> List[Float64]:
    ref elem = model.typed_elements[index]
    var ndf = elem.dof_count // 2
    var local = name == "twoNodeLink localDisplacement"
    var deformation = _two_node_link_deformation_for_recorder(
        elem,
        model.typed_nodes,
        ndf,
        model.ndm,
        u,
        local=local,
    )
    if not local:
        var force = _two_node_link_basic_force_for_recorder(
            index,
            elem,
            model.typed_nodes,
            ndf,
            model.ndm,
            u,
            model.uniaxial_defs,
            model.uniaxial_state_defs,
            assembly.uniaxial_states,
            model.elem_uniaxial_offsets,
            model.elem_uniaxial_counts,
            model.elem_uniaxial_state_ids,
            velocity=v,
        )
        for value in force:
            deformation.append(value)
    return deformation^


def zero_length_metadata_response(
    elem: ElementInput, nodes: List[NodeInput], material_tags: List[Int], name: String
) -> List[Float64]:
    if elem.type not in ["zeroLength", "twoNodeLink"]:
        return []
    if name == "directions":
        var values: List[Float64] = []
        for i in range(elem.material_count):
            values.append(Float64(_elem_dir(elem, i)))
        return values^
    if name == "materials":
        var tags = [
            elem.material_1,
            elem.material_2,
            elem.material_3,
            elem.material_4,
            elem.material_5,
            elem.material_6,
        ]
        var values: List[Float64] = []
        for i in range(elem.material_count):
            values.append(Float64(material_tags[tags[i]]))
        return values^
    ref a = nodes[elem.node_index_1]
    ref b = nodes[elem.node_index_2]
    var axes = link_orientation_matrix(
        a.coordinate_count,
        a.x,
        a.y,
        a.z,
        b.x,
        b.y,
        b.z,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        elem.type == "twoNodeLink",
    )
    var row = 0 if name == "xaxis" else (1 if name == "yaxis" else 2)
    return [axes[row][0], axes[row][1], axes[row][2]]


def _element_local_force_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    ndf: Int,
    u: List[Float64],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    nodes: List[NodeInput],
    sections_by_id: List[SectionInput],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut frame3d: Frame3dAssemblyScratch,
    surface: SurfaceAssemblyCache,
    response: String = "",
    velocity: List[Float64] = List[Float64](),
) raises -> List[Float64]:
    if response == "beamLocal energy":
        var energy = 0.0
        var offset = elem_uniaxial_offsets[elem_index]
        var weights = beam_geometry_values(
            elem, nodes, sections_by_id, u, "beamGeometry integrationWeights"
        )
        ref section = sections_by_id[elem.section]
        if section.type == "FiberSection2d":
            ref definition = fiber_section_defs[fiber_section_index_by_id[elem.section]]
            if definition.fiber_count > 0 and (
                len(definition.runtime_work) or len(definition.fallback_nonlinear_indices)
            ):
                var instance = (
                    offset - definition.runtime_state_offset_base
                ) // definition.fiber_count
                for i in range(len(weights)):
                    var work = definition.runtime_work[instance + i] if len(
                        definition.runtime_work
                    ) else 0.0
                    work += planar_fallback_section_energy(definition, instance + i, uniaxial_defs)
                    energy += weights[i] * work
        elif section.type == "FiberSection3d":
            ref definition = fiber_section3d_defs[fiber_section3d_index_by_id[elem.section]]
            if definition.fiber_count > 0 and (
                len(definition.runtime_work) or len(definition.fallback_flat_indices)
            ):
                var instance = (
                    offset - definition.runtime_state_offset_base
                ) // definition.fiber_count
                for i in range(len(weights)):
                    var work = definition.runtime_work[instance + i] if len(
                        definition.runtime_work
                    ) else 0.0
                    work += spatial_fallback_section_energy(
                        definition, fiber_section3d_cells, instance + i, uniaxial_defs
                    )
                    energy += weights[i] * work
        return [energy]
    if response == "beamLocal basicStiffness":
        ref section = sections_by_id[elem.section]
        var length = beam_length(elem, nodes)
        if section.type in ["ElasticSection2d", "ElasticSection3d"]:
            return uniform_elastic_beam_matrix(elem, section, length)
        var codes = beam_section_codes(elem, section)
        if len(codes) == 0 or section.cbdi.enabled():
            return []
        var spatial = ndf == 6
        var offset = elem_uniaxial_offsets[elem_index]
        if section.nd_fiber and not spatial:
            ref definition = fiber_section_defs[
                fiber_section_index_by_id[elem.section]
            ].nd_section.value()
            if len(definition.resultant_materials):
                return planar_aggregator_basic_stiffness(elem, definition, offset, length)
        var tangents: List[SectionMatrix] = []
        for i in range(elem.num_int_pts):
            var matrix = SectionMatrix(fill=0.0)
            if section.nd_fiber:
                if spatial:
                    ref definition = fiber_section3d_defs[
                        fiber_section3d_index_by_id[elem.section]
                    ].nd_section.value()
                    matrix = definition.responses[offset // definition.stride() + i].tangent.copy()
                else:
                    ref definition = fiber_section_defs[
                        fiber_section_index_by_id[elem.section]
                    ].nd_section.value()
                    matrix = definition.responses[offset // definition.stride() + i].tangent.copy()
            else:
                var deformation = _section_response_for_recorder(
                    elem_index,
                    elem,
                    i + 1,
                    ndf,
                    u,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    1.0,
                    nodes,
                    sections_by_id,
                    fiber_section_defs,
                    fiber_section_cells,
                    fiber_section_index_by_id,
                    fiber_section3d_defs,
                    fiber_section3d_cells,
                    fiber_section3d_index_by_id,
                    uniaxial_defs,
                    uniaxial_states,
                    elem_uniaxial_offsets,
                    elem_uniaxial_counts,
                    elem_uniaxial_state_ids,
                    force_basic_offsets,
                    force_basic_counts,
                    force_basic_q,
                    True,
                    surface.coupled_sections,
                )
                if spatial and len(deformation) == 4:
                    ref definition = fiber_section3d_defs[fiber_section3d_index_by_id[elem.section]]
                    var entry = fiber_section3d_set_trial_from_offset(
                        definition,
                        uniaxial_states,
                        offset + i * definition.fiber_count,
                        definition.fiber_count,
                        deformation[0],
                        deformation[2],
                        deformation[1],
                    )
                    matrix[0] = entry.k11
                    matrix[1] = entry.k13
                    matrix[2] = entry.k12
                    matrix[6] = entry.k13
                    matrix[7] = entry.k33
                    matrix[8] = entry.k23
                    matrix[12] = entry.k12
                    matrix[13] = entry.k23
                    matrix[14] = entry.k22
                    matrix[21] = section.G * section.J
                elif not spatial and len(deformation) == 2:
                    ref definition = fiber_section_defs[fiber_section_index_by_id[elem.section]]
                    var entry = fiber_section2d_set_trial_from_offset(
                        definition,
                        uniaxial_states,
                        offset + i * definition.fiber_count,
                        definition.fiber_count,
                        deformation[0],
                        deformation[1],
                    )
                    matrix[0] = entry.k11
                    matrix[1] = entry.k12
                    matrix[6] = entry.k12
                    matrix[7] = entry.k22
                else:
                    return []
            tangents.append(matrix^)
        return integrate_beam_tangents(
            elem,
            codes,
            tangents,
            length,
            spatial,
            elem.type_tag in [ElementTypeTag.ForceBeamColumn2d, ElementTypeTag.ForceBeamColumn3d],
        )
    if response in ["beamLocal tangentDrift", "beamLocal plasticDeformation"]:
        var local = _element_local_force_for_recorder(
            elem_index,
            elem,
            ndf,
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            nodes,
            sections_by_id,
            fiber_section_defs,
            fiber_section_cells,
            fiber_section_index_by_id,
            fiber_section3d_defs,
            fiber_section3d_cells,
            fiber_section3d_index_by_id,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            frame3d,
            surface,
            response="loadedLocalForce",
        )
        if response == "beamLocal plasticDeformation":
            ref section = sections_by_id[elem.section]
            var codes = beam_section_codes(elem, section)
            if not len(codes) or len(local) not in [6, 12]:
                return []
            var length = beam_length(elem, nodes)
            var spatial = ndf == 6
            var width = 6 if spatial else 3
            var tangent = elastic_section_tangent(section, codes)
            var initial_flexibility: Optional[SectionMatrix] = None
            if section.nd_fiber:
                if spatial:
                    return []
                ref definition = fiber_section_defs[
                    fiber_section_index_by_id[elem.section]
                ].nd_section.value()
                if len(definition.resultant_materials) == 0:
                    return []
                codes = planar_aggregator_codes(definition)
                tangent = definition.initial_tangent.copy()
                if elem.type_tag == ElementTypeTag.ForceBeamColumn2d:
                    var flexibility = SectionMatrix(fill=0.0)
                    if not definition.flexibility(tangent, flexibility, initial=True):
                        return []
                    initial_flexibility = flexibility^
                elif len(definition.resultant_group_orders) > 1:
                    definition.apply_nested_aggregator_workspace(tangent)
            elif section.type == "FiberSection2d":
                tangent = SectionMatrix(fill=0.0)
                ref definition = fiber_section_defs[fiber_section_index_by_id[elem.section]]
                for i in range(definition.fiber_count):
                    ref cell = fiber_section_cells[definition.fiber_offset + i]
                    var y = definition.y_bar - cell.y
                    var stiffness = cell.area * uni_mat_initial_tangent(
                        uniaxial_defs[cell.def_index]
                    )
                    tangent[0] += stiffness
                    tangent[1] += stiffness * y
                    tangent[6] += stiffness * y
                    tangent[7] += stiffness * y * y
            elif section.type == "FiberSection3d":
                tangent = SectionMatrix(fill=0.0)
                tangent[21] = section.G * section.J
                ref definition = fiber_section3d_defs[fiber_section3d_index_by_id[elem.section]]
                for i in range(definition.fiber_count):
                    ref cell = fiber_section3d_cells[definition.fiber_offset + i]
                    var shape: List[Float64] = [
                        1.0,
                        definition.y_bar - cell.y,
                        cell.z - definition.z_bar,
                    ]
                    var stiffness = cell.area * uni_mat_initial_tangent(
                        uniaxial_defs[cell.def_index]
                    )
                    for j in range(3):
                        for k in range(3):
                            tangent[6 * j + k] += shape[j] * shape[k] * stiffness
            var result = beam_spatial_deformation(
                elem_index, elem, nodes, u, frame3d.main
            ) if spatial else _beam2d_deformation_for_recorder(elem, nodes, ndf, u)
            if elem.type_tag in [ElementTypeTag.DispBeamColumn2d, ElementTypeTag.DispBeamColumn3d]:
                var basic_tangent = integrate_beam_tangents(
                    elem,
                    codes,
                    List[SectionMatrix](length=elem.num_int_pts, fill=tangent),
                    length,
                    spatial,
                    False,
                )
                var flexibility = SectionMatrix(fill=0.0)
                if not invert_section_matrix(
                    pack_beam_matrix(basic_tangent, width), width, flexibility
                ):
                    return result^
                var force = beam_local_values(
                    local, elem, nodes, "beamLocal basicForce"
                ) if spatial else [local[3], local[2], local[5]]
                for j in range(width):
                    for k in range(width):
                        result[j] -= flexibility[6 * j + k] * force[k]
                return result^

            var order = len(codes)
            var flexibility = initial_flexibility.value().copy() if initial_flexibility else (
                SectionMatrix(fill=0.0)
            )
            if not initial_flexibility and not invert_section_matrix(tangent, order, flexibility):
                return result^
            var points = beam_geometry_values(
                elem, nodes, sections_by_id, u, "beamGeometry integrationPoints"
            )
            var weights = beam_geometry_values(
                elem, nodes, sections_by_id, u, "beamGeometry integrationWeights"
            )
            for i in range(len(points)):
                var section_force = _section_response_for_recorder(
                    elem_index,
                    elem,
                    i + 1,
                    ndf,
                    u,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    1.0,
                    nodes,
                    sections_by_id,
                    fiber_section_defs,
                    fiber_section_cells,
                    fiber_section_index_by_id,
                    fiber_section3d_defs,
                    fiber_section3d_cells,
                    fiber_section3d_index_by_id,
                    uniaxial_defs,
                    uniaxial_states,
                    elem_uniaxial_offsets,
                    elem_uniaxial_counts,
                    elem_uniaxial_state_ids,
                    force_basic_offsets,
                    force_basic_counts,
                    force_basic_q,
                    False,
                    surface.coupled_sections,
                )
                if len(section_force) != order:
                    return []
                var xi = points[i] / length
                for j in range(order):
                    var deformation = 0.0
                    for k in range(order):
                        deformation += flexibility[6 * j + k] * section_force[k]
                    var weighted = weights[i] * deformation
                    if codes[j] == 0:
                        result[0] -= weighted
                    elif codes[j] == 1:
                        result[1] -= (xi - 1.0) * weighted
                        result[2] -= xi * weighted
                    elif codes[j] == 2:
                        result[1] -= weighted / length
                        result[2] -= weighted / length
                    elif codes[j] == 3:
                        result[3] -= (xi - 1.0) * weighted
                        result[4] -= xi * weighted
                    elif codes[j] == 4:
                        result[3] += weighted / length
                        result[4] += weighted / length
                    elif codes[j] == 5:
                        result[5] -= weighted
            return result^
        var inflections = beam_local_values(local, elem, nodes, "beamLocal inflectionPoint")
        if len(inflections) == 0:
            return []
        var points = beam_geometry_values(
            elem, nodes, sections_by_id, u, "beamGeometry integrationPoints"
        )
        var weights = beam_geometry_values(
            elem, nodes, sections_by_id, u, "beamGeometry integrationWeights"
        )
        var drift = List[Float64](length=2 * len(inflections), fill=0.0)
        var spatial_y = (
            3 if sections_by_id[elem.section].nd_fiber
            or sections_by_id[elem.section].shear_rigidity_y != 0.0 else 2
        )
        for i in range(len(points)):
            var deformation = _section_response_for_recorder(
                elem_index,
                elem,
                i + 1,
                ndf,
                u,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                1.0,
                nodes,
                sections_by_id,
                fiber_section_defs,
                fiber_section_cells,
                fiber_section_index_by_id,
                fiber_section3d_defs,
                fiber_section3d_cells,
                fiber_section3d_index_by_id,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                force_basic_offsets,
                force_basic_counts,
                force_basic_q,
                True,
                surface.coupled_sections,
            )
            if len(deformation) < 2 or (len(inflections) == 2 and len(deformation) <= spatial_y):
                return []
            for plane in range(len(inflections)):
                var distance = points[i] - inflections[plane]
                var curvature = deformation[1 if plane == 0 else spatial_y]
                drift[2 * plane + (0 if distance <= 0.0 else 1)] += (
                    weights[i] * curvature * distance
                )
        return drift^
    if elem.axial_equilibrium and response in ["basicForce", "basicForces", "element_basic_force"]:
        ref definition = fiber_section_defs[fiber_section_index_by_id[elem.section]]
        var base = axial_equilibrium_section_base(definition, elem_uniaxial_offsets[elem_index])
        var locations: List[Float64] = []
        var weights: List[Float64] = []
        beam_integration_rule(elem.integration, elem.num_int_pts, locations, weights)
        var result = axial_equilibrium_response(definition, base, locations, weights)
        ref first = nodes[elem.node_index_1]
        ref last = nodes[elem.node_index_2]
        var dx = last.x - first.x
        var dy = last.y - first.y
        var fixed = beam2d_basic_fixed_end_and_reactions(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            elem_index,
            1.0,
            sqrt(dx * dx + dy * dy),
        )
        return [result.force[0] + fixed[0], result.force[1] + fixed[1], result.force[2] + fixed[2]]
    if elem.type_tag == ElementTypeTag.QuadBeamEmbedContact:
        return surface.quad_beam_contacts[surface.quad_beam_contact_index[elem_index]].response(
            response
        )
    if elem.vertical_gate:
        var count = elem.dir_count
        var offset = elem_uniaxial_offsets[elem_index]
        var result: List[Float64] = []
        if response == "basicStiffness":
            result.resize(count * count, 0.0)
            for m in range(count):
                result[m * (count + 1)] = uniaxial_states[
                    elem_uniaxial_state_ids[offset + m]
                ].tangent_t
            return result^
        if response == "defoANDforce":
            for m in range(count):
                result.append(uniaxial_states[elem_uniaxial_state_ids[offset + m]].eps_t)
        for m in range(count):
            result.append(uniaxial_states[elem_uniaxial_state_ids[offset + m]].sig_t)
        return result^
    if elem.masonry_panel:
        var offset = elem_uniaxial_offsets[elem_index]
        if response.startswith("material "):
            var args = response.split(" ")
            var index = Int(args[1])
            if index < 1 or index > 6:
                return []
            return masonry_material_response(
                String(args[2]), uniaxial_states[elem_uniaxial_state_ids[offset + index - 1]]
            )
        var canonical = masonry_response(response, elem.type == "MasonPan3D")
        if response == "":
            canonical = "basicForce"
        if canonical == "" and response == "combined":
            canonical = response
        if canonical == "":
            return []
        return elem.masonry_panel.value().record(
            canonical,
            offset,
            elem_uniaxial_state_ids,
            uniaxial_states,
        )
    if elem.lehigh_joint:
        return elem.lehigh_joint.value().record(
            response, elem_uniaxial_offsets[elem_index], elem_uniaxial_state_ids, uniaxial_states
        )
    if elem.type in ["timoshenkoBeamColumn2d", "dispBeamColumnNL2d"]:
        return _planar_integrated_beam_record(
            elem_index,
            elem,
            ndf,
            u,
            nodes,
            sections_by_id[elem.section],
            fiber_section_defs,
            fiber_section_index_by_id,
            uniaxial_states,
            elem_uniaxial_offsets,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            response,
        )
    if elem.component_stiffness:
        return component_record(
            elem_index,
            elem,
            nodes,
            u,
            uniaxial_states,
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            response,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
        )
    if elem.type == "N4BiaxialTruss":
        return [0.0]
    if elem.spring_count > 0:
        var result = multiple_spring_response(
            elem,
            nodes,
            u,
            velocity,
            0.0,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[elem_index],
            update_materials=False,
        )
        if response in ["basicForce", "basicForces"]:
            return result.basic_force.copy()
        if response in ["localDisplacement", "localDisplacements"]:
            return result.local_displacement.copy()
        if response in [
            "deformation",
            "deformations",
            "basicDeformation",
            "basicDeformations",
            "basicDisplacement",
            "basicDisplacements",
        ]:
            return result.basic_deformation.copy()
        return result.local_force.copy()
    if elem.type_tag == ElementTypeTag.BeamContact3D:
        return surface.beam_contacts_3d[surface.beam_contact_3d_index[elem_index]].response(
            response
        )
    if elem.type == "BeamContact2Dp":
        ref entry = surface.contacts[surface.contact_index[elem_index]]
        if response in ["force", "forces"]:
            return entry.secondary_force()
        if response in ["frictionforce", "frictionforces"]:
            return entry.friction_force()
        if response in ["forcescalar", "forcescalars"]:
            return entry.contact_force()
        if response in ["masterforce", "masterforces", "primaryforce", "primaryforces"]:
            return entry.primary_force()
        return [entry.gap]
    if elem.type == "twoNodeLinkSection":
        var dimension = 1 if ndf == 1 else (3 if nodes[elem.node_index_1].has_z or ndf == 6 else 2)
        var result = section_link_response(
            elem,
            sections_by_id[elem.section],
            nodes,
            dimension,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_counts[elem_index],
            fiber_section_index_by_id,
            fiber_section_defs,
            fiber_section3d_index_by_id,
            fiber_section3d_defs,
        )
        if response in ["basicForce", "basicForces", "force", "forces"]:
            return result.basic_force.copy()
        if response in ["localDisplacement", "localDisplacements"]:
            if elem.link_reduced_1d:
                return [result.local_displacement[0], result.local_displacement[2]]
            return result.local_displacement.copy()
        if response in [
            "deformation",
            "deformations",
            "basicDeformation",
            "basicDeformations",
            "basicDisplacement",
            "basicDisplacements",
        ]:
            return result.basic_deformation.copy()
        if response in ["defoANDforce", "deformationANDforce", "deformationsANDforces"]:
            var values = result.basic_deformation.copy()
            for force in result.basic_force:
                values.append(force)
            return values^
        if response in ["xaxis", "yaxis", "zaxis"]:
            var first = 0 if response == "xaxis" else 3 if response == "yaxis" else 6
            return [result.axes[first], result.axes[first + 1], result.axes[first + 2]]
        if elem.link_reduced_1d:
            return [result.local_force[0], result.local_force[2]]
        return result.local_force.copy()
    if elem.type_tag == ElementTypeTag.ZeroLengthContactASDimplex:
        return surface.asd_contact_response(elem_index, response)
    if (
        elem.type_tag == ElementTypeTag.ZeroLengthContactNTS2D
        or elem.type_tag == ElementTypeTag.ZeroLengthInterface2D
    ):
        return surface.segment_contact_response(elem_index, response, u)
    if elem.type_tag == ElementTypeTag.Bearing:
        var id = elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index]]
        ref history = uniaxial_states[id].bearing_history[0]
        if elem.triple_pendulum.sliding and response in ["parameters", "compDisplacement"]:
            return history.triple[0].thermal[0].response(response)
        if elem.fp_ptv and response in ["temperature", "factors", "mu", "heatFlux"]:
            return fp_ptv_response(history.ptv[0], response)
        if elem.tfp and response in ["v", "vp"]:
            return tfp_response(history.tfp[0], response == "vp")
        if response == "z" and elem.bouc_wen_mod:
            return [history.internal[0], history.internal[1]]
        if response == "localDisplacement":
            return bearing_vector_to_list(
                BearingGeometry(elem, nodes, ndf).local_values(elem, u), 2 * ndf
            )
        return bearing_force_for_recorder(elem, nodes, ndf, u, history, True)
    var elem_ndm = 2
    if ndf >= 6 or nodes[elem.node_index_1].has_z or nodes[elem.node_index_2].has_z:
        elem_ndm = 3
    if elem.type_tag == ElementTypeTag.ZeroLength:
        return _zero_length_basic_force_for_recorder(
            elem_index,
            elem,
            nodes,
            ndf,
            elem_ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            velocity=velocity,
        )
    if elem.type_tag == ElementTypeTag.TwoNodeLink:
        return _two_node_link_local_force_for_recorder(
            elem_index,
            elem,
            nodes,
            ndf,
            elem_ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            velocity=velocity,
        )
    if (
        elem.type_tag == ElementTypeTag.ElasticBeamColumn2d
        or elem.type_tag == ElementTypeTag.ForceBeamColumn2d
        or elem.type_tag == ElementTypeTag.DispBeamColumn2d
    ):
        if (
            elem.geom_tag == GeomTransfTag.PDelta
            and elem.type_tag == ElementTypeTag.ElasticBeamColumn2d
            and not sections_by_id[elem.section].timoshenko
        ):
            var q = _elastic_beam2d_basic_force_for_recorder(
                elem_index,
                elem,
                nodes,
                sections_by_id,
                ndf,
                u,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
            )
            ref first = nodes[elem.node_index_1]
            ref last = nodes[elem.node_index_2]
            var dx = last.x - first.x
            var dy = last.y - first.y
            var length = sqrt(dx * dx + dy * dy)
            var fixed = beam2d_basic_fixed_end_and_reactions(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                elem_index,
                1.0,
                length,
                thermal=sections_by_id[elem.section].modified_beam_temperature(),
            )
            var shear = (q[1] + q[2]) / length
            return [-q[0] + fixed[3], shear + fixed[4], q[1], q[0], -shear + fixed[5], q[2]]
        var f_global: List[Float64]
        if elem.type_tag == ElementTypeTag.ElasticBeamColumn2d:
            if (
                sections_by_id[elem.section].timoshenko
                or elem.geom_tag == GeomTransfTag.Corotational
            ):
                return _beam2d_element_force_global(
                    elem_index,
                    elem,
                    nodes,
                    sections_by_id,
                    ndf,
                    u,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    1.0,
                    True,
                )
            if response == "loadedLocalForce":
                f_global = _beam2d_element_force_global(
                    elem_index,
                    elem,
                    nodes,
                    sections_by_id,
                    ndf,
                    u,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    1.0,
                )
                return _beam2d_force_global_to_local(
                    nodes[elem.node_index_1], nodes[elem.node_index_2], f_global
                )
            var empty_element_loads: List[ElementLoadInput] = []
            var empty_elem_load_offsets: List[Int] = []
            var empty_elem_load_pool: List[Int] = []
            f_global = _beam2d_element_force_global(
                elem_index,
                elem,
                nodes,
                sections_by_id,
                ndf,
                u,
                empty_element_loads,
                empty_elem_load_offsets,
                empty_elem_load_pool,
                0.0,
            )
        elif elem.type_tag == ElementTypeTag.ForceBeamColumn2d:
            f_global = _force_beam_column2d_element_force_global(
                elem_index,
                elem,
                nodes,
                sections_by_id,
                ndf,
                u,
                fiber_section_defs,
                fiber_section_cells,
                fiber_section_index_by_id,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                force_basic_offsets,
                force_basic_counts,
                force_basic_q,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                1.0,
                local_elastic_force=sections_by_id[elem.section].elastic_force
                or sections_by_id[elem.section].mixed_elastic,
            )
            if (
                sections_by_id[elem.section].elastic_force
                or sections_by_id[elem.section].mixed_elastic
            ):
                return f_global^
        else:
            f_global = _disp_beam_column2d_element_force_global(
                elem_index,
                elem,
                nodes,
                sections_by_id,
                ndf,
                u,
                fiber_section_defs,
                fiber_section_cells,
                fiber_section_index_by_id,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                1.0 if elem.geom_tag == GeomTransfTag.PDelta else 0.0,
            )
        ref first = nodes[elem.node_index_1]
        ref last = nodes[elem.node_index_2]
        var local = _beam2d_force_global_to_local(first, last, f_global)
        if elem.geom_tag == GeomTransfTag.PDelta:
            var dx = last.x - first.x
            var dy = last.y - first.y
            var length = sqrt(dx * dx + dy * dy)
            var fixed = beam2d_basic_fixed_end_and_reactions(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                elem_index,
                1.0,
                length,
            )
            var shear = (local[2] + local[5]) / length
            local[1] = shear + fixed[4]
            local[4] = -shear + fixed[5]
        return local^
    if (
        elem.type_tag == ElementTypeTag.ElasticBeamColumn3d
        and elem.geom_tag == GeomTransfTag.Corotational
        and not sections_by_id[elem.section].timoshenko
    ):
        return _corotational_elastic_beam3d_force(
            elem_index,
            elem,
            nodes,
            sections_by_id[elem.section],
            u,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            1.0,
            frame3d.main,
            True,
        )
    if (
        elem.type_tag == ElementTypeTag.ElasticBeamColumn3d
        or elem.type_tag == ElementTypeTag.ForceBeamColumn3d
        or elem.type_tag == ElementTypeTag.DispBeamColumn3d
    ):
        var f_global = _beam_column3d_element_force_global(
            elem_index,
            elem,
            nodes,
            sections_by_id,
            ndf,
            u,
            fiber_section3d_defs,
            fiber_section3d_cells,
            fiber_section3d_index_by_id,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            1.0,
            local_elastic_force=sections_by_id[elem.section].elastic_force
            or sections_by_id[elem.section].mixed_elastic
            or sections_by_id[elem.section].mixed_fiber,
        )
        if (
            sections_by_id[elem.section].elastic_force
            or sections_by_id[elem.section].mixed_elastic
            or sections_by_id[elem.section].mixed_fiber
        ):
            return f_global^
        if elem.pipe:
            ref pipe = elem.pipe.value()
            if pipe.geometry.radius > 0:
                return []
            return pipe_local_force(pipe.geometry, f_global)
        if elem.type == "dispBeamColumnNL3d":
            var local = _beam3d_force_global_to_local(
                elem, nodes[elem.node_index_1], nodes[elem.node_index_2], f_global
            )
            # OpenSees applies the six-entry planar local force layout to the
            # first half of the spatial response and leaves the global tail.
            f_global[0] = local[0]
            f_global[1] = local[1]
            f_global[2] = local[5]
            f_global[3] = local[6]
            f_global[4] = local[7]
            f_global[5] = local[11]
            return f_global^
        ref first = nodes[elem.node_index_1]
        ref last = nodes[elem.node_index_2]
        var local = _beam3d_force_global_to_local(elem, first, last, f_global)
        if elem.geom_tag == GeomTransfTag.PDelta:
            var dx = last.x - first.x
            var dy = last.y - first.y
            var dz = last.z - first.z
            var length = sqrt(dx * dx + dy * dy + dz * dz)
            var fixed = beam3d_basic_fixed_end_and_reactions(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                elem_index,
                1.0,
                length,
            )
            var shear_y = (local[5] + local[11]) / length
            var shear_z = (local[4] + local[10]) / length
            local[1] = shear_y + fixed[6]
            local[7] = -shear_y + fixed[7]
            local[2] = -shear_z + fixed[8]
            local[8] = shear_z + fixed[9]
        return local^
    if elem.type_tag == ElementTypeTag.Truss and elem.type in ["truss", "corotTruss"]:
        var force = _element_basic_force_for_recorder(
            elem_index,
            elem,
            ndf,
            u,
            nodes,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            False,
            velocity=velocity,
        )
        if elem.type == "corotTruss" or len(force) == 0:
            return force^
        var values = List[Float64](length=2 * ndf, fill=0.0)
        values[0] = -force[0]
        values[ndf] = force[0]
        return values^
    return []


def n4_biaxial_material_response(
    response: String,
    offset: Int,
    state_ids: List[Int],
    state_defs: List[Int],
    definitions: List[UniMaterialDef],
    states: List[UniMaterialState],
) -> List[Float64]:
    var values: List[Float64] = []
    for diagonal in range(2):
        var id = state_ids[offset + diagonal]
        ref state = states[id]
        if response == "beta":
            if len(state.concrete_beta) == 0:
                return []
            values.append(state.concrete_beta[1].beta)
        elif response in ["energy", "TempElong", "plasticStrain"] and len(state.concrete_beta):
            return []
        elif response == "energy":
            values.append(state.response_energy)
        elif response == "TempElong":
            values.append(0.0)
            values.append(0.0)
        else:
            ref material = definitions[state_defs[id]]
            for value in _truss_axial_response(material, state, 0.0, True, response):
                values.append(value)
    return values^


def _element_basic_force_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    ndf: Int,
    u: List[Float64],
    nodes: List[NodeInput],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    material_stress: Bool,
    velocity: List[Float64] = List[Float64](),
    material_response: String = "",
    material_index: Int = 1,
    pipe_loads: List[ElementLoadInput] = List[ElementLoadInput](),
    pipe_offsets: List[Int] = List[Int](),
    pipe_pool: List[Int] = List[Int](),
) raises -> List[Float64]:
    if (
        elem.type in ["twoNodeLink", "CoupledZeroLength"] or elem.truss_aux or elem.vertical_gate
    ) and material_response.startswith("link material "):
        if material_index < 1 or material_index > elem_uniaxial_counts[elem_index]:
            return []
        var name = String(material_response[byte=14:])
        if name == "TempElong":
            return [0.0, 0.0]
        var id = elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index] + material_index - 1]
        if name == "energy":
            return [uniaxial_states[id].response_energy]
        if elem.truss_aux:
            return _truss_element_force_global(
                elem_index,
                elem,
                nodes,
                ndf,
                u,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                axial_response=True,
                material_stress=True,
                material_response=name,
                velocity=velocity,
            )
        var ndm = nodes[elem.node_index_1].coordinate_count
        if elem.type == "CoupledZeroLength":
            _ = _zero_length_element_force_global(
                elem_index,
                elem,
                nodes,
                ndf,
                ndm,
                u,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                velocity=velocity,
            )
        elif not elem.vertical_gate:
            _ = _two_node_link_basic_force_for_recorder(
                elem_index,
                elem,
                nodes,
                ndf,
                ndm,
                u,
                uniaxial_defs,
                uniaxial_state_defs,
                uniaxial_states,
                elem_uniaxial_offsets,
                elem_uniaxial_counts,
                elem_uniaxial_state_ids,
                velocity=velocity,
            )
        return _truss_axial_response(
            uniaxial_defs[uniaxial_state_defs[id]],
            uniaxial_states[id],
            0.0,
            True,
            name,
        )
    if material_response == "truss energy" or material_response.startswith("truss material "):
        if material_response == "truss energy" and elem.type != "truss":
            return []
        if material_index < 1 or material_index > elem_uniaxial_counts[elem_index]:
            return []
        var id = elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index] + material_index - 1]
        if material_response == "truss material TempElong":
            return [0.0, 0.0]
        var energy = uniaxial_states[id].response_energy
        if material_response == "truss energy":
            ref a = nodes[elem.node_index_1]
            ref b = nodes[elem.node_index_2]
            var shift = elem.truss_reference_shift
            var dx = b.x - a.x + shift[0]
            var dy = b.y - a.y + shift[1]
            var dz = b.z - a.z + shift[2]
            var length = sqrt(dx * dx + dy * dy + dz * dz)
            energy *= elem.area * length
        return [energy]
    if elem.pipe:
        ref pipe = elem.pipe.value()
        if pipe.geometry.radius > 0:
            return []
        var values = List[Float64]()
        for node in [elem.node_index_1, elem.node_index_2]:
            for dof in range(1, 7):
                values.append(u[node_dof_index(node, dof, ndf)])
        var result = pipe_basic_force(pipe, values)
        var force = List[Float64](length=12, fill=0.0)
        var particular = pipe_member_loads(
            pipe, pipe_loads, pipe_offsets, pipe_pool, elem_index, 1.0, force
        )
        for i in range(6):
            result[i] += particular[i]
        return result^
    if elem.masonry_panel:
        return elem.masonry_panel.value().record(
            "basicForce",
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            uniaxial_states,
        )
    if elem.component_stiffness:
        return component_record(
            elem_index,
            elem,
            nodes,
            u,
            uniaxial_states,
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            "basicForce",
        )
    if elem.type == "TPB1D" and material_stress:
        var id = elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index]]
        return tpb1d_response(
            material_response,
            material_index - 1,
            uniaxial_defs[uniaxial_state_defs[id]],
            uniaxial_states[id],
        )
    if elem.type_tag == ElementTypeTag.ZeroLength and material_stress and material_response != "":
        if material_index < 1 or material_index > elem_uniaxial_counts[elem_index]:
            return []
        var state_id = elem_uniaxial_state_ids[
            elem_uniaxial_offsets[elem_index] + material_index - 1
        ]
        return _truss_axial_response(
            uniaxial_defs[uniaxial_state_defs[state_id]],
            uniaxial_states[state_id],
            0.0,
            True,
            material_response,
        )
    if elem.type == "N4BiaxialTruss":
        if not material_stress:
            return [0.0]
        if material_index != 1:
            return []
        return n4_biaxial_material_response(
            material_response,
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            uniaxial_state_defs,
            uniaxial_defs,
            uniaxial_states,
        )
    if (
        material_response.lower()
        in [
            "te",
            "ts",
            "tq",
            "ce",
            "cs",
            "cq",
            "damage",
            "equivalenttotalstrain",
            "equivalentplasticstrain",
            "cw",
            "crackwidth",
            "implexerror",
            "time",
        ]
        and 1 <= material_index <= elem_uniaxial_counts[elem_index]
    ):
        var state_id = elem_uniaxial_state_ids[
            elem_uniaxial_offsets[elem_index] + material_index - 1
        ]
        if state_id >= 0 and len(uniaxial_states[state_id].asd_concrete_1d):
            return uniaxial_states[state_id].asd_concrete_1d[0].response(material_response)
    if hysteretic_sm_response_name(material_response):
        if material_index <= 0 or material_index > elem_uniaxial_counts[elem_index]:
            return []
        var offset = elem_uniaxial_offsets[elem_index] + material_index - 1
        var state_id = elem_uniaxial_state_ids[offset]
        ref state = uniaxial_states[state_id]
        if not len(state.hysteretic_sm):
            return []
        ref definition = uniaxial_defs[uniaxial_state_defs[state_id]]
        return state.hysteretic_sm[0].response(
            material_response,
            state.eps_c,
            state.sig_c,
            state.tangent_t,
            definition.p1,
            definition.parameters.value()[],
        )
    if material_response in [
        "demand",
        "ratchetCount",
        "damage",
        "failure",
        "vgm",
        "mvc",
        "beta",
        "stiffness",
        "unloading",
        "plastic",
    ]:
        if material_index <= 0 or material_index > elem_uniaxial_counts[elem_index]:
            return []
        var offset = elem_uniaxial_offsets[elem_index] + material_index - 1
        var state_id = elem_uniaxial_state_ids[offset]
        ref state = uniaxial_states[state_id]
        if material_response in ["damage", "stiffness", "unloading", "plastic"] and len(
            state.snap_bilinear
        ):
            return state.snap_bilinear[0].response(material_response)
        if material_response == "beta":
            return [state.concrete_beta[1].beta] if len(state.concrete_beta) != 0 else []
        if material_response in ["damage", "failure", "vgm", "mvc"] and len(state.ductile_fracture):
            return state.ductile_fracture[0].response(material_response)
        if material_response in ["damage", "failure"]:
            if len(state.steel_fracture_di) == 0:
                return []
            ref definition = uniaxial_defs[uniaxial_state_defs[state_id]]
            return [
                state.steel_fracture_di[1].response(
                    material_response, definition.parameters.value()[][3]
                )
            ]
        if len(state.gng) == 0:
            return []
        return [state.gng[0].response(material_response)]
    if elem.type_tag == ElementTypeTag.Bearing:
        var id = elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index]]
        ref history = uniaxial_states[id].bearing_history[0]
        return bearing_vector_to_list(history.force, ndf)
    if elem.type_tag == ElementTypeTag.Truss:
        return _truss_element_force_global(
            elem_index,
            elem,
            nodes,
            ndf,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            axial_response=True,
            material_stress=material_stress,
            material_response=material_response,
            velocity=velocity,
        )
    var elem_ndm = 2
    if ndf >= 6 or nodes[elem.node_index_1].has_z or nodes[elem.node_index_2].has_z:
        elem_ndm = 3
    if elem.type_tag == ElementTypeTag.ZeroLength:
        return _zero_length_basic_force_for_recorder(
            elem_index,
            elem,
            nodes,
            ndf,
            elem_ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            velocity=velocity,
        )
    if elem.type_tag == ElementTypeTag.TwoNodeLink:
        return _two_node_link_basic_force_for_recorder(
            elem_index,
            elem,
            nodes,
            ndf,
            elem_ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            velocity=velocity,
        )
    return []


def _beam2d_deformation_for_recorder(
    elem: ElementInput, nodes: List[NodeInput], ndf: Int, u: List[Float64]
) raises -> List[Float64]:
    if ndf != 3:
        abort("element_deformation recorder for beam-column 2d requires ndf=3")
    var i1 = elem.node_index_1
    var i2 = elem.node_index_2
    var node1 = nodes[i1]
    var node2 = nodes[i2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var L = sqrt(dx * dx + dy * dy)
    if L == 0.0:
        abort("zero-length element")
    var c = dx / L
    var s = dy / L
    var dof_map: List[_] = [
        node_dof_index(i1, 1, ndf),
        node_dof_index(i1, 2, ndf),
        node_dof_index(i1, 3, ndf),
        node_dof_index(i2, 1, ndf),
        node_dof_index(i2, 2, ndf),
        node_dof_index(i2, 3, ndf),
    ]
    var u_global: List[Float64] = []
    u_global.resize(6, 0.0)
    for i in range(6):
        u_global[i] = u[dof_map[i]]
    var u_local: List[Float64] = []
    u_local.resize(6, 0.0)
    _beam2d_transform_u_global_to_local(c, s, u_global, u_local)
    if elem.geom_tag == GeomTransfTag.Corotational:
        var dulx = u_local[3] - u_local[0]
        var duly = u_local[4] - u_local[1]
        var Lx = L + dulx
        var Ly = duly
        var Ln = sqrt(Lx * Lx + Ly * Ly)
        if Ln == 0.0:
            abort("zero-length element")
        var alpha = atan2(Ly, Lx)
        return [Ln - L, u_local[2] - alpha, u_local[5] - alpha]
    var chord_rotation = (u_local[4] - u_local[1]) / L
    return [
        u_local[3] - u_local[0],
        u_local[2] - chord_rotation,
        u_local[5] - chord_rotation,
    ]


def _element_deformation_for_recorder(
    elem_index: Int,
    elem: ElementInput,
    ndf: Int,
    u: List[Float64],
    nodes: List[NodeInput],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_state_ids: List[Int],
) raises -> List[Float64]:
    if elem.masonry_panel:
        return elem.masonry_panel.value().record(
            "deformation",
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            uniaxial_states,
        )
    if elem.component_stiffness:
        return component_record(
            elem_index,
            elem,
            nodes,
            u,
            uniaxial_states,
            elem_uniaxial_offsets[elem_index],
            elem_uniaxial_state_ids,
            "deformation",
        )
    if elem.type == "N4BiaxialTruss":
        return [0.0]
    if elem.type_tag == ElementTypeTag.Bearing:
        var id = elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index]]
        ref history = uniaxial_states[id].bearing_history[0]
        return bearing_vector_to_list(history.displacement, ndf)
    var elem_ndm = 2
    if ndf >= 6 or nodes[elem.node_index_1].has_z or nodes[elem.node_index_2].has_z:
        elem_ndm = 3
    if elem.type_tag == ElementTypeTag.Truss:
        ref a = nodes[elem.node_index_1]
        ref b = nodes[elem.node_index_2]
        var reference = TrussVector(b.x - a.x, b.y - a.y, b.z - a.z, 0.0)
        var relative = TrussVector(0.0)
        for i in range(elem_ndm):
            relative[i] = u[_elem_dof(elem, ndf + i)] - u[_elem_dof(elem, i)]
        reference += elem.truss_reference_shift
        var length = sqrt((reference * reference).reduce_add())
        if elem.truss_geometry_refreshed:
            var state = elem_uniaxial_state_ids[elem_uniaxial_offsets[elem_index]]
            return [uniaxial_states[state].eps_t * length]
        if elem.type == "corotTruss":
            var chord = CorotTrussChord(reference, relative)
            return [chord.strain() * length]
        return [(reference * relative).reduce_add() / length]
    if elem.type_tag == ElementTypeTag.ZeroLength:
        return _zero_length_deformation_for_recorder(
            elem_index,
            elem,
            nodes,
            ndf,
            elem_ndm,
            u,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_state_ids,
        )
    if elem.type_tag == ElementTypeTag.TwoNodeLink:
        return _two_node_link_deformation_for_recorder(elem, nodes, ndf, elem_ndm, u)
    if (
        elem.type_tag == ElementTypeTag.ElasticBeamColumn2d
        or elem.type_tag == ElementTypeTag.ForceBeamColumn2d
        or elem.type_tag == ElementTypeTag.DispBeamColumn2d
    ):
        return _beam2d_deformation_for_recorder(elem, nodes, ndf, u)
    return []


def _node_coordinate(node: NodeInput, coord_index: Int) raises -> Float64:
    if coord_index == 1:
        return node.x
    if coord_index == 2:
        return node.y
    if coord_index == 3:
        return node.z
    abort("coordinate index out of range")


def _drift_value(
    rec: RecorderInput,
    nodes: List[NodeInput],
    id_to_index: List[Int],
    ndf: Int,
    u: List[Float64],
) raises -> Float64:
    var i_node = rec.i_node
    var j_node = rec.j_node
    if i_node >= len(id_to_index) or id_to_index[i_node] < 0:
        abort("drift i_node not found")
    if j_node >= len(id_to_index) or id_to_index[j_node] < 0:
        abort("drift j_node not found")
    var dof = rec.drift_dof
    var perp_dirn = rec.perp_dirn
    require_dof_in_range(dof, ndf, "drift recorder dof")
    if perp_dirn < 1 or perp_dirn > 3:
        abort("drift perp_dirn must be in 1..3")
    var i_idx = id_to_index[i_node]
    var j_idx = id_to_index[j_node]
    var node_i = nodes[i_idx]
    var node_j = nodes[j_idx]
    if perp_dirn == 3 and (not node_i.has_z or not node_j.has_z):
        abort("drift perp_dirn=3 requires z coordinates")
    var dof_i = node_dof_index(i_idx, dof, ndf)
    var dof_j = node_dof_index(j_idx, dof, ndf)
    var dx = abs(_node_coordinate(node_j, perp_dirn) - _node_coordinate(node_i, perp_dirn))
    if dx == 0.0:
        abort("drift denominator is zero")
    return (u[dof_j] - u[dof_i]) / dx


def _refresh_sfi_reactions(
    wall_indices: List[Int],
    elements: List[ElementInput],
    state_offsets: List[Int],
    state_ids: List[Int],
    mut states: List[UniMaterialState],
    mut internal_force: List[Float64],
    assembled_after_commit: Bool,
):
    for e in wall_indices:
        ref elem = elements[e]
        var correction: List[Float64]
        if elem.type_tag == ElementTypeTag.SFIMVLEM3D:
            correction = sfi_mvlem_3d_recorded_force(
                elem.wall3d[0],
                elem.wall,
                [],
                state_offsets[e],
                state_ids,
                states,
                elem.dof_count,
                refresh_for_reaction=True,
                assembled_after_commit=assembled_after_commit,
            )
        else:
            correction = sfi_mvlem_recorded_force(
                elem.wall,
                state_offsets[e],
                state_ids,
                states,
                refresh_for_reaction=True,
                assembled_after_commit=assembled_after_commit,
                include_panel_force=elem.dof_count > 6,
            )
        for j in range(elem.dof_count):
            internal_force[_elem_dof(elem, j)] += correction[j]


def inertia_truss_values(
    elem: ElementInput,
    nodes: List[NodeInput],
    dof_offset: Int,
    dof_pool: List[Int],
    acceleration: List[Float64],
    response: String,
) -> List[Float64]:
    var projection = 0.0
    if len(acceleration):
        ref first = nodes[elem.node_index_1]
        ref last = nodes[elem.node_index_2]
        var direction = inertia_truss_direction(
            last.x - first.x, last.y - first.y, last.z - first.z
        )
        var ndf = elem.dof_count // 2
        for i in range(min(ndf, 3)):
            var a = acceleration[dof_pool[dof_offset + i]]
            var b = acceleration[dof_pool[dof_offset + i + ndf]]
            projection += direction[i] * (b - a)
    if response == "axialForce":
        projection *= elem.element_mass
    return [projection]


def _solid_response_for_recorder(
    index: Int,
    elem: ElementInput,
    recorder: RecorderInput,
    dof_offset: Int,
    dof_pool: List[Int],
    u: List[Float64],
    mut surface: SurfaceAssemblyCache,
    nodes: List[NodeInput],
    sections: List[SectionInput],
    layered_shell_sections: List[LayeredShellSectionDef],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    state_offsets: List[Int],
    state_ids: List[Int],
    acceleration: List[Float64],
    velocity: List[Float64],
    ndm: Int,
) -> List[Float64]:
    if elem.type_tag == ElementTypeTag.SimpleContact3D:
        ref contact = surface.simple_contacts_3d[surface.simple_contact_index[index]]
        return contact.response(recorder.continuum_response)
    if elem.type_tag == ElementTypeTag.SimpleContact2D:
        ref contact = surface.simple_contacts[surface.simple_contact_index[index]]
        if recorder.continuum_response == "force":
            return contact.secondary_force()
        if recorder.continuum_response == "frictionforce":
            return contact.friction_force()
        return contact.contact_force()
    if len(elem.link_matrix) != 0:
        return matrix_link_response(
            elem, nodes, ndm, recorder.continuum_response, u, velocity, acceleration
        )
    if elem.type == "InertiaTruss":
        return inertia_truss_values(
            elem,
            nodes,
            dof_offset,
            dof_pool,
            acceleration,
            recorder.continuum_response,
        )
    if recorder.type_tag == RecorderTypeTag.ContinuumResponse:
        if recorder.continuum_response.startswith("beamGeometry "):
            var values = beam_geometry_values(elem, nodes, sections, u, recorder.continuum_response)
            if recorder.continuum_response == "beamGeometry dvdh":
                # The recorder allocates the three-entry vector from setResponse.
                values.resize(3, 0.0)
            return values^
        return surface.continuum.record_response(
            index,
            recorder.continuum_response,
            recorder.stress_components if recorder.continuum_response
            == "material" else recorder.integration_point,
            recorder.continuum_material_response,
            u,
        )
    if recorder.type_tag == RecorderTypeTag.ASDResponse:
        if elem.type_tag != ElementTypeTag.ASDAbsorbingBoundary:
            abort("ASD recorder requires an ASD absorbing boundary")
        return [
            surface.asd_boundaries[surface.asd_boundary_index[index]].response(
                recorder.asd_response
            )
        ]
    if recorder.type_tag == RecorderTypeTag.SfiWallResponse:
        if elem.type_tag == ElementTypeTag.MVLEM3D:
            return mvlem_3d_recorded_response(
                elem.wall3d[0],
                elem.wall,
                _gather_element_u(_elem_dof_map(elem), u),
                state_offsets[index],
                state_ids,
                uniaxial_states,
                recorder.wall_response,
            )
        if elem.type_tag != ElementTypeTag.SFIMVLEM and elem.type_tag != ElementTypeTag.SFIMVLEM3D:
            abort("wall response recorder requires an SFI_MVLEM element")
        if elem.type_tag == ElementTypeTag.SFIMVLEM3D:
            if recorder.wall_response == "sheardef":
                return [
                    sfi_mvlem_shear_deformation(
                        elem.wall,
                        sfi_mvlem_3d_in_plane(
                            elem.wall3d[0], _gather_element_u(_elem_dof_map(elem), u)
                        ),
                    )
                ]
            if recorder.wall_response == "curvature":
                return mvlem_3d_recorded_response(
                    elem.wall3d[0],
                    elem.wall,
                    _gather_element_u(_elem_dof_map(elem), u),
                    state_offsets[index],
                    state_ids,
                    uniaxial_states,
                    "curvature",
                )
        else:
            if recorder.wall_response == "sheardef":
                return [
                    sfi_mvlem_shear_deformation(
                        elem.wall, _gather_element_u(_elem_dof_map(elem), u)
                    )
                ]
            if recorder.wall_response == "curvature":
                if elem.type == "E_SFI" and len(elem.wall.fibers) == 1:
                    return [nan[DType.float64]()]
                return [(u[_elem_dof(elem, 5)] - u[_elem_dof(elem, 2)]) / elem.wall.height]
        var panel = recorder.integration_point
        if panel < 0 or panel >= len(elem.wall.fibers):
            abort("SFI_MVLEM recorder panel index out of range")
        return sfi_mvlem_panel_response(
            uniaxial_states[state_ids[state_offsets[index] + panel]].fsam[0],
            recorder.wall_response,
        )

    var stress = recorder.type_tag == RecorderTypeTag.QuadStress
    var want_state = recorder.type_tag == RecorderTypeTag.QuadState
    if elem.type_tag == ElementTypeTag.Shell and not want_state:
        var values = surface.shell.record_mitc4(
            index,
            elem,
            nodes,
            sections,
            layered_shell_sections,
            uniaxial_defs,
            uniaxial_states,
            u,
            recorder.integration_point,
            stress and recorder.shell_fiber == 0,
        )
        if recorder.shell_fiber > 0:
            if recorder.integration_point < 0:
                abort("shell fiber recorder requires a section integration point")
            return surface.shell.record_fiber(
                index,
                sections[elem.section],
                layered_shell_sections,
                uniaxial_states,
                values,
                recorder.integration_point,
                recorder.shell_fiber - 1,
                stress,
            )
        return values^
    if recorder.integration_point < 0 and elem.type == "fourNodeQuad" and not want_state:
        return surface.record_quad_field(
            index, stress, recorder.continuum_response == "stressAtNodes", dof_offset, dof_pool, u
        )
    if recorder.integration_point < 0 and elem.type == "quadWithSensitivity":
        var values: List[Float64] = []
        for p in range(4):
            var point = surface.record_quad(index, p, True, 2, dof_offset, dof_pool, u)
            for i in range(2):
                values.append(point[i])
        return values^
    if recorder.integration_point < 0 and elem.type not in [
        "20NodeBrick",
        "MEFI",
        "bbarBrickWithSensitivity",
    ]:
        abort("solid material recorder requires a positive integration point")
    if want_state and recorder.material_response.byte_length() > 0:
        return surface.continuum.asd_response(
            index,
            recorder.integration_point,
            recorder.material_response,
            recorder.material_response_average,
            [
                recorder.material_response_args[0],
                recorder.material_response_args[1],
                recorder.material_response_args[2],
            ],
        )
    var components = recorder.stress_components
    if elem.type in ["bbarQuad", "nineNodeMixedQuad"] and not want_state:
        # OpenSees records the four-component AxiSymmetric2D material copy.
        components = min(components, 4) if components > 0 else 4
    return surface.record_quad(
        index,
        recorder.integration_point,
        stress,
        components,
        dof_offset,
        dof_pool,
        u,
        want_state,
    )
