from materials.uniaxial.core import uni_mat_needs_trial_rate
from solver.assembly.coupled_section_cache import CoupledSectionCache
from elements.nd_beam_column import nd_section_record
from elements.mixed_beam_column import read_mixed_beam_history
from elements.force_beam_column2d import force_beam_column2d_fiber_state_count
from elements.force_beam_column3d import force_beam_column3d_fiber_state_count
from elements.mixed_beam_column_geometry import mixed_moment_lever
from solver.assembly.frame_mass import add_frame_recorded_excitation
from elements.elastic_timoshenko import add_timoshenko_uniform_load
from elements.elastic_timoshenko import elastic_timoshenko_2d, elastic_timoshenko_3d
from elements.sfi_mvlem_3d import sfi_mvlem_3d_in_plane, sfi_mvlem_3d_recorded_force
from elements.mvlem_3d import mvlem_3d_recorded_response, mvlem_3d_response
from elements.force_beam_column2d import force_beam_column2d_basic_displacement
from elements.beam_loads import beam2d_thermal_load
from sections.fiber2d import fiber_section2d_fiber_stress_strain
from sections.thermal_profile2d import ThermalProfile2d
from sections.fiber3d import fiber_section3d_stress_strain
from elements.force_beam_column2d import elastic_beam_column2d_global_tangent_and_internal
from elements.force_beam_column3d import (
    Beam3dVec12,
    ForceBeamColumn3dScratch,
    _beam3d_assemble_local_force_from_basic,
)
from solver.assembly.frame3d_scratch import Frame3dAssemblyScratch
from elements.force_beam_column_cbdi import cbdi_elastic_curvature
from solver.assembly.surface_cache import SurfaceAssemblyCache
from elements.coupled_zero_length import evaluate_coupled_zero_length
from solver.assembly.stiffness_internal_bearings import (
    bearing_force_for_recorder,
    bearing_vector_to_list,
)
from solver.assembly.stiffness_internal_links import _catenary_response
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
from std.collections import Dict, List
from std.math import atan2, sqrt
from std.os import abort
from std.time import perf_counter_ns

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
    beam3d_global_tangent_and_internal,
    beam_global_stiffness,
    beam_uniform_load_global_2d,
    disp_beam_column2d_global_tangent_and_internal,
    disp_beam_column3d_global_tangent_and_internal,
    ForceBeamColumn2dScratch,
    force_beam_column2d_global_tangent_and_internal,
    force_beam_column3d_fiber_global_tangent_and_internal,
    force_beam_column3d_fiber_section_response,
    force_beam_column3d_global_tangent_and_internal,
    link_orientation_matrix,
)
from elements.beam3d import (
    _beam3d_rotation,
    _beam3d_transform_matrix,
    _beam3d_transform_u_global_to_local,
)
from elements.corot_truss import CorotTrussChord, TrussVector
from elements.utils import (
    _beam2d_transform_force_local_to_global_in_place,
    _beam2d_transform_u_global_to_local,
    _ensure_zero_vector,
)
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_set_trial_strain,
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
from solver.run_case.recorder_text import append_recorder_row
from sections import (
    LayeredShellSectionDef,
    FiberCell,
    FiberSection2dDef,
    FiberSection3dDef,
    fiber_section2d_set_trial_from_offset,
    fiber_section3d_set_trial_from_offset,
    fiber_section2d_trial_resultants,
)
from tag_types import ElementTypeTag, GeomTransfTag, RecorderTypeTag, UniMaterialTypeTag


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


def _write_run_progress(
    progress_path: String,
    status: String,
    analysis_type: String,
    stage_number: Int,
    stage_count: Int,
    step_number: Int,
    step_count: Int,
) raises:
    if progress_path.byte_length() == 0:
        return
    var text = String()
    text += "{\n"
    text += '  "status": "' + status + '",\n'
    text += '  "analysis_type": "' + analysis_type + '",\n'
    text += '  "stage_number": ' + String(stage_number) + ",\n"
    text += '  "stage_count": ' + String(stage_count) + ",\n"
    text += '  "step_number": ' + String(step_number) + ",\n"
    text += '  "step_count": ' + String(step_count) + "\n"
    text += "}\n"
    with open(progress_path, "w") as file_obj:
        file_obj.write(text)


# Step and stage progress is advisory, and one write costs more than a whole step of a
# small model, so it is rate limited by wall time. Model size needs no special case:
# steps slower than the interval still report every step.
comptime RUN_PROGRESS_MIN_INTERVAL_NS: Int = 100_000_000


def _write_run_progress_throttled(
    progress_path: String,
    status: String,
    analysis_type: String,
    stage_number: Int,
    stage_count: Int,
    step_number: Int,
    step_count: Int,
    mut last_write_ns: Int,
) raises:
    if progress_path.byte_length() == 0:
        return
    # A negative `last_write_ns` turns the limit off: the interactive Tcl replay
    # reads the failed step from this file, so there it must be exact.
    if last_write_ns >= 0:
        var now_ns = Int(perf_counter_ns())
        if now_ns - last_write_ns < RUN_PROGRESS_MIN_INTERVAL_NS:
            return
        last_write_ns = now_ns
    _write_run_progress(
        progress_path,
        status,
        analysis_type,
        stage_number,
        stage_count,
        step_number,
        step_count,
    )


def _update_active_nodal_load[
    normalize_zero: Bool = False
](
    const_load: List[Float64],
    pattern_load: List[Float64],
    pattern_scale: Float64,
    mut active_load: List[Float64],
):
    if len(const_load) != len(pattern_load):
        abort("nodal load vectors must have the same size")
    active_load.resize(len(const_load), 0.0)
    for i in range(len(const_load)):
        var value = const_load[i] + pattern_scale * pattern_load[i]

        comptime if normalize_zero:
            value += 0.0
        active_load[i] = value


def _copy_nonlinear_vector(mut destination: List[Float64], source: List[Float64], count: Int = -1):
    var size = len(source) if count < 0 else count
    destination.resize(size, 0.0)
    for i in range(size):
        destination[i] = source[i]


struct _KrylovHistory(Movable):
    var updates: List[List[Float64]]
    var directions: List[List[Float64]]
    var recycled: List[List[Float64]]

    def __init__(out self):
        self.updates = []
        self.directions = []
        self.recycled = []

    def reset(mut self):
        while len(self.updates) > 0:
            self.recycled.append(self.updates.pop())
        while len(self.directions) > 0:
            self.recycled.append(self.directions.pop())

    def _save(mut self, source: List[Float64], count: Int) -> List[Float64]:
        var row = List[Float64]()
        if len(self.recycled) > 0:
            row = self.recycled.pop()
        _copy_nonlinear_vector(row, source, count)
        return row^

    def push(mut self, direction: List[Float64], update: List[Float64], count: Int):
        var saved_update = self._save(update, count)
        var saved_direction = self._save(direction, count)
        self.updates.append(saved_update^)
        self.directions.append(saved_direction^)


def _copy_uniaxial_states(mut destination: List[UniMaterialState], source: List[UniMaterialState]):
    if len(destination) != len(source):
        destination = source.copy()
    else:
        for i in range(len(source)):
            destination[i].copy_from(source[i])


def _elem_dof_map(elem: ElementInput) -> List[Int]:
    var dof_map: List[Int] = []
    dof_map.resize(elem.dof_count, -1)
    for i in range(elem.dof_count):
        dof_map[i] = _elem_dof(elem, i)
    return dof_map^


def _aggregator_section2d_expected_state_count(sec: SectionInput) -> Int:
    if sec.base_section >= 0:
        abort("AggregatorSection2d with -section is not yet supported")
    var count = 0
    if sec.axial_material >= 0:
        count += 1
    if sec.shear_y_material >= 0:
        count += 1
    if sec.flexural_material >= 0:
        count += 1
    if sec.moment_y_material >= 0 or sec.torsion_material >= 0 or sec.shear_z_material >= 0:
        abort("AggregatorSection2d only supports P, Vy, and Mz")
    if count == 0:
        abort("AggregatorSection2d requires at least one uniaxial response")
    return count


def _aggregator_section3d_expected_state_count(sec: SectionInput) -> Int:
    if sec.base_section >= 0:
        abort("AggregatorSection3d with -section is not yet supported")
    var count = 0
    if sec.axial_material >= 0:
        count += 1
    if sec.shear_y_material >= 0:
        count += 1
    if sec.shear_z_material >= 0:
        count += 1
    if sec.torsion_material >= 0:
        count += 1
    if sec.moment_y_material >= 0:
        count += 1
    if sec.flexural_material >= 0:
        count += 1
    if count == 0:
        abort("AggregatorSection3d requires at least one uniaxial response")
    return count


def _eval_aggregator_uniaxial_slot(
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_state_ids: List[Int],
    offset: Int,
    strain: Float64,
    label: String,
) raises -> Tuple[Float64, Float64]:
    if offset < 0 or offset >= len(elem_uniaxial_state_ids):
        abort(label + " state out of range")
    var state_id = elem_uniaxial_state_ids[offset]
    if state_id < 0 or state_id >= len(uniaxial_states):
        abort(label + " state id out of range")
    if state_id < 0 or state_id >= len(uniaxial_state_defs):
        abort(label + " state def out of range")
    var state = uniaxial_states[state_id]
    var def_index = uniaxial_state_defs[state_id]
    if def_index < 0 or def_index >= len(uniaxial_defs):
        abort(label + " material definition out of range")
    var mat_def = uniaxial_defs[def_index]
    uniaxial_set_trial_strain(mat_def, state, strain)
    var force = state.sig_t
    var tangent = state.tangent_t
    uniaxial_states[state_id] = state
    return (force, tangent)


def aggregator_section2d_set_trial_from_offset(
    sec: SectionInput,
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_state_ids: List[Int],
    elem_offset: Int,
    elem_state_count: Int,
    delta_axial: Float64,
    delta_shear_y: Float64,
    delta_curv: Float64,
) raises -> Tuple[Float64, Float64, Float64, Float64, Float64, Float64]:
    var expected = _aggregator_section2d_expected_state_count(sec)
    if elem_state_count != expected:
        abort("AggregatorSection2d state count mismatch")
    var axial_force = 0.0
    var shear_y = 0.0
    var moment_z = 0.0
    var k_p = 0.0
    var k_vy = 0.0
    var k_mz = 0.0
    var offset = elem_offset
    if sec.axial_material >= 0:
        (axial_force, k_p) = _eval_aggregator_uniaxial_slot(
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            offset,
            delta_axial,
            "AggregatorSection2d axial",
        )
        offset += 1
    if sec.shear_y_material >= 0:
        (shear_y, k_vy) = _eval_aggregator_uniaxial_slot(
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            offset,
            delta_shear_y,
            "AggregatorSection2d shear-y",
        )
        offset += 1
    if sec.flexural_material >= 0:
        (moment_z, k_mz) = _eval_aggregator_uniaxial_slot(
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            offset,
            delta_curv,
            "AggregatorSection2d flexural",
        )
    return (axial_force, shear_y, moment_z, k_p, k_vy, k_mz)


def aggregator_section3d_set_trial_from_offset(
    sec: SectionInput,
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_state_ids: List[Int],
    elem_offset: Int,
    elem_state_count: Int,
    delta_axial: Float64,
    delta_shear_y: Float64,
    delta_shear_z: Float64,
    delta_torsion: Float64,
    delta_curv_y: Float64,
    delta_curv_z: Float64,
) raises -> Tuple[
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
    Float64,
    Float64,
]:
    var expected = _aggregator_section3d_expected_state_count(sec)
    if elem_state_count != expected:
        abort("AggregatorSection3d state count mismatch")
    var f_p = 0.0
    var f_vy = 0.0
    var f_vz = 0.0
    var f_t = 0.0
    var f_my = 0.0
    var f_mz = 0.0
    var k_p = 0.0
    var k_vy = 0.0
    var k_vz = 0.0
    var k_t = 0.0
    var k_my = 0.0
    var k_mz = 0.0
    var offset = elem_offset
    if sec.axial_material >= 0:
        (f_p, k_p) = _eval_aggregator_uniaxial_slot(
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            offset,
            delta_axial,
            "AggregatorSection3d axial",
        )
        offset += 1
    if sec.shear_y_material >= 0:
        (f_vy, k_vy) = _eval_aggregator_uniaxial_slot(
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            offset,
            delta_shear_y,
            "AggregatorSection3d shear-y",
        )
        offset += 1
    if sec.shear_z_material >= 0:
        (f_vz, k_vz) = _eval_aggregator_uniaxial_slot(
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            offset,
            delta_shear_z,
            "AggregatorSection3d shear-z",
        )
        offset += 1
    if sec.torsion_material >= 0:
        (f_t, k_t) = _eval_aggregator_uniaxial_slot(
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            offset,
            delta_torsion,
            "AggregatorSection3d torsion",
        )
        offset += 1
    if sec.moment_y_material >= 0:
        (f_my, k_my) = _eval_aggregator_uniaxial_slot(
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            offset,
            delta_curv_y,
            "AggregatorSection3d moment-y",
        )
        offset += 1
    if sec.flexural_material >= 0:
        (f_mz, k_mz) = _eval_aggregator_uniaxial_slot(
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            offset,
            delta_curv_z,
            "AggregatorSection3d flexural",
        )
    return (f_p, f_vy, f_vz, f_t, f_my, f_mz, k_p, k_vy, k_vz, k_t, k_my, k_mz)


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


def _two_node_link_tgl(ndm: Int, ndf: Int, trans: LinkOrientation) -> List[List[Float64]]:
    var num_dof = 2 * ndf
    var tgl: List[List[Float64]] = []
    for _ in range(num_dof):
        var row: List[Float64] = []
        row.resize(num_dof, 0.0)
        tgl.append(row^)
    if ndm == 2 and ndf == 2:
        tgl[0][0] = trans[0][0]
        tgl[0][1] = trans[0][1]
        tgl[1][0] = trans[1][0]
        tgl[1][1] = trans[1][1]
        tgl[2][2] = trans[0][0]
        tgl[2][3] = trans[0][1]
        tgl[3][2] = trans[1][0]
        tgl[3][3] = trans[1][1]
        return tgl^
    if ndm == 2 and ndf == 3:
        tgl[0][0] = trans[0][0]
        tgl[0][1] = trans[0][1]
        tgl[1][0] = trans[1][0]
        tgl[1][1] = trans[1][1]
        tgl[2][2] = trans[2][2]
        tgl[3][3] = trans[0][0]
        tgl[3][4] = trans[0][1]
        tgl[4][3] = trans[1][0]
        tgl[4][4] = trans[1][1]
        tgl[5][5] = trans[2][2]
        return tgl^
    if ndm == 3 and ndf == 3:
        for i in range(3):
            for j in range(3):
                tgl[i][j] = trans[i][j]
                tgl[i + 3][j + 3] = trans[i][j]
        return tgl^
    for i in range(3):
        for j in range(3):
            tgl[i][j] = trans[i][j]
            tgl[i + 3][j + 3] = trans[i][j]
            tgl[i + 6][j + 6] = trans[i][j]
            tgl[i + 9][j + 9] = trans[i][j]
    return tgl^


def _two_node_link_tlb(
    ndm: Int, ndf: Int, elem: ElementInput, length: Float64
) -> List[List[Float64]]:
    var tlb: List[List[Float64]] = []
    for _ in range(elem.dir_count):
        var row: List[Float64] = []
        row.resize(elem.dof_count, 0.0)
        tlb.append(row^)
    var half = elem.dof_count // 2
    for i in range(elem.dir_count):
        var dir_id = _elem_dir(elem, i) - 1
        tlb[i][dir_id] = -1.0
        tlb[i][dir_id + half] = 1.0
        if ndm == 2 and ndf == 3 and dir_id == 1:
            tlb[i][2] = -elem.shear_dist_1 * length
            tlb[i][5] = -(1.0 - elem.shear_dist_1) * length
        elif ndm == 3 and ndf == 6 and dir_id == 1:
            tlb[i][5] = -elem.shear_dist_1 * length
            tlb[i][11] = -(1.0 - elem.shear_dist_1) * length
        elif ndm == 3 and ndf == 6 and dir_id == 2:
            tlb[i][4] = elem.shear_dist_2 * length
            tlb[i][10] = (1.0 - elem.shear_dist_2) * length
    return tlb^


def _two_node_link_add_pdelta_forces(
    ndm: Int,
    ndf: Int,
    elem: ElementInput,
    length: Float64,
    ul: List[Float64],
    q_basic: List[Float64],
    mut p_local: List[Float64],
):
    if not elem.has_pdelta or length == 0.0:
        return
    var axial = 0.0
    var delta_y = 0.0
    var delta_z = 0.0
    var half = elem.dof_count // 2
    for i in range(elem.dir_count):
        var dir_id = _elem_dir(elem, i)
        if dir_id == 1:
            axial = q_basic[i]
        elif dir_id == 2:
            delta_y = ul[1 + half] - ul[1]
        elif dir_id == 3 and ndm == 3:
            delta_z = ul[2 + half] - ul[2]
    if axial == 0.0:
        return
    for i in range(elem.dir_count):
        var dir_id = _elem_dir(elem, i)
        if elem.dof_count == 4 and dir_id == 2:
            var vp = axial * delta_y / length
            vp *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            p_local[1] -= vp
            p_local[3] += vp
        elif ndm == 2 and ndf == 3 and dir_id == 2:
            var vp = axial * delta_y / length
            vp *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            p_local[1] -= vp
            p_local[4] += vp
        elif ndm == 2 and ndf == 3 and dir_id == 3:
            var mp = axial * delta_y
            p_local[2] += elem.pdelta_3 * mp
            p_local[5] += elem.pdelta_4 * mp
        elif ndm == 3 and ndf == 3 and dir_id == 2:
            var vp = axial * delta_y / length
            vp *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            p_local[1] -= vp
            p_local[4] += vp
        elif ndm == 3 and ndf == 3 and dir_id == 3:
            var vp = axial * delta_z / length
            vp *= 1.0 - elem.pdelta_1 - elem.pdelta_2
            p_local[2] -= vp
            p_local[5] += vp
        elif elem.dof_count == 12 and dir_id == 2:
            var vp = axial * delta_y / length
            vp *= 1.0 - elem.pdelta_3 - elem.pdelta_4
            p_local[1] -= vp
            p_local[7] += vp
        elif elem.dof_count == 12 and dir_id == 3:
            var vp = axial * delta_z / length
            vp *= 1.0 - elem.pdelta_1 - elem.pdelta_2
            p_local[2] -= vp
            p_local[8] += vp
        elif elem.dof_count == 12 and dir_id == 5:
            var mp = axial * delta_z
            p_local[4] -= elem.pdelta_1 * mp
            p_local[10] -= elem.pdelta_2 * mp
        elif elem.dof_count == 12 and dir_id == 6:
            var mp = axial * delta_y
            p_local[5] += elem.pdelta_3 * mp
            p_local[11] += elem.pdelta_4 * mp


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
                element_loads, elem_load_offsets, elem_load_pool, elem_index, load_scale, length
            )
            var shear = (q[1] + q[2]) / length
            return [-q[0] + fixed[3], shear + fixed[4], q[1], q[0], -shear + fixed[5], q[2]]
        return f_elem^
    elif geom == GeomTransfTag.PDelta:
        f_elem = beam2d_pdelta_global_internal_force(
            E, A, I, node1.x, node1.y, node2.x, node2.y, u_elem
        )
    else:
        var k_global: List[List[Float64]] = []
        if geom == GeomTransfTag.Linear:
            k_global = beam_global_stiffness(
                E,
                A,
                I,
                node1.x,
                node1.y,
                node2.x,
                node2.y,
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
    )
    for i in range(6):
        f_elem[i] -= f_load[i]
    return f_elem^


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
                k_global,
                f_elem,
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
                k_global,
                f_elem,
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
    if material.mat_type != UniMaterialTypeTag.Steel02Fatigue and (
        not uni_mat_needs_trial_rate(material)
        or material.mat_type == UniMaterialTypeTag.ViscoelasticGap
    ):
        uniaxial_set_trial_strain_rate(material, state, strain, rate, dt)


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
        if mat_def.mat_type != UniMaterialTypeTag.ViscousDamper:
            _evaluate_uniaxial_for_recorder(
                mat_def, state, chord.strain(), chord.strain_rate(relative_velocity), 0.0
            )
        var force = A * state.sig_t
        if axial_response:
            return [state.sig_t if material_stress else force]
        var out: List[Float64] = []
        out.resize(2 * ndf, 0.0)
        for i in range(ndm):
            out[i] = -force * chord.direction[i]
            out[ndf + i] = -out[i]
        return out^

    if ndf == 2:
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
            node_dof_index(i2, 1, ndf),
            node_dof_index(i2, 2, ndf),
        ]
        var du = (u[dof_map[2]] - u[dof_map[0]]) * c + (u[dof_map[3]] - u[dof_map[1]]) * s
        var eps = du / L
        var rate = 0.0
        if len(velocity) == len(u):
            rate = (
                (velocity[dof_map[2]] - velocity[dof_map[0]]) * c
                + (velocity[dof_map[3]] - velocity[dof_map[1]]) * s
            ) / L
        _evaluate_uniaxial_for_recorder(mat_def, state, eps, rate, 0.0)
        var N = state.sig_t * A
        if axial_response:
            return [state.sig_t if material_stress else N]
        return [-N * c, -N * s, N * c, N * s]

    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var dz = node2.z - node1.z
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
        (u[dof_map[3]] - u[dof_map[0]]) * l
        + (u[dof_map[4]] - u[dof_map[1]]) * m
        + (u[dof_map[5]] - u[dof_map[2]]) * n
    )
    var eps = du / L
    var rate = 0.0
    if len(velocity) == len(u):
        rate = (
            (velocity[dof_map[3]] - velocity[dof_map[0]]) * l
            + (velocity[dof_map[4]] - velocity[dof_map[1]]) * m
            + (velocity[dof_map[5]] - velocity[dof_map[2]]) * n
        ) / L
    _evaluate_uniaxial_for_recorder(mat_def, state, eps, rate, 0.0)
    var N = state.sig_t * A
    if axial_response:
        return [state.sig_t if material_stress else N]
    return [-N * l, -N * m, -N * n, N * l, N * m, N * n]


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
                mat_def.mat_type == UniMaterialTypeTag.PyLiq1,
                state.py_tz_qz,
                mat_def.p1,
                mat_def.p4,
                rate,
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
                mat_def.mat_type == UniMaterialTypeTag.PyLiq1,
                state.py_tz_qz,
                mat_def.p1,
                mat_def.p4,
                rate,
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
    var p_local: List[Float64] = []
    p_local.resize(elem.dof_count, 0.0)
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
    var p_local: List[Float64] = []
    p_local.resize(elem.dof_count, 0.0)
    for i in range(elem.dof_count):
        for m in range(elem.dir_count):
            p_local[i] += tlb[m][i] * q_basic[m]
    _two_node_link_add_pdelta_forces(ndm, ndf, elem, length, ul, q_basic, p_local)
    return p_local^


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
    var sec = sections_by_id[elem.section]

    if sec.type == "ElasticSection2d":
        if (
            sec.cbdi.enabled()
            or sec.elastic_force
            or sec.mixed_elastic
            or sec.shear_rigidity_y != 0.0
            or sec.hinge_radau.is_defined()
            or geom == GeomTransfTag.Corotational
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
                sec.E,
                sec.A,
                sec.I,
                node1.x,
                node1.y,
                node2.x,
                node2.y,
            )
        elif geom == GeomTransfTag.PDelta:
            k_global = beam2d_pdelta_global_stiffness(
                sec.E,
                sec.A,
                sec.I,
                node1.x,
                node1.y,
                node2.x,
                node2.y,
                u_elem,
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
    var sec = sections_by_id[elem.section]

    if sec.type == "ElasticSection2d":
        if geom == GeomTransfTag.Corotational or sec.shear_rigidity_y != 0.0:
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
                sec.E,
                sec.A,
                sec.I,
                node1.x,
                node1.y,
                node2.x,
                node2.y,
            )
        elif geom == GeomTransfTag.PDelta:
            k_global = beam2d_pdelta_global_stiffness(
                sec.E,
                sec.A,
                sec.I,
                node1.x,
                node1.y,
                node2.x,
                node2.y,
                u_elem,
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
        record_committed=elem.thermal_beam,
    )
    return f_global^


def _beam_integration_xi_for_section(integration: String, num_int_pts: Int, ip: Int) -> Float64:
    return beam_integration_xi_weight(integration, num_int_pts, ip)[0]


def _sync_force_beam_column2d_committed_basic_states(
    typed_nodes: List[NodeInput],
    typed_elements: List[ElementInput],
    ndf: Int,
    u: List[Float64],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut u_local: List[Float64],
):
    if ndf != 3:
        return
    for e in range(len(typed_elements)):
        ref elem = typed_elements[e]
        if elem.type_tag != ElementTypeTag.ForceBeamColumn2d or elem.cbdi.enabled():
            continue
        var num_int_pts = elem.num_int_pts
        var required_count = 3 + 2 * num_int_pts + 3
        if force_basic_counts[e] < required_count:
            continue
        var i1 = elem.node_index_1
        var i2 = elem.node_index_2
        var node1 = typed_nodes[i1]
        var node2 = typed_nodes[i2]
        var dx = node2.x - node1.x
        var dy = node2.y - node1.y
        var L = sqrt(dx * dx + dy * dy)
        if L == 0.0:
            abort("zero-length element")
        var c = dx / L
        var s = dy / L
        var dof_map: Array[Int, 6] = [
            node_dof_index(i1, 1, ndf),
            node_dof_index(i1, 2, ndf),
            node_dof_index(i1, 3, ndf),
            node_dof_index(i2, 1, ndf),
            node_dof_index(i2, 2, ndf),
            node_dof_index(i2, 3, ndf),
        ]
        u_local.resize(6, 0.0)
        u_local[0] = c * u[dof_map[0]] + s * u[dof_map[1]]
        u_local[1] = -s * u[dof_map[0]] + c * u[dof_map[1]]
        u_local[2] = u[dof_map[2]]
        u_local[3] = c * u[dof_map[3]] + s * u[dof_map[4]]
        u_local[4] = -s * u[dof_map[3]] + c * u[dof_map[4]]
        u_local[5] = u[dof_map[5]]

        var basic = force_beam_column2d_basic_displacement(
            L, u_local, elem.geom_tag == GeomTransfTag.Corotational
        )
        var basic_state_offset = force_basic_offsets[e] + 3 + 2 * num_int_pts
        force_basic_q[basic_state_offset] = basic[0]
        force_basic_q[basic_state_offset + 1] = basic[1]
        force_basic_q[basic_state_offset + 2] = basic[2]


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
) raises -> List[Float64]:
    # Generic recorder path must refresh from the current displacement state
    # because linear analyses do not keep the force-beam cache synchronized
    # with the post-solve displacement vector.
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
    var sec = sections_by_id[elem.section]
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
        return fiber_section2d_trial_resultants(definition, offset, eps0, kappa)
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
    var sec = sections_by_id[elem.section]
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

    var sec = sections_by_id[elem.section]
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
        sec.elastic_force or sec.mixed_elastic or has_shear or elem.cbdi.enabled()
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
    coupled_sections: CoupledSectionCache,
    fiber_material: Int = -1,
    fiber_y: Float64 = 0.0,
    fiber_z: Float64 = 0.0,
) raises -> List[Float64]:
    if fiber_material >= 0 and elem.type_tag == ElementTypeTag.ForceBeamColumn3d:
        if (
            elem.section < 0
            or elem.section >= len(fiber_section3d_index_by_id)
            or fiber_section3d_index_by_id[elem.section] < 0
            or section_no < 1
            or section_no > elem.num_int_pts
        ):
            abort("fiber recorder requires a forceBeamColumn3d fiber integration point")
        ref section = fiber_section3d_defs[fiber_section3d_index_by_id[elem.section]]
        if section.fiber_count <= 0 or section.nd_section or section.mixed:
            abort("fiber recorder requires a uniaxial FiberSection3d")
        var local_offset = elem_uniaxial_offsets[elem_index] - section.runtime_state_offset_base
        var point = section_no - 1
        var instance = local_offset // section.fiber_count + point
        var eps0 = force_basic_offsets[elem_index] + 5 + point
        return fiber_section3d_stress_strain(
            section,
            fiber_section3d_cells,
            uniaxial_defs,
            instance,
            fiber_material,
            fiber_y,
            fiber_z,
            force_basic_q[eps0],
            force_basic_q[eps0 + elem.num_int_pts],
            force_basic_q[eps0 + 2 * elem.num_int_pts],
        )
    if fiber_material >= 0:
        if elem.type_tag != ElementTypeTag.ForceBeamColumn2d or elem.section < 0:
            abort("fiber stressStrain recorder requires a 2D forceBeamColumn with Fiber section")
        ref section = sections_by_id[elem.section]
        if (
            section.type != "FiberSection2d"
            or section.nd_fiber
            or section.hinge_radau.is_defined()
            or section.mixed_point_count != 0
        ):
            abort("fiber stressStrain recorder requires a uniaxial Fiber section")
        var ip = section_no - 1
        if ip < 0 or ip >= elem.num_int_pts:
            abort("fiber stressStrain recorder section index out of range")
        var basic_offset = force_basic_offsets[elem_index]
        ref definition = fiber_section_defs[fiber_section_index_by_id[elem.section]]
        var state_offset = elem_uniaxial_offsets[elem_index] + ip * definition.fiber_count
        return fiber_section2d_fiber_stress_strain(
            definition,
            fiber_section_cells,
            state_offset,
            force_basic_q[basic_offset + 3 + ip],
            force_basic_q[basic_offset + 3 + elem.num_int_pts + ip],
            fiber_y,
            fiber_material,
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
        )
    abort("section recorder supports forceBeamColumn2d/3d or dispBeamColumn2d/3d only")


def _append_output(
    mut filenames: List[String],
    mut buffers: List[String],
    filename: String,
    line: String,
):
    for i in range(len(filenames)):
        if filenames[i] == filename:
            buffers[i] += line
            return
    filenames.append(filename)
    buffers.append(line)


def _output_buffer_index(
    mut filenames: List[String],
    mut buffers: List[String],
    mut filename_to_index: Dict[String, Int],
    filename: String,
) -> Int:
    var existing_index = filename_to_index.get(filename)
    if existing_index:
        return existing_index.value()
    var index = len(filenames)
    filenames.append(filename)
    buffers.append(String())
    filename_to_index[filename] = index
    return index


def _append_output(
    mut filenames: List[String],
    mut buffers: List[String],
    mut filename_to_index: Dict[String, Int],
    filename: String,
    line: String,
):
    var index = _output_buffer_index(filenames, buffers, filename_to_index, filename)
    buffers[index] += line


def _append_recorder_row(
    mut filenames: List[String], mut buffers: List[String], filename: String, values: List[Float64]
):
    for i in range(len(filenames)):
        if filenames[i] == filename:
            append_recorder_row(buffers[i], values)
            return
    filenames.append(filename)
    buffers.append(_format_values_line(values))


def _append_recorder_row(mut buffers: List[String], file_index: Int, values: List[Float64]) raises:
    if file_index < 0 or file_index >= len(buffers):
        abort("output buffer index out of range")
    append_recorder_row(buffers[file_index], values)


def _append_recorder_row(mut buffers: List[String], file_index: Int, value: Float64):
    append_recorder_row(buffers[file_index], value)


def _append_recorder_row(
    mut buffers: List[String],
    file_index: Int,
    values: List[Float64],
    recorder: RecorderInput,
    dofs: List[Int],
):
    append_recorder_row(buffers[file_index], values, dofs, recorder.dof_offset, recorder.dof_count)


def _append_material_recorder_rows(
    mut filenames: List[String],
    mut buffers: List[String],
    recorder: RecorderInput,
    recorder_elements: List[Int],
    elem_id_to_index: List[Int],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    uniaxial_states: List[UniMaterialState],
):
    var point = recorder.integration_point
    for i in range(recorder.element_count):
        var tag = recorder_elements[recorder.element_offset + i]
        var elem = elem_id_to_index[tag]
        if point > elem_uniaxial_counts[elem]:
            continue
        var offset = elem_uniaxial_offsets[elem] + point - 1
        ref state = uniaxial_states[elem_uniaxial_state_ids[offset]]
        _append_recorder_row(
            filenames,
            buffers,
            recorder.output + "_ele" + String(tag) + ".out",
            [state.sig_c, state.eps_c],
        )


def _has_recorder_type(recorders: List[RecorderInput], wanted_tag: Int) -> Bool:
    for r in range(len(recorders)):
        if recorders[r].type_tag == wanted_tag:
            return True
    return False


def _format_values_line(values: List[Float64]) -> String:
    var line = String()
    append_recorder_row(line, values)
    return line


def eval_zero_length_section2d(
    sec: SectionInput,
    section_id: Int,
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_state_ids: List[Int],
    elem_offset: Int,
    elem_state_count: Int,
    fiber_section_index_by_id: List[Int],
    mut fiber_section_defs: List[FiberSection2dDef],
    delta_axial: Float64,
    delta_shear_y: Float64,
    delta_curv: Float64,
) raises -> Tuple[Float64, Float64, Float64, Float64, Float64, Float64, Float64]:
    var axial_force = 0.0
    var shear_y = 0.0
    var moment_z = 0.0
    var k11 = 0.0
    var k12 = 0.0
    var k22 = 0.0
    var k_vy = 0.0
    if sec.type == "ElasticSection2d":
        k11 = sec.E * sec.A
        k22 = sec.E * sec.I
        axial_force = k11 * delta_axial
        moment_z = k22 * delta_curv
    elif sec.type == "AggregatorSection2d":
        (
            axial_force,
            shear_y,
            moment_z,
            k11,
            k_vy,
            k22,
        ) = aggregator_section2d_set_trial_from_offset(
            sec,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_offset,
            elem_state_count,
            delta_axial,
            delta_shear_y,
            delta_curv,
        )
    elif sec.type == "FiberSection2d":
        var sec_index = fiber_section_index_by_id[section_id]
        if sec_index < 0 or sec_index >= len(fiber_section_defs):
            abort("zeroLengthSection fiber section not found")
        ref sec_def = fiber_section_defs[sec_index]
        if elem_state_count != sec_def.fiber_count:
            abort("zeroLengthSection fiber state count mismatch")
        if elem_offset < 0 or elem_offset + elem_state_count > len(elem_uniaxial_state_ids):
            abort("zeroLengthSection fiber state range out of bounds")
        var resp = fiber_section2d_set_trial_from_offset(
            sec_def,
            uniaxial_states,
            elem_offset,
            elem_state_count,
            delta_axial,
            delta_curv,
        )
        axial_force = resp.axial_force
        moment_z = resp.moment_z
        k11 = resp.k11
        k12 = resp.k12
        k22 = resp.k22
    else:
        abort("zeroLengthSection requires FiberSection2d, ElasticSection2d, or AggregatorSection2d")
    return (axial_force, shear_y, moment_z, k11, k12, k22, k_vy)


def eval_zero_length_section3d(
    sec: SectionInput,
    sec_id: Int,
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_state_ids: List[Int],
    elem_offset: Int,
    elem_state_count: Int,
    fiber_section3d_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    delta_p: Float64,
    delta_vy: Float64,
    delta_vz: Float64,
    delta_t: Float64,
    delta_my: Float64,
    delta_mz: Float64,
    mut f_sec: List[Float64],
    mut k_sec: List[Float64],
) raises:
    for i in range(6):
        f_sec[i] = 0.0
    for i in range(36):
        k_sec[i] = 0.0
    if sec.type == "ElasticSection3d":
        var k_p = sec.E * sec.A
        var k_t = sec.G * sec.J
        var k_my = sec.E * sec.Iy
        var k_mz = sec.E * sec.Iz
        f_sec[0] = k_p * delta_p
        f_sec[3] = k_t * delta_t
        f_sec[4] = k_my * delta_my
        f_sec[5] = k_mz * delta_mz
        k_sec[0 * 6 + 0] = k_p
        k_sec[3 * 6 + 3] = k_t
        k_sec[4 * 6 + 4] = k_my
        k_sec[5 * 6 + 5] = k_mz
    elif sec.type == "AggregatorSection3d":
        var resp = aggregator_section3d_set_trial_from_offset(
            sec,
            uniaxial_defs,
            uniaxial_state_defs,
            uniaxial_states,
            elem_uniaxial_state_ids,
            elem_offset,
            elem_state_count,
            delta_p,
            delta_vy,
            delta_vz,
            delta_t,
            delta_my,
            delta_mz,
        )
        f_sec[0] = resp[0]
        f_sec[1] = resp[1]
        f_sec[2] = resp[2]
        f_sec[3] = resp[3]
        f_sec[4] = resp[4]
        f_sec[5] = resp[5]
        k_sec[0 * 6 + 0] = resp[6]
        k_sec[1 * 6 + 1] = resp[7]
        k_sec[2 * 6 + 2] = resp[8]
        k_sec[3 * 6 + 3] = resp[9]
        k_sec[4 * 6 + 4] = resp[10]
        k_sec[5 * 6 + 5] = resp[11]
    elif sec.type == "FiberSection3d":
        var sec_index = fiber_section3d_index_by_id[sec_id]
        if sec_index < 0 or sec_index >= len(fiber_section3d_defs):
            abort("zeroLengthSection 3D fiber section not found")
        ref sec_def = fiber_section3d_defs[sec_index]
        if elem_state_count != sec_def.fiber_count:
            abort("zeroLengthSection 3D fiber state count mismatch")
        var resp = fiber_section3d_set_trial_from_offset(
            sec_def,
            uniaxial_states,
            elem_offset,
            elem_state_count,
            delta_p,
            delta_my,
            delta_mz,
        )
        f_sec[0] = resp.axial_force
        f_sec[4] = resp.moment_y
        f_sec[5] = resp.moment_z
        k_sec[0 * 6 + 0] = resp.k11
        k_sec[0 * 6 + 4] = resp.k12
        k_sec[0 * 6 + 5] = resp.k13
        k_sec[4 * 6 + 0] = resp.k12
        k_sec[4 * 6 + 4] = resp.k22
        k_sec[4 * 6 + 5] = resp.k23
        k_sec[5 * 6 + 0] = resp.k13
        k_sec[5 * 6 + 4] = resp.k23
        k_sec[5 * 6 + 5] = resp.k33
        if sec.G > 0.0 and sec.J > 0.0:
            var k_t = sec.G * sec.J
            f_sec[3] = k_t * delta_t
            k_sec[3 * 6 + 3] = k_t
    else:
        abort(
            "zeroLengthSection (3D) requires FiberSection3d, ElasticSection3d, or"
            " AggregatorSection3d"
        )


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
    if surface.coupled_sections.contains(elem_index):
        ref entry = surface.coupled_sections.elements[
            surface.coupled_sections.index_by_element[elem_index]
        ]
        return entry.evaluate(u, False).force.copy()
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
            )
        return _beam2d_force_global_to_local(
            nodes[elem.node_index_1], nodes[elem.node_index_2], f_global
        )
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
        return _beam3d_force_global_to_local(
            elem, nodes[elem.node_index_1], nodes[elem.node_index_2], f_global
        )
    abort(
        "element_local_force recorder supports zeroLength, twoNodeLink, "
        "elasticBeamColumn2d/3d, forceBeamColumn2d/3d, or dispBeamColumn2d/3d only"
    )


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
) raises -> List[Float64]:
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
    abort("element_basic_force recorder supports zeroLength and twoNodeLink only")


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
        var length = sqrt((reference * reference).reduce_add())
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
    abort(
        "element_deformation recorder supports zeroLength, twoNodeLink, "
        "or beam-column 2d elements only"
    )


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


def _scaled_forces(F_total: List[Float64], scale: Float64) -> List[Float64]:
    var scaled: List[Float64] = []
    scaled.resize(len(F_total), 0.0)
    for i in range(len(F_total)):
        scaled[i] = F_total[i] * scale
    return scaled^


def _update_envelope(
    filename: String,
    values: List[Float64],
    mut envelope_files: List[String],
    mut envelope_min: List[List[Float64]],
    mut envelope_max: List[List[Float64]],
    mut envelope_abs: List[List[Float64]],
):
    for i in range(len(envelope_files)):
        if envelope_files[i] == filename:
            for j in range(len(values)):
                var value = values[j]
                if value < envelope_min[i][j]:
                    envelope_min[i][j] = value
                if value > envelope_max[i][j]:
                    envelope_max[i][j] = value
                var abs_val = abs(value)
                if abs_val > envelope_abs[i][j]:
                    envelope_abs[i][j] = abs_val
            return
    var mins: List[Float64] = []
    var maxs: List[Float64] = []
    var abss: List[Float64] = []
    mins.resize(len(values), 0.0)
    maxs.resize(len(values), 0.0)
    abss.resize(len(values), 0.0)
    for j in range(len(values)):
        mins[j] = values[j]
        maxs[j] = values[j]
        abss[j] = abs(values[j])
    envelope_files.append(filename)
    envelope_min.append(mins^)
    envelope_max.append(maxs^)
    envelope_abs.append(abss^)


def _merge_envelope_rows(
    previous: String, minima: List[Float64], maxima: List[Float64], absolute: List[Float64]
) -> String:
    if previous.byte_length() == 0:
        return (
            _format_values_line(minima)
            + _format_values_line(maxima)
            + _format_values_line(absolute)
        )
    var lines = previous.split("\n")
    var combined = String()
    for row in range(3):
        var values = minima.copy()
        if row == 1:
            values = maxima.copy()
        elif row == 2:
            values = absolute.copy()
        var columns = lines[row].split(" ")
        for j in range(len(values)):
            try:
                var prior = atof(StringSpan(columns[j]))
                values[j] = min(prior, values[j]) if row == 0 else max(prior, values[j])
            except:
                abort("invalid stored recorder envelope value")
        combined += _format_values_line(values)
    return combined


def _flush_envelope_outputs(
    envelope_files: List[String],
    envelope_min: List[List[Float64]],
    envelope_max: List[List[Float64]],
    envelope_abs: List[List[Float64]],
    mut output_files: List[String],
    mut output_buffers: List[String],
):
    var output_file_index = Dict[String, Int]()
    for i in range(len(output_files)):
        output_file_index[output_files[i]] = i
    _flush_envelope_outputs(
        envelope_files,
        envelope_min,
        envelope_max,
        envelope_abs,
        output_files,
        output_buffers,
        output_file_index,
    )


def _flush_envelope_outputs(
    envelope_files: List[String],
    envelope_min: List[List[Float64]],
    envelope_max: List[List[Float64]],
    envelope_abs: List[List[Float64]],
    mut output_files: List[String],
    mut output_buffers: List[String],
    mut output_file_index: Dict[String, Int],
):
    for i in range(len(envelope_files)):
        var index = _output_buffer_index(
            output_files, output_buffers, output_file_index, envelope_files[i]
        )
        output_buffers[index] = _merge_envelope_rows(
            output_buffers[index], envelope_min[i], envelope_max[i], envelope_abs[i]
        )


def _solve_linear_system(
    mut A: List[List[Float64]], mut b: List[Float64], mut x: List[Float64]
) -> Bool:
    var n = len(b)
    if len(A) != n:
        return False
    x.resize(n, 0.0)
    for i in range(n):
        if len(A[i]) != n:
            return False

    var flat: List[Float64] = []
    flat.resize(n * n, 0.0)
    for row in range(n):
        for col in range(n):
            flat[row * n + col] = A[row][col]

    var eps = 1.0e-18
    for i in range(n):
        var pivot = i
        var max_val = abs(flat[i * n + i])
        for r in range(i + 1, n):
            var candidate = abs(flat[r * n + i])
            if candidate > max_val:
                max_val = candidate
                pivot = r
        if max_val <= eps:
            return False
        if pivot != i:
            var pivot_base = pivot * n
            var row_base = i * n
            for col in range(n):
                var tmp = flat[row_base + col]
                flat[row_base + col] = flat[pivot_base + col]
                flat[pivot_base + col] = tmp
            var tb = b[i]
            b[i] = b[pivot]
            b[pivot] = tb

        var piv = flat[i * n + i]
        for j in range(i, n):
            flat[i * n + j] /= piv
        b[i] /= piv

        for r in range(i + 1, n):
            var factor = flat[r * n + i]
            if factor == 0.0:
                continue
            for c in range(i, n):
                flat[r * n + c] -= factor * flat[i * n + c]
            b[r] -= factor * b[i]

    for i in range(n - 1, -1, -1):
        var s = b[i]
        for j in range(i + 1, n):
            s -= flat[i * n + j] * x[j]
        x[i] = s
    return True


def _collapse_vector_by_mpc_into(
    values: List[Float64],
    row_offsets: List[Int],
    dof_pool: List[Int],
    coeff_pool: List[Float64],
    mut out: List[Float64],
):
    _ensure_zero_vector(out, len(values))
    for i in range(len(values)):
        var row_start = row_offsets[i]
        var row_end = row_offsets[i + 1]
        for row_term in range(row_start, row_end):
            out[dof_pool[row_term]] += coeff_pool[row_term] * values[i]


def _collapse_vector_by_mpc(
    values: List[Float64],
    row_offsets: List[Int],
    dof_pool: List[Int],
    coeff_pool: List[Float64],
) -> List[Float64]:
    var out = List[Float64]()
    _collapse_vector_by_mpc_into(values, row_offsets, dof_pool, coeff_pool, out)
    return out^


def _collapse_vector_by_mpc_reusing(
    mut values: List[Float64],
    row_offsets: List[Int],
    dof_pool: List[Int],
    coeff_pool: List[Float64],
    mut work: List[Float64],
):
    _collapse_vector_by_mpc_into(values, row_offsets, dof_pool, coeff_pool, work)
    swap(values, work)


def _collapse_load_keeping_restrained(
    values: List[Float64],
    row_offsets: List[Int],
    dof_pool: List[Int],
    coeff_pool: List[Float64],
) -> List[Float64]:
    """Collapse a load vector through the constraints without losing restrained DOFs.

    A restrained DOF has no representative, so `_collapse_vector_by_mpc` drops
    its entry. The solve never reads those entries, but a reaction is the
    internal force minus this load, so they have to survive.
    """
    var out = _collapse_vector_by_mpc(values, row_offsets, dof_pool, coeff_pool)
    for i in range(len(values)):
        if row_offsets[i] == row_offsets[i + 1]:
            out[i] = values[i]
    return out^


def _build_reduced_diagonal_matrix_by_mpc(
    diag_values: List[Float64],
    free_index_by_dof: List[Int],
    row_offsets: List[Int],
    dof_pool: List[Int],
    coeff_pool: List[Float64],
) -> List[List[Float64]]:
    var free_count = len(free_index_by_dof)
    var max_free = -1
    for i in range(free_count):
        if free_index_by_dof[i] > max_free:
            max_free = free_index_by_dof[i]
    free_count = max_free + 1

    var out: List[List[Float64]] = []
    for _ in range(free_count):
        var row: List[Float64] = []
        row.resize(free_count, 0.0)
        out.append(row^)

    for i in range(len(diag_values)):
        var mass = diag_values[i]
        if mass == 0.0:
            continue
        var row_start = row_offsets[i]
        var row_end = row_offsets[i + 1]
        for term_i in range(row_start, row_end):
            var reduced_i = free_index_by_dof[dof_pool[term_i]]
            if reduced_i < 0:
                continue
            var coeff_i = coeff_pool[term_i]
            for term_j in range(row_start, row_end):
                var reduced_j = free_index_by_dof[dof_pool[term_j]]
                if reduced_j < 0:
                    continue
                out[reduced_i][reduced_j] += mass * coeff_i * coeff_pool[term_j]
    return out^


def _collapse_matrix_by_mpc(
    matrix: List[List[Float64]],
    row_offsets: List[Int],
    dof_pool: List[Int],
    coeff_pool: List[Float64],
) -> List[List[Float64]]:
    var n = len(matrix)
    var out: List[List[Float64]] = []
    for _ in range(n):
        var row: List[Float64] = []
        row.resize(n, 0.0)
        out.append(row^)
    for i in range(n):
        var row_i_start = row_offsets[i]
        var row_i_end = row_offsets[i + 1]
        if row_i_start == row_i_end:
            continue
        for j in range(n):
            var value = matrix[i][j]
            if value == 0.0:
                continue
            var row_j_start = row_offsets[j]
            var row_j_end = row_offsets[j + 1]
            if row_j_start == row_j_end:
                continue
            for term_i in range(row_i_start, row_i_end):
                var reduced_i = dof_pool[term_i]
                var coeff_i = coeff_pool[term_i]
                for term_j in range(row_j_start, row_j_end):
                    out[reduced_i][dof_pool[term_j]] += coeff_i * value * coeff_pool[term_j]
    return out^


def _enforce_mpc_values(
    mut values: List[Float64],
    constrained: List[Bool],
    slave_dof: List[Bool],
    row_offsets: List[Int],
    dof_pool: List[Int],
    coeff_pool: List[Float64],
    preserve_single_point_values: Bool = False,
):
    for i in range(len(values)):
        if slave_dof[i]:
            var value = 0.0
            var row_start = row_offsets[i]
            var row_end = row_offsets[i + 1]
            for row_term in range(row_start, row_end):
                value += coeff_pool[row_term] * values[dof_pool[row_term]]
            values[i] = value
        elif constrained[i] and not preserve_single_point_values:
            values[i] = 0.0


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
            )
        for j in range(elem.dof_count):
            internal_force[_elem_dof(elem, j)] += correction[j]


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
) -> List[Float64]:
    if recorder.type_tag == RecorderTypeTag.ContinuumResponse:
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
    if recorder.integration_point < 0:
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
    if elem.type == "bbarQuad" and not want_state:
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
