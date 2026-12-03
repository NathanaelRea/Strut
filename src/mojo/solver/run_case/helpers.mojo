from elements.force_beam_column2d import force_beam_column2d_basic_displacement
from std.collections import Dict, List
from std.math import sqrt
from std.os import abort
from std.time import perf_counter_ns

from elements.utils import _ensure_zero_vector
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_set_trial_strain,
)
from solver.dof import node_dof_index
from solver.run_case.input_types import (
    ElementInput,
    NodeInput,
    RecorderInput,
    SectionInput,
)
from solver.run_case.recorder_text import append_recorder_row
from sections import (
    FiberSection2dDef,
    FiberSection3dDef,
    fiber_section2d_set_trial_from_offset,
    fiber_section3d_set_trial_from_offset,
)
from tag_types import ElementTypeTag, GeomTransfTag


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
        k_vy = sec.shear_rigidity_y
        shear_y = k_vy * delta_shear_y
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
        f_sec[1] = sec.shear_rigidity_y * delta_vy
        f_sec[2] = sec.shear_rigidity_z * delta_vz
        k_sec[1 * 6 + 1] = sec.shear_rigidity_y
        k_sec[2 * 6 + 2] = sec.shear_rigidity_z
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


def _scaled_forces(F_total: List[Float64], scale: Float64) -> List[Float64]:
    var scaled: List[Float64] = []
    scaled.resize(len(F_total), 0.0)
    for i in range(len(F_total)):
        scaled[i] = F_total[i] * scale
    return scaled^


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
