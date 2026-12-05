from std.collections import Dict, List
from std.os import abort
from std.pathlib import Path

from elements import ForceBeamColumn2dScratch
from solver.dof import node_dof_index, require_dof_in_range
from solver.run_case.analysis.transient_state import TransientState
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.helpers import _format_values_line, _output_buffer_index
from solver.run_case.input_types import RecorderInput
from solver.run_case.recorder_text import append_recorder_row
from solver.time_series import find_time_series_input
from strut_io import output_file_path
from tag_types import ElementTypeTag, GeomTransfTag, RecorderTypeTag
from .responses import _select_element_recorder_dofs


struct RecorderTarget:
    comptime Node = 0
    comptime Element = 1
    comptime Section = 2
    comptime Drift = 3
    comptime Eigenvalues = 4
    comptime ModeShape = 5


def recorder_filename[target: Int](output: String, first: Int = 0, second: Int = 0) -> String:
    comptime if target == RecorderTarget.Node:
        return output + "_node" + String(first) + ".out"
    elif target == RecorderTarget.Element:
        return output + "_ele" + String(first) + ".out"
    elif target == RecorderTarget.Section:
        return output + "_ele" + String(first) + "_sec" + String(second) + ".out"
    elif target == RecorderTarget.Drift:
        return output + "_i" + String(first) + "_j" + String(second) + ".out"
    elif target == RecorderTarget.Eigenvalues:
        return output + "_eigenvalues.out"
    else:
        return output + "_mode" + String(first) + "_node" + String(second) + ".out"


struct RecorderOutput[indexed: Bool, overwrite: Bool](Movable):
    var envelope_files: List[String]
    var envelope_min: List[List[Float64]]
    var envelope_max: List[List[Float64]]
    var envelope_abs: List[List[Float64]]
    var output_file_index: Dict[String, Int]
    var recorder_node_dof_index_offsets: List[Int]
    var recorder_node_file_index_offsets: List[Int]
    var recorder_node_time_series_index: List[Int]
    var recorder_element_index_offsets: List[Int]
    var recorder_element_file_index_offsets: List[Int]
    var recorder_section_file_index_offsets: List[Int]
    var recorder_drift_i_dof_index: List[Int]
    var recorder_drift_j_dof_index: List[Int]
    var recorder_drift_denominator: List[Float64]
    var recorder_drift_file_index: List[Int]
    var recorder_node_dof_indices: List[Int]
    var recorder_node_file_indices: List[Int]
    var recorder_element_indices: List[Int]
    var recorder_element_file_indices: List[Int]
    var recorder_section_file_indices: List[Int]

    def __init__(out self):
        self.envelope_files = []
        self.envelope_min = []
        self.envelope_max = []
        self.envelope_abs = []
        self.output_file_index = {}
        self.recorder_node_dof_index_offsets = []
        self.recorder_node_file_index_offsets = []
        self.recorder_node_time_series_index = []
        self.recorder_element_index_offsets = []
        self.recorder_element_file_index_offsets = []
        self.recorder_section_file_index_offsets = []
        self.recorder_drift_i_dof_index = []
        self.recorder_drift_j_dof_index = []
        self.recorder_drift_denominator = []
        self.recorder_drift_file_index = []
        self.recorder_node_dof_indices = []
        self.recorder_node_file_indices = []
        self.recorder_element_indices = []
        self.recorder_element_file_indices = []
        self.recorder_section_file_indices = []

    def index_existing_outputs(mut self, files: List[String]):
        for i in range(len(self.output_file_index), len(files)):
            self.output_file_index[files[i]] = i

    def append_named(
        mut self,
        mut files: List[String],
        mut buffers: List[String],
        name: String,
        values: List[Float64],
    ):
        var index = _output_buffer_index(files, buffers, self.output_file_index, name)
        append_recorder_row(buffers[index], values)

    def prepare_indexed_outputs(
        mut self,
        model: AnalysisModel,
        transient_state: TransientState,
        standard_newmark: Bool,
        mut force_beam_column2d_scratch: ForceBeamColumn2dScratch,
        mut transient_output_files: List[String],
        mut transient_output_buffers: List[String],
    ):
        ref recorders = model.recorders
        ref recorder_nodes_pool = model.recorder_nodes_pool
        ref recorder_elements_pool = model.recorder_elements_pool
        ref recorder_dofs_pool = model.recorder_dofs_pool
        ref recorder_sections_pool = model.recorder_sections_pool
        ref typed_nodes = model.assembly.typed_nodes
        ref id_to_index = model.assembly.id_to_index
        ref elem_id_to_index = model.assembly.elem_id_to_index
        ref elem_type_tags = model.assembly.elem_type_tags
        ref elem_geom_tags = model.assembly.elem_geom_tags
        ref elem_uniaxial_counts = model.assembly.elem_uniaxial_counts
        var elem_count = len(model.assembly.typed_elements)
        var ndf = model.assembly.ndf
        var ndm = model.assembly.ndm
        if len(transient_output_files) != len(transient_output_buffers):
            abort("output files/buffers length mismatch")

        self.index_existing_outputs(transient_output_files)

        var recorder_count = len(recorders)
        self.recorder_node_dof_index_offsets.resize(recorder_count, -1)
        self.recorder_node_file_index_offsets.resize(recorder_count, -1)
        self.recorder_node_time_series_index.resize(recorder_count, -1)
        self.recorder_element_index_offsets.resize(recorder_count, -1)
        self.recorder_element_file_index_offsets.resize(recorder_count, -1)
        self.recorder_section_file_index_offsets.resize(recorder_count, -1)
        self.recorder_drift_i_dof_index.resize(recorder_count, -1)
        self.recorder_drift_j_dof_index.resize(recorder_count, -1)
        self.recorder_drift_denominator.resize(recorder_count, 0.0)
        self.recorder_drift_file_index.resize(recorder_count, -1)

        for r in range(recorder_count):
            var rec = recorders[r]

            if (
                rec.type_tag == RecorderTypeTag.NodeDisplacement
                or rec.type_tag == RecorderTypeTag.NodeVelocity
                or rec.type_tag == RecorderTypeTag.NodeAcceleration
                or rec.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement
                or rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration
                or rec.type_tag == RecorderTypeTag.NodeReaction
            ):
                self.recorder_node_dof_index_offsets[r] = len(self.recorder_node_dof_indices)
                self.recorder_node_file_index_offsets[r] = len(self.recorder_node_file_indices)
                if (
                    rec.type_tag == RecorderTypeTag.NodeAcceleration
                    or rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration
                ) and rec.time_series_tag >= 0:
                    var ts_index = find_time_series_input(model.time_series, rec.time_series_tag)
                    if ts_index < 0:
                        abort("recorder time series not found")
                    self.recorder_node_time_series_index[r] = ts_index
                for nidx in range(rec.node_count):
                    var node_id = recorder_nodes_pool[rec.node_offset + nidx]
                    if node_id >= len(id_to_index) or id_to_index[node_id] < 0:
                        abort("recorder node not found")
                    var node_index = id_to_index[node_id]
                    var file_index = -1
                    if not rec.sink:
                        var filename = recorder_filename[RecorderTarget.Node](rec.output, node_id)
                        file_index = _output_buffer_index(
                            transient_output_files,
                            transient_output_buffers,
                            self.output_file_index,
                            filename,
                        )
                    self.recorder_node_file_indices.append(file_index)
                    for j in range(rec.dof_count):
                        var dof = recorder_dofs_pool[rec.dof_offset + j]
                        self.recorder_node_dof_indices.append(
                            model.assembly.node_response_dof(node_index, dof)
                        )

            var section_recorder = (
                rec.type_tag == RecorderTypeTag.SectionForce
                or rec.type_tag == RecorderTypeTag.SectionDeformation
                or rec.type_tag == RecorderTypeTag.SectionFiberStressStrain
            )
            if (
                section_recorder
                or rec.type_tag == RecorderTypeTag.ElementForce
                or rec.type_tag == RecorderTypeTag.QuadStress
                or rec.type_tag == RecorderTypeTag.QuadStrain
                or rec.type_tag == RecorderTypeTag.QuadState
                or rec.type_tag == RecorderTypeTag.SfiWallResponse
                or rec.type_tag == RecorderTypeTag.ContinuumResponse
                or rec.type_tag == RecorderTypeTag.ASDResponse
                or rec.type_tag == RecorderTypeTag.ElementLocalForce
                or rec.type_tag == RecorderTypeTag.ElementBasicForce
                or rec.type_tag == RecorderTypeTag.ElementDeformation
                or rec.type_tag == RecorderTypeTag.EnvelopeElementForce
                or rec.type_tag == RecorderTypeTag.EnvelopeElementLocalForce
            ):
                self.recorder_element_index_offsets[r] = len(self.recorder_element_indices)
                if not section_recorder:
                    self.recorder_element_file_index_offsets[r] = len(
                        self.recorder_element_file_indices
                    )
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    if elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
                        abort("recorder element not found")
                    var elem_index = elem_id_to_index[elem_id]
                    self.recorder_element_indices.append(elem_index)
                    if (
                        standard_newmark
                        and ndm == 2
                        and ndf == 3
                        and rec.type_tag == RecorderTypeTag.ElementForce
                        and transient_state.stage >= rec.start_stage
                        and transient_state.stage < rec.end_stage
                        and elem_type_tags[elem_index] == ElementTypeTag.ElasticBeamColumn2d
                        and elem_geom_tags[elem_index] == GeomTransfTag.PDelta
                        and elem_uniaxial_counts[elem_index] == 0
                    ):
                        if len(force_beam_column2d_scratch.recorder_force_slots) == 0:
                            force_beam_column2d_scratch.recorder_force_slots.resize(elem_count, -1)
                        if force_beam_column2d_scratch.recorder_force_slots[elem_index] < 0:
                            force_beam_column2d_scratch.recorder_force_slots[elem_index] = len(
                                force_beam_column2d_scratch.recorder_forces
                            )
                            force_beam_column2d_scratch.recorder_forces.append(
                                Array[Float64, 6](fill=0.0)
                            )
                    if not section_recorder:
                        var file_index = -1
                        if not rec.sink:
                            var filename = recorder_filename[RecorderTarget.Element](
                                rec.output, elem_id
                            )
                            file_index = _output_buffer_index(
                                transient_output_files,
                                transient_output_buffers,
                                self.output_file_index,
                                filename,
                            )
                        self.recorder_element_file_indices.append(file_index)

            if section_recorder:
                self.recorder_section_file_index_offsets[r] = len(
                    self.recorder_section_file_indices
                )
                for eidx in range(rec.element_count):
                    var elem_id = recorder_elements_pool[rec.element_offset + eidx]
                    for sidx in range(rec.section_count):
                        var sec_no = recorder_sections_pool[rec.section_offset + sidx]
                        var file_index = -1
                        if not rec.sink:
                            var filename = recorder_filename[RecorderTarget.Section](
                                rec.output, elem_id, sec_no
                            )
                            file_index = _output_buffer_index(
                                transient_output_files,
                                transient_output_buffers,
                                self.output_file_index,
                                filename,
                            )
                        self.recorder_section_file_indices.append(file_index)

            if rec.type_tag == RecorderTypeTag.Drift:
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
                var node_i = typed_nodes[i_idx]
                var node_j = typed_nodes[j_idx]
                if perp_dirn == 3 and (not node_i.has_z or not node_j.has_z):
                    abort("drift perp_dirn=3 requires z coordinates")
                var dx = node_j.z - node_i.z
                if perp_dirn == 1:
                    dx = node_j.x - node_i.x
                elif perp_dirn == 2:
                    dx = node_j.y - node_i.y
                if dx == 0.0:
                    abort("drift denominator is zero")
                self.recorder_drift_i_dof_index[r] = node_dof_index(i_idx, dof, ndf)
                self.recorder_drift_j_dof_index[r] = node_dof_index(j_idx, dof, ndf)
                self.recorder_drift_denominator[r] = dx
                var file_index = -1
                if not rec.sink:
                    var filename = recorder_filename[RecorderTarget.Drift](
                        rec.output, i_node, j_node
                    )
                    file_index = _output_buffer_index(
                        transient_output_files,
                        transient_output_buffers,
                        self.output_file_index,
                        filename,
                    )
                self.recorder_drift_file_index[r] = file_index

    @always_inline
    def node_dof_index_base(
        self, model: AnalysisModel, rec: RecorderInput, r: Int, nidx: Int
    ) -> Int:
        comptime if Self.indexed:
            return self.recorder_node_dof_index_offsets[r] + nidx * rec.dof_count
        else:
            var node_id = model.recorder_nodes_pool[rec.node_offset + nidx]
            return model.assembly.id_to_index[node_id] * model.assembly.ndf

    @always_inline
    def node_dof(self, model: AnalysisModel, rec: RecorderInput, base: Int, column: Int) -> Int:
        comptime if Self.indexed:
            return self.recorder_node_dof_indices[base + column]
        else:
            var dof = model.recorder_dofs_pool[rec.dof_offset + column]
            return model.assembly.node_response_dof(base // model.assembly.ndf, dof)

    @always_inline
    def element_index(self, model: AnalysisModel, rec: RecorderInput, r: Int, eidx: Int) -> Int:
        comptime if Self.indexed:
            return self.recorder_element_indices[self.recorder_element_index_offsets[r] + eidx]
        else:
            var elem_id = model.recorder_elements_pool[rec.element_offset + eidx]
            ref index = model.assembly.elem_id_to_index
            if elem_id >= len(index) or index[elem_id] < 0:
                abort("recorder element not found")
            return index[elem_id]

    @always_inline
    def output_index[target: Int](self, rec: RecorderInput, r: Int, first: Int, second: Int) -> Int:
        comptime if target == RecorderTarget.Node:
            return self.recorder_node_file_indices[self.recorder_node_file_index_offsets[r] + first]
        elif target == RecorderTarget.Element:
            return self.recorder_element_file_indices[
                self.recorder_element_file_index_offsets[r] + first
            ]
        elif target == RecorderTarget.Section:
            return self.recorder_section_file_indices[
                self.recorder_section_file_index_offsets[r] + first * rec.section_count + second
            ]
        else:
            return self.recorder_drift_file_index[r]

    @always_inline
    def filename[
        target: Int
    ](self, model: AnalysisModel, rec: RecorderInput, first: Int, second: Int) -> String:
        comptime if target == RecorderTarget.Node:
            return recorder_filename[target](
                rec.output, model.recorder_nodes_pool[rec.node_offset + first]
            )
        elif target == RecorderTarget.Element:
            return recorder_filename[target](
                rec.output, model.recorder_elements_pool[rec.element_offset + first]
            )
        elif target == RecorderTarget.Section:
            return recorder_filename[target](
                rec.output,
                model.recorder_elements_pool[rec.element_offset + first],
                model.recorder_sections_pool[rec.section_offset + second],
            )
        else:
            return recorder_filename[target](rec.output, rec.i_node, rec.j_node)

    @always_inline
    def emit[
        target: Int, select_dofs: Bool = False, select_envelope_dofs: Bool = True
    ](
        mut self,
        model: AnalysisModel,
        rec: RecorderInput,
        r: Int,
        first: Int,
        second: Int,
        mut files: List[String],
        mut buffers: List[String],
        out_dir: Optional[Path],
        values: List[Float64],
        envelope: Bool = False,
    ) raises:
        if rec.sink:
            var sink = rec.sink.value()
            var count = 0
            comptime if Self.indexed and select_dofs:
                if not envelope or select_envelope_dofs:
                    count = rec.dof_count
            sink[].fields(
                Span(unsafe_ptr=values.unsafe_ptr(), length=len(values)),
                model.recorder_dofs_pool,
                rec.dof_offset,
                count,
                rec.sink_stride,
            )
            return
        if envelope:
            comptime if Self.indexed:
                var file_index = self.output_index[target](rec, r, first, second)
                comptime if select_dofs and select_envelope_dofs:
                    var selected = _select_element_recorder_dofs(
                        values, rec, model.recorder_dofs_pool
                    )
                    self.track_envelope(files[file_index], selected)
                else:
                    self.track_envelope(files[file_index], values)
            else:
                var filename = self.filename[target](model, rec, first, second)
                self.track_envelope(filename, values)
            return
        comptime if Self.indexed:
            var file_index = self.output_index[target](rec, r, first, second)
            comptime if select_dofs:
                if not envelope or select_envelope_dofs:
                    _append_recorder_row(buffers, file_index, values, rec, model.recorder_dofs_pool)
                    return
            _append_recorder_row(buffers, file_index, values)
        else:
            var filename = self.filename[target](model, rec, first, second)
            comptime if Self.overwrite:
                output_file_path(out_dir.value(), filename).write_text(_format_values_line(values))
            else:
                self.append_named(files, buffers, filename, values)

    @always_inline
    def track_envelope(mut self, filename: String, values: List[Float64]):
        _update_envelope(
            filename,
            values,
            self.envelope_files,
            self.envelope_min,
            self.envelope_max,
            self.envelope_abs,
        )

    def finish(
        mut self, mut files: List[String], mut buffers: List[String], out_dir: Optional[Path] = None
    ) raises:
        comptime if Self.overwrite:
            for i in range(len(self.envelope_files)):
                var line = String()
                line += _format_values_line(self.envelope_min[i])
                line += _format_values_line(self.envelope_max[i])
                line += _format_values_line(self.envelope_abs[i])
                output_file_path(out_dir.value(), self.envelope_files[i]).write_text(line)
        elif Self.indexed:
            _flush_envelope_outputs(
                self.envelope_files,
                self.envelope_min,
                self.envelope_max,
                self.envelope_abs,
                files,
                buffers,
                self.output_file_index,
            )
        else:
            _flush_envelope_outputs(
                self.envelope_files,
                self.envelope_min,
                self.envelope_max,
                self.envelope_abs,
                files,
                buffers,
            )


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
