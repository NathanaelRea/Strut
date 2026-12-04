from solver.run_case.input_types import RecorderInput
from tag_types import RecorderTypeTag
from engine_api.case_builder import CaseBuilder


def add_node_recorder(
    mut self: CaseBuilder, var recorder: RecorderInput, node: Int, dofs: List[Int]
):
    recorder.node_offset = len(self.input.recorder_nodes_pool)
    recorder.node_count = 1
    self.input.recorder_nodes_pool.append(node)
    recorder.dof_offset = len(self.input.recorder_dofs_pool)
    recorder.dof_count = len(dofs)
    for dof in dofs:
        self.input.recorder_dofs_pool.append(dof)
    recorder.start_stage = len(self.input.stages)
    self.input.recorders.append(recorder^)


def add_element_recorder(
    mut self: CaseBuilder,
    var recorder: RecorderInput,
    element: Int,
    dofs: List[Int],
    section: Optional[Int] = None,
):
    recorder.element_offset = len(self.input.recorder_elements_pool)
    recorder.element_count = 1
    self.input.recorder_elements_pool.append(element)
    if len(dofs):
        recorder.dof_offset = len(self.input.recorder_dofs_pool)
        recorder.dof_count = len(dofs)
        for dof in dofs:
            self.input.recorder_dofs_pool.append(dof)
    if section:
        recorder.section_offset = len(self.input.recorder_sections_pool)
        recorder.section_count = 1
        self.input.recorder_sections_pool.append(section.value())
    recorder.start_stage = len(self.input.stages)
    self.input.recorders.append(recorder^)


def has_force_beam_fiber_section(self: CaseBuilder, ids: List[Int]) -> Bool:
    var suffix = String(self.dimension) + "d"
    var beam_type = "forceBeamColumn" + suffix
    var section_type = "FiberSection" + suffix
    for element in self.input.elements:
        if element.id not in ids:
            continue
        if element.type != beam_type and not (
            self.dimension == 2 and element.type == "dispBeamColumn2d"
        ):
            return False
        var found = False
        for section in self.input.sections:
            if section.id == element.section and section.type == section_type:
                found = True
                break
        if not found:
            return False
    return len(ids) > 0


def add_drift_recorder(
    mut self: CaseBuilder, output: String, i_node: Int, j_node: Int, dof: Int, perp: Int
):
    var recorder = RecorderInput()
    recorder.type_tag = RecorderTypeTag.Drift
    recorder.output = output
    recorder.i_node = i_node
    recorder.j_node = j_node
    recorder.drift_dof = dof
    recorder.perp_dirn = perp
    recorder.start_stage = len(self.input.stages)
    self.input.recorders.append(recorder^)


def sample_displacement_recorders(mut self: CaseBuilder):
    for i in range(len(self.input.recorders)):
        if self.input.recorders[i].type_tag == RecorderTypeTag.NodeDisplacement:
            self.analysis_state.pending_samples.append(i)


def register_recorder_group(mut self: CaseBuilder, tag: Int):
    self.analysis_state.active_recorder_tags.append(tag)
    self.analysis_state.recorder_tags.resize(len(self.input.recorders), tag)


def remove_recorders(mut self: CaseBuilder, tag: Optional[Int] = None) raises:
    if tag and tag.value() not in self.analysis_state.active_recorder_tags:
        raise Error("unknown recorder tag")
    var stage = len(self.input.stages)
    for i in range(len(self.input.recorders) - 1, -1, -1):
        var group = self.analysis_state.recorder_tags[i]
        if group not in self.analysis_state.active_recorder_tags or (tag and group != tag.value()):
            continue
        if self.input.recorders[i].start_stage < stage:
            self.input.recorders[i].end_stage = stage
        else:
            _ = self.input.recorders.pop(i)
            _ = self.analysis_state.recorder_tags.pop(i)
            self.analysis_state.recorder_pools_need_compaction = True
    if not tag:
        self.analysis_state.active_recorder_tags.clear()
    else:
        for i in range(len(self.analysis_state.active_recorder_tags)):
            if self.analysis_state.active_recorder_tags[i] == tag.value():
                _ = self.analysis_state.active_recorder_tags.pop(i)
                break


def compact_recorder_pools(mut self: CaseBuilder):
    if not self.analysis_state.recorder_pools_need_compaction:
        return
    var nodes: List[Int] = []
    var dofs: List[Int] = []
    var elements: List[Int] = []
    var modes: List[Int] = []
    var sections: List[Int] = []
    for i in range(len(self.input.recorders)):
        ref recorder = self.input.recorders[i]
        compact_pool(
            nodes, self.input.recorder_nodes_pool, recorder.node_offset, recorder.node_count
        )
        compact_pool(dofs, self.input.recorder_dofs_pool, recorder.dof_offset, recorder.dof_count)
        compact_pool(
            elements,
            self.input.recorder_elements_pool,
            recorder.element_offset,
            recorder.element_count,
        )
        compact_pool(
            modes, self.input.recorder_modes_pool, recorder.mode_offset, recorder.mode_count
        )
        compact_pool(
            sections,
            self.input.recorder_sections_pool,
            recorder.section_offset,
            recorder.section_count,
        )
    self.input.recorder_nodes_pool = nodes^
    self.input.recorder_dofs_pool = dofs^
    self.input.recorder_elements_pool = elements^
    self.input.recorder_modes_pool = modes^
    self.input.recorder_sections_pool = sections^


def compact_pool(mut destination: List[Int], source: List[Int], mut offset: Int, count: Int):
    var old_offset = offset
    offset = len(destination) if count > 0 else 0
    for i in range(count):
        destination.append(source[old_offset + i])
