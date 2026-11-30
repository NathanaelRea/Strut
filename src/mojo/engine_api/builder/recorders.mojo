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
