from solver.run_case.input_types import RecorderInput
from tag_types import RecorderTypeTag
from engine_api.case_builder import CaseBuilder, require_builder


def add_node_recorder(
    mut self: CaseBuilder,
    output: String,
    nodes: List[Int],
    dofs: List[Int],
    response: Int = RecorderTypeTag.NodeDisplacement,
) raises:
    for node in nodes:
        require_builder(node in self.nodes)
        var recorder = RecorderInput()
        recorder.type_tag = response
        recorder.output = output
        recorder.node_offset = len(self.input.recorder_nodes_pool)
        recorder.node_count = 1
        self.input.recorder_nodes_pool.append(node)
        recorder.dof_offset = len(self.input.recorder_dofs_pool)
        recorder.dof_count = len(dofs)
        for dof in dofs:
            require_builder(1 <= dof <= self.nodes[node].ndf)
            self.input.recorder_dofs_pool.append(dof)
        self.input.recorders.append(recorder)


def add_element_force_recorder(
    mut self: CaseBuilder,
    output: String,
    element: Int,
    response: Int = RecorderTypeTag.ElementForce,
) raises:
    require_builder(element in self.elements_state.element_tags)
    var recorder = RecorderInput()
    recorder.type_tag = response
    recorder.output = output
    recorder.element_offset = len(self.input.recorder_elements_pool)
    recorder.element_count = 1
    self.input.recorder_elements_pool.append(element)
    self.input.recorders.append(recorder)
