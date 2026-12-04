from std.collections import Set
from engine_api.builder.recorders import compact_recorder_pools
from engine_api.case_builder import CaseBuilder, require_builder
from solver.run_case.input_types import CaseInput, ModelInput


def declare_model(mut builder: CaseBuilder, dimension: Int, dofs: Int):
    builder.dimension = dimension
    builder.dofs = dofs


def finish(mut self: CaseBuilder, compute_only: Bool) raises -> CaseInput:
    require_builder(self.dimension > 0 and self.dofs > 0)
    self.input.model = ModelInput(self.dimension, self.dofs)
    var ids = List[Int]()
    for tag in self.nodes.keys():
        ids.append(tag)
    sort(ids)
    var joint3d_centers: Set[Int] = Set[Int]()
    for element in self.input.elements:
        if element.type == "Joint3D":
            joint3d_centers.add(element.joint_center)
    for tag in ids:
        var node = self.nodes[tag]
        if tag in self.stale_element_coordinates:
            ref original = self.stale_element_coordinates[tag]
            node.x = original.x
            node.y = original.y
            node.z = original.z
        # The nine-DOF placeholder is replaced by a frame node and a
        # three-DOF spring node when the solver expands the joint.
        if tag not in joint3d_centers:
            self.input.model.ndf = max(self.input.model.ndf, node.ndf)
        self.input.nodes.append(node)
    if self.dimension == 1:
        require_builder(self.input.model.ndf == 1)
        for constraint in self.input.mp_constraints:
            require_builder(constraint.type in ["equalDOF", "equalDOF_Mixed"])
        for i in range(len(self.input.elements)):
            ref element = self.input.elements[i]
            require_builder(
                element.type
                in [
                    "truss",
                    "corotTruss",
                    "zeroLength",
                    "TPB1D",
                    "InertiaTruss",
                    "linearElasticSpring",
                    "inerter",
                    "twoNodeLinkSection",
                ]
            )
            element.link_reduced_1d = True
        self.input.model = ModelInput(2, 2, embedded_1d=True)
        for i in range(len(self.input.nodes)):
            ref node = self.input.nodes[i]
            node.ndf = 2
            if node.constraint_count == 0:
                node.constraint_1 = 2
            else:
                node.constraint_2 = 2
            node.constraint_count += 1
    if compute_only:
        self.input.recorders = []
        self.input.recorder_nodes_pool = []
        self.input.recorder_dofs_pool = []
        self.input.recorder_elements_pool = []
        self.input.recorder_modes_pool = []
        self.input.recorder_sections_pool = []
        # Explicit samples index the dropped recorders.
        for i in range(len(self.input.stages)):
            self.input.stages[i].sample_before.clear()
    else:
        compact_recorder_pools(self)
    var input = CaseInput()
    swap(input, self.input)
    return input^
