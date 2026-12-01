from std.math import isfinite
from solver.run_case.input_types import ElementLoadInput, NodalLoadInput
from engine_api.case_builder import CaseBuilder, require_builder


def add_load(mut self: CaseBuilder, node: Int, dof: Int, value: Float64) raises:
    require_builder(node in self.nodes and isfinite(value))
    if value != 0:
        self.input.loads.append(NodalLoadInput(node, dof, value))


def add_sp(mut self: CaseBuilder, node: Int, dof: Int, value: Float64) raises:
    require_builder(node in self.nodes and isfinite(value))
    require_builder(1 <= dof <= self.nodes[node].ndf)
    self.input.pattern.sp_constraints.append(NodalLoadInput(node, dof, value))


def add_element_load(mut self: CaseBuilder, load: ElementLoadInput):
    self.input.element_loads.append(load)


def remove_sp(mut self: CaseBuilder, tag: Int, dof: Int) raises:
    if tag not in self.nodes:
        return
    var node = self.nodes[tag]
    var current = [
        node.constraint_1,
        node.constraint_2,
        node.constraint_3,
        node.constraint_4,
        node.constraint_5,
        node.constraint_6,
    ]
    var fixed: List[Int] = []
    for i in range(node.constraint_count):
        if current[i] != dof:
            fixed.append(current[i])
    node.constraint_count = len(fixed)
    fixed.resize(6, 0)
    node.constraint_1 = fixed[0]
    node.constraint_2 = fixed[1]
    node.constraint_3 = fixed[2]
    node.constraint_4 = fixed[3]
    node.constraint_5 = fixed[4]
    node.constraint_6 = fixed[5]
    self.nodes[tag] = node
