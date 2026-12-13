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
    var fixed: List[Int] = []
    for i in range(node.constraint_count):
        var current = node.constraint_dof(i)
        if current != dof:
            fixed.append(current)
    node.set_constraint_dofs(fixed^)
    self.nodes[tag] = node
    for i in range(len(self.fixed_node_dofs)):
        if self.fixed_node_dofs[i] == (tag, dof):
            _ = self.fixed_node_dofs.pop(i)
            break
