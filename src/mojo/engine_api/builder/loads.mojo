from std.math import isfinite
from solver.run_case.input_types import NodalLoadInput
from engine_api.case_builder import CaseBuilder, require_builder


def add_load(mut self: CaseBuilder, node: Int, dof: Int, value: Float64) raises:
    require_builder(node in self.nodes and isfinite(value))
    if value != 0:
        self.input.loads.append(NodalLoadInput(node, dof, value))
