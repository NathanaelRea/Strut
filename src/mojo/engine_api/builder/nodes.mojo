from std.math import isfinite
from solver.run_case.input_types import NodeInput
from engine_api.case_builder import CaseBuilder, require_builder


def add_node(mut builder: CaseBuilder, tag: Int, coordinates: List[Float64], dofs: Int) raises:
    require_builder(
        builder.analysis_state.steps == 0
        and 1 <= builder.dimension <= 3
        and len(coordinates) == builder.dimension
        and dofs > 0
    )
    for value in coordinates:
        require_builder(isfinite(value))
    var has_y = len(coordinates) >= 2
    var has_z = len(coordinates) == 3
    var node = NodeInput(
        tag,
        coordinates[0],
        coordinates[1] if has_y else 0.0,
        coordinates[2] if has_z else 0.0,
        has_z,
    )
    node.coordinate_count = len(coordinates)
    node.ndf = dofs
    builder.nodes[tag] = node
