from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, expect
from ..reply import Reply
from .domain_queries import element_nodes


def set_node_coordinate[A: CommandArgs](mut builder: CaseBuilder, args: A) raises -> Reply:
    expect(args.count() >= 4, "setNodeCoord expects a node tag, dimension and value")
    var tag = args.integer(1)
    var axis = args.integer(2)
    var value = args.number(3)
    expect(tag in builder.nodes and tag not in builder.analysis_state.removed_nodes, "unknown node")
    var node = builder.nodes[tag].copy()
    expect(1 <= axis <= node.coordinate_count, "setNodeCoord dimension out of range")
    var previous = node.x if axis == 1 else (node.y if axis == 2 else node.z)
    if previous == value:
        return Reply()
    if tag not in builder.node_bounds_original_coordinates:
        builder.node_bounds_original_coordinates[tag] = node.copy()
    if tag not in builder.stale_element_coordinates:
        for element in builder.input.elements:
            if element.id in builder.analysis_state.removed_elements:
                continue
            if tag in element_nodes(element) or (
                element.truss_aux
                and (tag == element.truss_aux.value()[0] or tag == element.truss_aux.value()[1])
            ):
                builder.stale_element_coordinates[tag] = node.copy()
                break
    if axis == 1:
        node.x = value
    elif axis == 2:
        node.y = value
    else:
        node.z = value
    builder.nodes[tag] = node^
    return Reply()
