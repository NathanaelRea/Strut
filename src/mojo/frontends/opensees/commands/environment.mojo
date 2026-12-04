from ..reply import Reply
from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, expect, require


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    if command in ["getTime", "nodeBounds", "exit"]:
        expect(n == 1, command + " takes no arguments")
    if command == "getTime":
        return Reply(s.analysis_state.current_time)
    elif command == "nodeBounds":
        var bounds: List[Float64] = []
        for id in s.nodes.keys():
            if id in s.analysis_state.removed_nodes:
                continue
            var node = s.node_bounds_original_coordinates.get(id, s.nodes[id])
            if not len(bounds):
                bounds = [node.x, node.y, node.z, node.x, node.y, node.z]
            else:
                bounds[0] = min(bounds[0], node.x)
                bounds[1] = min(bounds[1], node.y)
                bounds[2] = min(bounds[2], node.z)
                bounds[3] = max(bounds[3], node.x)
                bounds[4] = max(bounds[4], node.y)
                bounds[5] = max(bounds[5], node.z)
        if not len(bounds):
            bounds.resize(6, 0.0)
        return Reply(bounds^)
    elif command in ["printModel", "logFile", "database"]:
        require(False, command + " in the batch converter")
    return Reply()
