from ..reply import Reply
from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, expect, require


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    if command in ["getTime", "getNodeTags", "nodeBounds", "exit"]:
        expect(n == 1, command + " takes no arguments")
    if command == "getTime":
        return Reply(s.analysis_state.current_time)
    elif command == "getNodeTags":
        var ids: List[Int] = []
        for id in s.nodes.keys():
            ids.append(id)
        sort(ids)
        return Reply(ids^)
    elif command == "nodeBounds":
        if not len(s.nodes):
            return Reply(List[Float64](length=6, fill=0.0))
        var bounds: List[Float64] = []
        for id in s.nodes.keys():
            var node = s.nodes[id]
            if not len(bounds):
                bounds = [node.x, node.y, node.z, node.x, node.y, node.z]
            else:
                bounds[0] = min(bounds[0], node.x)
                bounds[1] = min(bounds[1], node.y)
                bounds[2] = min(bounds[2], node.z)
                bounds[3] = max(bounds[3], node.x)
                bounds[4] = max(bounds[4], node.y)
                bounds[5] = max(bounds[5], node.z)
        return Reply(bounds^)
    elif command in ["nodeCoord", "getEleTags", "printModel", "logFile", "database"]:
        require(False, command + " in the batch converter")
    return Reply()
