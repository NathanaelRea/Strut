from engine_api.case_builder import CaseBuilder
from ..arguments import Raw, Words, expect, require, result


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command in ["getTime", "getNodeTags", "nodeBounds", "exit"]:
        expect(n == 1, command + " takes no arguments")
    if command == "getTime":
        var time = 0.0
        if s.analysis_state.steps > 0:
            time = Float64(s.analysis_state.steps) * s.analysis_state.step.value()
        result(interp, String(time))
    elif command == "getNodeTags":
        var ids: List[Int] = []
        for id in s.nodes.keys():
            ids.append(id)
        sort(ids)
        var tags: List[String] = []
        for id in ids:
            tags.append(String(id))
        result(interp, String(" ").join(tags))
    elif command == "nodeBounds":
        if not len(s.nodes):
            result(interp, "0 0 0 0 0 0")
            return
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
        var values: List[String] = []
        for value in bounds:
            values.append(String(value))
        result(interp, String(" ").join(values))
    elif command in ["nodeCoord", "getEleTags", "printModel", "logFile", "database"]:
        require(False, command + " in the batch converter")
