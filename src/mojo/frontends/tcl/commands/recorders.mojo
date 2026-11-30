from tag_types import RecorderTypeTag
from engine_api.case_builder import CaseBuilder
from ..arguments import Raw, Words, require, word, integer, number, result
from engine_api.builder.recorders import add_node_recorder, add_element_force_recorder


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "recorder":
        recorder(s, interp, n, w)


def recorder(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    require(n >= 7 and s.analysis_state.steps == 0)
    var i = 2
    if word(w, i) == "-precision":
        _ = integer(interp, w, i + 1)
        i += 2
    require(i + 4 < n and word(w, i) == "-file")
    var path = word(w, i + 1)
    require(path.endswith(".out") and "/" not in path and "\\" not in path)
    var output = String(StringSlice(unsafe_from_utf8=path.as_bytes()[: path.byte_length() - 4]))
    i += 2
    if word(w, i) in ["-time", "-load"]:
        i += 1
    require(i + 2 < n)
    if word(w, 1) == "Node":
        var response = word(w, n - 1)
        require(
            word(w, i) in ["-node", "-nodes"] and response in ["disp", "reaction"],
            "Node recorder " + response,
        )
        var kind = (
            RecorderTypeTag.NodeReaction if response
            == "reaction" else RecorderTypeTag.NodeDisplacement
        )
        i += 1
        var nodes = List[Int]()
        while i < n - 1 and word(w, i) != "-dof":
            nodes.append(integer(interp, w, i))
            i += 1
        require(len(nodes) > 0 and i + 1 < n - 1)
        var dofs = List[Int]()
        for j in range(i + 1, n - 1):
            dofs.append(integer(interp, w, j))
        add_node_recorder(s, output, nodes, dofs, kind)
    else:
        require(word(w, 1) == "Element" and word(w, i) == "-ele")
        var response = word(w, n - 1)
        var kind = RecorderTypeTag.ElementForce
        if response in ["localForce", "localForces"]:
            kind = RecorderTypeTag.ElementLocalForce
        elif response in ["basicForce", "basicForces"]:
            kind = RecorderTypeTag.ElementBasicForce
            var all_truss = True
            for j in range(i + 1, n - 1):
                var id = integer(interp, w, j)
                for element in s.input.elements:
                    if element.id == id and element.type != "truss":
                        all_truss = False
            if all_truss:
                return
        else:
            require(
                response in ["forces", "force", "globalForce", "globalForces"],
                "Element recorder " + response,
            )
        for j in range(i + 1, n - 1):
            add_element_force_recorder(s, output, integer(interp, w, j), kind)
