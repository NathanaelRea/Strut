from engine_api.case_builder import CaseBuilder
from ..arguments import Raw, Words, expect, require, word, integer, number, result
from engine_api.builder.loads import add_load


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "load":
        expect(n >= 2 and in_pattern, "load expects a node inside pattern Plain")
        var tag = integer(interp, w, 1)
        expect(tag in s.nodes, "load node not found")
        var dofs = s.nodes[tag].ndf
        expect(n - 2 >= dofs, "load argument count does not match ndf")
        if n - 2 > dofs and word(w, 2 + dofs) not in ["-const", "-pattern"]:
            return
        for i in range(dofs):
            add_load(s, tag, i + 1, number(interp, w, 2 + i))
