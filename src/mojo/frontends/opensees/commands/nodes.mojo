from engine_api.case_builder import CaseBuilder
from engine_api.builder.nodes import add_node
from engine_api.builder.mass import add_mass
from frontends.tcl.arguments import Raw, Words, doubles, expect, flag, integer


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    expect(s.dimension > 0, "node requires a model")
    var next_arg = 2 + s.dimension
    expect(n >= next_arg, "node expects tag and ndm coordinates")
    var tag = integer(interp, w, 1)
    var coordinates = doubles(interp, w, 2, next_arg)
    var dofs = s.dofs
    if flag(w, n, next_arg, "-ndf"):
        expect(n > next_arg + 1, "node -ndf requires a value")
        dofs = integer(interp, w, next_arg + 1)
        next_arg += 2
    expect(dofs > 0, "node requires positive ndf")
    var masses: List[Float64] = []
    if n > next_arg:
        expect(
            flag(w, n, next_arg, "-mass") and n - next_arg - 1 == dofs,
            "node optional mass expects -mass values matching ndf",
        )
        masses = doubles(interp, w, next_arg + 1, n)
    add_node(s, tag, coordinates, dofs)
    add_mass(s, tag, masses)
