from ..reply import Reply
from engine_api.case_builder import CaseBuilder
from engine_api.builder.nodes import add_node
from engine_api.builder.mass import add_mass
from ..args import CommandArgs, doubles, expect, flag


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    expect(s.dimension > 0, "node requires a model")
    var next_arg = 2 + s.dimension
    expect(n >= next_arg, "node expects tag and ndm coordinates")
    var tag = args.integer(1)
    var coordinates = doubles(args, 2, next_arg)
    var dofs = s.dofs
    if flag(args, n, next_arg, "-ndf"):
        expect(n > next_arg + 1, "node -ndf requires a value")
        dofs = args.integer(next_arg + 1)
        next_arg += 2
    expect(dofs > 0, "node requires positive ndf")
    var masses: List[Float64] = []
    if n > next_arg:
        expect(
            flag(args, n, next_arg, "-mass") and n - next_arg - 1 == dofs,
            "node optional mass expects -mass values matching ndf",
        )
        masses = doubles(args, next_arg + 1, n)
    add_node(s, tag, coordinates, dofs)
    add_mass(s, tag, masses)
    return Reply()
