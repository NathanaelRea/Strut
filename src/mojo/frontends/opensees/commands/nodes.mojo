from ..reply import Reply
from engine_api.case_builder import CaseBuilder
from engine_api.builder.nodes import add_node
from engine_api.builder.mass import add_mass
from ..args import CommandArgs, doubles, expect


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    expect(s.dimension > 0, "node requires a model")
    var next_arg = 2 + s.dimension
    expect(n >= next_arg, "node expects tag and ndm coordinates")
    var tag = args.integer(1)
    var coordinates = doubles(args, 2, next_arg)
    var dofs = s.dofs
    var temperature = 0.0
    var masses: List[Float64] = []
    while next_arg < n:
        var option = args.word(next_arg)
        next_arg += 1
        if option in ["-ndf", "-NDF"]:
            expect(next_arg < n, "node -ndf requires a value")
            dofs = args.integer(next_arg)
            next_arg += 1
        elif option in ["-mass", "-Mass"]:
            expect(dofs > 0 and next_arg + dofs <= n, "node -mass expects values matching ndf")
            masses = doubles(args, next_arg, next_arg + dofs)
            next_arg += dofs
        elif option in ["-temp", "-Temp"]:
            expect(next_arg < n, "node -temp requires a temperature")
            temperature = args.number(next_arg)
            next_arg += 1
        else:
            raise Error("unsupported node option " + option)
    expect(dofs > 0, "node requires positive ndf")
    add_node(s, tag, coordinates, dofs)
    s.nodes[tag].temperature = temperature
    if len(masses) == dofs:
        add_mass(s, tag, masses)
    return Reply()
