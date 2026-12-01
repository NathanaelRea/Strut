from ..reply import Reply
from engine_api.case_builder import CaseBuilder
from engine_api.builder.mass import add_mass
from ..args import CommandArgs, doubles, expect


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    expect(s.dimension > 0 and n >= 2, "mass expects a model and a node tag")
    var tag = args.integer(1)
    var dofs = s.nodes[tag].ndf if tag in s.nodes else s.dofs
    expect(n - 2 >= dofs, "mass argument count does not match ndf")
    add_mass(s, tag, doubles(args, 2, 2 + dofs))
    return Reply()
