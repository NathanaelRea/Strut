from ..reply import Reply
from engine_api.case_builder import CaseBuilder
from engine_api.builder.mass import add_mass
from ..args import CommandArgs, doubles, expect


def read_mass[
    A: CommandArgs
](s: CaseBuilder, args: A, python: Bool) raises -> Tuple[Int, List[Float64]]:
    var n = args.count()
    expect(s.dimension > 0 and n >= 2, "mass expects a model and a node tag")
    var tag = args.integer(1)
    expect(tag in s.nodes and tag not in s.analysis_state.removed_nodes, "unknown node")
    var dofs = s.nodes[tag].ndf
    if python:
        expect(n >= 3 and s.dofs == dofs, "mass does not match model ndf")
    else:
        expect(n == 2 + dofs, "mass argument count does not match node ndf")
    var values = doubles(args, 2, min(n, 2 + dofs))
    values.resize(dofs, 0.0)
    return (tag, values^)


def handle[
    A: CommandArgs
](mut s: CaseBuilder, command: String, args: A, python: Bool) raises -> Reply:
    var parsed = read_mass(s, args, python)
    add_mass(s, parsed[0], parsed[1])
    return Reply()
