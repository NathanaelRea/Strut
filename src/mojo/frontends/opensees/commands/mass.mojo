from engine_api.case_builder import CaseBuilder
from engine_api.builder.mass import add_mass
from frontends.tcl.arguments import Raw, Words, doubles, expect, integer


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    expect(s.dimension > 0 and n >= 2, "mass expects a model and a node tag")
    var tag = integer(interp, w, 1)
    var dofs = s.nodes[tag].ndf if tag in s.nodes else s.dofs
    expect(n - 2 >= dofs, "mass argument count does not match ndf")
    add_mass(s, tag, doubles(interp, w, 2, 2 + dofs))
