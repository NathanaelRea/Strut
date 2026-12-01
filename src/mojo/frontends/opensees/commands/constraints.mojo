from engine_api.builder.joint2d import fix_joint_center
from engine_api.case_builder import CaseBuilder
from engine_api.builder.constraints import (
    add_equal_dof,
    add_rigid_diaphragm,
    add_rigid_link,
    fix_axis,
    fix_node,
)
from frontends.tcl.arguments import (
    Raw,
    Words,
    expect,
    flag,
    integer,
    integers,
    number,
    number_option,
    word,
)


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "rigidLink":
        expect(n >= 4, "rigidLink expects bar|beam retained constrained")
        var kind = word(w, 1)
        expect(kind in ["bar", "-bar", "beam", "-beam"], "rigidLink type must be bar or beam")
        add_rigid_link(s, integer(interp, w, 2), integer(interp, w, 3), kind in ["beam", "-beam"])
        return
    if command == "rigidDiaphragm":
        expect(n >= 4, "rigidDiaphragm expects perpDirn retained constrained...")
        add_rigid_diaphragm(
            s, integer(interp, w, 1), integer(interp, w, 2), integers(interp, w, 3, n)
        )
        return
    if command == "equalDOF":
        expect(n >= 4, "equalDOF expects retained constrained dofs...")
        add_equal_dof(s, integer(interp, w, 1), integer(interp, w, 2), integers(interp, w, 3, n))
        return
    expect(s.dimension > 0 and n >= 2, command + " expects a model and fixities")
    if command == "fix":
        var tag = integer(interp, w, 1)
        if tag not in s.nodes and fix_joint_center(s, tag, integers(interp, w, 2, n)):
            return
        expect(tag in s.nodes, "node " + String(tag) + " not found")
        expect(n - 2 == s.nodes[tag].ndf, "fix argument count does not match node ndf")
        fix_node(s, tag, integers(interp, w, 2, n))
    else:
        var end = 2 + s.dofs
        var tolerance = 1e-10
        if n == end + 2 and flag(w, n, end, "-tol"):
            tolerance = number_option(interp, w, n, end, "-tol")
        else:
            expect(n == end, command + " expects coordinate, ndf fixities and optional -tol value")
        var axis = 0 if command == "fixX" else (1 if command == "fixY" else 2)
        fix_axis(s, axis, number(interp, w, 1), tolerance, integers(interp, w, 2, end))
