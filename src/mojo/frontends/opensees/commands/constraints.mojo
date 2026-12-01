from ..reply import Reply
from engine_api.builder.joint2d import fix_joint_center
from engine_api.case_builder import CaseBuilder
from engine_api.builder.constraints import (
    add_equal_dof,
    add_rigid_diaphragm,
    add_rigid_link,
    fix_axis,
    fix_node,
)
from ..args import CommandArgs, expect, flag, integers, number_option


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    if command == "rigidLink":
        expect(n >= 4, "rigidLink expects bar|beam retained constrained")
        var kind = args.word(1)
        expect(kind in ["bar", "-bar", "beam", "-beam"], "rigidLink type must be bar or beam")
        add_rigid_link(s, args.integer(2), args.integer(3), kind in ["beam", "-beam"])
        return Reply()
    if command == "rigidDiaphragm":
        expect(n >= 4, "rigidDiaphragm expects perpDirn retained constrained...")
        add_rigid_diaphragm(s, args.integer(1), args.integer(2), integers(args, 3, n))
        return Reply()
    if command == "equalDOF":
        expect(n >= 4, "equalDOF expects retained constrained dofs...")
        add_equal_dof(s, args.integer(1), args.integer(2), integers(args, 3, n))
        return Reply()
    expect(s.dimension > 0 and n >= 2, command + " expects a model and fixities")
    if command == "fix":
        var tag = args.integer(1)
        if tag not in s.nodes and fix_joint_center(s, tag, integers(args, 2, n)):
            return Reply()
        expect(tag in s.nodes, "node " + String(tag) + " not found")
        expect(n - 2 == s.nodes[tag].ndf, "fix argument count does not match node ndf")
        fix_node(s, tag, integers(args, 2, n))
    else:
        var end = 2 + s.dofs
        var tolerance = 1e-10
        if n == end + 2 and flag(args, n, end, "-tol"):
            tolerance = number_option(args, n, end, "-tol")
        else:
            expect(n == end, command + " expects coordinate, ndf fixities and optional -tol value")
        var axis = 0 if command == "fixX" else (1 if command == "fixY" else 2)
        fix_axis(s, axis, args.number(1), tolerance, integers(args, 2, end))
    return Reply()
