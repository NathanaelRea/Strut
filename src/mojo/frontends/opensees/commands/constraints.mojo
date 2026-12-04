from ..reply import Reply
from solver.run_case.input_types import MPConstraintInput, EquationConstraintInput
from engine_api.builder.joint2d import fix_joint_center
from engine_api.case_builder import CaseBuilder
from engine_api.builder.constraints import (
    add_equal_dof,
    append_public_mp,
    remove_public_mp,
    add_rigid_diaphragm,
    add_rigid_link,
    fix_axis,
    fix_node,
)
from ..args import CommandArgs, expect, flag, integers, number_option


def handle[
    A: CommandArgs
](mut s: CaseBuilder, command: String, args: A, python: Bool = False) raises -> Reply:
    var n = args.count()
    if command == "remove":
        expect(n >= 3, "remove mp expects a node or -tag and a constraint tag")
        var by_tag = n > 3
        expect(not by_tag or args.word(2) == "-tag", "remove mp expects -tag")
        remove_public_mp(s, args.integer(3 if by_tag else 2), by_tag)
        return Reply()
    if command == "rigidLink":
        expect(n >= 4, "rigidLink expects bar|beam retained constrained")
        var kind = args.word(1)
        expect(kind in ["bar", "-bar", "beam", "-beam"], "rigidLink type must be bar or beam")
        add_rigid_link(s, args.integer(2), args.integer(3), kind in ["beam", "-beam"])
        return Reply()
    if command == "rigidDiaphragm":
        expect(n >= (4 if python else 3), "rigidDiaphragm expects perpDirn retained constrained...")
        add_rigid_diaphragm(s, args.integer(1), args.integer(2), integers(args, 3, n))
        return Reply()
    if command == "equalDOF_Mixed":
        expect(n >= 4, "equalDOF_Mixed expects two nodes, a count and DOF pairs")
        var retained = args.integer(1)
        var constrained = args.integer(2)
        var count = args.integer(3)
        expect(retained in s.nodes and constrained in s.nodes, "unknown mixed constraint node")
        expect(0 <= count <= 6 and n >= 4 + 2 * count, "invalid mixed constraint pair count")
        var entry = MPConstraintInput("equalDOF_Mixed", retained, constrained)
        var constrained_dofs = SIMD[DType.int, 8](0)
        for i in range(count):
            var r = args.integer(4 + 2 * i)
            var c = args.integer(5 + 2 * i)
            expect(1 <= r <= s.nodes[retained].ndf, "retained DOF out of range")
            expect(1 <= c <= s.nodes[constrained].ndf, "constrained DOF out of range")
            entry.retained_dofs[i] = r
            constrained_dofs[i] = c
        entry.dof_count = count
        entry.dof_1 = constrained_dofs[0]
        entry.dof_2 = constrained_dofs[1]
        entry.dof_3 = constrained_dofs[2]
        entry.dof_4 = constrained_dofs[3]
        entry.dof_5 = constrained_dofs[4]
        entry.dof_6 = constrained_dofs[5]
        var tag = append_public_mp(s, entry)
        return Reply() if python else Reply(tag)
    if command == "equationConstraint":
        expect(
            n >= 7 and (n - 1) % 3 == 0,
            "equationConstraint expects node, DOF and coefficient triples",
        )
        var node = args.integer(1)
        var dof = args.integer(2)
        var coefficient = args.number(3)
        expect(node > 0 and node in s.nodes, "unknown constrained equation node")
        expect(
            1 <= dof <= s.nodes[node].ndf and coefficient != 0.0,
            "invalid constrained equation DOF or coefficient",
        )
        var retained: List[Tuple[Int, Int, Float64]] = []
        for i in range(4, n, 3):
            var r = args.integer(i)
            var d = args.integer(i + 1)
            var c = args.number(i + 2)
            expect(r > 0 and r in s.nodes, "unknown retained equation node")
            expect(
                1 <= d <= s.nodes[r].ndf and c != 0.0,
                "invalid retained equation DOF or coefficient",
            )
            retained.append((r, d, -c / coefficient))
        s.input.equation_constraints.append(EquationConstraintInput(node, dof, retained^))
        return Reply()
    if command == "equalDOF":
        expect(n >= 4, "equalDOF expects retained constrained dofs...")
        var retained = args.integer(1)
        var constrained = args.integer(2)
        var dofs = integers(args, 3, n)
        expect(retained in s.nodes and constrained in s.nodes, "unknown equalDOF node")
        for dof in dofs:
            expect(
                1 <= dof <= min(s.nodes[retained].ndf, s.nodes[constrained].ndf),
                "equalDOF DOF out of range",
            )
        var tag = add_equal_dof(s, retained, constrained, dofs)
        return Reply() if python else Reply(tag)
    expect(s.dimension > 0 and n >= 2, command + " expects a model and fixities")
    if command == "fix":
        var tag = args.integer(1)
        if fix_joint_center(s, tag, integers(args, 2, n)):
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
