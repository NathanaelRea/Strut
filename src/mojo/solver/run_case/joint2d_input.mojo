from std.collections import Dict
from std.math import hypot
from std.os import abort
from solver.run_case.input_types import CaseInput, MPConstraintInput, NodeInput


def _joint_translation_constraint(
    center: Int,
    exterior: Int,
    rotation: Int,
    dx: Float64,
    dy: Float64,
) -> MPConstraintInput:
    var mpc = MPConstraintInput("joint2d", center, exterior)
    mpc.joint_rotation_node = rotation
    mpc.rigid_perp_dirn = 3
    mpc.rigid_constrained_dof_count = 2
    mpc.rigid_constrained_dof_1 = 1
    mpc.rigid_constrained_dof_2 = 2
    mpc.rigid_retained_dof_count = 3
    mpc.rigid_retained_dof_1 = 1
    mpc.rigid_retained_dof_2 = 2
    mpc.rigid_retained_dof_3 = 3
    mpc.rigid_matrix_row_count = 2
    mpc.rigid_matrix_col_count = 3
    mpc.rigid_matrix_11 = 1.0
    mpc.rigid_matrix_13 = -dy
    mpc.rigid_matrix_22 = 1.0
    mpc.rigid_matrix_23 = dx
    return mpc


def _joint_rotation_constraint(center: Int, exterior: Int, rotation: Int) -> MPConstraintInput:
    var mpc = MPConstraintInput("joint2d", center, exterior)
    mpc.joint_rotation_node = rotation
    mpc.rigid_perp_dirn = 3
    mpc.rigid_constrained_dof_count = 1
    mpc.rigid_constrained_dof_1 = 3
    mpc.rigid_retained_dof_count = 1
    mpc.rigid_retained_dof_1 = 3
    mpc.rigid_matrix_row_count = 1
    mpc.rigid_matrix_col_count = 1
    mpc.rigid_matrix_11 = 1.0
    return mpc


def expand_joint2d_center_nodes(mut input: CaseInput) raises:
    var found = False
    for i in range(len(input.elements)):
        if input.elements[i].type == "Joint2D":
            found = True
            break
    if not found:
        return
    if input.model.ndm != 2 or input.model.ndf != 3:
        abort("Joint2D requires a 2D/3DOF model")
    var original_nodes = Dict[Int, NodeInput]()
    var next_tag = 0
    for i in range(len(input.nodes)):
        var node = input.nodes[i]
        original_nodes[node.id] = node
        next_tag = max(next_tag, node.id)
    for i in range(len(input.elements)):
        if input.elements[i].type == "Joint2D":
            next_tag = max(next_tag, input.elements[i].joint_center)
    for i in range(len(input.elements)):
        if input.elements[i].type != "Joint2D":
            continue
        ref elem = input.elements[i]
        var center = elem.joint_center
        if center < 0 or center in original_nodes:
            abort("Joint2D center must be a new node tag")
        if elem.joint_large_displacement < 0 or elem.joint_large_displacement > 2:
            abort("Joint2D LrgDsp must be 0, 1, or 2")
        var tags: List[Int] = [elem.node_1, elem.node_2, elem.node_3, elem.node_4]
        for tag in tags:
            if tag not in original_nodes:
                abort("Joint2D exterior node not found")
        var a = original_nodes[tags[0]]
        var b = original_nodes[tags[1]]
        var c = original_nodes[tags[2]]
        var d = original_nodes[tags[3]]
        var cx = 0.5 * (a.x + c.x)
        var cy = 0.5 * (a.y + c.y)
        if hypot(a.x - c.x, a.y - c.y) < 1.0e-12 or hypot(b.x - d.x, b.y - d.y) < 1.0e-12:
            abort("Joint2D exterior node pairs must have positive length")
        if hypot(cx - 0.5 * (b.x + d.x), cy - 0.5 * (b.y + d.y)) > 1.0e-6:
            abort("Joint2D exterior nodes must form a parallelogram")
        next_tag += 1
        var auxiliary = next_tag
        var central = NodeInput(center, cx, cy, 0.0, False)
        central.ndf = 3
        if elem.joint_center_fix & 1:
            central.constraint_1 = 1
            central.constraint_count += 1
        if elem.joint_center_fix & 2:
            if central.constraint_count == 0:
                central.constraint_1 = 2
            else:
                central.constraint_2 = 2
            central.constraint_count += 1
        if elem.joint_center_fix & 4:
            if central.constraint_count == 0:
                central.constraint_1 = 3
            elif central.constraint_count == 1:
                central.constraint_2 = 3
            else:
                central.constraint_3 = 3
            central.constraint_count += 1
        var aux = NodeInput(auxiliary, cx, cy, 0.0, False)
        aux.ndf = 3
        aux.constraint_1 = 1
        aux.constraint_2 = 2
        aux.constraint_count = 2
        if elem.joint_center_fix & 8:
            aux.constraint_3 = 3
            aux.constraint_count = 3
        original_nodes[center] = central
        input.nodes.append(central)
        input.nodes.append(aux)
        for arm in range(4):
            var node = original_nodes[tags[arm]]
            var main = center if arm % 2 == 0 else auxiliary
            var alternate = auxiliary if arm % 2 == 0 else center
            input.mp_constraints.append(
                _joint_translation_constraint(center, node.id, main, node.x - cx, node.y - cy)
            )
            if elem.joint_materials[arm] < 0:
                input.mp_constraints.append(_joint_rotation_constraint(center, node.id, alternate))
        var generated: List[Int] = [center, auxiliary]
        elem.solid_extra_nodes = generated^
        elem.node_count = 6
