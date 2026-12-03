from std.os import abort
from elements.joint3d import JointVector, joint_norm
from solver.run_case.input_types import CaseInput, ElementInput, NodeInput, NodalLoadInput


def joint3d_point(node: NodeInput) -> JointVector:
    return JointVector(node.x, node.y, node.z, 0.0)


def joint3d_external_tag(elem: ElementInput, i: Int) -> Int:
    if i == 0:
        return elem.node_1
    if i == 1:
        return elem.node_2
    if i == 2:
        return elem.node_3
    if i == 3:
        return elem.node_4
    return elem.solid_extra_nodes.value()[i - 4]


def _joint3d_relocate_loads(aux: Dict[Int, Int], mut loads: List[NodalLoadInput]):
    for i in range(len(loads)):
        if loads[i].dof > 6 and loads[i].node in aux:
            loads[i].node = aux.get(loads[i].node, -1)
            loads[i].dof -= 6


def _joint3d_add_fixities(mut node: NodeInput, flags: Int):
    var selected: List[Int] = []
    for i in range(6):
        if (flags & (1 << i)) != 0:
            selected.append(i + 1)
    node.constraint_count = len(selected)
    selected.resize(6, 0)
    node.constraint_1 = selected[0]
    node.constraint_2 = selected[1]
    node.constraint_3 = selected[2]
    node.constraint_4 = selected[3]
    node.constraint_5 = selected[4]
    node.constraint_6 = selected[5]


def expand_joint3d_center_nodes(mut input: CaseInput) raises -> Dict[Int, Int]:
    var centers: Dict[Int, Int] = {}
    var any_joint = False
    for elem in input.elements:
        any_joint = any_joint or elem.type == "Joint3D"
    if not any_joint:
        return centers^
    if input.model.ndm != 3 or input.model.ndf != 6:
        abort("Joint3D requires 3D frame nodes")
    var slots: Dict[Int, Int] = {}
    var next = 0
    for i in range(len(input.nodes)):
        slots[input.nodes[i].id] = i
        next = max(next, input.nodes[i].id)
    for elem in input.elements:
        if elem.type == "Joint3D":
            next = max(next, elem.joint_center)
    for ei in range(len(input.elements)):
        ref elem = input.elements[ei]
        if elem.type != "Joint3D":
            continue
        if not 0 <= elem.joint_large_displacement <= 2:
            abort("Joint3D LrgDsp must be 0, 1, or 2")
        var center = elem.joint_center
        if center < 0 or center in centers or elem.node_count != 6:
            abort("Joint3D requires six exterior nodes and a new center tag")
        var points = Array[JointVector, 6](fill=JointVector(0.0))
        var tags: List[Int] = []
        for i in range(6):
            var tag = joint3d_external_tag(elem, i)
            if tag not in slots or tag in tags or tag == center:
                abort("invalid Joint3D exterior node")
            tags.append(tag)
            ref node = input.nodes[slots[tag]]
            if node.ndf != 6:
                abort("Joint3D exterior nodes require six DOFs")
            points[i] = joint3d_point(node)
        var coordinates = 0.5 * (points[0] + points[1])
        for i in [0, 2, 4]:
            if joint_norm(points[i] - points[i + 1]) < 1.0e-12:
                abort("Joint3D exterior pairs must span a nonzero distance")
            if joint_norm(0.5 * (points[i] + points[i + 1]) - coordinates) > 1.0e-6:
                abort("Joint3D exterior pairs must share a midpoint")
        var central = NodeInput(center, coordinates[0], coordinates[1], coordinates[2], True)
        central.coordinate_count = 3
        central.ndf = 6
        _joint3d_add_fixities(central, elem.joint_center_fix)
        if center in slots:
            if input.nodes[slots[center]].ndf != 9:
                abort("Joint3D center must be a new node")
            input.nodes[slots[center]] = central
        else:
            slots[center] = len(input.nodes)
            input.nodes.append(central)
        next += 1
        var extra = NodeInput(next, coordinates[0], coordinates[1], coordinates[2], True)
        extra.coordinate_count = 3
        extra.ndf = 3
        _joint3d_add_fixities(extra, elem.joint_center_fix >> 6)
        input.nodes.append(extra)
        centers[center] = next
        var center_nodes: List[Int] = [tags[4], tags[5], center, next]
        elem.solid_extra_nodes = center_nodes^
        elem.node_count = 8
    _joint3d_relocate_loads(centers, input.loads)
    _joint3d_relocate_loads(centers, input.pattern.sp_constraints)
    for i in range(len(input.stages)):
        ref stage = input.stages[i]
        _joint3d_relocate_loads(centers, stage.loads)
        _joint3d_relocate_loads(centers, stage.pattern.sp_constraints)
        _joint3d_relocate_loads(centers, stage.constant_loads)
    return centers^
