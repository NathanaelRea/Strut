from engine_api.case_builder import CaseBuilder, require_builder
from solver.run_case.input_types import MPConstraintInput


def fix_node(mut builder: CaseBuilder, tag: Int, fixities: List[Int]) raises:
    require_builder(builder.analysis_state.steps == 0 and tag in builder.nodes)
    var node = builder.nodes[tag]
    var existing = List[Int]()
    for i in range(node.constraint_count):
        existing.append(node.constraint_dof(i))
    var dofs: List[Int] = []
    for i in range(len(fixities)):
        if (i + 1 in existing) or fixities[i] != 0:
            require_builder(i < 64)
            dofs.append(i + 1)
            if i + 1 not in existing:
                builder.fixed_node_dofs.append((tag, i + 1))
    node.set_constraint_dofs(dofs^)
    builder.nodes[tag] = node


def fix_axis(
    mut builder: CaseBuilder, axis: Int, target: Float64, tolerance: Float64, fixities: List[Int]
) raises:
    var tags: List[Int] = []
    for tag in builder.nodes.keys():
        var node = builder.nodes[tag]
        var coordinate = node.x if axis == 0 else (node.y if axis == 1 else node.z)
        if abs(coordinate - target) <= tolerance:
            tags.append(tag)
    for tag in tags:
        fix_node(builder, tag, fixities)


def append_public_mp(mut builder: CaseBuilder, mut entry: MPConstraintInput) -> Int:
    entry.public_tag = builder.next_mp_tag
    builder.next_mp_tag += 1
    builder.input.mp_constraints.append(entry)
    return entry.public_tag


def remove_public_mp(mut builder: CaseBuilder, target: Int, by_tag: Bool):
    var kept = List[MPConstraintInput]()
    var detached = False
    for entry in builder.input.mp_constraints:
        if (entry.public_tag if by_tag else entry.constrained_node) != target:
            kept.append(entry)
        else:
            detached = True
    if detached and by_tag:
        builder.mp_detached = True
    if len(kept) == 0 and not builder.mp_detached:
        builder.next_mp_tag = 0
    builder.input.mp_constraints = kept^


def add_equal_dof(
    mut builder: CaseBuilder, retained: Int, constrained: Int, dofs: List[Int]
) raises -> Int:
    require_builder(builder.analysis_state.steps == 0)
    var entry = MPConstraintInput("equalDOF", retained, constrained)
    entry.dof_count = min(len(dofs), 6)
    var padded = dofs.copy()
    padded.resize(max(6, len(padded)), 0)
    entry.dof_1 = padded[0]
    entry.dof_2 = padded[1]
    entry.dof_3 = padded[2]
    entry.dof_4 = padded[3]
    entry.dof_5 = padded[4]
    entry.dof_6 = padded[5]
    return append_public_mp(builder, entry)


def add_rigid_diaphragm(
    mut builder: CaseBuilder, direction: Int, retained: Int, constrained_nodes: List[Int]
) raises:
    require_builder(builder.analysis_state.steps == 0)
    if retained not in builder.nodes or retained in constrained_nodes or not 1 <= direction <= 3:
        return
    var reference = builder.nodes[retained]
    var is_3d = reference.coordinate_count == 3 and reference.ndf == 6
    if not (is_3d or (reference.coordinate_count == 2 and reference.ndf == 3)):
        return
    for tag in constrained_nodes:
        if tag not in builder.nodes:
            continue
        var node = builder.nodes[tag]
        if node.coordinate_count != reference.coordinate_count or node.ndf != reference.ndf:
            continue
        var entry = MPConstraintInput("rigidDiaphragm", retained, tag)
        entry.rigid_perp_dirn = direction
        entry.rigid_dx = node.x - reference.x
        entry.rigid_dy = node.y - reference.y
        entry.rigid_dz = node.z - reference.z if is_3d else 0.0
        var dofs = (1, 2, 6 if is_3d else 3)
        var a = -entry.rigid_dy
        var b = entry.rigid_dx
        if is_3d and direction == 2:
            dofs = (1, 3, 5)
            a = entry.rigid_dz
            b = -entry.rigid_dx
        elif is_3d and direction == 1:
            dofs = (2, 3, 4)
            a = -entry.rigid_dz
            b = entry.rigid_dy
        var count = 3
        entry.rigid_matrix_11 = 1.0
        if not is_3d and direction != 3:
            count = 1
            dofs = (direction, 0, 0)
        else:
            entry.rigid_matrix_22 = 1.0
            entry.rigid_matrix_33 = 1.0
            entry.rigid_matrix_13 = a
            entry.rigid_matrix_23 = b
        entry.rigid_matrix_row_count = count
        entry.rigid_matrix_col_count = count
        entry.rigid_constrained_dof_count = count
        entry.rigid_retained_dof_count = count
        var (x, y, z) = dofs
        entry.rigid_constrained_dof_1 = x
        entry.rigid_constrained_dof_2 = y
        entry.rigid_constrained_dof_3 = z
        entry.rigid_retained_dof_1 = x
        entry.rigid_retained_dof_2 = y
        entry.rigid_retained_dof_3 = z
        _ = append_public_mp(builder, entry)


def _rigid_link_row(
    retained: Int,
    constrained: Int,
    axis: Int,
    rotation_1: Int,
    rotation_2: Int,
    coefficient_1: Float64,
    coefficient_2: Float64,
) -> MPConstraintInput:
    # The typed MPC representation stores at most three coefficients per row.
    var entry = MPConstraintInput("rigidDiaphragm", retained, constrained)
    entry.rigid_perp_dirn = axis
    entry.rigid_constrained_dof_count = 1
    entry.rigid_constrained_dof_1 = axis
    entry.rigid_retained_dof_count = 3
    entry.rigid_retained_dof_1 = axis
    entry.rigid_retained_dof_2 = rotation_1
    entry.rigid_retained_dof_3 = rotation_2
    entry.rigid_matrix_row_count = 1
    entry.rigid_matrix_col_count = 3
    entry.rigid_matrix_11 = 1.0
    entry.rigid_matrix_12 = coefficient_1
    entry.rigid_matrix_13 = coefficient_2
    return entry


def add_rigid_link(mut builder: CaseBuilder, retained: Int, constrained: Int, beam: Bool) raises:
    require_builder(builder.analysis_state.steps == 0 and builder.dimension in [1, 2, 3])
    if retained not in builder.nodes or constrained not in builder.nodes:
        return
    if retained == constrained:
        return
    var reference = builder.nodes[retained]
    var node = builder.nodes[constrained]
    if reference.coordinate_count != node.coordinate_count or reference.ndf != node.ndf:
        return
    var ndm = reference.coordinate_count
    if reference.ndf < ndm:
        return
    if not beam or reference.ndf == ndm:
        var dofs = List[Int](capacity=ndm)
        for i in range(ndm):
            dofs.append(i + 1)
        _ = add_equal_dof(builder, retained, constrained, dofs)
    elif ndm == 2 and reference.ndf == 3:
        add_rigid_diaphragm(builder, 3, retained, [constrained])
    elif ndm == 3 and reference.ndf == 6:
        var dx = node.x - reference.x
        var dy = node.y - reference.y
        var dz = node.z - reference.z
        var first = len(builder.input.mp_constraints)
        builder.input.mp_constraints.append(
            _rigid_link_row(retained, constrained, 1, 5, 6, dz, -dy)
        )
        builder.input.mp_constraints.append(
            _rigid_link_row(retained, constrained, 2, 4, 6, -dz, dx)
        )
        builder.input.mp_constraints.append(
            _rigid_link_row(retained, constrained, 3, 4, 5, dy, -dx)
        )
        var tag = add_equal_dof(builder, retained, constrained, [4, 5, 6])
        for i in range(first, first + 3):
            builder.input.mp_constraints[i].public_tag = tag
