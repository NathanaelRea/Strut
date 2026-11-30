from engine_api.case_builder import CaseBuilder, require_builder
from solver.run_case.input_types import MPConstraintInput


def fix_node(mut builder: CaseBuilder, tag: Int, fixities: List[Int]) raises:
    require_builder(builder.analysis_state.steps == 0 and tag in builder.nodes)
    var node = builder.nodes[tag]
    var existing = [
        node.constraint_1,
        node.constraint_2,
        node.constraint_3,
        node.constraint_4,
        node.constraint_5,
        node.constraint_6,
    ]
    var dofs: List[Int] = []
    for i in range(max(len(fixities), 6)):
        if i + 1 in existing or (i < len(fixities) and fixities[i] != 0):
            dofs.append(i + 1)
    node.constraint_count = min(len(dofs), 6)
    dofs.resize(max(6, len(dofs)), 0)
    node.constraint_1 = dofs[0]
    node.constraint_2 = dofs[1]
    node.constraint_3 = dofs[2]
    node.constraint_4 = dofs[3]
    node.constraint_5 = dofs[4]
    node.constraint_6 = dofs[5]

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


def add_equal_dof(
    mut builder: CaseBuilder, retained: Int, constrained: Int, dofs: List[Int]
) raises:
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
    builder.input.mp_constraints.append(entry)


def add_rigid_diaphragm(
    mut builder: CaseBuilder, direction: Int, retained: Int, constrained_nodes: List[Int]
) raises:
    require_builder(builder.analysis_state.steps == 0)
    if retained not in builder.nodes:
        raise Error("rigidDiaphragm retained_node not found")
    if retained in constrained_nodes:
        raise Error("rigidDiaphragm retained_node cannot also be constrained")
    var is_3d = builder.dimension == 3 and builder.dofs == 6
    if not (is_3d or (builder.dimension == 2 and builder.dofs == 3)):
        raise Error("rigidDiaphragm requires a 3D/6DOF or 2D/3DOF model")
    if not 1 <= direction <= 3:
        raise Error("rigidDiaphragm perpDirn must be 1, 2, or 3")
    for node in constrained_nodes:
        if node not in builder.nodes:
            raise Error("rigidDiaphragm constrained node " + String(node) + " not found")

    var reference = builder.nodes[retained]
    for tag in constrained_nodes:
        var node = builder.nodes[tag]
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
        builder.input.mp_constraints.append(entry)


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
    require_builder(builder.analysis_state.steps == 0 and builder.dimension in [2, 3])
    if retained not in builder.nodes or constrained not in builder.nodes:
        raise Error("retained or constrained node not found")
    if retained == constrained:
        raise Error("retained and constrained node must be distinct")
    var reference = builder.nodes[retained]
    var node = builder.nodes[constrained]
    if reference.has_z != node.has_z or reference.ndf != node.ndf:
        raise Error("retained and constrained node must have matching dimensions and DOFs")
    var ndm = 3 if reference.has_z else 2
    if reference.ndf < ndm:
        raise Error("nodes have fewer DOFs than coordinates")
    if not beam or reference.ndf == ndm:
        var dofs = List[Int](capacity=ndm)
        for i in range(ndm):
            dofs.append(i + 1)
        add_equal_dof(builder, retained, constrained, dofs)
    elif ndm == 2 and reference.ndf == 3:
        require_builder(builder.dimension == 2 and builder.dofs == 3)
        add_rigid_diaphragm(builder, 3, retained, [constrained])
    elif ndm == 3 and reference.ndf == 6:
        require_builder(builder.dimension == 3 and builder.dofs == 6)
        var dx = node.x - reference.x
        var dy = node.y - reference.y
        var dz = node.z - reference.z
        builder.input.mp_constraints.append(
            _rigid_link_row(retained, constrained, 1, 5, 6, dz, -dy)
        )
        builder.input.mp_constraints.append(
            _rigid_link_row(retained, constrained, 2, 4, 6, -dz, dx)
        )
        builder.input.mp_constraints.append(
            _rigid_link_row(retained, constrained, 3, 4, 5, dy, -dx)
        )
        add_equal_dof(builder, retained, constrained, [4, 5, 6])
    else:
        raise Error("nodes do not have valid DOFs for a rigid beam")
