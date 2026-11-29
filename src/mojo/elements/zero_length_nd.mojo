from elements.continuum import (
    ContinuumElement,
    ContinuumSoil,
    ContinuumTangent,
    prepare_constitutive_point,
)
from elements.link import link_orientation_matrix
from solver.run_case.input_types import ElementInput


def prepare_zero_length_nd(
    elem: ElementInput,
    tangent: ContinuumTangent,
    var soil: Optional[ContinuumSoil],
) -> ContinuumElement:
    var dofs = elem.dof_count
    var ndf = dofs // 2
    var components = 3 if ndf == 3 else 6
    var orientation = link_orientation_matrix(
        2 if ndf == 3 else 3,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        elem.has_orient_x,
        elem.orient_x_1,
        elem.orient_x_2,
        elem.orient_x_3,
        elem.has_orient_y,
        elem.orient_y_1,
        elem.orient_y_2,
        elem.orient_y_3,
        False,
    )
    var B: List[Float64] = []
    B.resize(components * dofs, 0.0)
    for row in range(components):
        for col in range(3):
            var value = 0.0
            if row < 3:
                value = orientation[row][col]
            elif col < 2:
                # The pinned build reads row 3..5 of the 3x3 column-major
                # transformation as row 0..2 of the following column.
                value = orientation[row - 3][col + 1]
            if row == 2 and elem.material_1 >= 0 and ndf == 3 and col == 2:
                value = 0.0
            B[row * dofs + col] = -value
            B[row * dofs + ndf + col] = value
            if ndf == 6:
                B[row * dofs + 3 + col] = -value
                B[row * dofs + ndf + 3 + col] = value
    return prepare_constitutive_point(dofs, components, B^, tangent, soil^)
