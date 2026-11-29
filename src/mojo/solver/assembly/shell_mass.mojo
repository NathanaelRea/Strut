from std.collections import List

from elements.shell_mass import ShellMass
from solver.sparse_pattern import SparseAssembler


def add_shell_mass_sparse(
    masses: List[ShellMass], mut assembler: SparseAssembler, mut values: List[Float64]
):
    if len(masses) == 0:
        return
    var matrix: List[Float64] = []
    var unused_free_pool: List[Int] = []
    swap(assembler.values, values)
    for mass in masses:
        var ndof = 6 * mass.node_count + mass.extra_dofs
        matrix.resize(ndof * ndof, 0.0)
        for i in range(mass.node_count):
            for j in range(mass.node_count):
                var weight = mass.weight(i, j)
                if mass.translation_metric:
                    ref metric = mass.translation_metric.value()
                    for d in range(3):
                        for e in range(3):
                            matrix[(6 * i + d) * ndof + 6 * j + e] = weight * metric[3 * d + e]
                else:
                    for d in range(3):
                        matrix[(6 * i + d) * ndof + 6 * j + d] = weight
        assembler.add_element_matrix_flat(mass.element, unused_free_pool, 0, ndof, matrix)
        matrix.clear()
    swap(assembler.values, values)


def shell_excitation_mass(masses: List[ShellMass], diagonal: List[Float64]) -> List[Float64]:
    # Every node has the same translational influence vector under
    # UniformExcitation, so its force uses the full element mass row sum.
    var out = diagonal.copy()
    add_shell_excitation_mass(masses, out, 1.0)
    return out^


def add_shell_excitation_mass(masses: List[ShellMass], mut diagonal: List[Float64], scale: Float64):
    for mass in masses:
        # MVLEM_3D does not persist the inertia load written by UniformExcitation.
        if mass.translation_metric:
            continue
        for i in range(mass.node_count):
            var row_sum = 0.0
            for j in range(mass.node_count):
                row_sum += mass.weight(i, j)
            for d in range(3):
                diagonal[mass.node_dof(i) + d] += scale * row_sum


def add_shell_mass_reduced(
    masses: List[ShellMass],
    free_index: List[Int],
    offsets: List[Int],
    dofs: List[Int],
    coeffs: List[Float64],
    mut matrix: List[List[Float64]],
):
    for mass in masses:
        for i in range(mass.node_count):
            for j in range(mass.node_count):
                var weight = mass.weight(i, j)
                for d in range(3):
                    var row = mass.node_dof(i) + d
                    var start = 0 if mass.translation_metric else d
                    var end = 3 if mass.translation_metric else d + 1
                    for e in range(start, end):
                        var col = mass.node_dof(j) + e
                        var entry = weight
                        if mass.translation_metric:
                            entry *= mass.translation_metric.value()[3 * d + e]
                        for a in range(offsets[row], offsets[row + 1]):
                            var free_a = free_index[dofs[a]]
                            if free_a < 0:
                                continue
                            for b in range(offsets[col], offsets[col + 1]):
                                var free_b = free_index[dofs[b]]
                                if free_b >= 0:
                                    matrix[free_a][free_b] += entry * coeffs[a] * coeffs[b]
