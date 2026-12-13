from std.collections import List
from std.math import sqrt
from std.os import abort

from solver.eigen import jacobi_symmetric_eigen
from solver.generalized_eigen import sorted_eigen_indices
from solver.run_case.analysis.modal_eigen import (
    _cholesky_factor_dense_spd,
    _multiply_dense_by_transpose,
    _multiply_dense_matrices,
    _solve_lower_triangular,
    _solve_upper_from_lower_transpose,
    sparse_eigen_applies,
)
from solver.sparse_eigen import sparse_pattern_eigen
from solver.sparse_pattern import SparsePattern, sparse_matvec


def _modal_damping_from_modes(
    pattern: SparsePattern,
    stiffness: List[Float64],
    mass: List[Float64],
    ratios: List[Float64],
    mode_count: Int,
    mut damping: List[Float64],
) -> Bool:
    """Sum the modal terms from a partial eigensolve. False when it does not apply."""
    var n = pattern.n
    try:
        var modes = sparse_pattern_eigen(pattern, stiffness, mass, mode_count)
        # The dense path below decides which modes are finite, so a short
        # count goes to it.
        if not modes.usable() or modes.count < mode_count:
            return False
        var broadcast = len(ratios) == 1
        var mass_mode: List[Float64] = []
        mass_mode.resize(n, 0.0)
        for mode in range(modes.count):
            var ratio = ratios[0] if broadcast else ratios[mode]
            if ratio == 0.0:
                continue
            var omega = sqrt(modes.eigenvalues[mode])
            sparse_matvec(pattern, mass, modes.mode(mode), mass_mode)
            for i in range(n):
                var coefficient = 2.0 * ratio * omega * mass_mode[i]
                for s in range(pattern.row_start[i], pattern.row_start[i + 1]):
                    damping[s] += coefficient * mass_mode[pattern.col_index[s]]
        return True
    except:
        return False


def build_modal_damping(
    pattern: SparsePattern,
    stiffness: List[Float64],
    mass: List[Float64],
    ratios: List[Float64],
    num_modes: Int,
) -> List[Float64]:
    var n = pattern.n
    var broadcast = len(ratios) == 1
    var available_modes = n if num_modes < 0 else min(n, num_modes)
    var mode_count = available_modes if broadcast else min(available_modes, len(ratios))
    var damping: List[Float64] = []
    damping.resize(pattern.value_count(), 0.0)
    if sparse_eigen_applies(n, mode_count):
        if _modal_damping_from_modes(pattern, stiffness, mass, ratios, mode_count, damping):
            return damping^
        for s in range(len(damping)):
            damping[s] = 0.0
    var k: List[List[Float64]] = []
    var m: List[List[Float64]] = []
    for i in range(n):
        var k_row: List[Float64] = []
        var m_row: List[Float64] = []
        k_row.resize(n, 0.0)
        m_row.resize(n, 0.0)
        for slot in range(pattern.row_start[i], pattern.row_start[i + 1]):
            var j = pattern.col_index[slot]
            k_row[j] = stiffness[slot]
            m_row[j] = mass[slot]
        k.append(k_row^)
        m.append(m_row^)

    # Factor K so zero-mass DOFs do not need an artificial mass.
    var factor: List[List[Float64]]
    try:
        factor = _cholesky_factor_dense_spd(k)
    except error:
        abort(String(error))
    var inverse: List[List[Float64]] = []
    for _ in range(n):
        var row: List[Float64] = []
        row.resize(n, 0.0)
        inverse.append(row^)
    for j in range(n):
        var basis: List[Float64] = []
        basis.resize(n, 0.0)
        basis[j] = 1.0
        var column = _solve_lower_triangular(factor, basis)
        for i in range(n):
            inverse[i][j] = column[i]
    var scaled = _multiply_dense_matrices(inverse, m)
    scaled = _multiply_dense_by_transpose(scaled, inverse)
    var scale = 0.0
    for i in range(n):
        scale = max(scale, abs(scaled[i][i]))
    var eigenvalues: List[Float64] = []
    var eigenvectors: List[List[Float64]] = []
    jacobi_symmetric_eigen(scaled, eigenvalues, eigenvectors, 8 * n * n, scale * 1.0e-13)
    var order = sorted_eigen_indices(eigenvalues)

    for mode in range(mode_count):
        var column = order[n - mode - 1]
        var reciprocal = eigenvalues[column]
        if reciprocal <= scale * 1.0e-12:
            break
        var ratio = ratios[0] if broadcast else ratios[mode]
        if ratio == 0.0:
            continue
        var omega = 1.0 / sqrt(reciprocal)
        var vector: List[Float64] = []
        for i in range(n):
            vector.append(eigenvectors[i][column])
        vector = _solve_upper_from_lower_transpose(factor, vector)

        # With mass-normalized eigenvectors phi, each mode contributes
        # 2 * ratio * omega * (M phi) (M phi)^T.
        var mass_mode: List[Float64] = []
        mass_mode.resize(n, 0.0)
        for i in range(n):
            for j in range(n):
                mass_mode[i] += m[i][j] * vector[j]
            mass_mode[i] *= omega
        for i in range(n):
            var coefficient = 2.0 * ratio * omega * mass_mode[i]
            for slot in range(pattern.row_start[i], pattern.row_start[i + 1]):
                damping[slot] += coefficient * mass_mode[pattern.col_index[slot]]
    return damping^
