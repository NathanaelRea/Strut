from std.math import atan2, cos, sin, sqrt
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from solver.eigen import jacobi_symmetric_eigen
from solver.generalized_eigen import dense_generalized_modes, sorted_eigen_indices
from solver.run_case.analysis.modal_eigen import (
    _cholesky_factor_dense_spd,
    _invert_lower_triangular,
    _multiply_dense_by_transpose,
    _multiply_dense_matrices,
    _solve_assembled_sparse_modes,
    _solve_lower_triangular,
    _zero_dense_matrix,
)
from solver.simd_contiguous import FLOAT64_SIMD_WIDTH
from solver.sparse_pattern import SparsePattern


def _assert_same_bits(actual: Float64, expected: Float64) raises:
    assert_equal(bitcast[DType.uint64](actual), bitcast[DType.uint64](expected))


def test_dense_products_preserve_each_sum_order() raises:
    # Exercise complete SIMD tiles, a partial tile, and cancellation in k order.
    var n = 4 * FLOAT64_SIMD_WIDTH + 3
    var left = _zero_dense_matrix(2, n)
    var right = _zero_dense_matrix(n, n)
    for k in range(n):
        left[0][k] = 1.0
        left[1][k] = Float64(k % 5 - 2) / 3.0
        for j in range(n):
            right[k][j] = Float64((k + 2 * j) % 11 - 5) / 7.0
    for j in range(n):
        right[j][0] = 1.0e16
        right[j][1] = 1.0
        right[j][2] = -1.0e16

    var product = _multiply_dense_matrices(left, right)
    var transposed_product = _multiply_dense_by_transpose(left, right)
    for i in range(len(left)):
        assert_equal(len(product[i]), n)
        assert_equal(len(transposed_product[i]), n)
        for j in range(n):
            var expected = 0.0
            var expected_transposed = 0.0
            for k in range(n):
                if left[i][k] != 0.0:
                    expected += left[i][k] * right[k][j]
                expected_transposed += left[i][k] * right[j][k]
            _assert_same_bits(product[i][j], expected)
            _assert_same_bits(transposed_product[i][j], expected_transposed)


def test_cholesky_and_inverse_match_scalar_substitution() raises:
    var n = 2 * FLOAT64_SIMD_WIDTH + 3
    var matrix = _zero_dense_matrix(n, n)
    for i in range(n):
        matrix[i][i] = Float64(n) + 0.3 * Float64(i)
        for j in range(i):
            matrix[i][j] = Float64((i + 3 * j) % 11 - 5) / 7.0
    matrix[n - 1][0] = -0.0

    var expected = _zero_dense_matrix(n, n)
    for i in range(n):
        for j in range(i + 1):
            var value = matrix[i][j]
            for k in range(j):
                value -= expected[i][k] * expected[j][k]
            expected[i][j] = sqrt(value) if i == j else value / expected[j][j]

    var factor = _cholesky_factor_dense_spd(matrix)
    for i in range(n):
        for j in range(n):
            _assert_same_bits(factor[i][j], expected[i][j])

    var inverse = _invert_lower_triangular(factor)
    var basis: List[Float64] = []
    basis.resize(n, 0.0)
    for j in range(n):
        basis[j] = 1.0
        var column = _solve_lower_triangular(factor, basis)
        for i in range(n):
            _assert_same_bits(inverse[i][j], column[i])
        basis[j] = 0.0


def test_jacobi_keeps_first_pivot_on_ties() raises:
    var n = 2 * FLOAT64_SIMD_WIDTH + 3
    var later = FLOAT64_SIMD_WIDTH + 2
    var A = _zero_dense_matrix(n, n)
    for i in range(n):
        A[i][i] = Float64(i + 1)
    A[0][2] = 2.0
    A[2][0] = 2.0
    A[0][later] = -2.0
    A[later][0] = -2.0
    var eigenvalues: List[Float64] = []
    var eigenvectors: List[List[Float64]] = []
    jacobi_symmetric_eigen(A, eigenvalues, eigenvectors, max_sweeps=1)
    _assert_same_bits(A[0][2], 0.0)
    assert_true(A[0][later] != 0.0)
    var phi = 0.5 * atan2(Float64(4.0), Float64(2.0))
    _assert_same_bits(eigenvectors[0][0], cos(phi))
    _assert_same_bits(eigenvectors[0][2], sin(phi))
    _assert_same_bits(eigenvectors[2][0], -sin(phi))


def test_jacobi_keeps_first_pivot_after_updating_rows() raises:
    var A: List[List[Float64]] = [
        [0.0, 1.0, 1.0, 1.0],
        [1.0, 0.0, -1.0, 1.0],
        [1.0, -1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
    ]
    var values: List[Float64] = []
    var vectors: List[List[Float64]] = []
    jacobi_symmetric_eigen(A, values, vectors, max_sweeps=2)
    # Rotating (0, 1) creates equal maxima at (0, 2) and (1, 3).
    _assert_same_bits(A[0][2], 0.0)
    assert_true(A[1][3] > 1.0)


def test_assembled_sparse_modes_mirror_cancellation_and_reject_asymmetry() raises:
    var pattern = SparsePattern()
    pattern.n = 3
    pattern.row_start = [0, 3, 6, 9]
    pattern.col_index = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    pattern.diag_slot = [0, 4, 8]
    var upper = pattern.require_slot(0, 1)
    var lower = pattern.require_slot(1, 0)
    var stiffness: List[Float64] = [4.0, 4.0e-13, -1.0, 1.0e-15, 9.0, -2.0, -1.0, -2.0, 6.0]
    var mass: List[Float64] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    var expected_mirror = stiffness[lower]

    var sparse = _solve_assembled_sparse_modes(pattern, stiffness, mass, pattern.n)
    assert_true(sparse.usable())
    assert_equal(sparse.count, pattern.n)
    _assert_same_bits(stiffness[upper], expected_mirror)
    _assert_same_bits(stiffness[lower], expected_mirror)

    # With identity mass, the dense generalized problem reduces to K x = lambda x.
    var dense: List[List[Float64]] = [
        [4.0, expected_mirror, -1.0],
        [expected_mirror, 9.0, -2.0],
        [-1.0, -2.0, 6.0],
    ]
    var dense_values: List[Float64] = []
    var dense_vectors: List[List[Float64]] = []
    jacobi_symmetric_eigen(dense, dense_values, dense_vectors)
    var order = sorted_eigen_indices(dense_values)
    for mode in range(pattern.n):
        var dense_mode = order[mode]
        assert_true(abs(sparse.eigenvalues[mode] - dense_values[dense_mode]) < 1.0e-10)
        var sparse_vector = sparse.mode(mode)
        var alignment = 0.0
        for i in range(pattern.n):
            alignment += sparse_vector[i] * dense_vectors[i][dense_mode]
        # Eigenvectors are defined up to sign.
        assert_true(abs(abs(alignment) - 1.0) < 1.0e-10)

    stiffness[upper] = 0.125
    var asymmetric = _solve_assembled_sparse_modes(pattern, stiffness, mass, pattern.n)
    assert_false(asymmetric.usable())


def test_indefinite_stiffness_excludes_infinite_mode() raises:
    # B^T K^-1 B = [[1, 3], [3, 9]]. Its second eigenvalue is zero
    # even when Jacobi leaves a small signed residual after rotation.
    var stiffness: List[List[Float64]] = [[1.0, 0.0, -3.0], [0.0, 0.0, 1.0], [-3.0, 1.0, 0.0]]
    var mass = _zero_dense_matrix(3, 3)
    mass[0][0] = 1.0
    mass[1][1] = 1.0
    var modes = dense_generalized_modes(stiffness, mass, 1, True, True)
    assert_true(abs(modes[0][0] - 0.1) < 1.0e-14)
    var rejected = False
    try:
        _ = dense_generalized_modes(stiffness, mass, 2, True, False)
    except error:
        rejected = String(error) == "modal_eigen num_modes exceeds the number of finite modes"
    assert_true(rejected)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
