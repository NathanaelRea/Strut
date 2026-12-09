from std.math import isnan, nan
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from solver.profile import RuntimeProfileMetrics
from solver.run_case.input_types import AnalysisInput
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    ReusedFactorization,
    factorize,
    initialize_structure,
    load_reduced_matrix,
    solve,
    try_factorize_loaded,
)
from tag_types import AnalysisSystemTag


def _band_backend(n: Int) raises -> LinearSolverBackend:
    var analysis = AnalysisInput()
    analysis.system_tag = AnalysisSystemTag.BandGeneral
    var backend = LinearSolverBackend()
    initialize_structure(backend, analysis, n)
    return backend^


def _banded_matrix(n: Int, half_bw: Int, seed: Int) -> List[List[Float64]]:
    """Diagonally dominant band with non-terminating entries."""
    var state = UInt64(seed)
    var matrix: List[List[Float64]] = []
    for i in range(n):
        var row: List[Float64] = []
        for j in range(n):
            var value = 0.0
            if abs(i - j) <= half_bw:
                state = state * 6364136223846793005 + 1442695040888963407
                value = Float64(Int(state >> 40) % 1000 + 1) / 997.0
                if i == j:
                    value += Float64(2 * half_bw + 1)
            row.append(value)
        matrix.append(row^)
    return matrix^


def _rhs(n: Int) -> List[Float64]:
    var rhs: List[Float64] = []
    for i in range(n):
        rhs.append(Float64(i + 1) / 7.0 - 0.3)
    return rhs^


def _assert_same_bits(a: List[Float64], b: List[Float64]) raises:
    assert_equal(len(a), len(b))
    for i in range(len(a)):
        assert_equal(bitcast[DType.uint64](a[i]), bitcast[DType.uint64](b[i]))


def test_band_general_pivot_after_packed_columns() raises:
    var matrix: List[List[Float64]] = [
        [8.0, 2.0, 0.0, 0.0],
        [2.0, 8.0, 2.0, 0.0],
        [0.0, 2.0, 1.0, 1.0],
        [0.0, 0.0, 4.0, 4.0],
    ]
    var rhs: List[Float64] = [12.0, 24.0, 11.0, 28.0]
    var backend = _band_backend(len(rhs))
    var metrics = RuntimeProfileMetrics()
    var solution: List[Float64] = []

    # Elimination can pack the first two columns before the third requires
    # pivoting. The fallback still needs the original, unfactored input.
    factorize(backend, matrix, metrics)
    assert_true(backend.band_general_pivoted)
    solve(backend, rhs, solution)
    for i in range(len(rhs)):
        assert_true(abs(solution[i] - Float64(i + 1)) < 1.0e-13)

    matrix[2][2] = 8.0
    rhs[2] = 32.0
    factorize(backend, matrix, metrics)
    assert_true(not backend.band_general_pivoted)
    solve(backend, rhs, solution)
    for i in range(len(rhs)):
        assert_true(abs(solution[i] - Float64(i + 1)) < 1.0e-13)


def test_band_general_start_does_not_change_factors() raises:
    # A backend that expects pivoting starts the pivoted elimination directly.
    # Its solutions must equal, bit for bit, those of a backend that tries the
    # unpivoted elimination first, with and without row exchanges.
    var n = 9
    var half_bw = 3
    var metrics = RuntimeProfileMetrics()
    var rhs = _rhs(n)
    var exchanging = _banded_matrix(n, half_bw, 17)
    # A small pivot at step 4 needs a row exchange there.
    exchanging[4][4] = 1.0e-3
    exchanging[5][4] = 3.25
    var dominant = _banded_matrix(n, half_bw, 29)
    for i in range(2):
        var matrix = exchanging.copy() if i == 0 else dominant.copy()
        var fresh = _band_backend(n)
        factorize(fresh, matrix, metrics)
        var primed = _band_backend(n)
        factorize(primed, exchanging, metrics)
        assert_true(primed.band_general_expect_pivot)
        factorize(primed, matrix, metrics)
        assert_equal(fresh.band_general_pivoted, i == 0)
        assert_equal(primed.band_general_pivoted, fresh.band_general_pivoted)
        assert_equal(primed.band_general_expect_pivot, fresh.band_general_expect_pivot)
        var fresh_solution: List[Float64] = []
        var primed_solution: List[Float64] = []
        solve(fresh, rhs, fresh_solution)
        solve(primed, rhs, primed_solution)
        _assert_same_bits(fresh_solution, primed_solution)


def _nan_matrix(below: Float64) -> List[List[Float64]]:
    return [
        [4.0, 1.0, 0.0, 0.0],
        [1.0, nan[DType.float64](), 1.0, 0.0],
        [0.0, below, 4.0, 1.0],
        [0.0, 0.0, 1.0, 4.0],
    ]


def test_band_general_nan_pivot_matches_unpivoted_start() raises:
    # The unpivoted search skips a NaN diagonal. It fails when nothing below
    # is nonzero, and otherwise hands over to the pivoted elimination, which
    # keeps the NaN pivot. A backend that starts pivoted must do the same.
    var metrics = RuntimeProfileMetrics()
    for i in range(2):
        var matrix = _nan_matrix(0.0 if i == 0 else 2.0)
        var fresh = _band_backend(4)
        load_reduced_matrix(fresh, matrix)
        var fresh_ok = try_factorize_loaded(fresh, metrics)
        var primed = _band_backend(4)
        load_reduced_matrix(primed, matrix)
        primed.band_general_expect_pivot = True
        var primed_ok = try_factorize_loaded(primed, metrics)
        assert_equal(fresh_ok, i == 1)
        assert_equal(primed_ok, fresh_ok)
        assert_equal(primed.dense_failed_pivot, fresh.dense_failed_pivot)
        if not fresh_ok:
            assert_equal(fresh.dense_failed_pivot, 1)
            continue
        assert_false(primed.band_general_expect_pivot)
        var rhs = _rhs(4)
        var fresh_solution: List[Float64] = []
        var primed_solution: List[Float64] = []
        solve(fresh, rhs, fresh_solution)
        solve(primed, rhs, primed_solution)
        assert_true(isnan(fresh_solution[0]))
        _assert_same_bits(fresh_solution, primed_solution)


def test_reused_factorization_needs_same_bits_and_factors() raises:
    var metrics = RuntimeProfileMetrics()
    var matrix = _banded_matrix(5, 1, 3)
    var backend = _band_backend(5)
    var reused = ReusedFactorization()
    var values: List[Float64] = [1.0, -0.0, 2.5]
    factorize(backend, matrix, metrics)
    assert_false(reused.matches(backend, values))
    reused.capture(backend, values)
    assert_true(reused.matches(backend, values))
    # Values are compared bit for bit, so -0.0 and 0.0 differ.
    var positive_zero = values.copy()
    positive_zero[1] = 0.0
    assert_false(reused.matches(backend, positive_zero))
    var shorter: List[Float64] = [1.0, -0.0]
    assert_false(reused.matches(backend, shorter))
    # Any later factorization replaces the factors, even of the same matrix.
    factorize(backend, matrix, metrics)
    assert_false(reused.matches(backend, values))
    reused.capture(backend, values)
    assert_true(reused.matches(backend, values))
    # A failed factorization leaves nothing to reuse.
    var singular = _banded_matrix(5, 1, 3)
    for j in range(5):
        singular[2][j] = 0.0
        singular[j][2] = 0.0
    load_reduced_matrix(backend, singular)
    assert_false(try_factorize_loaded(backend, metrics))
    reused.capture(backend, values)
    assert_false(reused.matches(backend, values))
    # UmfPack factors before every solve, as OpenSees does.
    factorize(backend, matrix, metrics)
    reused.capture(backend, values)
    backend.system_tag = AnalysisSystemTag.UmfPack
    assert_false(reused.matches(backend, values))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
