from std.math import inf, isnan, nan
from std.memory import bitcast
from std.sys import simd_width_of
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from solver.assembly.context import SparseStageStorage
from solver.profile import RuntimeProfileMetrics
from solver.run_case.input_types import AnalysisInput
from solver.run_case.linear_solver_backend import (
    HASH_WIDTH,
    LinearSolverBackend,
    _band_lu_layout,
    _first_max_abs,
    factorize,
    hash_add,
    hash_lanes_add,
    hash_lanes_finish,
    hash_lanes_start,
    hash_values,
    initialize_structure,
    initialize_symbolic_from_pattern,
    load_pattern_values,
    load_reduced_matrix,
    refactor_from_pattern_if_needed,
    refactor_loaded_if_needed,
    solve,
    try_factorize_loaded,
    try_factorize_pattern,
    try_factorize_pattern_hashed,
)
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.sparse_pattern import ElementScatterMap, SparseAssembler, SparsePattern
from tag_types import AnalysisSystemTag


def test_full_general_matches_ssp_quad_up_pressure_correction() raises:
    # The first step after releasing drainage in the pinned cyclic calibration.
    var pressure_diagonal = -1.1276118285123966e-05
    var pressure_coupling = -2.5180785123966944e-08
    var pressure_stabilization = 1.1225756714876034e-05
    var matrix: List[List[Float64]] = [
        [48948.5976608911, 0.0, 0.0, 0.0],
        [0.0, pressure_diagonal, pressure_coupling, pressure_stabilization],
        [0.0, pressure_coupling, pressure_diagonal, pressure_coupling],
        [0.0, pressure_stabilization, pressure_coupling, pressure_diagonal],
    ]
    var pressure_force = -2.626050420168063e-06
    var rhs: List[Float64] = [0.0, pressure_force, pressure_force, pressure_force]
    var expected: List[Float64] = [
        0.0,
        52.14393449687758,
        -8.863900118660277e-15,
        52.14393449687758,
    ]
    var analysis = AnalysisInput()
    analysis.system_tag = AnalysisSystemTag.FullGeneral
    var backend = LinearSolverBackend()
    backend.dense_netlib_lu = True
    initialize_structure(backend, analysis, len(rhs))
    var metrics = RuntimeProfileMetrics()
    factorize(backend, matrix, metrics)
    _assert_same_bits(_solution(backend, rhs), expected)


def test_profile_spd_solves_irregular_skyline() raises:
    # The diagonal-only columns create gaps between the coupled columns and
    # at the right edge of the profile.
    var matrix: List[List[Float64]] = [
        [4.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 4.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 8.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0, 8.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
    ]
    var rhs: List[Float64] = [12.0, 18.0, 12.0, 34.0, 44.0, 24.0]
    var expected: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var analysis = AnalysisInput()
    analysis.system_tag = AnalysisSystemTag.ProfileSPD
    var backend = LinearSolverBackend()
    initialize_structure(backend, analysis, len(rhs))
    var metrics = RuntimeProfileMetrics()
    factorize(backend, matrix, metrics)
    _assert_same_bits(_solution(backend, rhs), expected)


def test_profile_spd_active_columns_match_suffix_scan() raises:
    var n = 20
    var matrix = _banded_matrix(n, 0, 17)
    # The profiles of columns 9 and 13 cross. Column 18 spans both
    # and keeps many diagonal-only columns inside the suffix scan.
    var couplings: List[Tuple[Int, Int, Float64]] = [
        (2, 9, 0.17),
        (5, 13, -0.23),
        (1, 18, 0.31),
        (5, 18, 0.19),
    ]
    for coupling in couplings:
        var (row, col, value) = coupling
        matrix[row][col] = value
        matrix[col][row] = value
    var analysis = AnalysisInput()
    analysis.system_tag = AnalysisSystemTag.ProfileSPD
    var backend = LinearSolverBackend()
    var reference = LinearSolverBackend()
    initialize_structure(backend, analysis, n)
    initialize_structure(reference, analysis, n)
    var metrics = RuntimeProfileMetrics()
    factorize(backend, matrix, metrics)
    factorize(reference, matrix, metrics)
    assert_equal(len(backend.profile_next_column), n)
    reference.profile_next_column.clear()

    var rhs = _rhs(n)
    var solution: List[Float64] = []
    for trial in range(3):
        rhs[13] = Float64(trial) / 13.0
        solve(backend, rhs, solution)
        _assert_same_bits(solution, _solution(reference, rhs))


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
    # Another matrix that needs the exchange, so the primed backend factors
    # it instead of keeping the factors of `exchanging`.
    var also_exchanging = _banded_matrix(n, half_bw, 18)
    also_exchanging[4][4] = 2.0e-3
    also_exchanging[5][4] = 4.5
    var dominant = _banded_matrix(n, half_bw, 29)
    for i in range(2):
        var matrix = also_exchanging.copy() if i == 0 else dominant.copy()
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


# Vectorized pivoted elimination. Its pivot search, multipliers and row layout
# must give exactly what the scalar elimination it replaced gave.


def _scan_first_max_abs(column: List[Float64]) -> Int:
    """The scalar pivot scan: keep only strictly larger magnitudes."""
    var best = 0
    var best_abs = abs(column[0])
    for i in range(1, len(column)):
        if abs(column[i]) > best_abs:
            best_abs = abs(column[i])
            best = i
    return best


def _vector_first_max_abs(column: List[Float64]) -> Int:
    var copy = column.copy()
    return _first_max_abs(copy.unsafe_ptr(), len(copy))


def test_first_max_abs_keeps_the_scan_rules() raises:
    var not_a_number = nan[DType.float64]()
    var infinity = inf[DType.float64]()
    # The first of equal magnitudes wins, and offset 0 wins every tie.
    assert_equal(_vector_first_max_abs([1.0, -3.0, 3.0, 2.0]), 1)
    assert_equal(_vector_first_max_abs([-5.0, 5.0, -5.0]), 0)
    assert_equal(_vector_first_max_abs([0.0, -0.0, 0.0]), 0)
    assert_equal(_vector_first_max_abs([1.0, -infinity, infinity]), 1)
    # A NaN at offset 0 stays the pivot. A NaN below is never chosen.
    assert_equal(_vector_first_max_abs([not_a_number, 4.0, 9.0]), 0)
    assert_equal(_vector_first_max_abs([1.0, not_a_number, 0.5]), 0)
    assert_equal(_vector_first_max_abs([0.0, not_a_number, 0.0]), 0)
    assert_equal(_vector_first_max_abs([0.5, not_a_number, 2.0]), 2)
    # Every length up to four vectors plus a tail, with ties, signed zeros,
    # infinities and NaNs in the vector lanes and in the tail.
    comptime width = simd_width_of[DType.float64]()
    var levels: List[Float64] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.5,
        -2.5,
        4.0,
        not_a_number,
        infinity,
    ]
    var state = UInt64(2024)
    for count in range(1, 4 * width + 4):
        for _ in range(64):
            var column: List[Float64] = []
            for _ in range(count):
                state = state * 6364136223846793005 + 1442695040888963407
                column.append(levels[Int(state >> 33) % len(levels)])
            assert_equal(_vector_first_max_abs(column), _scan_first_max_abs(column))


@fieldwise_init
struct _ScalarBandLU(Movable):
    """What the scalar pivoted elimination produced."""

    # The step whose column had no usable pivot, or -1.
    var failed_pivot: Int
    var exchanged: Bool
    var pivots: List[Int]
    # The step-k multipliers at k * kl.
    var lower: List[Float64]
    # n x n, row-major: row k holds U from column k on.
    var rows: List[Float64]


def _scalar_band_lu(matrix: List[List[Float64]], kl: Int) -> _ScalarBandLU:
    """The pivoted band elimination as written before it was vectorized, on
    dense rows: a pivot scan that keeps strictly larger magnitudes, one scalar
    division per multiplier, row exchanges over columns k to k + 2 kl, and row
    updates that stop at LAPACK's `ju` and skip zero multipliers."""
    var n = len(matrix)
    var a: List[Float64] = []
    for i in range(n):
        for j in range(n):
            a.append(matrix[i][j] if abs(i - j) <= kl else 0.0)
    var pivots: List[Int] = []
    pivots.resize(n, 0)
    var lower: List[Float64] = []
    lower.resize(n * kl, 0.0)
    var exchanged = False
    var ju = 0
    for k in range(n):
        var i1 = min(k + kl, n - 1)
        var pivot_row = k
        var pivot_abs = abs(a[k * n + k])
        for row in range(k + 1, i1 + 1):
            if abs(a[row * n + k]) > pivot_abs:
                pivot_abs = abs(a[row * n + k])
                pivot_row = row
        if pivot_abs <= 0.0:
            return _ScalarBandLU(k, exchanged, pivots^, lower^, a^)
        ju = max(ju, min(pivot_row + kl, n - 1))
        pivots[k] = pivot_row
        if pivot_row != k:
            exchanged = True
            for j in range(k, min(k + 2 * kl, n - 1) + 1):
                var tmp = a[k * n + j]
                a[k * n + j] = a[pivot_row * n + j]
                a[pivot_row * n + j] = tmp
        var diag = a[k * n + k]
        for i in range(k + 1, i1 + 1):
            var factor = a[i * n + k] / diag
            lower[k * kl + i - k - 1] = factor
            if factor == 0.0:
                continue
            for j in range(k + 1, ju + 1):
                a[i * n + j] = a[i * n + j] - factor * a[k * n + j]
    return _ScalarBandLU(-1, exchanged, pivots^, lower^, a^)


def _assert_same_value(actual: Float64, expected: Float64) raises:
    assert_equal(bitcast[DType.uint64](actual), bitcast[DType.uint64](expected))


def _assert_factors_match(backend: LinearSolverBackend, expected: _ScalarBandLU) raises:
    """The backend's factors, in whichever layout it stored them, against the
    scalar elimination's, bit for bit."""
    assert_equal(backend.dense_failed_pivot, expected.failed_pivot)
    if expected.failed_pivot >= 0:
        return
    var n = backend.free_count
    var kl = backend.band_general_half_bandwidth
    var width = 2 * kl + 1
    var layout = _band_lu_layout(n, kl)
    assert_equal(backend.band_general_pivoted, expected.exchanged)
    for k in range(n):
        if expected.exchanged:
            assert_equal(backend.band_lu_pivots[k], expected.pivots[k])
        for t in range(min(kl, n - 1 - k)):
            var multiplier: Float64
            if expected.exchanged:
                multiplier = backend.band_lu_lower[k * kl + t]
            else:
                multiplier = backend.band_general_factors[k * width + t]
            _assert_same_value(multiplier, expected.lower[k * kl + t])
        for j in range(k, min(k + 2 * kl, n - 1) + 1):
            var upper = expected.rows[k * n + j]
            if expected.exchanged:
                _assert_same_value(backend.band_lu_values[layout.slot(k, j)], upper)
            elif j - k <= kl:
                # Unpivoted layout: upper column j sits at the end of row j.
                var slot = k * width + kl if j == k else j * width + width - (j - k)
                _assert_same_value(backend.band_general_factors[slot], upper)
            else:
                # Without an exchange nothing fills in beyond the band.
                _assert_same_value(upper, 0.0)


def _pivoting_band_matrix(n: Int, kl: Int, seed: Int) -> List[List[Float64]]:
    """A band matrix of half-bandwidth kl that needs row exchanges: small or
    zero diagonals, a third of the entries exact zeros of either sign, and
    few distinct magnitudes, so pivot candidates tie."""
    var levels: List[Float64] = [
        0.0,
        0.0,
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.0,
        -1.0,
        0.75,
        1.0 / 3.0,
        -2.0 / 7.0,
        1.25,
    ]
    var state = UInt64(seed) * 2654435761 + 1
    var matrix: List[List[Float64]] = []
    for i in range(n):
        var row: List[Float64] = []
        for j in range(n):
            var value = 0.0
            if abs(i - j) <= kl:
                state = state * 6364136223846793005 + 1442695040888963407
                value = levels[Int(state >> 33) % len(levels)]
                if i == j:
                    value *= 0.25
            row.append(value)
        matrix.append(row^)
    if kl > 0:
        # The backend reads the half-bandwidth off the nonzero entries.
        matrix[n - 1][n - 1 - kl] = 0.625
    return matrix^


def test_pivoted_elimination_matches_scalar_elimination() raises:
    # Random band matrices of many widths, in both row layouts and on both
    # sides of the switch between them, started pivoted and unpivoted.
    var shapes: List[Tuple[Int, Int]] = [
        (1, 0),
        (2, 1),
        (6, 0),
        (7, 2),
        (8, 2),
        (13, 4),
        (14, 4),
        (20, 1),
        (24, 7),
        (33, 16),
        (40, 3),
        (64, 9),
        (64, 21),
        (30, 29),
    ]
    var metrics = RuntimeProfileMetrics()
    var exchanging = 0
    var factored = 0
    for shape in shapes:
        var n = shape[0]
        var kl = shape[1]
        for seed in range(4):
            var matrix = _pivoting_band_matrix(n, kl, 100 * n + 10 * kl + seed)
            var expected = _scalar_band_lu(matrix, kl)
            for primed in [False, True]:
                var backend = _band_backend(n)
                load_reduced_matrix(backend, matrix)
                assert_equal(backend.band_general_half_bandwidth, kl)
                backend.band_general_expect_pivot = primed
                _ = try_factorize_loaded(backend, metrics)
                _assert_factors_match(backend, expected)
                if expected.failed_pivot < 0:
                    factored += 1
                    if expected.exchanged:
                        exchanging += 1
    # Three quarters of these factor, and most of those exchange rows
    # (94 and 86 of 112).
    assert_true(factored >= 6 * len(shapes))
    assert_true(exchanging >= 5 * len(shapes))


def _assert_small_residual(matrix: List[List[Float64]], x: List[Float64], b: List[Float64]) raises:
    var norm_a = 0.0
    var norm_x = 0.0
    var norm_b = 0.0
    var residual = 0.0
    for i in range(len(matrix)):
        var row_sum = 0.0
        var product = 0.0
        for j in range(len(matrix)):
            row_sum += abs(matrix[i][j])
            product += matrix[i][j] * x[j]
        norm_a = max(norm_a, row_sum)
        norm_x = max(norm_x, abs(x[i]))
        norm_b = max(norm_b, abs(b[i]))
        residual = max(residual, abs(product - b[i]))
    assert_true(residual <= 1.0e-12 * (norm_a * norm_x + norm_b))


def _narrow_exchanging_matrix(n: Int, kl: Int, seed: Int) -> List[List[Float64]]:
    """A band matrix whose small diagonals need a row exchange at most steps."""
    var matrix = _banded_matrix(n, kl, seed)
    for i in range(n):
        matrix[i][i] = Float64(i % 3 + 1) / 64.0
    return matrix^


def test_band_rows_when_the_band_is_narrow() raises:
    # Rows hold columns [i - kl, i + 2 kl] until that is n columns or more.
    assert_equal(_band_lu_layout(7, 2).width, 7)
    assert_equal(_band_lu_layout(8, 2).width, 7)
    assert_equal(_band_lu_layout(8, 2).stride, 6)
    assert_equal(_band_lu_layout(8, 2).offset, 2)
    assert_equal(_band_lu_layout(7, 2).stride, 7)
    assert_equal(_band_lu_layout(7, 2).offset, 0)

    var n = 48
    var kl = 4
    var metrics = _counting_metrics()
    var rhs = _rhs(n)
    var first = _narrow_exchanging_matrix(n, kl, 41)
    var second = _narrow_exchanging_matrix(n, kl, 43)
    var solutions: List[List[Float64]] = []
    for matrix in [first.copy(), second.copy()]:
        var fresh = _band_backend(n)
        load_reduced_matrix(fresh, matrix)
        assert_true(try_factorize_loaded(fresh, metrics))
        assert_true(fresh.band_general_pivoted)
        assert_equal(len(fresh.band_lu_values), n * (3 * kl + 1))
        _assert_factors_match(fresh, _scalar_band_lu(matrix, kl))
        var solution = _solution(fresh, rhs)
        _assert_small_residual(matrix, solution, rhs)
        # Started pivoted, it stores and solves the same bits.
        var primed = _band_backend(n)
        load_reduced_matrix(primed, matrix)
        primed.band_general_expect_pivot = True
        assert_true(try_factorize_loaded(primed, metrics))
        _assert_same_bits(_solution(primed, rhs), solution)
        solutions.append(solution^)

    # One backend, factorizations between solves. The elimination uses the
    # solve's scratch, and kept factors must not depend on it.
    var backend = _band_backend(n)
    var factorizations = metrics.tangent_factorizations
    var skipped = metrics.tangent_factorizations_skipped
    for step in range(5):
        var index = 0 if step != 2 else 1
        var matrix = first.copy() if index == 0 else second.copy()
        load_reduced_matrix(backend, matrix)
        assert_true(try_factorize_loaded(backend, metrics))
        _assert_same_bits(_solution(backend, rhs), solutions[index])
    # Steps 0, 2 and 3 factor; steps 1 and 4 keep the factors.
    assert_equal(metrics.tangent_factorizations, factorizations + 3)
    assert_equal(metrics.tangent_factorizations_skipped, skipped + 2)


# Factorization reuse. Every solution below must equal, bit for bit, the one
# from a backend that factors the same matrix from scratch.


def _reuse_systems() -> List[Int]:
    return [
        AnalysisSystemTag.BandGeneral,
        AnalysisSystemTag.BandSPD,
        AnalysisSystemTag.ProfileSPD,
        AnalysisSystemTag.FullGeneral,
        AnalysisSystemTag.SparseSYM,
        AnalysisSystemTag.UmfPack,
        AnalysisSystemTag.SuperLU,
    ]


def _accepts_unsymmetric(tag: Int) -> Bool:
    return (
        tag == AnalysisSystemTag.BandGeneral
        or tag == AnalysisSystemTag.FullGeneral
        or tag == AnalysisSystemTag.UmfPack
        or tag == AnalysisSystemTag.SuperLU
    )


def _in_test_pattern(n: Int, row: Int, col: Int) -> Bool:
    if abs(row - col) <= 2:
        return True
    # Far couplings give the profile and sparse layouts some fill.
    return (min(row, col) == 0 and max(row, col) == n - 3) or (
        min(row, col) == 3 and max(row, col) == n - 1
    )


def _test_pattern(n: Int) -> SparsePattern:
    var pattern = SparsePattern()
    pattern.n = n
    for row in range(n):
        for col in range(n):
            if _in_test_pattern(n, row, col):
                if row == col:
                    pattern.diag_slot.append(len(pattern.col_index))
                pattern.col_index.append(col)
        pattern.row_start.append(len(pattern.col_index))
    return pattern^


def _tridiagonal_pattern(n: Int) -> SparsePattern:
    var pattern = SparsePattern()
    pattern.n = n
    for row in range(n):
        for col in range(max(0, row - 1), min(n, row + 2)):
            if row == col:
                pattern.diag_slot.append(len(pattern.col_index))
            pattern.col_index.append(col)
        pattern.row_start.append(len(pattern.col_index))
    return pattern^


def _pattern_values(pattern: SparsePattern, symmetric: Bool, seed: Int) -> List[Float64]:
    """Diagonally dominant values with non-terminating fractions."""
    var values: List[Float64] = []
    for row in range(pattern.n):
        for slot in range(pattern.row_start[row], pattern.row_start[row + 1]):
            var col = pattern.col_index[slot]
            var low = min(row, col)
            var high = max(row, col)
            if row == col:
                values.append(10.0 + Float64(row) * 0.37 + Float64(seed) / 7.0)
            elif symmetric or row < col:
                values.append(Float64(low + 2 * high + 1 + seed) / 97.0)
            else:
                values.append(-Float64(2 * low + high + 3 + seed) / 89.0)
    return values^


def _next_up(value: Float64) -> Float64:
    """The next float64 above a positive value: one ulp away."""
    return bitcast[DType.float64](bitcast[DType.uint64](value) + 1)


def _nudged(pattern: SparsePattern, values: List[Float64], row: Int, col: Int) -> List[Float64]:
    """`values` with (row, col) and (col, row) one ulp larger."""
    var result = values.copy()
    var slot = pattern.require_slot(row, col)
    result[slot] = _next_up(result[slot])
    var mirror = pattern.require_slot(col, row)
    if mirror != slot:
        result[mirror] = _next_up(result[mirror])
    return result^


def _pattern_backend(
    tag: Int, pattern: SparsePattern, profile_ldlt: Bool = False
) raises -> LinearSolverBackend:
    var analysis = AnalysisInput()
    analysis.system_tag = tag
    # Without row pivoting, SuperLU's column order can put a zero on the
    # diagonal of these unsymmetric matrices.
    analysis.superlu_enable_pivot = True
    var backend = LinearSolverBackend()
    initialize_structure(backend, analysis, pattern.n)
    var stage = SparseStageStorage()
    initialize_symbolic_from_pattern(backend, pattern, stage)
    backend.profile_uses_ldlt = profile_ldlt
    return backend^


def _solution(mut backend: LinearSolverBackend, rhs: List[Float64]) -> List[Float64]:
    var solution: List[Float64] = []
    solve(backend, rhs, solution)
    return solution^


def _fresh_solution(
    tag: Int,
    pattern: SparsePattern,
    values: List[Float64],
    rhs: List[Float64],
    profile_ldlt: Bool = False,
) raises -> List[Float64]:
    var backend = _pattern_backend(tag, pattern, profile_ldlt)
    var metrics = RuntimeProfileMetrics()
    assert_true(try_factorize_pattern(backend, pattern, values, metrics))
    return _solution(backend, rhs)


def _counting_metrics() -> RuntimeProfileMetrics:
    var metrics = RuntimeProfileMetrics()
    metrics.enabled = True
    return metrics^


def _check_identical_matrix_keeps_factors(tag: Int, symmetric: Bool, profile_ldlt: Bool) raises:
    var pattern = _test_pattern(12)
    var matrix = _pattern_values(pattern, symmetric, 0)
    var rhs = _rhs(12)
    var expected = _fresh_solution(tag, pattern, matrix, rhs, profile_ldlt)
    var backend = _pattern_backend(tag, pattern, profile_ldlt)
    var metrics = _counting_metrics()

    assert_true(try_factorize_pattern(backend, pattern, matrix, metrics))
    _assert_same_bits(_solution(backend, rhs), expected)
    assert_true(try_factorize_pattern(backend, pattern, matrix.copy(), metrics))
    assert_equal(metrics.tangent_factorizations, 1)
    assert_equal(metrics.tangent_factorizations_skipped, 1)
    _assert_same_bits(_solution(backend, rhs), expected)

    # One ulp in one coupling is a different matrix.
    var nudged = _nudged(pattern, matrix, 2, 3)
    assert_true(try_factorize_pattern(backend, pattern, nudged, metrics))
    assert_equal(metrics.tangent_factorizations, 2)
    _assert_same_bits(
        _solution(backend, rhs), _fresh_solution(tag, pattern, nudged, rhs, profile_ldlt)
    )
    # Only the last matrix is remembered.
    assert_true(try_factorize_pattern(backend, pattern, matrix, metrics))
    assert_equal(metrics.tangent_factorizations, 3)
    _assert_same_bits(_solution(backend, rhs), expected)

    # The loaded path compares the loaded storage.
    load_pattern_values(backend, pattern, matrix)
    assert_true(try_factorize_loaded(backend, metrics))
    assert_equal(metrics.tangent_factorizations, 4)
    load_pattern_values(backend, pattern, matrix)
    assert_true(try_factorize_loaded(backend, metrics))
    assert_equal(metrics.tangent_factorizations, 4)
    assert_equal(metrics.tangent_factorizations_skipped, 2)
    _assert_same_bits(_solution(backend, rhs), expected)
    load_pattern_values(backend, pattern, nudged)
    assert_true(try_factorize_loaded(backend, metrics))
    assert_equal(metrics.tangent_factorizations, 5)
    _assert_same_bits(
        _solution(backend, rhs), _fresh_solution(tag, pattern, nudged, rhs, profile_ldlt)
    )


def test_identical_matrix_keeps_factors_on_every_system() raises:
    for tag in _reuse_systems():
        _check_identical_matrix_keeps_factors(tag, True, False)
        if _accepts_unsymmetric(tag):
            _check_identical_matrix_keeps_factors(tag, False, False)
    _check_identical_matrix_keeps_factors(AnalysisSystemTag.ProfileSPD, True, True)


def test_signed_zero_is_a_different_matrix() raises:
    var pattern = _test_pattern(12)
    var rhs = _rhs(12)
    for tag in [AnalysisSystemTag.BandGeneral, AnalysisSystemTag.UmfPack]:
        var positive = _pattern_values(pattern, False, 1)
        positive[pattern.require_slot(4, 5)] = 0.0
        var negative = positive.copy()
        negative[pattern.require_slot(4, 5)] = -0.0
        var backend = _pattern_backend(tag, pattern)
        var metrics = _counting_metrics()
        assert_true(try_factorize_pattern(backend, pattern, positive, metrics))
        assert_true(try_factorize_pattern(backend, pattern, negative, metrics))
        assert_equal(metrics.tangent_factorizations, 2)
        _assert_same_bits(_solution(backend, rhs), _fresh_solution(tag, pattern, negative, rhs))


def test_kept_factors_reload_a_changed_storage() raises:
    # A load without a factorization changes the loaded matrix but not the
    # factors. Keeping them for the old values must load those values again,
    # so that a later factorization of the loaded matrix still sees them.
    var pattern = _test_pattern(12)
    var rhs = _rhs(12)
    for tag in _reuse_systems():
        var matrix = _pattern_values(pattern, True, 2)
        var other = _pattern_values(pattern, True, 5)
        var backend = _pattern_backend(tag, pattern)
        var metrics = _counting_metrics()
        assert_true(try_factorize_pattern(backend, pattern, matrix, metrics))
        load_pattern_values(backend, pattern, other)
        assert_false(backend.factorized)
        assert_true(try_factorize_pattern(backend, pattern, matrix, metrics))
        assert_equal(metrics.tangent_factorizations_skipped, 1)
        assert_true(backend.factorized)
        assert_true(try_factorize_loaded(backend, metrics))
        assert_equal(metrics.tangent_factorizations, 2)
        _assert_same_bits(_solution(backend, rhs), _fresh_solution(tag, pattern, matrix, rhs))


def test_failed_factorization_is_not_reused() raises:
    var pattern = _test_pattern(12)
    var rhs = _rhs(12)
    var matrix = _pattern_values(pattern, False, 3)
    for pivot in [2, 0]:
        # Zero row and column: a singular pivot at `pivot`.
        var singular = matrix.copy()
        for row in range(pattern.n):
            for slot in range(pattern.row_start[row], pattern.row_start[row + 1]):
                if row == pivot or pattern.col_index[slot] == pivot:
                    singular[slot] = 0.0
        var backend = _pattern_backend(AnalysisSystemTag.BandGeneral, pattern)
        var metrics = _counting_metrics()
        assert_true(try_factorize_pattern(backend, pattern, matrix, metrics))
        for _ in range(2):
            # A singular first pivot gives LAPACK's X = B. Neither is kept.
            assert_equal(try_factorize_pattern(backend, pattern, singular, metrics), pivot == 0)
        assert_equal(metrics.tangent_factorizations, 1 + 2 * Int(pivot == 0))
        if pivot == 0:
            _assert_same_bits(_solution(backend, rhs), rhs)
        assert_true(try_factorize_pattern(backend, pattern, matrix, metrics))
        assert_equal(metrics.tangent_factorizations_skipped, 0)
        _assert_same_bits(
            _solution(backend, rhs),
            _fresh_solution(AnalysisSystemTag.BandGeneral, pattern, matrix, rhs),
        )


def test_large_matrix_is_reused_once_it_repeats() raises:
    # More than 65536 values: the first factorization keeps only a hash, the
    # second one with that hash keeps the values, and the third is reused.
    var n = 22000
    var pattern = _tridiagonal_pattern(n)
    var matrix = _pattern_values(pattern, False, 4)
    var rhs = _rhs(n)
    var expected = _fresh_solution(AnalysisSystemTag.BandGeneral, pattern, matrix, rhs)
    var backend = _pattern_backend(AnalysisSystemTag.BandGeneral, pattern)
    var metrics = _counting_metrics()
    for _ in range(3):
        assert_true(try_factorize_pattern(backend, pattern, matrix, metrics))
        _assert_same_bits(_solution(backend, rhs), expected)
    assert_equal(metrics.tangent_factorizations, 2)
    assert_equal(metrics.tangent_factorizations_skipped, 1)
    for _ in range(3):
        load_pattern_values(backend, pattern, matrix)
        assert_true(try_factorize_loaded(backend, metrics))
        _assert_same_bits(_solution(backend, rhs), expected)
    assert_equal(metrics.tangent_factorizations, 4)
    assert_equal(metrics.tangent_factorizations_skipped, 2)


def test_changing_matrices_back_off_and_probe_again() raises:
    # Four misses in a row stop hashing for 8 factorizations. The next one
    # keeps its matrix again, and a repeat of it is reused.
    var pattern = _test_pattern(12)
    var rhs = _rhs(12)
    var backend = _pattern_backend(AnalysisSystemTag.BandGeneral, pattern)
    var metrics = _counting_metrics()
    for seed in range(5):
        var changing = _pattern_values(pattern, False, 10 + seed)
        assert_true(try_factorize_pattern(backend, pattern, changing, metrics))
    var matrix = _pattern_values(pattern, False, 6)
    var expected = _fresh_solution(AnalysisSystemTag.BandGeneral, pattern, matrix, rhs)
    for _ in range(11):
        assert_true(try_factorize_pattern(backend, pattern, matrix, metrics))
        _assert_same_bits(_solution(backend, rhs), expected)
    assert_equal(metrics.tangent_factorizations, 5 + 9)
    assert_equal(metrics.tangent_factorizations_skipped, 2)


def test_folded_hash_backs_off_and_probes_again() raises:
    # The transient drivers fold the hash into forming K_eff. Four misses in a
    # row pause it for 8 factorizations, which form K_eff without the hash. The
    # next one hashes again, and a repeat of its K_eff is reused.
    var pattern = _test_pattern(12)
    var rhs = _rhs(12)
    var a0 = 3.0 / 7.0
    for tag in [AnalysisSystemTag.SparseSYM, AnalysisSystemTag.BandGeneral]:
        var mats = TransientSparseMatrices(pattern.copy(), SparseAssembler(ElementScatterMap(), 0))
        mats.mass = _pattern_values(pattern, True, 1)
        var backend = _pattern_backend(tag, pattern)
        var metrics = _counting_metrics()
        for seed in range(5):
            mats.k_tangent = _pattern_values(pattern, True, 10 + seed)
            assert_true(mats.factorize_effective(backend, a0, 0.0, False, metrics))
        mats.k_tangent = _pattern_values(pattern, True, 6)
        mats.form_effective(a0, 0.0, False)
        var expected = _fresh_solution(tag, pattern, mats.k_effective, rhs)
        for _ in range(11):
            assert_true(mats.factorize_effective(backend, a0, 0.0, False, metrics))
            _assert_same_bits(_solution(backend, rhs), expected)
        assert_equal(metrics.tangent_factorizations, 5 + 9)
        assert_equal(metrics.tangent_factorizations_skipped, 2)


def test_folded_hash_matches_hash_values() raises:
    var pattern = _test_pattern(13)
    var values = _pattern_values(pattern, True, 7)
    assert_true(len(values) % HASH_WIDTH != 0)
    var lanes = hash_lanes_start()
    var i = 0
    while i + HASH_WIDTH <= len(values):
        lanes = hash_lanes_add(lanes, values.unsafe_ptr().unsafe_load[width=HASH_WIDTH](i))
        i += HASH_WIDTH
    var hash = hash_lanes_finish(lanes, len(values))
    while i < len(values):
        hash = hash_add(hash, values[i])
        i += 1
    assert_equal(hash, hash_values(values))

    # The hashed path swaps the kept values out of the caller's list. Both
    # paths hash alike, so either one finds the other's factors.
    var rhs = _rhs(13)
    var expected = _fresh_solution(AnalysisSystemTag.SparseSYM, pattern, values, rhs)
    var backend = _pattern_backend(AnalysisSystemTag.SparseSYM, pattern)
    var metrics = _counting_metrics()
    var formed = values.copy()
    assert_true(try_factorize_pattern_hashed(backend, pattern, formed, hash, metrics))
    formed = values.copy()
    assert_true(try_factorize_pattern_hashed(backend, pattern, formed, hash, metrics))
    assert_true(try_factorize_pattern(backend, pattern, values, metrics))
    assert_equal(metrics.tangent_factorizations, 1)
    assert_equal(metrics.tangent_factorizations_skipped, 2)
    _assert_same_bits(_solution(backend, rhs), expected)


def test_hash_collision_is_caught_by_exact_comparison() raises:
    # Pass the remembered matrix's hash with other values: the bit-for-bit
    # comparison must still reject them.
    var pattern = _test_pattern(12)
    var rhs = _rhs(12)
    for tag in _reuse_systems():
        var matrix = _pattern_values(pattern, True, 12)
        var nudged = _nudged(pattern, matrix, 1, 2)
        var expected = _fresh_solution(tag, pattern, nudged, rhs)
        var hash = hash_values(matrix)
        var backend = _pattern_backend(tag, pattern)
        var metrics = _counting_metrics()
        assert_true(try_factorize_pattern_hashed(backend, pattern, matrix, hash, metrics))
        assert_true(try_factorize_pattern_hashed(backend, pattern, nudged, hash, metrics))
        assert_equal(metrics.tangent_factorizations, 2)
        assert_equal(metrics.tangent_factorizations_skipped, 0)
        _assert_same_bits(_solution(backend, rhs), expected)


def test_refactor_helpers_keep_their_semantics() raises:
    var pattern = _test_pattern(12)
    var rhs = _rhs(12)
    var matrix = _pattern_values(pattern, False, 8)
    var nudged = _nudged(pattern, matrix, 5, 6)
    for tag in [AnalysisSystemTag.UmfPack, AnalysisSystemTag.BandGeneral]:
        var backend = _pattern_backend(tag, pattern)
        var metrics = _counting_metrics()
        assert_true(refactor_from_pattern_if_needed(backend, pattern, matrix, True, metrics))
        assert_true(refactor_from_pattern_if_needed(backend, pattern, matrix, False, metrics))
        # UmfPack factors the caller's values before every solve, as OpenSees
        # does. Other systems keep their factors while nothing changed.
        assert_true(refactor_from_pattern_if_needed(backend, pattern, nudged, False, metrics))
        var umfpack = tag == AnalysisSystemTag.UmfPack
        assert_equal(metrics.tangent_factorizations, 2 if umfpack else 1)
        assert_equal(metrics.tangent_factorizations_skipped, 1 if umfpack else 0)
        var current = nudged.copy() if umfpack else matrix.copy()
        var expected = _fresh_solution(tag, pattern, current, rhs)
        _assert_same_bits(_solution(backend, rhs), expected)
        # The backend still holds the factors of the loaded matrix.
        assert_true(refactor_loaded_if_needed(backend, False, metrics))
        assert_equal(metrics.tangent_factorizations, 2 if umfpack else 1)
        _assert_same_bits(_solution(backend, rhs), expected)


def test_random_call_sequences_match_fresh_factorizations() raises:
    # Mix every entry point, repeats, one-ulp changes and loads that are
    # never factored. Each solve must match a fresh factorization of the
    # matrix the backend is meant to hold.
    var pattern = _test_pattern(12)
    var rhs = _rhs(12)
    var state = UInt64(12345)
    for tag in _reuse_systems():
        var symmetric = not _accepts_unsymmetric(tag)
        var base = _pattern_values(pattern, symmetric, 9)
        var matrices: List[List[Float64]] = [
            base.copy(),
            _pattern_values(pattern, symmetric, 11),
            _nudged(pattern, base, 0, 1),
            _nudged(pattern, base, 7, 9),
        ]
        var backend = _pattern_backend(tag, pattern)
        var metrics = _counting_metrics()
        var current = 0
        var factored = -1
        for _ in range(160):
            state = state * 6364136223846793005 + 1442695040888963407
            var draw = Int(state >> 33)
            # Repeat the last matrix most of the time.
            if draw % 8 >= 5:
                current = (draw // 8) % len(matrices)
            var values = matrices[current].copy()
            var call = (draw // 64) % 5
            if call == 0:
                assert_true(try_factorize_pattern(backend, pattern, values, metrics))
                factored = current
            elif call == 1:
                load_pattern_values(backend, pattern, values)
                assert_true(try_factorize_loaded(backend, metrics))
                factored = current
            elif call == 2:
                var hash = hash_values(values)
                assert_true(try_factorize_pattern_hashed(backend, pattern, values, hash, metrics))
                factored = current
            elif call == 3:
                var changed = (draw // 320) % 2 == 0
                var needs = (
                    changed
                    or not backend.factorized
                    or tag == AnalysisSystemTag.UmfPack
                    or factored < 0
                )
                assert_true(
                    refactor_from_pattern_if_needed(backend, pattern, values, changed, metrics)
                )
                if needs:
                    factored = current
            else:
                # Loaded but never factored: there is nothing to solve with.
                load_pattern_values(backend, pattern, values)
                continue
            _assert_same_bits(
                _solution(backend, rhs), _fresh_solution(tag, pattern, matrices[factored], rhs)
            )
        assert_true(metrics.tangent_factorizations_skipped > 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
