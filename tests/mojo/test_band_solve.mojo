from std.math import isnan, nan
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from solver.assembly.context import SparseStageStorage
from solver.profile import RuntimeProfileMetrics
from solver.run_case.input_types import AnalysisInput
from solver.run_case.linear_solver_backend import (
    HASH_WIDTH,
    LinearSolverBackend,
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
