from tuning.sparse import (
    LDLTRuntimeTuning,
    LDLT_CACHE_ROWS,
    LDLT_DAG_LEAF_MIN_WORK,
    LDLT_DAG_LEAF_MAX_WORK,
    LDLT_DAG_LEAVES_PER_THREAD,
    LDLT_FORWARD_CHUNK_WORK,
    LDLT_PARALLEL_FORWARD_WORK,
    LDLT_PARALLEL_FORWARD_NODE_WORK,
    LDLT_PARALLEL_SOLVE_ENTRIES,
    LDLT_PARALLEL_SOLVE_NODE_ENTRIES,
    LDLT_MAILBOX_POLL_NS,
    LDLT_MIN_PARALLEL_WORK,
    LDLT_WORK_PER_LANE,
    LDLT_SOLVE_WORK_PER_LANE,
    LDLT_TRAILING_WORK_PER_LANE,
    LDLT_BLOCK_MIN_WORK,
    LDLT_PROGRESS_SPIN_NS,
    LDLT_PIVOT_BLOCK,
    LDLT_TILE_ROWS,
)
from std.atomic import Atomic, Ordering
from std.math import fma, inf, nan
from std.tempfile import TemporaryDirectory
from std.testing import assert_equal, assert_raises, assert_true, TestSuite
from std.time import perf_counter_ns, sleep

from solver.parallel import unsafe_untrack
from solver.simd_contiguous import FLOAT64_SIMD_WIDTH
from solver.sparse_ldlt import (
    _ActivePanel,
    _adjacency,
    _AMD_CANDIDATE,
    _auto_candidate,
    _auto_plan,
    _AutoCandidates,
    _await_progress,
    _blocked_update,
    _compute_auto_candidates,
    _dispatch,
    _HUB_AMD_CANDIDATE,
    _MULTILEVEL_CANDIDATE,
    _PACK_WORK,
    _publish_progress,
    _solve_columns,
    _solve_panel_rows,
    _SymbolicOrder,
    _update_runs,
    _WorkerPool,
    estimate_sparse_ldlt_ordering,
    GpuTrialLeaders,
    GpuTrialTimer,
    LDLTFirstRHS,
    staged_gpu_plan,
    SparseFactorMode,
    SparseLDLT,
    SparseOrdering,
    use_staged_calibration,
)
from solver.sparse_nd import nested_dissection_regions
from sparse_ldlt_bench import (
    floor_dissection,
    load_csc_pattern,
    make_banded,
    make_lattice,
    make_rhs,
    relative_residual,
    SparseBenchMatrix,
)


def _matrix(
    n: Int, var col_ptr: List[Int], var rows: List[Int], var values: List[Float64]
) -> SparseBenchMatrix:
    var result = SparseBenchMatrix(n, 0, 0)
    result.col_ptr = col_ptr^
    result.rows = rows^
    result.values = values^
    return result^


def _check_modes(matrix: SparseBenchMatrix, negative: Int = 0, expected_nnz: Int = -1) raises:
    var rhs = make_rhs(matrix.n)
    var a = SparseLDLT(1)
    var b = SparseLDLT(1)
    var xa = rhs.copy()
    var xb = rhs.copy()
    for ordering in [SparseOrdering.AMD, SparseOrdering.RCM]:
        a.analyze(matrix.n, matrix.col_ptr, matrix.rows, ordering, SparseFactorMode.Simplicial)
        b.analyze(matrix.n, matrix.col_ptr, matrix.rows, ordering, SparseFactorMode.Supernodal)
        assert_equal(a.factor_nnz(), b.factor_nnz())
        assert_true(b.supernode_count() <= a.supernode_count())
        if expected_nnz >= 0:
            assert_equal(b.factor_nnz(), expected_nnz)
        assert_true(a.factorize(matrix.values))
        assert_true(b.factorize(matrix.values))
        assert_equal(a.negative_pivots(), negative)
        assert_equal(b.negative_pivots(), negative)
        a.solve(rhs, xa)
        b.solve(rhs, xb)
        assert_true(relative_residual(matrix, xa, rhs) <= 1.0e-10)
        assert_true(relative_residual(matrix, xb, rhs) <= 1.0e-10)
        for i in range(matrix.n):
            assert_true(abs(xa[i] - xb[i]) <= 5.0e-13 * max(1.0, abs(xa[i])))


def test_diagonal_and_empty() raises:
    _check_modes(_matrix(0, [0], [], []), expected_nnz=0)
    _check_modes(_matrix(3, [0, 1, 2, 3], [0, 1, 2], [2.0, 3.0, 4.0]), expected_nnz=3)


def test_tridiagonal() raises:
    _check_modes(make_banded(65, 1), expected_nnz=129)
    _check_modes(make_banded(145, 20), expected_nnz=2835)


def test_arrow() raises:
    var n = 259
    var matrix = SparseBenchMatrix(n, n - 1, 2 * n - 1)
    matrix.col_ptr.append(0)
    matrix.append(0, 1.0 + Float64(n - 1) * 0.5)
    for i in range(1, n):
        matrix.append(i, -0.5)
    for i in range(1, n):
        matrix.col_ptr.append(len(matrix.rows))
        matrix.append(i, 1.5)
    matrix.col_ptr.append(len(matrix.rows))
    _check_modes(matrix, expected_nnz=2 * n - 1)


def test_grid_2d_and_grid_3d() raises:
    _check_modes(make_lattice(16, 14, 1))
    _check_modes(make_lattice(7, 6, 5))


def test_dense_element_blocks() raises:
    _check_modes(make_lattice(4, 3, 6, 6))


def test_indefinite_negative_pivots() raises:
    _check_modes(
        _matrix(
            4,
            [0, 2, 5, 7, 8],
            [0, 1, 1, 2, 3, 2, 3, 3],
            [4.0, 1.0, -6.0, 0.5, 0.25, -3.0, 0.5, 3.0],
        ),
        negative=2,
    )


def test_pivot_failures_and_retry() raises:
    for mode in [SparseFactorMode.Simplicial, SparseFactorMode.Supernodal]:
        var solver = SparseLDLT()
        assert_true(not solver.factorize([]))
        solver.analyze(2, [0, 2, 3], [0, 1, 1], mode=mode)
        assert_true(not solver.factorize([1.0, 1.0, 1.0]))
        assert_true(not solver.factorize([0.0, 1.0, 0.0]))
        assert_true(not solver.factorize([1.0, 1.0]))
        assert_true(not solver.factorize([1.0, inf[DType.float64](), 1.0]))
        assert_true(not solver.factorize([1.0, 1.0, nan[DType.float64]()]))
        assert_true(solver.factorize([2.0, -1.0, 2.0]))
        var rhs: List[Float64] = [1.0, 1.0]
        var x: List[Float64] = [0.0, 0.0]
        solver.solve(rhs, x)
        assert_true(abs(x[0] - 1.0) <= 1.0e-14)
        assert_true(abs(x[1] - 1.0) <= 1.0e-14)
        solver.analyze(1, [0, 1], [0], mode=mode)
        assert_true(not solver.factorize([1.0e-310]))
        assert_true(solver.factorize([1.0e-100]))


def test_repeated_numeric_factorization() raises:
    var matrix = make_lattice(5, 6, 3, 6)
    var rhs = make_rhs(matrix.n)
    for mode in [SparseFactorMode.Simplicial, SparseFactorMode.Supernodal]:
        var solver = SparseLDLT()
        solver.analyze(matrix.n, matrix.col_ptr, matrix.rows, mode=mode)
        var x = rhs.copy()
        for _ in range(3):
            assert_true(solver.factorize(matrix.values))
            solver.solve(rhs, x)
            assert_true(relative_residual(matrix, x, rhs) <= 1.0e-10)
            for j in range(matrix.n):
                matrix.values[matrix.col_ptr[j]] += 0.5
            for j in range(len(rhs)):
                rhs[j] += 0.25


def test_auto_uses_the_lower_predicted_fill() raises:
    var matrix = make_lattice(20, 17, 1)
    var solver = SparseLDLT()
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows, SparseOrdering.AMD)
    var amd_nnz = solver.factor_nnz()
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows, SparseOrdering.RCM)
    var rcm_nnz = solver.factor_nnz()
    assert_true(amd_nnz < rcm_nnz)
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows)
    assert_equal(solver.factor_nnz(), min(amd_nnz, rcm_nnz))


def _check_threaded(matrix: SparseBenchMatrix, permutation: List[Int] = []) raises:
    var rhs = make_rhs(matrix.n)
    var x1 = rhs.copy()
    var x8 = rhs.copy()
    var repeat = rhs.copy()
    var serial = SparseLDLT(1)
    var parallel = SparseLDLT(8)
    serial.analyze(
        matrix.n,
        matrix.col_ptr,
        matrix.rows,
        SparseOrdering.AMD,
        permutation=permutation,
    )
    parallel.analyze(
        matrix.n,
        matrix.col_ptr,
        matrix.rows,
        SparseOrdering.AMD,
        permutation=permutation,
    )
    assert_true(serial.largest_supernode() >= 24)
    assert_true(serial.largest_front() >= serial.largest_supernode())
    assert_true(serial.factor_flops() >= LDLT_MIN_PARALLEL_WORK)
    assert_equal(serial.factor_nnz(), parallel.factor_nnz())
    assert_equal(serial.factor_flops(), parallel.factor_flops())
    assert_true(serial.factorize(matrix.values))
    assert_true(parallel.factorize(matrix.values))
    assert_equal(serial.negative_pivots(), parallel.negative_pivots())
    serial.solve(rhs, x1)
    parallel.solve(rhs, x8)
    assert_true(relative_residual(matrix, x1, rhs) <= 1.0e-10)
    assert_true(relative_residual(matrix, x8, rhs) <= 1.0e-10)
    assert_true(parallel.factorize(matrix.values))
    parallel.solve(rhs, repeat)
    for i in range(matrix.n):
        assert_equal(x1[i], x8[i])
        assert_equal(x8[i], repeat[i])


def test_blocked_dense_reference() raises:
    var n = 181
    var matrix = make_banded(n, n - 1)
    for j in range(0, n, 4):
        # Keep the matrix strictly dominant while giving D both signs.
        matrix.values[matrix.col_ptr[j]] *= -1.0
    _check_modes(matrix, negative=(n + 3) // 4, expected_nnz=n * (n + 1) // 2)


def test_parallel_dense_front() raises:
    _check_threaded(make_banded(504, 503))


def test_threaded_failure_then_retry() raises:
    var matrix = make_banded(504, 503)
    var solver = SparseLDLT(8)
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows)
    var broken = matrix.values.copy()
    for j in range(matrix.n):
        broken[matrix.col_ptr[j]] = 0.0
    assert_true(not solver.factorize(broken))
    assert_true(solver.factorize(matrix.values))
    var rhs = make_rhs(matrix.n)
    var x = rhs.copy()
    solver.solve(rhs, x)
    assert_true(relative_residual(matrix, x, rhs) <= 1.0e-10)


def test_floor_masters_and_independent_subtrees() raises:
    var matrix = make_lattice(12, 12, 8, 6, True)
    _check_threaded(matrix)
    _check_threaded(matrix, floor_dissection(12, 12, 8))


def _same_bits(a: List[Float64], b: List[Float64]) raises:
    assert_equal(len(a), len(b))
    var lhs = a.unsafe_ptr().unsafe_bitcast[UInt64]()
    var rhs = b.unsafe_ptr().unsafe_bitcast[UInt64]()
    for i in range(len(a)):
        assert_equal(lhs[unsafe_offset=i], rhs[unsafe_offset=i])


def test_threaded_factor_bytes_match_serial() raises:
    # Fronts run concurrently and split into chunks, but every factor
    # entry must receive the same operations in the same order. Priorities
    # only choose which ready task a worker takes next, and a worker can
    # read a stale one while a slot is reused. Inverted and scrambled
    # priorities give very different schedules and must not change a byte.
    var matrix = make_lattice(10, 10, 24, 6, True)
    for j in range(0, matrix.n, 7):
        matrix.values[matrix.col_ptr[j]] *= -1.0
    var rhs = make_rhs(matrix.n)
    var serial = SparseLDLT(1)
    serial.analyze(matrix.n, matrix.col_ptr, matrix.rows)
    assert_true(serial.factorize(matrix.values))
    var expected = rhs.copy()
    serial.solve(rhs, expected)
    # 16 threads on an 8-core host also exercises oversubscribed waiting.
    for threads in [2, 3, 4, 8, 16]:
        var solver = SparseLDLT(threads)
        solver.analyze(matrix.n, matrix.col_ptr, matrix.rows)
        var nodes = len(solver._dag_priority)
        assert_true(nodes > 1)
        var planned = solver._dag_priority.copy()
        for schedule in range(3):
            for u in range(nodes):
                if schedule == 1:
                    solver._dag_priority[u] = -planned[u]
                elif schedule == 2:
                    solver._dag_priority[u] = (u * 40_503) % 65_521
            for _ in range(2):
                assert_true(solver.factorize(matrix.values))
                assert_equal(solver.negative_pivots(), serial.negative_pivots())
                _same_bits(solver._factor, serial._factor)
                var x = rhs.copy()
                solver.solve(rhs, x)
                _same_bits(x, expected)


def _first_bit_difference(a: List[Float64], b: List[Float64]) -> Int:
    """First index where the bits differ, or -1. One assert per list keeps
    large comparisons fast."""
    if len(a) != len(b):
        return min(len(a), len(b))
    var lhs = a.unsafe_ptr().unsafe_bitcast[UInt64]()
    var rhs = b.unsafe_ptr().unsafe_bitcast[UInt64]()
    for i in range(len(a)):
        if lhs[unsafe_offset=i] != rhs[unsafe_offset=i]:
            return i
    return -1


def _first_difference(a: List[Int], b: List[Int]) -> Int:
    if len(a) != len(b):
        return min(len(a), len(b))
    for i in range(len(a)):
        if a[i] != b[i]:
            return i
    return -1


def test_auto_ordering_matches_at_every_thread_count() raises:
    # Floors of 12 x 12 nodes with three DOFs each, tied to diaphragm
    # masters. The masters are hubs, so Auto also tries the wide AMD cutoff,
    # and the pattern is large enough to compute the multilevel candidate
    # ahead. With threads those candidates run side by side, and the
    # multilevel partition splits on the threads left over. None of that may
    # change the ordering, the factor or the solution by a bit.
    var matrix = make_lattice(12, 12, 19, 3, True)
    var n = matrix.n
    var graph = _adjacency(n, matrix.col_ptr, matrix.rows)
    var rcm = _SymbolicOrder(graph, SparseOrdering.RCM)
    assert_true(n >= 8192)
    assert_true(len(graph.rows) >= 200_000)
    assert_true(_auto_plan(graph, 8).hub_cutoffs)
    assert_true(rcm.nnz > len(matrix.rows))
    assert_true(rcm.flops >= 50_000_000)
    # Each candidate computed side by side equals the one computed alone.
    var plan = _auto_plan(graph, 8)
    for threads in [2, 4, 8]:
        var ahead = _AutoCandidates()
        _compute_auto_candidates(graph, 8, plan, ahead, threads, True)
        for candidate in [_MULTILEVEL_CANDIDATE, _HUB_AMD_CANDIDATE, _AMD_CANDIDATE]:
            assert_true(Bool(ahead.found[candidate]))
            var found = ahead.found[candidate].take()
            var alone = _auto_candidate(graph, candidate, 8, plan)
            assert_equal(found.kind, alone.kind)
            assert_equal(found.nnz, alone.nnz)
            assert_equal(found.flops, alone.flops)
            assert_equal(_first_difference(found.order, alone.order), -1)
    var rhs = make_rhs(n)
    var serial = SparseLDLT(1)
    serial.analyze(n, matrix.col_ptr, matrix.rows)
    assert_true(serial.factorize(matrix.values))
    var expected = rhs.copy()
    serial.solve(rhs, expected)
    for threads in [4, 8]:
        var solver = SparseLDLT(threads)
        solver.analyze(n, matrix.col_ptr, matrix.rows)
        assert_equal(solver.factor_nnz(), serial.factor_nnz())
        assert_equal(solver.factor_flops(), serial.factor_flops())
        assert_equal(_first_difference(solver._order, serial._order), -1)
        assert_true(solver.factorize(matrix.values))
        assert_equal(solver.negative_pivots(), serial.negative_pivots())
        assert_equal(_first_bit_difference(solver._factor, serial._factor), -1)
        var x = rhs.copy()
        solver.solve(rhs, x)
        assert_equal(_first_bit_difference(x, expected), -1)


def _star(n: Int) -> SparseBenchMatrix:
    # Column 0 couples to every other column, so the rest share no edge.
    var matrix = SparseBenchMatrix(n, n - 1, 2 * n - 1)
    matrix.col_ptr.append(0)
    matrix.append(0, Float64(n))
    for i in range(1, n):
        matrix.append(i, -0.5)
    for i in range(1, n):
        matrix.col_ptr.append(len(matrix.rows))
        matrix.append(i, 1.5)
    matrix.col_ptr.append(len(matrix.rows))
    return matrix^


def test_parallel_nested_dissection_matches_serial() raises:
    # The top splits and their subtrees run side by side, but every vertex
    # must land in the region, and every region at the number, that a serial
    # partition gives it. The shapes cover halves that split again, halves
    # too small to split, a top split that fails, and hub vertices.
    var matrices = List[SparseBenchMatrix]()
    matrices.append(make_lattice(16, 17, 1))
    matrices.append(make_lattice(20, 15, 1))
    matrices.append(make_lattice(9, 9, 9))
    matrices.append(make_lattice(12, 12, 19, 3, True))
    matrices.append(_star(400))
    for m in range(len(matrices)):
        var graph = _adjacency(matrices[m].n, matrices[m].col_ptr, matrices[m].rows)
        var serial = nested_dissection_regions(graph.ptr, graph.rows)
        for threads in [2, 3, 4, 5, 8]:
            var split = nested_dissection_regions(graph.ptr, graph.rows, threads, threads - 1)
            assert_equal(_first_difference(split[0], serial[0]), -1)
            assert_equal(_first_difference(split[1], serial[1]), -1)


def _dag_task_of(solver: SparseLDLT, panel: Int) -> Int:
    # The DAG task that factors `panel`: a leaf subtree or the panel's own front.
    for u in range(len(solver._dag_panel)):
        var begin = solver._dag_post_begin[u]
        if begin < 0:
            if solver._dag_panel[u] == panel:
                return u
            continue
        for k in range(begin, solver._dag_post_end[u]):
            if solver._panel_post[k] == panel:
                return u
    return -1


def test_threaded_failure_in_leaf_split_front_and_root() raises:
    # A zero row and column keep the input finite, so the scale scan passes
    # and the zero pivot stops the threaded numeric factorization itself.
    # Permuted column 0 fails in a leaf subtree task while other workers
    # run. An interior front split across workers fails inside its slot.
    # Column n - 1 fails in the root after every other front, so the
    # negative pivots counted before it match a serial attempt. Each time,
    # the next factorization must match the serial factor bytes.
    var matrix = make_lattice(10, 10, 24, 6, True)
    var n = matrix.n
    for j in range(0, n, 7):
        matrix.values[matrix.col_ptr[j]] *= -1.0
    var rhs = make_rhs(n)
    var serial = SparseLDLT(1)
    serial.analyze(n, matrix.col_ptr, matrix.rows)
    assert_true(serial.factorize(matrix.values))
    var expected = rhs.copy()
    serial.solve(rhs, expected)
    var attempt = SparseLDLT(1)
    attempt.analyze(n, matrix.col_ptr, matrix.rows)
    for threads in [2, 8, 16]:
        var solver = SparseLDLT(threads)
        solver.analyze(n, matrix.col_ptr, matrix.rows)
        var leaf = _dag_task_of(solver, solver._panel_of[0])
        assert_true(leaf >= 0 and solver._dag_post_begin[leaf] >= 0)
        var root = _dag_task_of(solver, solver._panel_of[n - 1])
        assert_true(root >= 0 and solver._dag_parent[root] == -1)
        var split = -1
        for u in range(len(solver._dag_panel)):
            if solver._dag_lanes[u] > 1 and solver._dag_parent[u] >= 0:
                split = solver._panel_start[solver._dag_panel[u]]
                break
        assert_true(split > 0)
        for position in [0, split, n - 1]:
            var column = solver._order[position]
            var broken = matrix.values.copy()
            for j in range(n):
                for p in range(matrix.col_ptr[j], matrix.col_ptr[j + 1]):
                    if j == column or matrix.rows[p] == column:
                        broken[p] = 0.0
            assert_true(not solver.factorize(broken))
            if position == n - 1:
                assert_true(not attempt.factorize(broken))
                assert_true(attempt.negative_pivots() > 0)
                assert_equal(solver.negative_pivots(), attempt.negative_pivots())
            assert_true(solver.factorize(matrix.values))
            assert_equal(solver.negative_pivots(), serial.negative_pivots())
            _same_bits(solver._factor, serial._factor)
            var x = rhs.copy()
            solver.solve(rhs, x)
            _same_bits(x, expected)


def _row_block_plan(solver: SparseLDLT) -> List[Int]:
    """Fronts with row-block cuts, the most diagonal parts and external row
    blocks in one of them, and the row-block tasks a factorization runs."""
    var fronts = 0
    var parts = 0
    var external = 0
    var tasks = 0
    for s in range(solver.supernode_count()):
        var first = solver._block_ptr[s]
        var cuts = solver._block_ptr[s + 1] - first
        if cuts == 0:
            continue
        var width = solver._panel_start[s + 1] - solver._panel_start[s]
        var diagonal = 0
        while Int(solver._block_cuts[first + diagonal + 1]) <= width:
            diagonal += 1
        fronts += 1
        parts = max(parts, diagonal)
        external = max(external, cuts - 1 - diagonal)
        tasks += cuts - 1
    return [fronts, parts, external, tasks]


def test_row_block_fronts_match_serial_bytes() raises:
    # Large multi-lane fronts run as row-block tasks. Diagonal parts apply
    # their rows' updates, the last one factors the diagonal block, and the
    # external row blocks follow one pivot block behind. The cuts change
    # with the thread count, but every entry gets the operations of one
    # thread in the same order, so the factor, the negative pivots and the
    # solution must not change by a bit. The backward solve runs over the
    # DAG here too. 16 threads exceed the cores of most hosts, where row
    # blocks also wait for descheduled diagonal workers.
    var matrix = make_lattice(12, 12, 8, 6, True)
    for j in range(0, matrix.n, 7):
        matrix.values[matrix.col_ptr[j]] *= -1.0
    var rhs = make_rhs(matrix.n)
    var serial = SparseLDLT(1)
    serial.analyze(matrix.n, matrix.col_ptr, matrix.rows)
    assert_true(serial.factorize(matrix.values))
    assert_true(serial.negative_pivots() > 0)
    assert_equal(serial._row_block_tasks, 0)
    var expected = rhs.copy()
    serial.solve(rhs, expected)
    for threads in [2, 4, 8, 16]:
        var solver = SparseLDLT(threads)
        solver.analyze(matrix.n, matrix.col_ptr, matrix.rows)
        var plan = _row_block_plan(solver)
        assert_true(plan[0] > 0)
        assert_true(plan[1] >= 2)
        assert_true(plan[2] >= 2)
        assert_true(solver._parallel_backward)
        for _ in range(2):
            assert_true(solver.factorize(matrix.values))
            assert_equal(solver._row_block_tasks, plan[3])
            assert_equal(solver.negative_pivots(), serial.negative_pivots())
            assert_equal(_first_bit_difference(solver._factor, serial._factor), -1)
            var x = rhs.copy()
            solver.solve(rhs, x)
            assert_equal(_first_bit_difference(x, expected), -1)


def test_row_block_pivot_failure_in_diagonal_block() raises:
    # A zero pivot in a row-block front's diagonal block fails while its
    # external row blocks wait for pivot blocks. It fails in the first pivot
    # block, before any progress, and in the third, after the external
    # blocks used two. Every block of the front must finish, factorize must
    # report the failure, and the next factorization must match the serial
    # bytes.
    var matrix = make_lattice(12, 12, 8, 6, True)
    for j in range(0, matrix.n, 7):
        matrix.values[matrix.col_ptr[j]] *= -1.0
    var n = matrix.n
    var rhs = make_rhs(n)
    var serial = SparseLDLT(1)
    serial.analyze(n, matrix.col_ptr, matrix.rows)
    assert_true(serial.factorize(matrix.values))
    var expected = rhs.copy()
    serial.solve(rhs, expected)
    for threads in [2, 8, 16]:
        var solver = SparseLDLT(threads)
        solver.analyze(n, matrix.col_ptr, matrix.rows)
        var front = -1
        for s in range(solver.supernode_count()):
            if solver._block_ptr[s + 1] == solver._block_ptr[s]:
                continue
            var width = solver._panel_start[s + 1] - solver._panel_start[s]
            if front < 0 or width > solver._panel_start[front + 1] - solver._panel_start[front]:
                front = s
        assert_true(front >= 0)
        var start = solver._panel_start[front]
        var tasks = solver._block_ptr[front + 1] - solver._block_ptr[front] - 1
        assert_true(solver._panel_start[front + 1] - start > 2 * 16 + 5)
        for position in [start, start + 2 * 16 + 5]:
            var column = solver._order[position]
            var broken = matrix.values.copy()
            for j in range(n):
                for p in range(matrix.col_ptr[j], matrix.col_ptr[j + 1]):
                    if j == column or matrix.rows[p] == column:
                        broken[p] = 0.0
            assert_true(not solver.factorize(broken))
            assert_true(solver._row_block_tasks >= tasks)
            assert_true(solver.factorize(matrix.values))
            assert_equal(solver.negative_pivots(), serial.negative_pivots())
            assert_equal(_first_bit_difference(solver._factor, serial._factor), -1)
            var x = rhs.copy()
            solver.solve(rhs, x)
            assert_equal(_first_bit_difference(x, expected), -1)


struct _ProgressProbe:
    var slot: Pointer[_ActivePanel, MutUntrackedOrigin]
    var lanes: Int
    var steps: Int
    var fail_at: Int
    var parked: Int
    var acknowledged: Int32
    var early: Int32
    var finals: Pointer[Int32, MutUntrackedOrigin]

    def __init__(
        out self,
        slot: Pointer[_ActivePanel, MutUntrackedOrigin],
        lanes: Int,
        steps: Int,
        fail_at: Int,
        finals: Pointer[Int32, MutUntrackedOrigin],
    ):
        self.slot = slot
        self.lanes = lanes
        self.steps = steps
        self.fail_at = fail_at
        self.parked = 0
        self.acknowledged = 0
        self.early = 0
        self.finals = finals


def _wait_for(counter: Pointer[Int32, MutUntrackedOrigin], target: Int32):
    # Poll for at most two seconds.
    var begin = Int(perf_counter_ns())
    while (
        Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](counter) < target
        and Int(perf_counter_ns()) - begin < 2_000_000_000
    ):
        sleep(0.00005)


def _progress_task(context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    var probe = context.unsafe_bitcast[_ProgressProbe]()
    var slot = probe[].slot
    var waiters = Pointer(to=slot[].progress_waiters)
    var acknowledged = Pointer(to=probe[].acknowledged)
    if lane == 0:
        # The diagonal worker. Once every row block has taken the previous
        # pivot block, wait until one of them has spun past its budget and
        # parked for the next, then publish it.
        for step in range(1, probe[].steps + 1):
            _wait_for(acknowledged, Int32((step - 1) * (probe[].lanes - 1)))
            _wait_for(waiters, Int32(1))
            if Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](waiters) > 0:
                probe[].parked += 1
            if step == probe[].fail_at:
                _publish_progress(slot, Int32(-1))
                return
            _publish_progress(slot, Int32(step))
        return
    # A row block waiting for each pivot block in turn.
    var last = Int32(0)
    for needed in range(1, probe[].steps + 1):
        last = _await_progress(slot, Int32(needed), LDLTRuntimeTuning())
        if last >= 0 and last < Int32(needed):
            _ = Atomic[Int32].fetch_add(Pointer(to=probe[].early), Int32(1))
        if last < 0:
            break
        _ = Atomic[Int32].fetch_add(acknowledged, Int32(1))
    probe[].finals[unsafe_offset=lane] = last


def test_row_block_waits_park_and_wake() raises:
    # Row blocks spin briefly for the next pivot block, then park on a
    # futex. Here the diagonal worker publishes each pivot block only while
    # a row block is parked for it, so every publish must wake the parked
    # blocks, and a failed pivot (-1) must release all of them. A lost
    # wake-up hangs this test.
    for threads in [2, 4, 8]:
        var pool = _WorkerPool(LDLT_MAILBOX_POLL_NS)
        pool.start(threads)
        for fail_at in [0, 3]:
            var panel = _ActivePanel()
            var finals = List[Int32](length=threads, fill=Int32(99))
            var probe = _ProgressProbe(
                unsafe_untrack(Pointer(to=panel)),
                threads,
                5,
                fail_at,
                unsafe_untrack(finals.unsafe_ptr()),
            )
            _dispatch(
                pool.slots, threads, _progress_task, Pointer(to=probe).unsafe_bitcast[UInt8]()
            )
            assert_equal(probe.parked, fail_at if fail_at > 0 else 5)
            assert_equal(probe.early, 0)
            assert_equal(panel.progress_waiters, 0)
            assert_equal(panel.progress, Int32(-1) if fail_at > 0 else Int32(5))
            for lane in range(1, threads):
                assert_equal(finals[lane], Int32(-1) if fail_at > 0 else Int32(5))


def test_backward_solve_plan_and_chain_bytes() raises:
    # The backward solve wakes the workers only for large trees of coarse
    # DAG nodes. A tall column of small floors reads over a million factor
    # entries spread over about two thousand nodes, so the plan keeps it
    # serial. Forced onto the workers anyway, each worker follows one child
    # down the chain and hands out its siblings; the solution must not
    # change by a bit.
    var matrix = make_lattice(3, 3, 400, 6, True)
    var n = matrix.n
    var rhs = make_rhs(n)
    var serial = SparseLDLT(1)
    serial.analyze(n, matrix.col_ptr, matrix.rows)
    assert_true(serial.factorize(matrix.values))
    var expected = rhs.copy()
    serial.solve(rhs, expected)
    for threads in [2, 8]:
        var solver = SparseLDLT(threads)
        solver.analyze(n, matrix.col_ptr, matrix.rows)
        assert_true(len(solver._dag_panel) > 1_000)
        assert_true(solver._col_start[n] >= 1_000_000)
        assert_true(not solver._parallel_backward)
        assert_true(solver.factorize(matrix.values))
        for forced in [False, True]:
            solver._parallel_backward = forced
            var x = rhs.copy()
            solver.solve(rhs, x)
            assert_equal(_first_bit_difference(x, expected), -1)


def test_reanalysis_drops_the_parallel_plans() raises:
    # A threaded supernodal analysis plans row blocks and a DAG backward
    # solve. A simplicial analysis of a smaller matrix on the same instance
    # builds no DAG, so neither plan may outlive the old pattern: a solve
    # that followed the old DAG would read panels the new factor lacks.
    var large = make_lattice(12, 12, 8, 6, True)
    var small = make_lattice(7, 6, 5)
    var rhs = make_rhs(small.n)
    var fresh = SparseLDLT(8)
    fresh.analyze(small.n, small.col_ptr, small.rows, mode=SparseFactorMode.Simplicial)
    assert_true(fresh.factorize(small.values))
    var expected = rhs.copy()
    fresh.solve(rhs, expected)
    var solver = SparseLDLT(8)
    solver.analyze(large.n, large.col_ptr, large.rows)
    # Also forced, so the plan is there whatever the size rules decide.
    solver._parallel_backward = True
    assert_true(solver.factorize(large.values))
    assert_true(solver._row_block_tasks > 0)
    var large_x = make_rhs(large.n)
    solver.solve(make_rhs(large.n), large_x)
    solver.analyze(small.n, small.col_ptr, small.rows, mode=SparseFactorMode.Simplicial)
    assert_true(solver.factorize(small.values))
    var x = rhs.copy()
    solver.solve(rhs, x)
    assert_equal(_first_bit_difference(x, expected), -1)
    assert_true(not solver._parallel_backward)
    assert_equal(len(solver._dag_panel), 0)
    assert_equal(len(solver._block_cuts), 0)
    assert_equal(solver._row_block_tasks, 0)


def _test_values(count: Int, seed: UInt64) -> List[Float64]:
    # Deterministic values in [-1, 1).
    var state = seed
    var values = List[Float64](length=count, fill=0.0)
    for i in range(count):
        state = state * 6364136223846793005 + 1442695040888963407
        values[i] = Float64(Int(state >> 11)) / Float64(1 << 52) - 1.0
    return values^


def _input_value(matrix: SparseBenchMatrix, row: Int, column: Int) -> Float64:
    # The input entry at (row, column) of the symmetric matrix, or 0.
    var c = min(row, column)
    var r = max(row, column)
    var lo = matrix.col_ptr[c]
    var hi = matrix.col_ptr[c + 1]
    while lo < hi:
        var mid = (lo + hi) // 2
        if matrix.rows[mid] < r:
            lo = mid + 1
        else:
            hi = mid
    if lo < matrix.col_ptr[c + 1] and matrix.rows[lo] == r:
        return matrix.values[lo]
    return 0.0


def _reference_factor(solver: SparseLDLT, matrix: SparseBenchMatrix) -> List[Float64]:
    """A scalar LDLᵀ over the solver's own panels. Each stored entry gets its
    input value, then one fma(L_ik, -d_k * L_jk, ·) per source column k: the
    incoming panels in the solver's update order with each panel's columns
    ascending, then the panel's own earlier columns ascending. Last comes
    L_ij = (·) * (1 / d_j). Every factor kernel promises exactly this."""
    var col_start = solver._col_start.copy()
    var rows = solver._panel_rows.copy()
    var factor = List[Float64](length=col_start[matrix.n], fill=0.0)
    var local = List[Int](length=matrix.n, fill=-1)
    for s in range(solver.supernode_count()):
        var start = solver._panel_start[s]
        var width = solver._panel_start[s + 1] - start
        var row_begin = solver._panel_row_ptr[s]
        var height = width + solver._panel_row_ptr[s + 1] - row_begin
        var global_row = List[Int](length=height, fill=0)
        for l in range(height):
            global_row[l] = start + l if l < width else Int(rows[row_begin + l - width])
            local[global_row[l]] = l
        for t in range(width):
            var at = col_start[start + t] - t
            var column = solver._order[start + t]
            for l in range(t, height):
                factor[at + l] = _input_value(matrix, solver._order[global_row[l]], column)
        for u in range(solver._updates_ptr[s], solver._updates_ptr[s + 1]):
            var update = solver._updates[u]
            var source_end = solver._panel_start[update.source + 1]
            var limit = solver._panel_row_ptr[update.source + 1] - update.first
            var external = source_end + update.first - solver._panel_row_ptr[update.source]
            for p in range(update.split - update.first):
                var t = Int(rows[update.first + p]) - start
                var at = col_start[start + t] - t
                for q in range(p, limit):
                    var l = local[Int(rows[update.first + q])]
                    var value = factor[at + l]
                    for k in range(solver._panel_start[update.source], source_end):
                        var slot = col_start[k] + external - k
                        value = fma(
                            factor[slot + q], -factor[col_start[k]] * factor[slot + p], value
                        )
                    factor[at + l] = value
        for t in range(width):
            var at = col_start[start + t] - t
            for l in range(t, height):
                var value = factor[at + l]
                for k in range(t):
                    var source = col_start[start + k] - k
                    value = fma(factor[source + l], -factor[source + k] * factor[source + t], value)
                factor[at + l] = value
            var scale = 1.0 / factor[at + t]
            for l in range(t + 1, height):
                factor[at + l] = factor[at + l] * scale
    return factor^


def _check_reference(matrix: SparseBenchMatrix, row_blocks: Bool) raises:
    var reference = List[Float64]()
    for threads in [1, 8]:
        var solver = SparseLDLT(threads)
        solver.analyze(matrix.n, matrix.col_ptr, matrix.rows)
        assert_true(solver.factorize(matrix.values))
        assert_true(solver.negative_pivots() > 0)
        if threads == 1:
            reference = _reference_factor(solver, matrix)
        else:
            assert_equal(solver._row_block_tasks > 0, row_blocks)
        var stored = List[Float64](length=len(reference), fill=0.0)
        for i in range(len(reference)):
            stored[i] = solver._factor[i]
        assert_equal(_first_bit_difference(stored, reference), -1)


def test_factor_matches_scalar_reference() raises:
    # The factor kernels keep every operation of a scalar LDLᵀ and its order:
    # register-tiled, masked, run and gather tiles, fused scalar updates,
    # register strips and the column loop all give its bits. A dense band
    # runs one blocked panel with a partial last pivot block. The lattice
    # has 6-DOF runs, hub rows from its diaphragms, and fronts that split
    # into row blocks at 8 threads.
    var band = make_banded(181, 180)
    for j in range(0, band.n, 4):
        band.values[band.col_ptr[j]] *= -1.0
    _check_reference(band, row_blocks=False)
    var lattice = make_lattice(12, 12, 8, 6, True)
    for j in range(0, lattice.n, 7):
        lattice.values[lattice.col_ptr[j]] *= -1.0
    _check_reference(lattice, row_blocks=True)


def test_register_solve_matches_column_loop() raises:
    # A full pivot block solves its rows in registers: two vectors at a time
    # where 32 registers hold them, then one, then a masked tail. Every row
    # range must give the column loop's bits and leave other entries alone.
    comptime lanes = FLOAT64_SIMD_WIDTH
    var first = 5
    var width = LDLT_PIVOT_BLOCK
    var height = width + 9 * lanes + 5
    var col_start = List[Int](length=first + width + 1, fill=0)
    for j in range(width):
        # Entry (r, c) lives at (c - first) * height + r - first.
        col_start[first + j] = j * height + j
    var values = _test_values(width * height, 11)
    for j in range(width):
        var diagonal = col_start[first + j]
        values[diagonal] = (1.5 + values[diagonal]) * (1.0 if j % 3 else -1.0)
    # Rows below the block: none, one, a vector less one, a vector, two
    # vectors, two strips with a vector and a tail, all, and an inner range.
    var below = first + width
    var rows = height - width
    var offsets: List[Int] = [0, 0, 2, 1, 0, 3, 0, 7]
    var counts: List[Int] = [0, 1, lanes - 1, lanes, 2 * lanes, 3 * lanes + 5, rows, rows - 9]
    var cols = unsafe_untrack(col_start.unsafe_ptr())
    for t in range(len(counts)):
        var begin = below + offsets[t]
        var stop = begin + counts[t]
        var registers = values.copy()
        var columns = values.copy()
        _solve_panel_rows(
            unsafe_untrack(registers.unsafe_ptr()), cols, first, first + width, begin, stop
        )
        _solve_columns(
            unsafe_untrack(columns.unsafe_ptr()), cols, first, first + width, begin, stop
        )
        assert_equal(_first_bit_difference(registers, columns), -1)
        assert_equal(_first_bit_difference(registers, values) >= 0, stop > begin)
    # The kernels reach it only through an untracked pointer.
    _ = len(col_start)


def _update_reference[
    sparse: Bool
](
    mut factor: List[Float64],
    col_start: List[Int],
    first_pivot: Int,
    end_pivot: Int,
    source_row: Int,
    target_row: Int,
    target_cols: List[Int32],
    mapped: List[Int32],
    first_col: Int,
    end_col: Int,
    first_row: Int,
    end_row: Int,
):
    # _blocked_update one entry at a time: an FMA per source column in
    # ascending order, with the product the packed path forms.
    for p in range(first_col, end_col):
        var column = Int(target_cols[p]) if sparse else target_row + p
        var base = col_start[column] - column + target_row
        for i in range(max(p, first_row), end_row):
            var at = base + (Int(mapped[i]) if sparse else i)
            var value = factor[at]
            for j in range(first_pivot, end_pivot):
                var source = col_start[j] + source_row - j
                value = fma(factor[source + i], -factor[col_start[j]] * factor[source + p], value)
            factor[at] = value


def _tile_row_map(rows: Int, overlap: Int) -> List[Int32]:
    # Strictly increasing target rows. The first `overlap` source rows land
    # on target columns, contiguous and then with gaps. The rest run in
    # stretches that make whole tiles contiguous, runs of five rows, single
    # rows, and runs of two or three. Extra entries keep the reads of a last
    # partial tile inside the list.
    var mapped = List[Int32](capacity=rows + 2 * LDLT_TILE_ROWS)
    var row = 0
    for i in range(rows + 2 * LDLT_TILE_ROWS):
        mapped.append(Int32(row))
        var gap = 0
        if i < overlap - 1:
            gap = Int(i >= overlap // 2 and i % 3 == 2)
        elif i == overlap - 1:
            gap = 2
        else:
            var e = i - overlap
            if e >= 3 * LDLT_TILE_ROWS and e < 7 * LDLT_TILE_ROWS:
                gap = Int(e % 5 == 4)
            elif e >= 7 * LDLT_TILE_ROWS and e < 9 * LDLT_TILE_ROWS:
                gap = 1
            elif e >= 9 * LDLT_TILE_ROWS and e < 11 * LDLT_TILE_ROWS:
                gap = Int(e % 7 == 1 or e % 7 == 3)
        row += 1 + gap
    return mapped^


def test_runtime_tuning_scales_work_and_waits() raises:
    var fallback = LDLTRuntimeTuning()
    assert_equal(fallback.cache_rows(192), LDLT_CACHE_ROWS)
    assert_equal(fallback.min_parallel_work, LDLT_MIN_PARALLEL_WORK)
    assert_equal(fallback.progress_spin_ns, LDLT_PROGRESS_SPIN_NS)
    assert_equal(fallback.mailbox_poll_ns, LDLT_MAILBOX_POLL_NS)
    var tuned = LDLTRuntimeTuning(32 * 1024, 0, 50, 200)
    assert_equal(tuned.min_parallel_work, LDLT_MIN_PARALLEL_WORK // 2)
    assert_equal(tuned.work_per_lane, LDLT_WORK_PER_LANE // 2)
    assert_equal(tuned.solve_work_per_lane, LDLT_SOLVE_WORK_PER_LANE // 2)
    assert_equal(tuned.trailing_work_per_lane, LDLT_TRAILING_WORK_PER_LANE // 2)
    assert_equal(tuned.block_min_work, LDLT_BLOCK_MIN_WORK // 2)
    assert_equal(tuned.progress_spin_ns, LDLT_PROGRESS_SPIN_NS * 2)
    assert_equal(tuned.mailbox_poll_ns, LDLT_MAILBOX_POLL_NS * 2)
    assert_equal(tuned.cache_rows(192, 32 * 1024), LDLT_TILE_ROWS)
    assert_equal(tuned.cache_rows(6), LDLT_CACHE_ROWS)
    var override = LDLTRuntimeTuning(32 * 1024, 2 * LDLT_TILE_ROWS + 1)
    assert_equal(override.cache_rows(192, 32 * 1024), 2 * LDLT_TILE_ROWS)


def test_runtime_tuning_scales_solve_thresholds_and_dag_leaf_budget() raises:
    var defaults = LDLTRuntimeTuning()
    var tuned = LDLTRuntimeTuning(solve_percent=50, dag_percent=200)
    assert_equal(tuned.solve_threshold[LDLT_FORWARD_CHUNK_WORK](), LDLT_FORWARD_CHUNK_WORK // 2)
    assert_equal(
        tuned.solve_threshold[LDLT_PARALLEL_FORWARD_WORK](), LDLT_PARALLEL_FORWARD_WORK // 2
    )
    assert_equal(
        tuned.solve_threshold[LDLT_PARALLEL_FORWARD_NODE_WORK](),
        LDLT_PARALLEL_FORWARD_NODE_WORK // 2,
    )
    assert_equal(
        tuned.solve_threshold[LDLT_PARALLEL_SOLVE_ENTRIES](), LDLT_PARALLEL_SOLVE_ENTRIES // 2
    )
    assert_equal(
        tuned.solve_threshold[LDLT_PARALLEL_SOLVE_NODE_ENTRIES](),
        LDLT_PARALLEL_SOLVE_NODE_ENTRIES // 2,
    )
    comptime lanes = 4
    comptime target_work = lanes * LDLT_DAG_LEAVES_PER_THREAD
    assert_equal(defaults.dag_leaf_budget(0, lanes), LDLT_DAG_LEAF_MIN_WORK)
    assert_equal(tuned.dag_leaf_budget(0, lanes), 2 * LDLT_DAG_LEAF_MIN_WORK)
    assert_equal(tuned.dag_leaf_budget(1_000_000 * target_work, lanes), 2_000_000)
    assert_equal(
        tuned.dag_leaf_budget(2 * LDLT_DAG_LEAF_MAX_WORK * target_work, lanes),
        2 * LDLT_DAG_LEAF_MAX_WORK,
    )


def test_tile_paths_match_scalar_update() raises:
    _check_tile_paths(LDLTRuntimeTuning())
    _check_tile_paths(LDLTRuntimeTuning(32 * 1024))
    _check_tile_paths(LDLTRuntimeTuning(0, LDLT_TILE_ROWS))


def _check_tile_paths(tuning: LDLTRuntimeTuning) raises:
    # Blocked updates send each tile down one path: in-place vectors for
    # contiguous rows, up to three masked runs per half, a gather and
    # scatter for more runs, and masked edge tiles at the diagonal, at the
    # last rows and at the last columns, moved in place or gathered. Narrow
    # and wide tiles, whole updates and a worker's slice of rows must all
    # give the bits of one FMA per source column in ascending order.
    var scratch = List[Float64](length=_PACK_WORK, fill=0.0)
    var work = unsafe_untrack(scratch.unsafe_ptr())
    var shapes: List[Int] = [10, 23, 30, 35]
    for shape in range(2):
        var rank = shapes[2 * shape]
        var overlap = shapes[2 * shape + 1]
        var count = overlap + 11 * LDLT_TILE_ROWS + 13
        var mapped = _tile_row_map(count, overlap)
        var columns = Int(mapped[overlap - 1]) + 2
        var height = Int(mapped[count - 1]) + 4
        var target_cols = List[Int32](length=overlap, fill=0)
        for p in range(overlap):
            target_cols[p] = Int32(rank) + mapped[p]
        # Source column k holds its diagonal and then `count` rows; target
        # column t holds local rows 0..height-1 from (rank + t, rank + t).
        var col_start = List[Int](length=rank + columns + 1, fill=0)
        var target_start = rank * (count + rank)
        for k in range(rank):
            col_start[k] = k * (count + rank)
        for t in range(columns):
            col_start[rank + t] = target_start + t * height + t
        var values = _test_values(target_start + columns * height, UInt64(17 + shape))
        var slices: List[Int] = [
            0,
            count,
            5,
            count - 3,
            overlap + 7,
            overlap + 8 + 6 * LDLT_TILE_ROWS,
        ]
        for s in range(len(slices) // 2):
            var first_row = slices[2 * s]
            var end_row = slices[2 * s + 1]
            var tiled = values.copy()
            var expected = values.copy()
            _blocked_update[True](
                unsafe_untrack(tiled.unsafe_ptr()),
                unsafe_untrack(col_start.unsafe_ptr()),
                0,
                rank,
                rank,
                rank,
                unsafe_untrack(target_cols.unsafe_ptr()),
                unsafe_untrack(mapped.unsafe_ptr()),
                0,
                overlap,
                first_row,
                end_row,
                work,
                tuning,
            )
            _update_reference[True](
                expected,
                col_start,
                0,
                rank,
                rank,
                rank,
                target_cols,
                mapped,
                0,
                overlap,
                first_row,
                end_row,
            )
            assert_equal(_first_bit_difference(tiled, expected), -1)
            assert_true(_first_bit_difference(tiled, values) >= 0)

    # Dense in-panel updates: the trailing update of a pivot block, a chunk
    # of its columns, and an external row block's rows. Ranks 16 and 24
    # pick narrow and wide tiles.
    var unused = List[Int32](length=1, fill=0)
    var pivots: List[Int] = [16, 32, 8, 32]
    for shape in range(2):
        var first = pivots[2 * shape]
        var stop = pivots[2 * shape + 1]
        var width = stop + 47
        var height = width + 150
        var col_start = List[Int](length=width + 1, fill=0)
        for c in range(width):
            col_start[c] = c * height + c
        var values = _test_values(width * height, UInt64(29 + shape))
        var parts: List[Int] = [0, 47, 0, 197, 9, 31, 0, 197, 0, 47, 50, 150]
        for s in range(len(parts) // 4):
            var tiled = values.copy()
            var expected = values.copy()
            _blocked_update[False](
                unsafe_untrack(tiled.unsafe_ptr()),
                unsafe_untrack(col_start.unsafe_ptr()),
                first,
                stop,
                stop,
                stop,
                unsafe_untrack(unused.unsafe_ptr()),
                unsafe_untrack(unused.unsafe_ptr()),
                parts[4 * s],
                parts[4 * s + 1],
                parts[4 * s + 2],
                parts[4 * s + 3],
                work,
                tuning,
            )
            _update_reference[False](
                expected,
                col_start,
                first,
                stop,
                stop,
                stop,
                unused,
                unused,
                parts[4 * s],
                parts[4 * s + 1],
                parts[4 * s + 2],
                parts[4 * s + 3],
            )
            assert_equal(_first_bit_difference(tiled, expected), -1)
            assert_true(_first_bit_difference(tiled, values) >= 0)
    # The kernels reach it only through an untracked pointer.
    _ = len(scratch)


def test_fused_runs_match_column_passes() raises:
    # The scalar update path applies up to eight source columns per pass
    # over each run of target rows and masks runs shorter than a vector.
    # Ranks around the chunk size, runs of one row to several vectors, and
    # a first row inside a run must give one pass per column's bits.
    var lengths: List[Int] = [1, 2, 3, 7, 8, 9, 15, 16, 17, 30, 4, 1]
    var mapped = List[Int32]()
    var runs = List[Int32]()
    var row = 3
    for length in lengths:
        var run_end = len(mapped) + length
        for q in range(length):
            mapped.append(Int32(row + q))
            runs.append(Int32(run_end))
        row += length + 2
    var count = len(mapped)
    for rank in [1, 4, 7, 8, 9, 16, 19]:
        var stride = count + 3
        var sources = List[Int](length=rank, fill=0)
        for k in range(rank):
            sources[k] = k * stride + 1
        var factor = _test_values(rank * stride, UInt64(rank))
        var weights = _test_values(rank, UInt64(100 + rank))
        for first in [0, 4, 20]:
            var target = _test_values(row + 5, UInt64(200 + rank + first))
            var expected = target.copy()
            for i in range(first, count):
                var at = Int(mapped[i])
                var value = expected[at]
                for k in range(rank):
                    value = fma(factor[sources[k] + i], weights[k], value)
                expected[at] = value
            _update_runs(
                unsafe_untrack(target.unsafe_ptr()),
                unsafe_untrack(factor.unsafe_ptr()),
                unsafe_untrack(sources.unsafe_ptr()),
                unsafe_untrack(weights.unsafe_ptr()),
                rank,
                unsafe_untrack(mapped.unsafe_ptr()),
                unsafe_untrack(runs.unsafe_ptr()),
                first,
                count,
            )
            assert_equal(_first_bit_difference(target, expected), -1)
        # The kernel reaches these only through untracked pointers.
        _ = len(factor)
        _ = len(sources)
        _ = len(weights)
    _ = len(mapped)
    _ = len(runs)


def test_invalid_pattern_reports_error() raises:
    var solver = SparseLDLT()
    with assert_raises(contains="column pointers"):
        solver.analyze(1, [0], [0])
    with assert_raises(contains="start with the diagonal"):
        solver.analyze(2, [0, 1, 2], [1, 1])
    with assert_raises(contains="sorted and unique"):
        solver.analyze(2, [0, 3, 4], [0, 1, 1, 1])
    with assert_raises(contains="permutation"):
        solver.analyze(2, [0, 2, 3], [0, 1, 1], permutation=[0, 0])


def test_load_csc_pattern_and_score_ordering() raises:
    for scaled in [False, True]:
        var matrix = load_csc_pattern("tests/mojo/sparse_ldlt_pattern.txt", scaled)
        assert_equal(matrix.n, 4)
        assert_equal(len(matrix.rows), 8)
        assert_equal(matrix.col_ptr[1], 3)
        assert_equal(matrix.rows[2], 3)
        assert_true(matrix.values[2] < 0.0)
        var rhs = make_rhs(matrix.n)
        var x = rhs.copy()
        for ordering in [SparseOrdering.AMD, SparseOrdering.RCM, SparseOrdering.Auto]:
            var score = estimate_sparse_ldlt_ordering(
                matrix.n, matrix.col_ptr, matrix.rows, ordering
            )
            var solver = SparseLDLT(1)
            solver.analyze(matrix.n, matrix.col_ptr, matrix.rows, ordering)
            assert_equal(score.nnz, solver.factor_nnz())
            assert_equal(score.flops, solver.factor_flops())
            assert_true(solver.factorize(matrix.values))
            solver.solve(rhs, x)
            assert_true(relative_residual(matrix, x, rhs) <= 1.0e-10)


def test_solve_block_matches_single_rhs_bytes() raises:
    var matrix = make_lattice(5, 6, 4, 6)
    var solver = SparseLDLT(1)
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows, SparseOrdering.AMD)
    assert_true(solver.factorize(matrix.values))
    var n = matrix.n
    var max_rhs = 12
    var rhs_all = List[Float64](capacity=max_rhs * n)
    var single_rhs = List[Float64](length=n, fill=0.0)
    var single_x = List[Float64](length=n, fill=0.0)
    var expected = List[Float64](length=max_rhs * n, fill=0.0)
    for r in range(max_rhs):
        for i in range(n):
            var val = (0.25 + Float64((3 * i + 7 * r + 5) % 29) / 29.0) * (
                1.0 if (i + r) % 2 == 0 else -1.0
            )
            rhs_all.append(val)
            single_rhs[i] = val
        solver.solve(single_rhs, single_x)
        for i in range(n):
            expected[r * n + i] = single_x[i]

    var block_x = List[Float64](length=max_rhs * n, fill=0.0)
    for count in [1, 2, 3, 4, 5, 7, 8, 10, 12]:
        for i in range(len(block_x)):
            block_x[i] = 0.0
        solver.solve_block(rhs_all, block_x, count)
        var exp_bits = expected.unsafe_ptr().unsafe_bitcast[UInt64]()
        var act_bits = block_x.unsafe_ptr().unsafe_bitcast[UInt64]()
        for i in range(count * n):
            assert_equal(act_bits[unsafe_offset=i], exp_bits[unsafe_offset=i])

    # Nonzero offsets into column-major buffers.
    for i in range(len(block_x)):
        block_x[i] = 0.0
    solver.solve_block(rhs_all, block_x, 5, rhs_offset=3 * n, x_offset=2 * n)
    var exp_bits = expected.unsafe_ptr().unsafe_bitcast[UInt64]()
    var act_bits = block_x.unsafe_ptr().unsafe_bitcast[UInt64]()
    for i in range(5 * n):
        assert_equal(act_bits[unsafe_offset=2 * n + i], exp_bits[unsafe_offset=3 * n + i])


def _file_bytes(path: String) raises -> List[UInt8]:
    with open(path, "r") as file:
        return file.read_bytes()


def test_solve_block_traces_each_rhs_like_solve() raises:
    # Block Lanczos solves through solve_block, so a linear trace must get
    # the records of one `solve` per right-hand side, read from each buffer
    # at its own offset. The counts cover every batch path: one RHS, a
    # 4-wide batch, a full and a partial 8-wide batch, and their mixes.
    var matrix = make_lattice(5, 6, 4, 6)
    var n = matrix.n
    var solver = SparseLDLT(1)
    solver.analyze(n, matrix.col_ptr, matrix.rows, SparseOrdering.AMD)
    assert_true(solver.factorize(matrix.values))
    var rhs_all = List[Float64](length=16 * n, fill=0.0)
    for i in range(len(rhs_all)):
        rhs_all[i] = Float64((5 * i + 3) % 31) / 31.0 - 0.5
    var block_x = List[Float64](length=16 * n, fill=0.0)
    var single_rhs = List[Float64](length=n, fill=0.0)
    var single_x = List[Float64](length=n, fill=0.0)
    var rhs_offset = 2 * n + 1
    var x_offset = n + 3
    var counts: List[Int] = [1, 3, 8, 9, 11, 13]
    var blocks: List[List[UInt8]] = []
    var singles: List[List[UInt8]] = []
    # TemporaryDirectory swallows an error raised inside its block, so the
    # block only writes and reads the traces and every check follows it.
    with TemporaryDirectory() as directory:
        for count in counts:
            var block_path = directory + "/block" + String(count) + ".bin"
            var single_path = directory + "/single" + String(count) + ".bin"
            solver._trace.path = block_path
            solver.solve_block(rhs_all, block_x, count, rhs_offset, x_offset)
            solver._trace.path = single_path
            for r in range(count):
                for i in range(n):
                    single_rhs[i] = rhs_all[rhs_offset + r * n + i]
                solver.solve(single_rhs, single_x)
            solver._trace.path = ""
            blocks.append(_file_bytes(block_path))
            singles.append(_file_bytes(single_path))
    assert_equal(len(blocks), len(counts))
    assert_equal(len(singles), len(counts))
    for k in range(len(counts)):
        assert_equal(len(blocks[k]), counts[k] * 8 * (1 + 2 * n))
        assert_equal(len(blocks[k]), len(singles[k]))
        for i in range(len(blocks[k])):
            assert_equal(blocks[k][i], singles[k][i])


def test_fused_forward_matches_serial_trace_and_resets_on_fallback() raises:
    var matrix = make_banded(145, 20)
    var solver = SparseLDLT(1)
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows, mode=SparseFactorMode.Supernodal)
    var rhs = make_rhs(matrix.n)
    var first = LDLTFirstRHS(unsafe_untrack(rhs.unsafe_ptr()), matrix.n, False)
    var request = unsafe_untrack(Pointer(to=first))
    var expected = rhs.copy()
    var actual = rhs.copy()
    var ordinary: List[UInt8] = []
    var fused: List[UInt8] = []
    var success = False
    with TemporaryDirectory() as directory:
        solver._trace.path = directory + "/ordinary.bin"
        if solver.factorize(matrix.values):
            solver.solve(rhs, expected)
            ordinary = _file_bytes(solver._trace.path)
        solver._trace.path = directory + "/fused.bin"
        success = solver.factorize(matrix.values, request)
        if success:
            solver.solve(rhs, actual, first.forwarded)
            fused = _file_bytes(solver._trace.path)
        solver._trace.path = ""
    assert_true(success and first.forwarded)
    assert_equal(_first_bit_difference(actual, expected), -1)
    assert_equal(len(ordinary), 8 * (2 + len(matrix.values) + 2 * matrix.n))
    assert_equal(len(fused), len(ordinary))
    for i in range(len(ordinary)):
        assert_equal(fused[i], ordinary[i])

    # A failed factorization and a mode that needs the RHS scratch for its
    # own numeric work must both discard a previous successful forward pass.
    assert_true(not solver.factorize([], request))
    assert_true(not first.forwarded)
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows, mode=SparseFactorMode.Simplicial)
    assert_true(solver.factorize(matrix.values, request))
    assert_true(not first.forwarded)
    solver.solve(rhs, actual, first.forwarded)
    assert_true(relative_residual(matrix, actual, rhs) <= 1.0e-10)


def test_parallel_forward_chunks_match_serial_bytes() raises:
    # Floor masters give source fronts both contiguous and scattered target
    # rows. The three-dimensional lattice also yields heavy ancestor fronts
    # whose deferred updates are split across multiple row chunks.
    var matrix = make_lattice(14, 14, 15, 6, True)
    var solver = SparseLDLT(4)
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows)
    assert_true(solver._parallel_forward)
    assert_true(len(solver._forward_chunk_node) > 0)
    assert_true(solver.factorize(matrix.values))
    var rhs = make_rhs(matrix.n)
    var expected = rhs.copy()
    var actual = rhs.copy()
    for step in range(3):
        solver._parallel_forward = False
        solver.solve(rhs, expected)
        solver._parallel_forward = True
        solver.solve(rhs, actual)
        assert_equal(_first_bit_difference(actual, expected), -1)
        if step == 0:
            # Subsequent steps must still run an ordinary solve on a new RHS.
            var first = LDLTFirstRHS(unsafe_untrack(rhs.unsafe_ptr()), matrix.n, False)
            assert_true(solver.factorize(matrix.values, unsafe_untrack(Pointer(to=first))))
            assert_true(first.forwarded)
            solver.solve(rhs, actual, first.forwarded)
            assert_equal(_first_bit_difference(actual, expected), -1)
        for i in range(step, matrix.n, 5):
            rhs[i] += 0.125

    # Re-analyzing the same object must release the old forward plan.
    var small = make_banded(19, 2)
    solver.analyze(small.n, small.col_ptr, small.rows, mode=SparseFactorMode.Simplicial)
    assert_true(not solver._parallel_forward)
    assert_equal(len(solver._forward_stack), 0)
    assert_true(solver.factorize(small.values))
    var small_rhs = make_rhs(small.n)
    var small_result = small_rhs.copy()
    solver.solve(small_rhs, small_result)
    assert_true(relative_residual(small, small_result, small_rhs) < 1.0e-10)


struct _TrialScript(GpuTrialTimer):
    var samples: List[Int]
    var cuts: List[Int]
    var teams: List[Int]
    var factors: Int

    def __init__(out self, var samples: List[Int]):
        self.samples = samples^
        self.cuts = []
        self.teams = []
        self.factors = 0

    def _gpu_trial_ns(
        mut self,
        values: List[Float64],
        cut: Int,
        team: Int,
        mut expected_negative: Int,
        screen: Bool,
    ) -> Int:
        self.cuts.append(cut)
        self.teams.append(team)
        self.factors += 2 if screen else 4
        return self.samples[len(self.cuts) - 1]


def test_staged_gpu_plan_confirms_cut_and_team() raises:
    # Cut 10 wins screening but loses confirmation to 20. The faster
    # challenger on cut 20 must beat its confirmed base median.
    var timer = _TrialScript([10, 11, 30, 40, 17, 14, 13, 10, 15])
    var negative = -1
    var plan = staged_gpu_plan(timer, [], [10, 20, 30, 0], [14, 12, 16], negative)
    assert_equal(plan[0], 20)
    assert_equal(plan[1], 14)
    assert_equal(timer.factors, 24)
    var expected_cuts: List[Int] = [10, 20, 30, 0, 10, 20, 20, 20, 20]
    assert_equal(timer.cuts, expected_cuts)
    var expected_teams: List[Int] = [14, 14, 14, 14, 14, 14, 12, 16, 16]
    assert_equal(timer.teams, expected_teams)


def test_staged_gpu_plan_cpu_winner_and_failed_confirmation() raises:
    var negative = -1
    var cpu = _TrialScript([20, 30, 10, 11, 22, 8, 9])
    var plan = staged_gpu_plan(cpu, [], [10, 20, 0], [8, 6], negative)
    assert_equal(plan[0], 0)
    assert_equal(plan[1], 6)
    var failure = _TrialScript([20, 30, 10, 11, Int.MAX])
    var invalid = staged_gpu_plan(failure, [], [10, 20, 0], [8, 6], negative)
    assert_equal(invalid[0], -1)
    assert_equal(invalid[1], -1)


def test_gpu_trial_leaders_ignore_failed_trials() raises:
    var leaders = GpuTrialLeaders()
    leaders.record(0, Int.MAX)
    assert_equal(leaders.best, -1)
    assert_equal(leaders.second, -1)

    leaders.record(1, 100)
    leaders.record(2, Int.MAX)
    assert_equal(leaders.best, 1)
    assert_equal(leaders.best_ns, 100)
    assert_equal(leaders.second, -1)


def test_gpu_trial_leaders_rank_successes_with_stable_ties() raises:
    var leaders = GpuTrialLeaders()
    leaders.record(0, 100)
    leaders.record(1, 100)
    leaders.record(2, 100)
    assert_equal(leaders.best, 0)
    assert_equal(leaders.second, 1)

    leaders.record(3, 80)
    assert_equal(leaders.best, 3)
    assert_equal(leaders.best_ns, 80)
    assert_equal(leaders.second, 0)
    assert_equal(leaders.second_ns, 100)

    leaders.record(4, 90)
    leaders.record(5, 110)
    leaders.record(6, Int.MAX)
    assert_equal(leaders.best, 3)
    assert_equal(leaders.best_ns, 80)
    assert_equal(leaders.second, 4)
    assert_equal(leaders.second_ns, 90)


def test_staged_gpu_calibration_requires_both_dimensions_and_more_than_four_trials() raises:
    assert_true(not use_staged_calibration(3, 3, False))
    assert_true(not use_staged_calibration(1, 5, True))
    assert_true(not use_staged_calibration(5, 1, True))
    assert_true(not use_staged_calibration(2, 2, True))
    assert_true(use_staged_calibration(2, 3, True))
    assert_true(use_staged_calibration(3, 2, True))


def test_gmres_fp32_and_q16_stale_factor_and_determinism() raises:
    var matrix = make_lattice(4, 4, 4, 6)
    var n = matrix.n
    var rhs = make_rhs(n)

    # Build full symmetric CSR of a perturbed matrix A_cur (simulating stale factor).
    var deg = List[Int](length=n, fill=0)
    for col in range(n):
        var p0 = matrix.col_ptr[col]
        deg[col] += 1
        for p in range(p0 + 1, matrix.col_ptr[col + 1]):
            deg[col] += 1
            deg[matrix.rows[p]] += 1
    var row_start = List[Int](length=n + 1, fill=0)
    for i in range(n):
        row_start[i + 1] = row_start[i] + deg[i]
    var csr_nnz = row_start[n]
    var col_index = List[Int](length=csr_nnz, fill=0)
    var compact_cols = List[UInt32](length=csr_nnz, fill=0)
    var csr_vals = List[Float64](length=csr_nnz, fill=0.0)
    var perturbed = matrix.values.copy()
    for col in range(n):
        perturbed[matrix.col_ptr[col]] *= 1.0 + 0.03 * Float64((col % 7) - 3)
    var cur = row_start.copy()
    for col in range(n):
        var p0 = matrix.col_ptr[col]
        var pos = cur[col]
        col_index[pos] = col
        compact_cols[pos] = UInt32(col)
        csr_vals[pos] = perturbed[p0]
        cur[col] = pos + 1
        for p in range(p0 + 1, matrix.col_ptr[col + 1]):
            var r = matrix.rows[p]
            var v = perturbed[p]
            var p1 = cur[col]
            col_index[p1] = r
            compact_cols[p1] = UInt32(r)
            csr_vals[p1] = v
            cur[col] = p1 + 1
            var p2 = cur[r]
            col_index[p2] = col
            compact_cols[p2] = UInt32(col)
            csr_vals[p2] = v
            cur[r] = p2 + 1

    var perturbed_matrix = _matrix(n, matrix.col_ptr.copy(), matrix.rows.copy(), perturbed^)
    for quant in [False, True]:
        var s1 = SparseLDLT(1)
        var s4 = SparseLDLT(4)
        s1.analyze(n, matrix.col_ptr, matrix.rows, SparseOrdering.Auto, SparseFactorMode.Supernodal)
        s4.analyze(n, matrix.col_ptr, matrix.rows, SparseOrdering.Auto, SparseFactorMode.Supernodal)
        assert_true(s1.factorize(matrix.values))
        assert_true(s4.factorize(matrix.values))
        s1.refresh_fp32_factor(matrix.col_ptr, matrix.values, quant)
        s4.refresh_fp32_factor(matrix.col_ptr, matrix.values, quant)
        assert_true(s1.has_fp32_factor())
        assert_true(s4.has_fp32_factor())
        var x1 = List[Float64](length=n, fill=0.0)
        var x4 = List[Float64](length=n, fill=0.0)
        var r1 = s1.try_solve_gmres_fp32(
            row_start, col_index, compact_cols, csr_vals, rhs, x1, 16, 1.0e-10
        )
        var r4 = s4.try_solve_gmres_fp32(
            row_start, col_index, compact_cols, csr_vals, rhs, x4, 16, 1.0e-10
        )
        assert_true(r1[0])
        assert_true(r4[0])
        assert_equal(r1[1], r4[1])
        var direct = SparseLDLT(1)
        direct.analyze(
            n, matrix.col_ptr, matrix.rows, SparseOrdering.Auto, SparseFactorMode.Supernodal
        )
        assert_true(direct.factorize(perturbed_matrix.values))
        var x_ref = List[Float64](length=n, fill=0.0)
        direct.solve(rhs, x_ref)
        var max_err = 0.0
        var max_ref = 0.0
        for i in range(n):
            max_err = max(max_err, abs(x1[i] - x_ref[i]))
            max_ref = max(max_ref, abs(x_ref[i]))
            assert_equal(x1[i], x4[i])
        assert_true(max_err / max_ref < 1.0e-8)

        # Also test symmetric strict-lower + diagonal GMRES (1t == 4t bit-identical).
        var lo_deg = List[Int](length=n, fill=0)
        for col in range(n):
            for p in range(matrix.col_ptr[col] + 1, matrix.col_ptr[col + 1]):
                lo_deg[matrix.rows[p]] += 1
        var lo_rs = List[Int](length=n + 1, fill=0)
        for i in range(n):
            lo_rs[i + 1] = lo_rs[i] + lo_deg[i]
        var lo_nnz = lo_rs[n]
        var lo_col = List[UInt32](length=lo_nnz, fill=0)
        var lo_val = List[Float64](length=lo_nnz, fill=0.0)
        var diag_val = List[Float64](length=n, fill=0.0)
        var lo_cur = lo_rs.copy()
        for col in range(n):
            diag_val[col] = perturbed_matrix.values[matrix.col_ptr[col]]
            for p in range(matrix.col_ptr[col] + 1, matrix.col_ptr[col + 1]):
                var r = matrix.rows[p]
                var dst = lo_cur[r]
                lo_col[dst] = UInt32(col)
                lo_val[dst] = perturbed_matrix.values[p]
                lo_cur[r] = dst + 1
        var chunk_rows = List[Int](length=9, fill=n)
        chunk_rows[0] = 0
        for c in range(1, 8):
            chunk_rows[c] = (n * c) // 8
        var xs1 = List[Float64](length=n, fill=0.0)
        var xs4 = List[Float64](length=n, fill=0.0)
        var rs1 = s1.try_solve_gmres_fp32_sym(
            lo_rs, lo_col, lo_val, diag_val, chunk_rows, rhs, xs1, 16, 1.0e-10
        )
        var rs4 = s4.try_solve_gmres_fp32_sym(
            lo_rs, lo_col, lo_val, diag_val, chunk_rows, rhs, xs4, 16, 1.0e-10
        )
        assert_true(rs1[0])
        assert_true(rs4[0])
        assert_equal(rs1[1], rs4[1])
        var max_sym_err = 0.0
        for i in range(n):
            max_sym_err = max(max_sym_err, abs(xs1[i] - x_ref[i]))
            assert_equal(xs1[i], xs4[i])
        assert_true(max_sym_err / max_ref < 1.0e-8)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
