from tuning.execution import LINEAR_TIMING_MIN_EQUATIONS
from tuning.gpu import GPU_SPARSE_MIN_DOFS
from tuning.sparse import (
    SPARSE_REUSE_MIN_NNZ,
    SPARSE_LOAD_MIN_VALUES,
    BOUNDED_LU_FILL_FACTOR,
    BOUNDED_LU_MAX_DOFS,
    BOUNDED_LU_MAX_ENTRIES,
    BOUNDED_LU_MIN_ENTRIES,
    FACTOR_REUSE_BACKOFF_MAX,
    FACTOR_REUSE_BACKOFF_MIN,
    FACTOR_REUSE_KEEP_LIMIT,
    FACTOR_REUSE_MISS_LIMIT,
)
from solver.band_lapack import BandLAPACK
from solver.rocking_numeric import RockingUMFPACK
from solver.superlu import SuperLUFactors
from solver.huge_pages import copy_huge, reserve_huge, resize_huge
from solver.simd_contiguous import FLOAT64_REDUCTION_WIDTH
from std.algorithm import vectorize
from std.collections import List
from std.math import isfinite, isnan, sqrt
from std.memory import bitcast, unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from std.sys import simd_width_of
from std.os import abort, getenv
from std.time import perf_counter_ns

from solver.analysis_failure import analysis_failure
from solver.profile import (
    LinearKernel,
    LinearSolverStats,
    RuntimeProfileMetrics,
)
from solver.assembly.context import SparseStageCachePointer, SparseStageStorage
from solver.reorder import min_degree_order, rcm_order
from solver.parallel import bulk_begin, bulk_workers, strut_parallelize, unsafe_untrack
from solver.sparse_ldlt import LDLTFirstRHSRequest, SparseLDLT
from solver.threads import solver_thread_count
from solver.sparse_pattern import (
    ElementMatrixSink,
    SparsePattern,
    build_transpose_slots,
)
from solver.run_case.input_types import AnalysisInput
from solver.run_case.profile_ldlt import factor_profile_ldlt, solve_profile_ldlt
from tag_types import AnalysisSystemTag

# Factorization reuse
#
# Drivers often factor a matrix that is bit for bit the one the backend
# factored last: elastic and piecewise-linear models under Newton,
# ModifiedNewton -initial at every step, a fixed secant mass. Every
# factorization below is a deterministic function of the loaded values and the
# symbolic structure, so factoring the same bits again gives the same factors.
# The backend therefore remembers the matrix behind its current factors
# (`_FactorReuse`) and keeps the factors when the next matrix is identical.
#
# - A 64-bit hash only filters candidates. An exact comparison of the IEEE-754
#   bit patterns decides, so a collision cannot change a result, and 0.0 and
#   -0.0 count as different values.
# - Factors live apart from the loaded matrix (`band_general_factors`,
#   `band_spd_factors`, `profile_factors`, `dense_factors_flat`; the sparse
#   factors always did). Loading a matrix keeps the previous factors, and the
#   loaded storage always holds the matrix last loaded. Diagonal inverts in
#   place and never reuses.
# - The matrix is remembered either as the pattern values a driver passed to
#   `try_factorize_pattern` or `try_factorize_pattern_hashed` (compared before
#   loading, so a hit also skips the load) or as the loaded storage
#   (`try_factorize_loaded`, compared after the load). Every factorization
#   forgets it first, and so does every change of the symbolic structure.
# - Every path stops hashing for a while after repeated misses
#   (`reuse_hashing`). A model whose matrix changes every time then does the
#   work it did before reuse existed: the transient drivers, which fold the
#   hash into forming K_eff, form it without the hash.

comptime _REUSE_NONE: Int = 0
comptime _REUSE_PATTERN: Int = 1
comptime _REUSE_LOADED: Int = 2

comptime HASH_WIDTH = simd_width_of[DType.float64]()
comptime _HASH_SEED: UInt64 = 1469598103934665603
comptime _HASH_PRIME: UInt64 = 1099511628211
comptime _HASH_LANE_STEP: UInt64 = 7046029254386353131


@always_inline
def hash_lanes_start() -> SIMD[DType.uint64, HASH_WIDTH]:
    """Start a hash of float64 values fed `HASH_WIDTH` at a time.

    Feed whole groups with `hash_lanes_add`, then `hash_lanes_finish`, then
    any remaining values one by one with `hash_add`. `hash_values` does the
    same over a list, so both give the same hash for the same values.
    """
    var lanes = SIMD[DType.uint64, HASH_WIDTH](_HASH_SEED)
    comptime for lane in range(HASH_WIDTH):
        lanes[lane] = _HASH_SEED + UInt64(lane) * _HASH_LANE_STEP
    return lanes


@always_inline
def hash_lanes_add(
    lanes: SIMD[DType.uint64, HASH_WIDTH], values: SIMD[DType.float64, HASH_WIDTH]
) -> SIMD[DType.uint64, HASH_WIDTH]:
    return (lanes ^ bitcast[DType.uint64, HASH_WIDTH](values)) * SIMD[DType.uint64, HASH_WIDTH](
        _HASH_PRIME
    )


@always_inline
def hash_lanes_finish(lanes: SIMD[DType.uint64, HASH_WIDTH], count: Int) -> UInt64:
    """Fold the lanes; `count` is the number of values in the whole list."""
    var hash = _HASH_SEED ^ UInt64(count)
    comptime for lane in range(HASH_WIDTH):
        hash = (hash ^ lanes[lane]) * _HASH_PRIME
    return hash


@always_inline
def hash_add(hash: UInt64, value: Float64) -> UInt64:
    return (hash ^ bitcast[DType.uint64, 1](value)) * _HASH_PRIME


def hash_values(values: List[Float64]) -> UInt64:
    """Hash the bit patterns of `values` (a filter for `_same_bits` only)."""
    var count = len(values)
    var data = values.unsafe_ptr()
    var lanes = hash_lanes_start()
    var i = 0
    while i + HASH_WIDTH <= count:
        lanes = hash_lanes_add(lanes, data.unsafe_load[width=HASH_WIDTH](i))
        i += HASH_WIDTH
    var hash = hash_lanes_finish(lanes, count)
    while i < count:
        hash = hash_add(hash, data[unsafe_offset=i])
        i += 1
    return hash


def _same_bits(a: List[Float64], b: List[Float64]) -> Bool:
    """True when both lists hold the same IEEE-754 bit patterns."""
    var count = len(a)
    if count != len(b):
        return False
    var left = a.unsafe_ptr()
    var right = b.unsafe_ptr()
    var i = 0
    while i + HASH_WIDTH <= count:
        var lhs = bitcast[DType.uint64, HASH_WIDTH](left.unsafe_load[width=HASH_WIDTH](i))
        var rhs = bitcast[DType.uint64, HASH_WIDTH](right.unsafe_load[width=HASH_WIDTH](i))
        if lhs.ne(rhs).reduce_or():
            return False
        i += HASH_WIDTH
    while i < count:
        if bitcast[DType.uint64, 1](left[unsafe_offset=i]) != bitcast[DType.uint64, 1](
            right[unsafe_offset=i]
        ):
            return False
        i += 1
    return True


def _copy_values(source: List[Float64], mut destination: List[Float64]):
    var count = len(source)
    if len(destination) != count:
        resize_huge(destination, count, 0.0)
    if count > 0:
        unsafe_memcpy(dest=destination.unsafe_ptr(), src=source.unsafe_ptr(), count=count)


struct _FactorReuse(Movable):
    """The matrix behind the backend's current factors (see "Factorization
    reuse" above), and the miss history that pauses hashing."""

    var enabled: Bool
    # _REUSE_NONE when the factors belong to no remembered matrix.
    var source: Int
    var hash: UInt64
    var values: List[Float64]
    # False while a large matrix keeps only its hash.
    var has_values: Bool
    var pivot_bits: UInt64
    var misses: Int
    var backoff: Int
    var countdown: Int
    var probing: Bool

    def __init__(out self):
        self.enabled = False
        self.source = _REUSE_NONE
        self.hash = 0
        self.values = []
        self.has_values = False
        self.pivot_bits = 0
        self.misses = 0
        self.backoff = 0
        self.countdown = 0
        self.probing = False

    def reset(mut self):
        """Forget the matrix and the miss history, for a new structure."""
        self.source = _REUSE_NONE
        self.has_values = False
        self.misses = 0
        self.backoff = 0
        self.countdown = 0
        self.probing = False

    def bypass(mut self) -> Bool:
        """True while hashing backs off. Counts the call."""
        if self.countdown == 0:
            return False
        self.countdown -= 1
        return True

    def note_hit(mut self):
        self.misses = 0
        self.backoff = 0
        self.probing = False

    def back_off_after_miss(mut self, compared: Bool) -> Bool:
        """Record a factorization of a hashed matrix. `compared` is True when
        a remembered matrix was there to compare with. Returns True when
        hashing backs off; the caller then remembers nothing."""
        if not compared:
            # The first factorization after a pause probes for repeats.
            self.probing = self.backoff > 0
            return False
        self.misses += 1
        if self.probing:
            self.backoff = min(
                max(2 * self.backoff, FACTOR_REUSE_BACKOFF_MIN), FACTOR_REUSE_BACKOFF_MAX
            )
        elif self.misses >= FACTOR_REUSE_MISS_LIMIT:
            self.backoff = FACTOR_REUSE_BACKOFF_MIN
        else:
            return False
        self.countdown = self.backoff
        self.probing = False
        return True

    def keep(mut self, source: Int, hash: UInt64, pivot_bits: UInt64, keep_values: Bool):
        """Remember the matrix just factored. With `keep_values` the caller
        then stores its values in `values`."""
        self.source = source
        self.hash = hash
        self.pivot_bits = pivot_bits
        self.has_values = keep_values


struct _SparseLU(Copyable, Movable):
    # L columns store original row numbers so a later pivot never moves
    # previously computed multipliers. U rows keep increasing column order.
    var lower_start: List[Int]
    var lower_row: List[Int]
    var lower_value: List[Float64]
    var upper_head: List[Int]
    var upper_tail: List[Int]
    var upper_next: List[Int]
    var upper_col: List[Int]
    var upper_value: List[Float64]
    var diagonal: List[Float64]
    var position: List[Int]
    var row_at: List[Int]
    var acc: List[Float64]
    var epoch: List[Int]
    var first_elimination: List[Int]
    var touched: List[Int]
    var state: Int
    var active: Bool
    var factor_nnz: Int

    def __init__(out self):
        self.factor_nnz = 0
        self.lower_start = []
        self.lower_row = []
        self.lower_value = []
        self.upper_head = []
        self.upper_tail = []
        self.upper_next = []
        self.upper_col = []
        self.upper_value = []
        self.diagonal = []
        self.position = []
        self.row_at = []
        self.acc = []
        self.epoch = []
        self.first_elimination = []
        self.touched = []
        self.state = 0
        self.active = False

    def analyze(mut self, n: Int, nnz: Int):
        self.state = -1
        # Leave very large patterns to the sparse fallback. Within this bound,
        # reserve enough for the dense triangle on small systems, or a bounded
        # fill allowance on large systems. Pivot-dependent fill can exceed the
        # allowance. Factorization then rejects the layout without growing it.
        if n > BOUNDED_LU_MAX_DOFS:
            return
        var triangle = n * (n - 1) // 2
        var capacity = min(
            triangle,
            min(BOUNDED_LU_MAX_ENTRIES, max(BOUNDED_LU_MIN_ENTRIES, BOUNDED_LU_FILL_FACTOR * nnz)),
        )
        self.lower_start.resize(n + 1, 0)
        resize_huge(self.lower_row, capacity, 0)
        resize_huge(self.lower_value, capacity, 0.0)
        self.upper_head.resize(n, -1)
        self.upper_tail.resize(n, -1)
        resize_huge(self.upper_next, capacity, -1)
        resize_huge(self.upper_col, capacity, 0)
        resize_huge(self.upper_value, capacity, 0.0)
        self.diagonal.resize(n, 0.0)
        self.position.resize(n, 0)
        self.row_at.resize(n, 0)
        self.acc.resize(n, 0.0)
        self.epoch.resize(n, -1)
        self.first_elimination.resize(n, n)
        self.touched.resize(n, 0)
        self.state = 1

    def factorize(
        mut self,
        col_start: List[Int],
        row_index: List[Int],
        values: List[Float64],
        order: List[Int],
        pivot_rows: Bool,
    ) -> Bool:
        # Left-looking LU with an accumulator and bounded factor storage.
        comptime drop_tol = 1.0e-14
        var n = len(order)
        var capacity = len(self.lower_row)
        var l_end = 0
        var u_end = 0
        self.lower_start[0] = 0
        for row in range(n):
            self.position[row] = row
            self.row_at[row] = row
            self.epoch[row] = -1
            self.first_elimination[row] = n
            self.upper_head[row] = -1
            self.upper_tail[row] = -1

        for k in range(n):
            var source = order[k]
            var touched_count = 0
            var first = k
            for p in range(col_start[source], col_start[source + 1]):
                var value = values[p]
                if value == 0.0:
                    continue
                var row = row_index[p]
                self.acc[row] = value
                self.epoch[row] = k
                self.touched[touched_count] = row
                touched_count += 1
                first = min(first, self.position[row])

            # Every L edge leads to a later pivot. Visit predecessors in their
            # original elimination order, even when several update one row.
            for col in range(first, k):
                var pivot = self.row_at[col]
                if self.epoch[pivot] != k:
                    continue
                var upper = self.acc[pivot]
                if upper == 0.0 or (abs(upper) <= drop_tol and self.first_elimination[pivot] < col):
                    continue
                if u_end == capacity:
                    return False
                var tail = self.upper_tail[col]
                if tail < 0:
                    self.upper_head[col] = u_end
                else:
                    self.upper_next[tail] = u_end
                self.upper_tail[col] = u_end
                self.upper_next[u_end] = -1
                self.upper_col[u_end] = k
                self.upper_value[u_end] = upper
                u_end += 1
                for p in range(self.lower_start[col], self.lower_start[col + 1]):
                    var row = self.lower_row[p]
                    var update = self.lower_value[p] * upper
                    var value = -update
                    if self.epoch[row] != k:
                        self.epoch[row] = k
                        self.touched[touched_count] = row
                        touched_count += 1
                    else:
                        var previous = self.acc[row]
                        # The old row merge dropped tiny untouched entries
                        # during the first elimination of each row.
                        if abs(previous) > drop_tol or self.first_elimination[row] >= col:
                            value = previous - update
                    self.acc[row] = value if abs(value) > drop_tol else 0.0

            var best_row = self.row_at[k]
            var best_pos = k
            var best_abs = 0.0
            if self.epoch[best_row] == k:
                best_abs = abs(self.acc[best_row])
            if pivot_rows:
                for t in range(touched_count):
                    var row = self.touched[t]
                    var pos = self.position[row]
                    if pos < k:
                        continue
                    var magnitude = abs(self.acc[row])
                    if magnitude > best_abs or (magnitude == best_abs and pos < best_pos):
                        best_abs = magnitude
                        best_row = row
                        best_pos = pos
            if not isfinite(best_abs) or best_abs <= drop_tol:
                return False

            var original = self.row_at[k]
            self.row_at[k] = best_row
            self.row_at[best_pos] = original
            self.position[best_row] = k
            self.position[original] = best_pos
            var diagonal = self.acc[best_row]
            self.diagonal[k] = diagonal
            for t in range(touched_count):
                var row = self.touched[t]
                if self.position[row] <= k:
                    continue
                var value = self.acc[row]
                if value == 0.0 or (abs(value) <= drop_tol and self.first_elimination[row] < k):
                    continue
                if l_end == capacity:
                    return False
                self.lower_row[l_end] = row
                self.lower_value[l_end] = value / diagonal
                self.first_elimination[row] = min(self.first_elimination[row], k)
                l_end += 1
            self.lower_start[k + 1] = l_end
        self.factor_nnz = l_end + u_end + n
        return True

    def solve(
        self,
        order: List[Int],
        rhs: List[Float64],
        mut work: List[Float64],
        mut result: List[Float64],
    ):
        var n = len(order)
        for row in range(n):
            work[row] = rhs[row]
        for k in range(n):
            var value = work[self.row_at[k]]
            for p in range(self.lower_start[k], self.lower_start[k + 1]):
                work[self.lower_row[p]] -= self.lower_value[p] * value
        for k in range(n - 1, -1, -1):
            var value = work[self.row_at[k]]
            var p = self.upper_head[k]
            while p >= 0:
                value -= self.upper_value[p] * result[order[self.upper_col[p]]]
                p = self.upper_next[p]
            result[order[k]] = value / self.diagonal[k]


struct LinearSolverBackend(ElementMatrixSink, Movable):
    var system_tag: Int
    var gpu_required: Bool
    var free_count: Int
    var initialized: Bool
    var factorized: Bool
    var superlu_prefer_symmetric: Bool
    var superlu_enable_pivot: Bool
    var superlu_np_row: Int
    var superlu_np_col: Int
    var superlu_perm_spec: Int
    var use_superlu: Bool
    var superlu: SuperLUFactors
    var use_rocking_umfpack: Bool
    var rocking_umfpack: RockingUMFPACK
    var umfpack_factor_once: Bool
    var umfpack_print_time: Bool
    var umfpack_lvalue_fact: Int
    var sparse_sym_ordering: Int
    var lu_matrix: List[List[Float64]]
    var chol_matrix: List[List[Float64]]
    var dense_matrix_flat: List[Float64]
    var dense_factors_flat: List[Float64]
    var lu_pivots: List[Int]
    var lapack_rhs_unchanged: Bool
    var dense_failed_pivot: Int
    var dense_netlib_lu: Bool
    # Scratch for the solves. The pivoted BandGeneral elimination also keeps
    # the current column here; every solve writes an entry before it reads it.
    var solve_work: List[Float64]
    var sparse_symbolic_ready: Bool
    var sparse_col_start: List[Int]
    var sparse_row_indices: List[Int]
    var sparse_values: List[Float64]
    var sparse_col_permutation: List[Int]
    var sparse_rhs_work: List[Float64]
    var sparse_solution_work: List[Float64]
    var sparse_factor_row_start: List[Int]
    var sparse_factor_col_indices: List[Int]
    var sparse_factor_values: List[Float64]
    var sparse_factor_diag_indices: List[Int]
    var sparse_row_permutation: List[Int]
    var generic_copies: List[Tuple[Int, Int]]
    var copy_offsets: List[Int]
    var band_general_half_bandwidth: Int
    var band_general_values: List[Float64]
    var use_band_lapack: Bool
    var band_lapack: BandLAPACK
    var band_general_dense_fallback: Bool
    # Banded LU with partial pivoting (used when the no-pivot band LU would
    # need a row interchange): the eliminated rows in the layout of
    # `_band_lu_layout`, the step-k multipliers, and the pivot rows.
    var band_general_pivoted: Bool
    # Set when the last factorization needed a row interchange. The next one
    # then starts with partial pivoting instead of retrying without it.
    var band_general_expect_pivot: Bool
    var band_lu_values: List[Float64]
    var band_lu_lower: List[Float64]
    var band_lu_pivots: List[Int]
    var band_spd_half_bandwidth: Int
    var band_spd_values: List[Float64]
    var band_spd_factors: List[Float64]
    # Sparse LDL^T for SparseSYM, and for SuperLU/UmfPack when the loaded matrix
    # is numerically symmetric. state: 0 = not analyzed, 1 = ready, -1 = unusable
    # for the current symbolic structure.
    var sparse_ldlt: SparseLDLT
    var sparse_ldlt_state: Int
    var sparse_ldlt_active: Bool
    var sparse_ldlt_col_start: List[Int]
    var sparse_ldlt_rows: List[Int]
    var sparse_ldlt_source: List[Int]
    var sparse_ldlt_mirror: List[Int]
    var sparse_ldlt_values: List[Float64]
    var profile_symbolic_ready: Bool
    var profile_col_start: List[Int]
    var profile_first_row: List[Int]
    var profile_next_column: List[Int]
    var profile_values: List[Float64]
    var profile_factors: List[Float64]
    var profile_uses_ldlt: Bool
    var diagonal: List[Float64]
    var diagonal_tolerance_checked: Bool
    var diagonal_lumped: Bool
    var profile_single_precision: Bool
    var profile_single_values: List[Float32]
    var profile_single_inverse_diagonal: List[Float32]
    var profile_inverse_diagonal: List[Float64]
    # Pattern-driven loading (see initialize_symbolic_from_pattern): storage
    # index of every pattern slot (-1 for upper-triangle slots of symmetric
    # storage) and the transpose slot used for symmetry checks.
    var pattern_nnz: Int
    var pattern_slot_map: List[Int]
    var pattern_transpose: List[Int]
    var symmetric_tangents: Bool
    var pattern_symmetry_verified: Bool
    var sparse_lu: List[_SparseLU]
    # Unpivoted BandGeneral factors in the layout of `band_general_values`.
    var band_general_factors: List[Float64]
    var reuse: _FactorReuse
    var stats: LinearSolverStats

    @inline(.never)
    def __deinit__(deinit self):
        # Share solver workspace cleanup across the analysis drivers.
        pass

    def __init__(out self):
        self.system_tag = AnalysisSystemTag.Unknown
        self.gpu_required = False
        self.free_count = 0
        self.initialized = False
        self.factorized = False
        self.superlu_prefer_symmetric = False
        self.superlu_enable_pivot = False
        self.superlu_np_row = -1
        self.superlu_np_col = -1
        self.superlu_perm_spec = -1
        self.use_superlu = False
        self.superlu = SuperLUFactors()
        self.use_rocking_umfpack = False
        self.rocking_umfpack = RockingUMFPACK()
        self.umfpack_factor_once = False
        self.umfpack_print_time = False
        self.umfpack_lvalue_fact = -1
        self.sparse_sym_ordering = 0
        self.lu_matrix = []
        self.chol_matrix = []
        self.dense_matrix_flat = []
        self.dense_factors_flat = []
        self.lu_pivots = []
        self.lapack_rhs_unchanged = False
        self.dense_failed_pivot = -1
        self.dense_netlib_lu = False
        self.solve_work = []
        self.sparse_symbolic_ready = False
        self.sparse_col_start = []
        self.sparse_row_indices = []
        self.sparse_values = []
        self.sparse_col_permutation = []
        self.sparse_rhs_work = []
        self.sparse_solution_work = []
        self.sparse_factor_row_start = []
        self.sparse_factor_col_indices = []
        self.sparse_factor_values = []
        self.sparse_factor_diag_indices = []
        self.sparse_row_permutation = []
        self.generic_copies = []
        self.copy_offsets = []
        self.band_general_half_bandwidth = 0
        self.band_general_values = []
        self.use_band_lapack = False
        self.band_lapack = BandLAPACK()
        self.band_general_dense_fallback = False
        self.band_general_pivoted = False
        self.band_general_expect_pivot = False
        self.band_lu_values = []
        self.band_lu_lower = []
        self.band_lu_pivots = []
        self.band_spd_half_bandwidth = 0
        self.band_spd_values = []
        self.band_spd_factors = []
        self.sparse_ldlt = SparseLDLT(solver_thread_count())
        self.sparse_ldlt_state = 0
        self.sparse_ldlt_active = False
        self.sparse_ldlt_col_start = []
        self.sparse_ldlt_rows = []
        self.sparse_ldlt_source = []
        self.sparse_ldlt_mirror = []
        self.sparse_ldlt_values = []
        self.profile_symbolic_ready = False
        self.profile_col_start = []
        self.profile_first_row = []
        self.profile_next_column = []
        self.profile_values = []
        self.profile_factors = []
        self.profile_uses_ldlt = False
        self.diagonal = []
        self.diagonal_tolerance_checked = True
        self.diagonal_lumped = False
        self.profile_single_precision = False
        self.profile_single_values = []
        self.profile_single_inverse_diagonal = []
        self.profile_inverse_diagonal = []
        self.pattern_nnz = -1
        self.pattern_slot_map = []
        self.pattern_transpose = []
        self.symmetric_tangents = False
        self.pattern_symmetry_verified = False
        self.sparse_lu = []
        self.band_general_factors = []
        self.reuse = _FactorReuse()
        self.stats = LinearSolverStats()

    def configure_copies(mut self, pairs: List[Tuple[Int, Int]], offsets: List[Int]):
        self.generic_copies = pairs.copy()
        self.copy_offsets = offsets.copy() if len(pairs) != 0 else List[Int]()

    def zero_matrix(mut self):
        zero_loaded_matrix(self)

    def add_element_matrix(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        k_elem: List[List[Float64]],
    ):
        add_element_matrix_from_pool(self, elem_free_pool, free_offset, dof_count, k_elem)
        for i in range(len(self.generic_copies)):
            var pair = self.generic_copies[i]
            if pair[0] == elem_index:
                add_element_matrix_from_pool(
                    self, elem_free_pool, self.copy_offsets[pair[1]], dof_count, k_elem
                )

    def add_element_matrix_flat(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        k_flat: List[Float64],
        k_offset: Int = 0,
    ):
        add_element_matrix_flat_from_pool(
            self, elem_free_pool, free_offset, dof_count, k_flat, k_offset=k_offset
        )
        for i in range(len(self.generic_copies)):
            var pair = self.generic_copies[i]
            if pair[0] == elem_index:
                add_element_matrix_flat_from_pool(
                    self,
                    elem_free_pool,
                    self.copy_offsets[pair[1]],
                    dof_count,
                    k_flat,
                    k_offset=k_offset,
                )

    def add_element_matrix_borrowed(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        matrix: Pointer[Float64, _],
        matrix_size: Int,
    ):
        _add_element_matrix_borrowed_from_pool(
            self, elem_free_pool, free_offset, dof_count, matrix, matrix_size, 1.0
        )
        for i in range(len(self.generic_copies)):
            var pair = self.generic_copies[i]
            if pair[0] == elem_index:
                _add_element_matrix_borrowed_from_pool(
                    self,
                    elem_free_pool,
                    self.copy_offsets[pair[1]],
                    dof_count,
                    matrix,
                    matrix_size,
                    1.0,
                )

    def accepts_element_matrices(self) -> Bool:
        return True


@always_inline
def _entries_asymmetric(
    lower: Float64, upper: Float64, diag_row: Float64, diag_col: Float64
) -> Bool:
    """True when two mirrored entries differ by more than roundoff.

    The tolerance scales with the entries and their diagonals: stiffness terms
    are routinely 1e9 or larger, where an absolute test rejects ordinary
    floating-point asymmetry from element transformations.
    """
    var scale = max(max(abs(lower), abs(upper)), max(abs(diag_row), abs(diag_col)))
    return abs(lower - upper) > 1.0e-10 + 1.0e-9 * scale


def _reset_sparse_factors(mut backend: LinearSolverBackend):
    backend.sparse_ldlt_state = 0
    backend.sparse_ldlt_active = False
    backend.sparse_lu.clear()
    backend.reuse.reset()
    backend.pattern_symmetry_verified = False


def _ensure_square_storage(mut mat: List[List[Float64]], n: Int):
    if len(mat) != n:
        mat.clear()
        for _ in range(n):
            var row: List[Float64] = []
            row.resize(n, 0.0)
            mat.append(row^)
        return
    for i in range(n):
        if len(mat[i]) != n:
            mat[i].resize(n, 0.0)


def _zero_square_storage(mut mat: List[List[Float64]], n: Int):
    _ensure_square_storage(mat, n)
    for i in range(n):
        for j in range(n):
            mat[i][j] = 0.0


def _ensure_vector_storage(mut vec: List[Float64], n: Int):
    if len(vec) != n:
        vec.resize(n, 0.0)


def _dense_flat_index(n: Int, row: Int, col: Int) -> Int:
    return row * n + col


def _ensure_dense_flat_storage(mut values: List[Float64], n: Int):
    var size = n * n
    if len(values) != size:
        resize_huge(values, size, 0.0)


def _zero_dense_flat_storage(mut values: List[Float64], n: Int):
    _ensure_dense_flat_storage(values, n)
    for i in range(n * n):
        values[i] = 0.0


def _load_dense_flat_from_square_matrix(mut values: List[Float64], A: List[List[Float64]], n: Int):
    _ensure_dense_flat_storage(values, n)
    for row in range(n):
        for col in range(n):
            values[_dense_flat_index(n, row, col)] = A[row][col]


def _load_dense_flat_from_full_matrix(
    mut values: List[Float64], K_full: List[List[Float64]], free: List[Int], n: Int
):
    _ensure_dense_flat_storage(values, n)
    for row in range(n):
        var src_row = free[row]
        for col in range(n):
            values[_dense_flat_index(n, row, col)] = K_full[src_row][free[col]]


def _swap_dense_flat_rows(mut values: List[Float64], n: Int, first: Int, second: Int):
    if first == second:
        return
    var first_base = first * n
    var second_base = second * n
    for col in range(n):
        var slot_first = first_base + col
        var slot_second = second_base + col
        var tmp = values[slot_first]
        values[slot_first] = values[slot_second]
        values[slot_second] = tmp


def _validate_square_matrix_shape(A: List[List[Float64]], n: Int):
    if len(A) != n:
        abort("linear solver backend matrix row count mismatch")
    for i in range(n):
        if len(A[i]) != n:
            abort("linear solver backend matrix column count mismatch")


def _try_factorize_dense_unsymmetric_loaded(
    mut backend: LinearSolverBackend, minimum_pivot: Float64 = 1.0e-14
) -> Bool:
    backend.dense_failed_pivot = -1
    var n = backend.free_count
    _copy_values(backend.dense_matrix_flat, backend.dense_factors_flat)
    ref factors = backend.dense_factors_flat
    if len(backend.lu_pivots) != n:
        backend.lu_pivots.resize(n, 0)
    for i in range(n):
        backend.lu_pivots[i] = i

    for col in range(n):
        var pivot_row = col
        var pivot_abs = abs(factors[_dense_flat_index(n, col, col)])
        for row in range(col + 1, n):
            var candidate = abs(factors[_dense_flat_index(n, row, col)])
            if candidate > pivot_abs:
                pivot_abs = candidate
                pivot_row = row
        if pivot_abs <= minimum_pivot:
            backend.dense_failed_pivot = col
            return False
        if pivot_row != col:
            _swap_dense_flat_rows(factors, n, col, pivot_row)
            var pivot_tmp = backend.lu_pivots[col]
            backend.lu_pivots[col] = backend.lu_pivots[pivot_row]
            backend.lu_pivots[pivot_row] = pivot_tmp
        var diag = factors[_dense_flat_index(n, col, col)]
        if abs(diag) <= minimum_pivot:
            backend.dense_failed_pivot = col
            return False
        # The reference DGETF2 scales the pivot column by one reciprocal.
        var inverse_pivot = 1.0 / diag if backend.dense_netlib_lu else 0.0
        for row in range(col + 1, n):
            var row_col_slot = _dense_flat_index(n, row, col)
            var factor = (
                factors[row_col_slot]
                * inverse_pivot if backend.dense_netlib_lu else factors[row_col_slot]
                / diag
            )
            factors[row_col_slot] = factor
            if factor == 0.0:
                continue
            for rhs_col in range(col + 1, n):
                var row_slot = _dense_flat_index(n, row, rhs_col)
                var pivot_slot = _dense_flat_index(n, col, rhs_col)
                factors[row_slot] -= factor * factors[pivot_slot]
    return True


def _solve_dense_unsymmetric(
    mut backend: LinearSolverBackend, rhs: List[Float64], mut solution_out: List[Float64]
):
    var n = backend.free_count
    if len(solution_out) != n:
        solution_out.resize(n, 0.0)
    if backend.dense_netlib_lu:
        _solve_dense_netlib_lu(backend, rhs, solution_out)
        return
    ref factors = backend.dense_factors_flat
    for i in range(n):
        var s = rhs[backend.lu_pivots[i]]
        for j in range(i):
            s -= factors[_dense_flat_index(n, i, j)] * backend.solve_work[j]
        backend.solve_work[i] = s

    for i in range(n - 1, -1, -1):
        var s = backend.solve_work[i]
        for j in range(i + 1, n):
            s -= factors[_dense_flat_index(n, i, j)] * solution_out[j]
        solution_out[i] = s / factors[_dense_flat_index(n, i, i)]


def _solve_dense_netlib_lu(
    backend: LinearSolverBackend, rhs: List[Float64], mut solution_out: List[Float64]
):
    var n = backend.free_count
    ref factors = backend.dense_factors_flat
    for row in range(n):
        solution_out[row] = rhs[backend.lu_pivots[row]]
    # DGETRS applies each column to every remaining row in DTRSM.
    for col in range(n):
        var value = solution_out[col]
        if value != 0.0:
            for row in range(col + 1, n):
                solution_out[row] -= value * factors[_dense_flat_index(n, row, col)]
    for col in range(n - 1, -1, -1):
        if solution_out[col] != 0.0:
            var value = solution_out[col] / factors[_dense_flat_index(n, col, col)]
            solution_out[col] = value
            for row in range(col):
                solution_out[row] -= value * factors[_dense_flat_index(n, row, col)]


def _solve_spd(
    mut backend: LinearSolverBackend, rhs: List[Float64], mut solution_out: List[Float64]
):
    var n = backend.free_count
    if len(solution_out) != n:
        solution_out.resize(n, 0.0)
    for i in range(n):
        var sum = rhs[i]
        for j in range(i):
            sum -= backend.chol_matrix[i][j] * backend.solve_work[j]
        var diag = backend.chol_matrix[i][i]
        if diag == 0.0:
            abort("singular cholesky factor")
        backend.solve_work[i] = sum / diag

    for i in range(n - 1, -1, -1):
        var sum = backend.solve_work[i]
        for j in range(i + 1, n):
            sum -= backend.chol_matrix[j][i] * solution_out[j]
        var diag = backend.chol_matrix[i][i]
        if diag == 0.0:
            abort("singular cholesky factor")
        solution_out[i] = sum / diag


def _symmetric_entry(row: Int, col: Int, A: List[List[Float64]]) -> Float64:
    var lower = A[row][col]
    var upper = A[col][row]
    if abs(lower - upper) > 1.0e-10:
        abort("matrix is not symmetric")
    return lower


def _append_unique_int(mut values: List[Int], candidate: Int):
    for i in range(len(values)):
        if values[i] == candidate:
            return
    values.append(candidate)


def _insert_sorted_unique_int(mut values: List[Int], candidate: Int):
    for i in range(len(values)):
        if values[i] == candidate:
            return
        if values[i] > candidate:
            var out: List[Int] = []
            out.resize(len(values) + 1, 0)
            for j in range(i):
                out[j] = values[j]
            out[i] = candidate
            for j in range(i, len(values)):
                out[j + 1] = values[j]
            values = out^
            return
    values.append(candidate)


def _identity_permutation(n: Int) -> List[Int]:
    var out: List[Int] = []
    out.resize(n, 0)
    for i in range(n):
        out[i] = i
    return out^


def _is_valid_permutation(perm: List[Int], n: Int) -> Bool:
    if len(perm) != n:
        return False
    var seen: List[Bool] = []
    seen.resize(n, False)
    for i in range(n):
        var value = perm[i]
        if value < 0 or value >= n:
            return False
        if seen[value]:
            return False
        seen[value] = True
    return True


def _sparse_entry_is_structural(row: Int, col: Int, value: Float64) -> Bool:
    if row == col:
        return True
    return value != 0.0


def _sparse_symmetric_entry_is_structural(
    row: Int, col: Int, lower_value: Float64, upper_value: Float64
) -> Bool:
    if row == col:
        return True
    return lower_value != 0.0 or upper_value != 0.0


def _detect_general_band_half_width(A: List[List[Float64]]) -> Int:
    var n = len(A)
    var max_bw = 0
    for row in range(n):
        for col in range(n):
            if not _sparse_entry_is_structural(row, col, A[row][col]):
                continue
            var diff = row - col
            if diff < 0:
                diff = -diff
            if diff > max_bw:
                max_bw = diff
    return max_bw


def _detect_symmetric_band_half_width(A: List[List[Float64]]) -> Int:
    var n = len(A)
    var max_bw = 0
    for row in range(n):
        for col in range(row + 1):
            if not _sparse_symmetric_entry_is_structural(row, col, A[row][col], A[col][row]):
                continue
            var diff = row - col
            if diff > max_bw:
                max_bw = diff
    return max_bw


def _ensure_banded_general_storage(mut backend: LinearSolverBackend, n: Int, half_bw: Int):
    var width = half_bw * 2 + 1
    var size = n * width
    if len(backend.band_general_values) != size:
        resize_huge(backend.band_general_values, size, 0.0)
        backend.reuse.reset()
        backend.pattern_symmetry_verified = False
    if len(backend.band_general_factors) != size:
        resize_huge(backend.band_general_factors, size, 0.0)
    var pivot_size = n * _band_lu_layout(n, half_bw).width
    if len(backend.band_lu_values) != pivot_size:
        resize_huge(backend.band_lu_values, pivot_size, 0.0)
    if len(backend.band_lu_lower) != n * half_bw:
        resize_huge(backend.band_lu_lower, n * half_bw, 0.0)
    if len(backend.band_lu_pivots) != n:
        backend.band_lu_pivots.resize(n, 0)


def _ensure_banded_spd_storage(mut backend: LinearSolverBackend, n: Int, half_bw: Int):
    var width = half_bw + 1
    var size = n * width
    if len(backend.band_spd_values) != size:
        resize_huge(backend.band_spd_values, size, 0.0)
        backend.reuse.reset()
        backend.pattern_symmetry_verified = False


def _band_general_slot(half_bw: Int, row: Int, col: Int) -> Int:
    var offset = col - row + half_bw
    if offset < 0 or offset > half_bw * 2:
        return -1
    return row * (half_bw * 2 + 1) + offset


def _band_spd_slot(half_bw: Int, row: Int, col: Int) -> Int:
    if col > row:
        return -1
    var offset = row - col
    if offset < 0 or offset > half_bw:
        return -1
    return row * (half_bw + 1) + offset


def _zero_banded_general_storage(mut backend: LinearSolverBackend):
    for i in range(len(backend.band_general_values)):
        backend.band_general_values[i] = 0.0


def _zero_banded_spd_storage(mut backend: LinearSolverBackend):
    for i in range(len(backend.band_spd_values)):
        backend.band_spd_values[i] = 0.0


def _add_profile_value(mut backend: LinearSolverBackend, index: Int, contribution: Float64):
    var value = backend.profile_values[index] + contribution
    backend.profile_values[index] = Float64(
        Float32(value)
    ) if backend.profile_single_precision else value


def _zero_profile_storage(mut backend: LinearSolverBackend):
    for i in range(len(backend.profile_values)):
        backend.profile_values[i] = 0.0


def _zero_sparse_storage(mut backend: LinearSolverBackend):
    for i in range(len(backend.sparse_values)):
        backend.sparse_values[i] = 0.0


def _update_banded_general_values_from_dense(
    mut backend: LinearSolverBackend, A: List[List[Float64]]
):
    var n = len(A)
    var half_bw = backend.band_general_half_bandwidth
    _zero_banded_general_storage(backend)
    for i in range(n):
        var j0 = i - half_bw
        if j0 < 0:
            j0 = 0
        var j1 = i + half_bw
        if j1 > n - 1:
            j1 = n - 1
        for j in range(j0, j1 + 1):
            var slot = _band_general_slot(half_bw, i, j)
            backend.band_general_values[slot] = A[i][j]


def _update_banded_spd_values_from_dense(mut backend: LinearSolverBackend, A: List[List[Float64]]):
    var n = len(A)
    var half_bw = backend.band_spd_half_bandwidth
    _zero_banded_spd_storage(backend)
    for i in range(n):
        var j0 = i - half_bw
        if j0 < 0:
            j0 = 0
        for j in range(j0, i + 1):
            var slot = _band_spd_slot(half_bw, i, j)
            backend.band_spd_values[slot] = _symmetric_entry(i, j, A)


def _profile_first_row_for_col(A: List[List[Float64]], col: Int) -> Int:
    for row in range(col):
        if _sparse_symmetric_entry_is_structural(col, row, A[col][row], A[row][col]):
            return row
    return col


def _prepare_profile_back_substitution(mut backend: LinearSolverBackend):
    var n = len(backend.profile_first_row)
    var suffix_first = n
    var scanned = 0
    # A suffix scan visits column c at row r < c whenever some column at
    # or after c reaches row r. Count those visits without scanning the rows.
    for col in range(n - 1, -1, -1):
        suffix_first = min(suffix_first, backend.profile_first_row[col])
        scanned += col - suffix_first
    var stored = backend.profile_col_start[n] - n
    # Keep the contiguous scan when most of its visits reach stored entries.
    backend.profile_next_column.resize(n if scanned - stored > stored else 0, n)


def _build_profile_symbolic(mut backend: LinearSolverBackend, A: List[List[Float64]]):
    var n = len(A)
    backend.profile_col_start.resize(n + 1, 0)
    backend.profile_first_row.resize(n, 0)
    backend.profile_col_start[0] = 0
    for col in range(n):
        var first_row = _profile_first_row_for_col(A, col)
        backend.profile_first_row[col] = first_row
        backend.profile_col_start[col + 1] = backend.profile_col_start[col] + (col - first_row + 1)
    backend.profile_values.resize(backend.profile_col_start[n], 0.0)
    _prepare_profile_back_substitution(backend)
    backend.profile_symbolic_ready = True
    backend.reuse.reset()
    backend.pattern_symmetry_verified = False


def _dense_matches_profile_pattern(
    A: List[List[Float64]], col_start: List[Int], first_row: List[Int]
) -> Bool:
    var n = len(A)
    if len(first_row) != n:
        return False
    if len(col_start) != n + 1:
        return False
    if col_start[0] != 0:
        return False
    for col in range(n):
        var expected_first = _profile_first_row_for_col(A, col)
        if first_row[col] != expected_first:
            return False
        var expected_next = col_start[col] + (col - expected_first + 1)
        if col_start[col + 1] != expected_next:
            return False
    return True


def _ensure_profile_symbolic(mut backend: LinearSolverBackend, A: List[List[Float64]]):
    var needs_symbolic = not backend.profile_symbolic_ready
    if not needs_symbolic:
        needs_symbolic = not _dense_matches_profile_pattern(
            A, backend.profile_col_start, backend.profile_first_row
        )
    if needs_symbolic:
        _build_profile_symbolic(backend, A)


def _profile_value_index(col_start: List[Int], first_row: List[Int], col: Int, row: Int) -> Int:
    if col < 0 or col >= len(first_row):
        abort("profile index out of range")
    var first = first_row[col]
    if row < first or row > col:
        abort("profile index out of range")
    return col_start[col] + (row - first)


def _update_profile_values_from_dense(mut backend: LinearSolverBackend, A: List[List[Float64]]):
    var n = len(A)
    if len(backend.profile_col_start) != n + 1:
        abort("profile symbolic layout mismatch")
    if len(backend.profile_first_row) != n:
        abort("profile symbolic layout mismatch")
    backend.profile_values.resize(backend.profile_col_start[n], 0.0)
    for col in range(n):
        var first = backend.profile_first_row[col]
        for row in range(first, col + 1):
            var idx = backend.profile_col_start[col] + (row - first)
            backend.profile_values[idx] = _symmetric_entry(col, row, A)


def _factorize_profile_spd_loaded(mut backend: LinearSolverBackend) -> Bool:
    if backend.profile_single_precision:
        backend.profile_single_values.resize(len(backend.profile_values), 0.0)
        for i in range(len(backend.profile_values)):
            backend.profile_single_values[i] = Float32(backend.profile_values[i])
        return factor_profile_ldlt(
            backend.profile_first_row,
            backend.profile_col_start,
            backend.profile_single_values,
            backend.profile_single_inverse_diagonal,
        )
    _copy_values(backend.profile_values, backend.profile_factors)
    if backend.profile_uses_ldlt:
        return factor_profile_ldlt(
            backend.profile_first_row,
            backend.profile_col_start,
            backend.profile_factors,
            backend.profile_inverse_diagonal,
        )
    var n = backend.free_count
    ref starts = backend.profile_col_start
    ref first_rows = backend.profile_first_row
    ref values = backend.profile_factors
    for col in range(n):
        var first_col = first_rows[col]
        var col_base = starts[col] - first_col
        for row in range(first_col, col):
            var first_row = first_rows[row]
            var row_base = starts[row] - first_row
            var sum = values[col_base + row]
            for k in range(max(first_col, first_row), row):
                sum -= values[col_base + k] * values[row_base + k]
            values[col_base + row] = sum

        var diagonal = col_base + col
        var pivot = values[diagonal]
        for row in range(first_col, col):
            var entry = col_base + row
            var previous_diagonal = starts[row] + row - first_rows[row]
            var scaled_entry = values[entry] / values[previous_diagonal]
            pivot -= scaled_entry * values[entry]
            values[entry] = scaled_entry
        # OpenSees' skyline solve uses unit triangular factors and a signed
        # diagonal. Only the leading pivot is required to be positive.
        if (col == 0 and pivot <= 0.0) or (col > 0 and abs(pivot) <= 1.0e-12):
            return False
        values[diagonal] = pivot
    return True


def static_determinant_sign(backend: LinearSolverBackend) -> Float64:
    # OpenSees' other supported static solvers inherit getDeterminant() = 1.
    if backend.system_tag != AnalysisSystemTag.ProfileSPD:
        return 1.0
    if backend.profile_single_precision:
        var inverse = Float32(1.0)
        for value in backend.profile_single_inverse_diagonal:
            inverse *= value
        return -1.0 if 1.0 / inverse < 0.0 else 1.0
    var inverse_determinant = 1.0
    for col in range(backend.free_count):
        var inverse_pivot: Float64
        if backend.profile_uses_ldlt:
            inverse_pivot = backend.profile_inverse_diagonal[col]
        else:
            inverse_pivot = 1.0 / backend.profile_factors[backend.profile_col_start[col + 1] - 1]
        inverse_determinant *= inverse_pivot
    return -1.0 if 1.0 / inverse_determinant < 0.0 else 1.0


def _solve_profile_spd(
    mut backend: LinearSolverBackend, rhs: List[Float64], mut solution_out: List[Float64]
):
    if backend.profile_single_precision:
        var single_rhs: List[Float32] = []
        for value in rhs:
            single_rhs.append(Float32(value))
        var single_solution: List[Float32] = []
        solve_profile_ldlt(
            backend.profile_first_row,
            backend.profile_col_start,
            backend.profile_single_values,
            backend.profile_single_inverse_diagonal,
            single_rhs,
            single_solution,
        )
        solution_out.resize(len(single_solution), 0.0)
        for i in range(len(single_solution)):
            solution_out[i] = Float64(single_solution[i])
        return
    if backend.profile_uses_ldlt:
        solve_profile_ldlt(
            backend.profile_first_row,
            backend.profile_col_start,
            backend.profile_factors,
            backend.profile_inverse_diagonal,
            rhs,
            solution_out,
        )
        return
    var n = backend.free_count
    if len(solution_out) != n:
        solution_out.resize(n, 0.0)
    _ensure_vector_storage(backend.solve_work, n)

    ref first_rows = backend.profile_first_row
    ref starts = backend.profile_col_start
    ref values = backend.profile_factors
    for row in range(n):
        var first = first_rows[row]
        var base = starts[row] - first
        var sum = rhs[row]
        for col in range(first, row):
            sum -= values[base + col] * backend.solve_work[col]
        backend.solve_work[row] = sum

    if len(backend.profile_next_column) != 0:
        ref next_column = backend.profile_next_column
        for row in range(n - 1, -1, -1):
            var diagonal = starts[row] + row - first_rows[row]
            var sum = backend.solve_work[row] / values[diagonal]
            # Prepend the newly reachable column to the previous row's list.
            # Remove expired columns permanently and subtract in column order.
            var previous = row
            var col = row + 1
            next_column[row] = col
            while col < n:
                var first = first_rows[col]
                var following = next_column[col]
                if first <= row:
                    sum -= values[starts[col] + row - first] * solution_out[col]
                    previous = col
                else:
                    next_column[previous] = following
                col = following
            solution_out[row] = sum
        return

    var column_end = n
    for row in range(n - 1, -1, -1):
        # A column that starts below this row cannot reach any earlier row.
        while column_end > row + 1 and first_rows[column_end - 1] > row:
            column_end -= 1
        var diagonal = starts[row] + row - first_rows[row]
        var sum = backend.solve_work[row] / values[diagonal]
        for col in range(row + 1, column_end):
            var first = first_rows[col]
            if first <= row:
                sum -= values[starts[col] + row - first] * solution_out[col]
        solution_out[row] = sum


def _copy_band_general_values_to_dense_flat(
    mut backend: LinearSolverBackend, band_values: List[Float64]
):
    var n = backend.free_count
    var half_bw = backend.band_general_half_bandwidth
    _zero_dense_flat_storage(backend.dense_matrix_flat, n)
    for row in range(n):
        var col0 = row - half_bw
        if col0 < 0:
            col0 = 0
        var col1 = row + half_bw
        if col1 > n - 1:
            col1 = n - 1
        for col in range(col0, col1 + 1):
            var slot = _band_general_slot(half_bw, row, col)
            if slot >= 0:
                backend.dense_matrix_flat[_dense_flat_index(n, row, col)] = band_values[slot]


def _try_factorize_band_general_loaded(mut backend: LinearSolverBackend) -> Bool:
    var n = backend.free_count
    var half_bw = backend.band_general_half_bandwidth
    var width = 2 * half_bw + 1
    var column_stride = width - 1
    var pivot_tol = 0.0
    if backend.band_general_expect_pivot:
        return _try_factorize_band_general_pivoted(backend, after_unpivoted=False)
    var values = backend.band_general_factors.unsafe_ptr()
    unsafe_memcpy(dest=values, src=backend.band_general_values.unsafe_ptr(), count=n * width)
    for k in range(n):
        var count = min(half_bw, n - 1 - k)
        var diag_slot = k * width + half_bw
        var pivot_row = k
        var pivot_abs = 0.0
        for offset in range(count + 1):
            var candidate_abs = abs(values[unsafe_offset=diag_slot + offset * column_stride])
            if candidate_abs > pivot_abs:
                pivot_abs = candidate_abs
                pivot_row = k + offset
        if pivot_abs <= pivot_tol:
            backend.dense_failed_pivot = k
            return False
        if pivot_row != k:
            backend.band_general_expect_pivot = True
            return _try_factorize_band_general_pivoted(backend, after_unpivoted=True)
        var diag = values[unsafe_offset=diag_slot]
        if abs(diag) <= pivot_tol:
            backend.dense_failed_pivot = k
            return False
        for offset in range(1, count + 1):
            var ik_slot = diag_slot + offset * column_stride
            var factor = values[unsafe_offset=ik_slot] / diag
            # The active matrix remains row-oriented. Slots left of
            # the current pivot have been eliminated and can store
            # the step's lower column contiguously for forward solve.
            values[unsafe_offset=k * width + offset - 1] = factor
            if factor != 0.0:
                _band_row_axpy(values, ik_slot + 1, diag_slot + 1, factor, count)
    # Upper columns also fit in the existing band storage. Work backward
    # so every destination row has already been read in its original layout.
    for row in range(n - 1, -1, -1):
        var diagonal = row * width + half_bw
        for offset in range(1, min(half_bw, n - 1 - row) + 1):
            var column = row + offset
            values[unsafe_offset=column * width + width - offset] = values[
                unsafe_offset=diagonal + offset
            ]
    backend.band_general_dense_fallback = False
    backend.band_general_pivoted = False
    return True


@always_inline
def _band_row_axpy(ptr: MutPointer[Float64, _], dst: Int, src: Int, factor: Float64, count: Int):
    """ptr[dst + j] -= factor * ptr[src + j] for j < count (non-overlapping rows)."""
    comptime width = simd_width_of[DType.float64]()

    def body[w: Int](j: Int) {imm}:
        var d = ptr.unsafe_load[width=w](dst + j)
        var s = ptr.unsafe_load[width=w](src + j)
        ptr.unsafe_store(dst + j, d - SIMD[DType.float64, w](factor) * s)

    vectorize[width](count, body)


@always_inline
def _vector_axpy_from(
    dst_ptr: MutPointer[Float64, _],
    dst: Int,
    src_ptr: MutPointer[Float64, _],
    src: Int,
    factor: Float64,
    count: Int,
):
    """dst_ptr[dst + j] -= src_ptr[src + j] * factor for j < count."""
    comptime width = simd_width_of[DType.float64]()

    def body[w: Int](j: Int) {imm}:
        var d = dst_ptr.unsafe_load[width=w](dst + j)
        var s = src_ptr.unsafe_load[width=w](src + j)
        dst_ptr.unsafe_store(dst + j, d - s * SIMD[DType.float64, w](factor))

    vectorize[width](count, body)


@always_inline
def _vector_dot(
    a_ptr: MutPointer[Float64, _], a: Int, b_ptr: MutPointer[Float64, _], b: Int, count: Int
) -> Float64:
    comptime width = FLOAT64_REDUCTION_WIDTH
    var acc = SIMD[DType.float64, width](0.0)
    var j = 0
    while j + width <= count:
        acc += a_ptr.unsafe_load[width=width](a + j) * b_ptr.unsafe_load[width=width](b + j)
        j += width
    var sum = acc.reduce_add()
    while j < count:
        sum += a_ptr[unsafe_offset=a + j] * b_ptr[unsafe_offset=b + j]
        j += 1
    return sum


@fieldwise_init
struct _BandLULayout(TrivialRegisterPassable):
    """Where the pivoted band LU keeps column j of row i: slot
    `i * stride + j + offset`, in rows of `width` slots."""

    var stride: Int
    var offset: Int
    var width: Int

    @always_inline
    def slot(self, row: Int, col: Int) -> Int:
        return row * self.stride + col + self.offset


@always_inline
def _band_lu_layout(n: Int, kl: Int) -> _BandLULayout:
    """Row layout of the pivoted band LU.

    Row i needs columns [i - kl, i + 2 * kl]: its band and the fill that row
    exchanges can bring. Band rows hold exactly those 3 * kl + 1 columns. When
    that is at least n, full rows of n columns are shorter: the Ex8 pushover
    matrix (n = 174, kl = 162) copies and clears 174 slots per row instead of
    487. Each layout keeps a row's columns contiguous, so the elimination and
    the solve only differ in `stride` and `offset`.
    """
    if 3 * kl + 1 >= n:
        return _BandLULayout(n, 0, n)
    return _BandLULayout(3 * kl, kl, 3 * kl + 1)


@always_inline
def _copy_band_rows_to_lu(
    dst: MutPointer[Float64, _], src: MutPointer[Float64, _], n: Int, kl: Int
):
    """Copy the band rows of `src` (column j of row i at
    i * (2 * kl + 1) + j - i + kl) into the LU rows of `dst`, and clear the
    fill columns (i + kl, i + 2 * kl]. The elimination and the solve read no
    other slot of row i, and no column outside the matrix."""
    var layout = _band_lu_layout(n, kl)
    var src_width = 2 * kl + 1
    for i in range(n):
        var first = max(0, i - kl)
        var last = min(n - 1, i + kl)
        unsafe_memcpy(
            dest=dst.unsafe_offset(layout.slot(i, first)),
            src=src.unsafe_offset(i * src_width + first - i + kl),
            count=last - first + 1,
        )
        for j in range(last + 1, min(n - 1, i + 2 * kl) + 1):
            dst[unsafe_offset=layout.slot(i, j)] = 0.0


@always_inline
def _first_max_abs(column: MutPointer[Float64, _], count: Int) -> Int:
    """Offset of the pivot in column[0 .. count), as a sequential scan that
    keeps only strictly larger magnitudes picks it (reference BLAS IDAMAX):
    the first entry of largest magnitude. A NaN is never picked, and a NaN at
    offset 0 stays the pivot, since nothing compares larger than it."""
    comptime width = simd_width_of[DType.float64]()
    var first = abs(column[unsafe_offset=0])
    # A lane takes a candidate only when the ordered compare is true, so the
    # lanes hold no NaN unless `first` is NaN, and then no lane changes.
    var lanes = SIMD[DType.float64, width](first)
    var j = 1
    while j + width <= count:
        var candidates = abs(column.unsafe_load[width=width](j))
        lanes = candidates.gt(lanes).select(candidates, lanes)
        j += width
    var best = lanes.reduce_max()
    while j < count:
        var candidate = abs(column[unsafe_offset=j])
        if candidate > best:
            best = candidate
        j += 1
    if not (best > first):
        return 0
    for i in range(1, count):
        if abs(column[unsafe_offset=i]) == best:
            return i
    return 0


@always_inline
def _divide_into(
    dst: MutPointer[Float64, _], src: MutPointer[Float64, _], divisor: Float64, count: Int
):
    """dst[j] = src[j] / divisor for j < count. Division is correctly rounded
    in every lane, so each quotient equals the scalar one."""
    comptime width = simd_width_of[DType.float64]()

    def body[w: Int](j: Int) {imm}:
        dst.unsafe_store(j, src.unsafe_load[width=w](j) / SIMD[DType.float64, w](divisor))

    vectorize[width](count, body)


def _try_factorize_band_general_pivoted(
    mut backend: LinearSolverBackend, after_unpivoted: Bool
) -> Bool:
    """Banded LU with partial pivoting (LAPACK dgbtrf scheme).

    Pivots and arithmetic match a dense LU with partial pivoting of the same
    matrix (rows outside the band are structurally zero), without dense storage.
    The matrix comes from `band_general_values`, which factorization never
    changes. `after_unpivoted` is True when the unpivoted elimination already
    ran and needed a row exchange.

    As in LAPACK `dgbtf2`, each update stops at the last column `ju` that a
    pivot row can reach. Columns beyond it are zero in the pivot row, so the
    result is the same as updating the full `2 * kl` columns. While no row has
    been exchanged, `ju` is `k + kl`, which is exactly the update of the
    unpivoted elimination. A factorization that ends without an exchange is
    therefore the unpivoted one, and it is stored and solved as such.

    Started without the unpivoted attempt (`after_unpivoted=False`), this run
    also fails where that attempt would have failed before its first exchange,
    so the result never depends on which path ran first.

    Each step copies column k into `solve_work`, which every solve refills
    before reading. The pivot search scans that copy with the rules of a
    scalar scan (`_first_max_abs`), and one vector division of it gives the
    multipliers, which go to `band_lu_lower` only: nothing reads the
    eliminated slots of the LU rows. So the pivots, multipliers and U are bit
    for bit those of the scalar elimination this replaced.
    """
    var n = backend.free_count
    var kl = backend.band_general_half_bandwidth
    var ku = kl
    var layout = _band_lu_layout(n, kl)
    var stride = layout.stride
    _copy_band_rows_to_lu(
        backend.band_lu_values.unsafe_ptr(), backend.band_general_values.unsafe_ptr(), n, kl
    )
    _ensure_vector_storage(backend.solve_work, n)
    var a = backend.band_lu_values.unsafe_ptr()
    var lower = backend.band_lu_lower.unsafe_ptr()
    var column = backend.solve_work.unsafe_ptr()
    var eps = 0.0
    var ju = 0
    var exchanged = False
    var unpivoted_search = not after_unpivoted
    for k in range(n):
        var count = min(kl, n - 1 - k) + 1
        var diag_slot = layout.slot(k, k)
        for t in range(count):
            column[unsafe_offset=t] = a[unsafe_offset=diag_slot + t * stride]
        var pivot_row = k + _first_max_abs(column, count)
        var pivot_abs = abs(column[unsafe_offset=pivot_row - k])
        if unpivoted_search and isnan(pivot_abs):
            # This search keeps a NaN diagonal as the pivot, as LAPACK's IDAMAX
            # does. The unpivoted search skips it: it fails when no other entry
            # of the column is nonzero, and otherwise hands over to this
            # elimination, which keeps the NaN pivot.
            var nonzero_below = False
            for t in range(1, count):
                if abs(column[unsafe_offset=t]) > 0.0:
                    nonzero_below = True
                    break
            if not nonzero_below:
                backend.dense_failed_pivot = k
                return False
            unpivoted_search = False
        if pivot_abs <= eps:
            backend.dense_failed_pivot = k
            return False
        var j_max = min(k + kl + ku, n - 1)
        ju = max(ju, min(pivot_row + ku, n - 1))
        backend.band_lu_pivots[k] = pivot_row
        if pivot_row != k:
            exchanged = True
            unpivoted_search = False
            var pivot_slot = layout.slot(pivot_row, k)
            for offset in range(j_max - k + 1):
                var tmp = a[unsafe_offset=diag_slot + offset]
                a[unsafe_offset=diag_slot + offset] = a[unsafe_offset=pivot_slot + offset]
                a[unsafe_offset=pivot_slot + offset] = tmp
            var pivot_entry = column[unsafe_offset=pivot_row - k]
            column[unsafe_offset=pivot_row - k] = column[unsafe_offset=0]
            column[unsafe_offset=0] = pivot_entry
        var diag = column[unsafe_offset=0]
        if abs(diag) <= eps:
            backend.dense_failed_pivot = k
            return False
        var multipliers = lower.unsafe_offset(k * kl)
        _divide_into(multipliers, column.unsafe_offset(1), diag, count - 1)
        for t in range(count - 1):
            var factor = multipliers[unsafe_offset=t]
            if factor == 0.0:
                continue
            # Row k + 1 + t from column k + 1 on, minus factor times row k.
            _band_row_axpy(a, diag_slot + (t + 1) * stride + 1, diag_slot + 1, factor, ju - k)
    backend.band_general_dense_fallback = False
    backend.band_general_expect_pivot = exchanged
    if exchanged:
        backend.band_general_pivoted = True
        return True
    _store_band_general_unpivoted_factor(backend)
    backend.band_general_pivoted = False
    return True


def _store_band_general_unpivoted_factor(mut backend: LinearSolverBackend):
    """Copy a pivoted factorization that made no row exchange into the
    unpivoted layout of `band_general_factors`: the step-k multipliers at the
    start of row k, and upper column j above its diagonal at the end of row j."""
    var n = backend.free_count
    var kl = backend.band_general_half_bandwidth
    var width = 2 * kl + 1
    var layout = _band_lu_layout(n, kl)
    var dst = backend.band_general_factors.unsafe_ptr()
    var lu = backend.band_lu_values.unsafe_ptr()
    var lower = backend.band_lu_lower.unsafe_ptr()
    for k in range(n):
        var count = min(kl, n - 1 - k)
        var diag = layout.slot(k, k)
        for offset in range(1, count + 1):
            dst[unsafe_offset=k * width + offset - 1] = lower[unsafe_offset=k * kl + offset - 1]
            dst[unsafe_offset=(k + offset) * width + width - offset] = lu[
                unsafe_offset=diag + offset
            ]
        dst[unsafe_offset=k * width + kl] = lu[unsafe_offset=diag]


def _solve_band_general_pivoted(
    mut backend: LinearSolverBackend, rhs: List[Float64], mut solution_out: List[Float64]
):
    var n = backend.free_count
    var kl = backend.band_general_half_bandwidth
    var ku = kl
    var layout = _band_lu_layout(n, kl)
    if len(solution_out) != n:
        solution_out.resize(n, 0.0)
    _ensure_vector_storage(backend.solve_work, n)
    for i in range(n):
        backend.solve_work[i] = rhs[i]
    for k in range(n):
        var p = backend.band_lu_pivots[k]
        if p != k:
            var tmp = backend.solve_work[k]
            backend.solve_work[k] = backend.solve_work[p]
            backend.solve_work[p] = tmp
        var yk = backend.solve_work[k]
        var i1 = k + kl
        if i1 > n - 1:
            i1 = n - 1
        if yk != 0.0 and i1 > k:
            _vector_axpy_from(
                backend.solve_work.unsafe_ptr(),
                k + 1,
                backend.band_lu_lower.unsafe_ptr(),
                k * kl,
                yk,
                i1 - k,
            )
    var lu_ptr = backend.band_lu_values.unsafe_ptr()
    var x_ptr = solution_out.unsafe_ptr()
    for i in range(n - 1, -1, -1):
        var j1 = i + kl + ku
        if j1 > n - 1:
            j1 = n - 1
        var diag = layout.slot(i, i)
        var sum = backend.solve_work[i] - _vector_dot(lu_ptr, diag + 1, x_ptr, i + 1, j1 - i)
        solution_out[i] = sum / backend.band_lu_values[diag]


def _factorize_band_spd_loaded(mut backend: LinearSolverBackend) -> Bool:
    var n = backend.free_count
    var half_bw = backend.band_spd_half_bandwidth
    var width = half_bw + 1
    _copy_values(backend.band_spd_values, backend.band_spd_factors)
    var values = backend.band_spd_factors.unsafe_ptr()
    for row in range(n):
        var first_col = max(0, row - half_bw)
        var row_diag = row * width
        for col in range(first_col, row):
            var col_diag = col * width
            var entry = row_diag + row - col
            var sum = values[unsafe_offset=entry]
            # Since col precedes row, the overlap begins at the first
            # stored column of row. Increasing k walks both rows backward.
            var row_end = row_diag + row - first_col
            var col_end = col_diag + col - first_col
            for k in range(col - first_col):
                sum -= values[unsafe_offset=row_end - k] * values[unsafe_offset=col_end - k]
            var diag = values[unsafe_offset=col_diag]
            if diag == 0.0:
                return False
            values[unsafe_offset=entry] = sum / diag

        var diag_sum = values[unsafe_offset=row_diag]
        for col in range(first_col, row):
            var value = values[unsafe_offset=row_diag + row - col]
            diag_sum -= value * value
        if not isfinite(diag_sum) or diag_sum <= 0.0:
            backend.dense_failed_pivot = row if isfinite(diag_sum) else -1
            return False
        values[unsafe_offset=row_diag] = sqrt(diag_sum)
    return True


def _solve_band_general(
    mut backend: LinearSolverBackend, rhs: List[Float64], mut solution_out: List[Float64]
):
    var n = backend.free_count
    var half_bw = backend.band_general_half_bandwidth
    if len(solution_out) != n:
        solution_out.resize(n, 0.0)
    for i in range(n):
        solution_out[i] = rhs[i]
    var band_width = 2 * half_bw + 1
    var values = backend.band_general_factors.unsafe_ptr()
    var x = solution_out.unsafe_ptr()

    for col in range(n):
        _vector_axpy_from(
            x, col + 1, values, col * band_width, x[unsafe_offset=col], min(half_bw, n - 1 - col)
        )

    # Visit upper columns from right to left, as reference BLAS DTBSV does.
    for col in range(n - 1, -1, -1):
        var row_base = col * band_width
        var diag = values[unsafe_offset=row_base + half_bw]
        if diag == 0.0:
            abort("singular band LU factor")
        var solution = x[unsafe_offset=col] / diag
        x[unsafe_offset=col] = solution
        var count = min(col, half_bw)
        _vector_axpy_from(x, col - count, values, row_base + band_width - count, solution, count)


def _solve_band_spd(
    mut backend: LinearSolverBackend, rhs: List[Float64], mut solution_out: List[Float64]
):
    var n = backend.free_count
    var half_bw = backend.band_spd_half_bandwidth
    if len(solution_out) != n:
        solution_out.resize(n, 0.0)

    var width = half_bw + 1
    var values = backend.band_spd_factors.unsafe_ptr()
    var x = solution_out.unsafe_ptr()
    for row in range(n):
        var first = max(0, row - half_bw)
        var diagonal = row * width
        var row_base = diagonal + row
        var sum = rhs[row]
        for col in range(first, row):
            sum -= values[unsafe_offset=row_base - col] * x[unsafe_offset=col]
        var diag = values[unsafe_offset=diagonal]
        if diag == 0.0:
            abort("singular band cholesky factor")
        x[unsafe_offset=row] = sum / diag

    for row in range(n - 1, -1, -1):
        var diagonal = row * width
        var result = x[unsafe_offset=row] / values[unsafe_offset=diagonal]
        x[unsafe_offset=row] = result
        for offset in range(1, min(row, half_bw) + 1):
            x[unsafe_offset=row - offset] -= values[unsafe_offset=diagonal + offset] * result


def _build_csc_pattern_from_dense(
    A: List[List[Float64]], mut col_start: List[Int], mut row_indices: List[Int]
):
    var n = len(A)
    col_start.resize(n + 1, 0)
    col_start[0] = 0
    for col in range(n):
        var count = 0
        for row in range(n):
            if _sparse_entry_is_structural(row, col, A[row][col]):
                count += 1
        col_start[col + 1] = col_start[col] + count

    var nnz = col_start[n]
    row_indices.resize(nnz, 0)
    var write_idx = 0
    for col in range(n):
        for row in range(n):
            if _sparse_entry_is_structural(row, col, A[row][col]):
                row_indices[write_idx] = row
                write_idx += 1


def _build_symmetric_csc_pattern_from_dense(
    A: List[List[Float64]], mut col_start: List[Int], mut row_indices: List[Int]
):
    var n = len(A)
    col_start.resize(n + 1, 0)
    col_start[0] = 0
    for col in range(n):
        var count = 0
        for row in range(col, n):
            if _sparse_symmetric_entry_is_structural(row, col, A[row][col], A[col][row]):
                count += 1
        col_start[col + 1] = col_start[col] + count

    var nnz = col_start[n]
    row_indices.resize(nnz, 0)
    var write_idx = 0
    for col in range(n):
        for row in range(col, n):
            if _sparse_symmetric_entry_is_structural(row, col, A[row][col], A[col][row]):
                row_indices[write_idx] = row
                write_idx += 1


def _dense_matches_csc_pattern(
    A: List[List[Float64]], col_start: List[Int], row_indices: List[Int]
) -> Bool:
    var n = len(A)
    if len(col_start) != n + 1:
        return False
    if len(row_indices) != col_start[n]:
        return False

    var read_idx = 0
    for col in range(n):
        if col_start[col] != read_idx:
            return False
        for row in range(n):
            if _sparse_entry_is_structural(row, col, A[row][col]):
                if read_idx >= len(row_indices):
                    return False
                if row_indices[read_idx] != row:
                    return False
                read_idx += 1
        if col_start[col + 1] != read_idx:
            return False
    return read_idx == len(row_indices)


def _dense_matches_symmetric_csc_pattern(
    A: List[List[Float64]], col_start: List[Int], row_indices: List[Int]
) -> Bool:
    var n = len(A)
    if len(col_start) != n + 1:
        return False
    if len(row_indices) != col_start[n]:
        return False

    var read_idx = 0
    for col in range(n):
        if col_start[col] != read_idx:
            return False
        for row in range(col, n):
            if _sparse_symmetric_entry_is_structural(row, col, A[row][col], A[col][row]):
                if read_idx >= len(row_indices):
                    return False
                if row_indices[read_idx] != row:
                    return False
                read_idx += 1
        if col_start[col + 1] != read_idx:
            return False
    return read_idx == len(row_indices)


def _build_symmetric_adjacency_from_csc(
    n: Int, col_start: List[Int], row_indices: List[Int]
) -> List[List[Int]]:
    var adjacency: List[List[Int]] = []
    for _ in range(n):
        var row: List[Int] = []
        adjacency.append(row^)

    for col in range(n):
        for idx in range(col_start[col], col_start[col + 1]):
            var row = row_indices[idx]
            if row == col:
                continue
            _append_unique_int(adjacency[col], row)
            _append_unique_int(adjacency[row], col)
    return adjacency^


def _build_superlu_column_permutation(
    backend: LinearSolverBackend, n: Int, col_start: List[Int], row_indices: List[Int]
) -> List[Int]:
    var perm_spec = backend.superlu_perm_spec
    if perm_spec < 0:
        perm_spec = 1
    if perm_spec == 0:
        return _identity_permutation(n)

    var adjacency = _build_symmetric_adjacency_from_csc(n, col_start, row_indices)
    if perm_spec == 2:
        var permutation = rcm_order(adjacency)
        if not _is_valid_permutation(permutation, n):
            return _identity_permutation(n)
        return permutation^
    if perm_spec == 1 or perm_spec == 3:
        if backend.superlu_prefer_symmetric:
            var permutation = min_degree_order(adjacency)
            if not _is_valid_permutation(permutation, n):
                return _identity_permutation(n)
            return permutation^
        var permutation = rcm_order(adjacency)
        if not _is_valid_permutation(permutation, n):
            return _identity_permutation(n)
        return permutation^

    var permutation = min_degree_order(adjacency)
    if not _is_valid_permutation(permutation, n):
        return _identity_permutation(n)
    return permutation^


def _build_umfpack_column_permutation(
    backend: LinearSolverBackend, n: Int, col_start: List[Int], row_indices: List[Int]
) -> List[Int]:
    var adjacency = _build_symmetric_adjacency_from_csc(n, col_start, row_indices)
    if backend.umfpack_lvalue_fact == 0:
        var permutation = rcm_order(adjacency)
        if not _is_valid_permutation(permutation, n):
            return _identity_permutation(n)
        return permutation^

    var permutation = min_degree_order(adjacency)
    if not _is_valid_permutation(permutation, n):
        return _identity_permutation(n)
    return permutation^


def _build_sparse_sym_column_permutation(
    backend: LinearSolverBackend, n: Int, col_start: List[Int], row_indices: List[Int]
) -> List[Int]:
    var ordering = backend.sparse_sym_ordering
    if ordering == 0:
        return _identity_permutation(n)

    var adjacency = _build_symmetric_adjacency_from_csc(n, col_start, row_indices)
    if ordering == 1:
        var permutation = min_degree_order(adjacency)
        if not _is_valid_permutation(permutation, n):
            return _identity_permutation(n)
        return permutation^
    if ordering == 2 or ordering == 3:
        # Ordering `2` maps to provisional nested dissection via RCM.
        var permutation = rcm_order(adjacency)
        if not _is_valid_permutation(permutation, n):
            return _identity_permutation(n)
        return permutation^
    return _identity_permutation(n)


def _ensure_sparse_col_permutation(mut backend: LinearSolverBackend):
    """Build the fill-reducing column order for the elimination fallback.

    Deferred to first use: the LDL^T path has its own ordering, and the
    minimum-degree order here is costly on large systems.
    """
    var n = backend.free_count
    if len(backend.sparse_col_permutation) == n:
        return
    var start = Int(perf_counter_ns())
    if backend.system_tag == AnalysisSystemTag.SuperLU:
        backend.sparse_col_permutation = _build_superlu_column_permutation(
            backend, n, backend.sparse_col_start, backend.sparse_row_indices
        )
    elif backend.system_tag == AnalysisSystemTag.UmfPack:
        backend.sparse_col_permutation = _build_umfpack_column_permutation(
            backend, n, backend.sparse_col_start, backend.sparse_row_indices
        )
    elif backend.system_tag == AnalysisSystemTag.SparseSYM:
        backend.sparse_col_permutation = _build_sparse_sym_column_permutation(
            backend, n, backend.sparse_col_start, backend.sparse_row_indices
        )
    else:
        backend.sparse_col_permutation = _identity_permutation(n)
    if not _is_valid_permutation(backend.sparse_col_permutation, n):
        backend.sparse_col_permutation = _identity_permutation(n)
    backend.stats.symbolic_analyses += 1
    backend.stats.symbolic_ns += Int(perf_counter_ns()) - start


def _build_sparse_symbolic(mut backend: LinearSolverBackend, A: List[List[Float64]]):
    if backend.system_tag == AnalysisSystemTag.SparseSYM:
        _build_symmetric_csc_pattern_from_dense(
            A, backend.sparse_col_start, backend.sparse_row_indices
        )
    else:
        _build_csc_pattern_from_dense(A, backend.sparse_col_start, backend.sparse_row_indices)
    var n = backend.free_count
    backend.sparse_col_permutation.clear()

    backend.sparse_values.resize(len(backend.sparse_row_indices), 0.0)
    _ensure_vector_storage(backend.sparse_rhs_work, n)
    _ensure_vector_storage(backend.sparse_solution_work, n)
    backend.sparse_symbolic_ready = True
    _reset_sparse_factors(backend)


def _ensure_sparse_symbolic(mut backend: LinearSolverBackend, A: List[List[Float64]]):
    var needs_symbolic = not backend.sparse_symbolic_ready
    if not needs_symbolic:
        if backend.system_tag == AnalysisSystemTag.SparseSYM:
            needs_symbolic = not _dense_matches_symmetric_csc_pattern(
                A, backend.sparse_col_start, backend.sparse_row_indices
            )
        else:
            needs_symbolic = not _dense_matches_csc_pattern(
                A, backend.sparse_col_start, backend.sparse_row_indices
            )
    if needs_symbolic:
        _build_sparse_symbolic(backend, A)


def _update_sparse_values_from_dense(mut backend: LinearSolverBackend, A: List[List[Float64]]):
    var n = len(A)
    if len(backend.sparse_col_start) != n + 1:
        abort("sparse symbolic layout mismatch")
    if len(backend.sparse_row_indices) != backend.sparse_col_start[n]:
        abort("sparse symbolic layout mismatch")

    backend.sparse_values.resize(len(backend.sparse_row_indices), 0.0)
    if backend.system_tag == AnalysisSystemTag.SparseSYM:
        for col in range(n):
            for idx in range(backend.sparse_col_start[col], backend.sparse_col_start[col + 1]):
                var row = backend.sparse_row_indices[idx]
                var lower = A[row][col]
                var upper = A[col][row]
                if _entries_asymmetric(lower, upper, A[row][row], A[col][col]):
                    abort("SparseSYM matrix is not symmetric")
                backend.sparse_values[idx] = lower
        return

    for col in range(n):
        for idx in range(backend.sparse_col_start[col], backend.sparse_col_start[col + 1]):
            var row = backend.sparse_row_indices[idx]
            backend.sparse_values[idx] = A[row][col]


def _sparse_value_index(backend: LinearSolverBackend, row: Int, col: Int) -> Int:
    if col < 0 or col + 1 >= len(backend.sparse_col_start):
        abort("sparse symbolic column out of range")
    for idx in range(backend.sparse_col_start[col], backend.sparse_col_start[col + 1]):
        var stored_row = backend.sparse_row_indices[idx]
        if stored_row == row:
            return idx
        if stored_row > row:
            break
    abort("sparse symbolic layout missing structural entry")


def _build_inverse_permutation(permutation: List[Int], n: Int) -> List[Int]:
    var inverse: List[Int] = []
    inverse.resize(n, -1)
    for i in range(n):
        var src = permutation[i]
        if src < 0 or src >= n:
            abort("invalid sparse column permutation index")
        if inverse[src] != -1:
            abort("invalid sparse column permutation index")
        inverse[src] = i
    return inverse^


def _append_sparse_row_value(
    mut row_cols: List[Int], mut row_vals: List[Float64], col: Int, value: Float64
):
    row_cols.append(col)
    row_vals.append(value)


def _insert_sparse_row_value_sorted(
    mut row_cols: List[Int], mut row_vals: List[Float64], col: Int, value: Float64
):
    var out_cols: List[Int] = []
    var out_vals: List[Float64] = []
    var inserted = False
    var drop_tol = 1.0e-14
    for i in range(len(row_cols)):
        var current_col = row_cols[i]
        if not inserted and col < current_col:
            if abs(value) > drop_tol:
                out_cols.append(col)
                out_vals.append(value)
            inserted = True
        if current_col == col:
            var merged = row_vals[i] + value
            if abs(merged) > drop_tol:
                out_cols.append(current_col)
                out_vals.append(merged)
            inserted = True
            continue
        out_cols.append(current_col)
        out_vals.append(row_vals[i])
    if not inserted and abs(value) > drop_tol:
        out_cols.append(col)
        out_vals.append(value)
    row_cols = out_cols^
    row_vals = out_vals^


def _sparse_row_value(cols: List[Int], vals: List[Float64], col: Int) -> Float64:
    for i in range(len(cols)):
        var current = cols[i]
        if current == col:
            return vals[i]
        if current > col:
            break
    return 0.0


def _swap_sparse_factor_rows(
    mut row_cols_rows: List[List[Int]],
    mut row_vals_rows: List[List[Float64]],
    first: Int,
    second: Int,
):
    if first == second:
        return
    var cols_tmp = row_cols_rows[first].copy()
    row_cols_rows[first] = row_cols_rows[second].copy()
    row_cols_rows[second] = cols_tmp^
    var vals_tmp = row_vals_rows[first].copy()
    row_vals_rows[first] = row_vals_rows[second].copy()
    row_vals_rows[second] = vals_tmp^


def _sparse_row_eliminate_with_pivot(
    pivot_col: Int,
    factor: Float64,
    pivot_cols: List[Int],
    pivot_vals: List[Float64],
    mut row_cols: List[Int],
    mut row_vals: List[Float64],
):
    var out_cols: List[Int] = []
    var out_vals: List[Float64] = []
    var row_idx = 0
    while row_idx < len(row_cols) and row_cols[row_idx] < pivot_col:
        out_cols.append(row_cols[row_idx])
        out_vals.append(row_vals[row_idx])
        row_idx += 1
    out_cols.append(pivot_col)
    out_vals.append(factor)
    if row_idx < len(row_cols) and row_cols[row_idx] == pivot_col:
        row_idx += 1
    var pivot_idx = 0
    while pivot_idx < len(pivot_cols) and pivot_cols[pivot_idx] <= pivot_col:
        pivot_idx += 1

    var drop_tol = 1.0e-14
    while row_idx < len(row_cols) or pivot_idx < len(pivot_cols):
        if pivot_idx >= len(pivot_cols) or (
            row_idx < len(row_cols) and row_cols[row_idx] < pivot_cols[pivot_idx]
        ):
            var value = row_vals[row_idx]
            if abs(value) > drop_tol:
                out_cols.append(row_cols[row_idx])
                out_vals.append(value)
            row_idx += 1
            continue
        if row_idx >= len(row_cols) or pivot_cols[pivot_idx] < row_cols[row_idx]:
            var update = -factor * pivot_vals[pivot_idx]
            if abs(update) > drop_tol:
                out_cols.append(pivot_cols[pivot_idx])
                out_vals.append(update)
            pivot_idx += 1
            continue

        var merged = row_vals[row_idx] - factor * pivot_vals[pivot_idx]
        if abs(merged) > drop_tol:
            out_cols.append(row_cols[row_idx])
            out_vals.append(merged)
        row_idx += 1
        pivot_idx += 1
    row_cols = out_cols^
    row_vals = out_vals^


def _build_sparse_rows_from_csc(
    mut backend: LinearSolverBackend,
    mut row_cols_rows: List[List[Int]],
    mut row_vals_rows: List[List[Float64]],
):
    var n = backend.free_count
    row_cols_rows.clear()
    row_vals_rows.clear()
    for _ in range(n):
        var cols: List[Int] = []
        var vals: List[Float64] = []
        row_cols_rows.append(cols^)
        row_vals_rows.append(vals^)

    if len(backend.sparse_col_permutation) != n:
        backend.sparse_col_permutation = _identity_permutation(n)
    if not _is_valid_permutation(backend.sparse_col_permutation, n):
        backend.sparse_col_permutation = _identity_permutation(n)

    if backend.system_tag == AnalysisSystemTag.SparseSYM:
        var inverse_permutation = _build_inverse_permutation(backend.sparse_col_permutation, n)
        for perm_col in range(n):
            var src_col = backend.sparse_col_permutation[perm_col]
            for idx in range(
                backend.sparse_col_start[src_col], backend.sparse_col_start[src_col + 1]
            ):
                var src_row = backend.sparse_row_indices[idx]
                var perm_row = inverse_permutation[src_row]
                _insert_sparse_row_value_sorted(
                    row_cols_rows[perm_row],
                    row_vals_rows[perm_row],
                    perm_col,
                    backend.sparse_values[idx],
                )
                if perm_row != perm_col:
                    _insert_sparse_row_value_sorted(
                        row_cols_rows[perm_col],
                        row_vals_rows[perm_col],
                        perm_row,
                        backend.sparse_values[idx],
                    )
        return

    for perm_col in range(n):
        var src_col = backend.sparse_col_permutation[perm_col]
        if src_col < 0 or src_col >= n:
            abort("invalid sparse column permutation index")
        for idx in range(backend.sparse_col_start[src_col], backend.sparse_col_start[src_col + 1]):
            var row = backend.sparse_row_indices[idx]
            _append_sparse_row_value(
                row_cols_rows[row], row_vals_rows[row], perm_col, backend.sparse_values[idx]
            )


def _flatten_sparse_factor_rows(
    mut backend: LinearSolverBackend,
    row_cols_rows: List[List[Int]],
    row_vals_rows: List[List[Float64]],
    row_permutation: List[Int],
):
    var n = backend.free_count
    backend.sparse_factor_row_start.resize(n + 1, 0)
    backend.sparse_factor_diag_indices.resize(n, -1)
    backend.sparse_row_permutation = row_permutation.copy()

    var total = 0
    for row in range(n):
        backend.sparse_factor_row_start[row] = total
        total += len(row_cols_rows[row])
    backend.sparse_factor_row_start[n] = total
    backend.sparse_factor_col_indices.resize(total, 0)
    backend.sparse_factor_values.resize(total, 0.0)

    var write_idx = 0
    for row in range(n):
        for entry in range(len(row_cols_rows[row])):
            var col = row_cols_rows[row][entry]
            backend.sparse_factor_col_indices[write_idx] = col
            backend.sparse_factor_values[write_idx] = row_vals_rows[row][entry]
            if col == row:
                backend.sparse_factor_diag_indices[row] = write_idx
            write_idx += 1
        if backend.sparse_factor_diag_indices[row] < 0:
            abort("sparse factorization lost a diagonal entry")
    backend.sparse_factor_row_start[n] = write_idx


def _factorize_sparse_unsymmetric_loaded(mut backend: LinearSolverBackend) -> Bool:
    _ensure_sparse_col_permutation(backend)
    # OpenSees configures UMFPACK with a pivot tolerance of 1.0. The
    # symmetric LDLᵀ path is tried before this unsymmetric factorization.
    var pivot_rows = backend.system_tag == AnalysisSystemTag.UmfPack or (
        backend.system_tag == AnalysisSystemTag.SuperLU and backend.superlu_enable_pivot
    )
    var n = backend.free_count
    if len(backend.sparse_lu) == 0:
        var workspace = _SparseLU()
        workspace.analyze(n, len(backend.sparse_row_indices))
        backend.sparse_lu.append(workspace^)
    ref workspace = backend.sparse_lu[0]
    workspace.active = False
    if workspace.state == 1:
        workspace.active = workspace.factorize(
            backend.sparse_col_start,
            backend.sparse_row_indices,
            backend.sparse_values,
            backend.sparse_col_permutation,
            pivot_rows,
        )
        if workspace.active:
            return True
    var row_cols_rows: List[List[Int]] = []
    var row_vals_rows: List[List[Float64]] = []
    _build_sparse_rows_from_csc(backend, row_cols_rows, row_vals_rows)
    var row_permutation = _identity_permutation(n)
    var pivot_tol = 1.0e-14

    for k in range(n):
        var pivot_row = k
        var pivot_value = _sparse_row_value(row_cols_rows[k], row_vals_rows[k], k)
        if pivot_rows:
            var max_value = abs(pivot_value)
            for row in range(k + 1, n):
                var candidate = _sparse_row_value(row_cols_rows[row], row_vals_rows[row], k)
                var candidate_abs = abs(candidate)
                if candidate_abs > max_value:
                    max_value = candidate_abs
                    pivot_row = row
            if max_value <= pivot_tol:
                return False
            _swap_sparse_factor_rows(row_cols_rows, row_vals_rows, k, pivot_row)
            var perm_tmp = row_permutation[k]
            row_permutation[k] = row_permutation[pivot_row]
            row_permutation[pivot_row] = perm_tmp
            pivot_value = _sparse_row_value(row_cols_rows[k], row_vals_rows[k], k)
        if abs(pivot_value) <= pivot_tol:
            return False

        var pivot_cols = row_cols_rows[k].copy()
        var pivot_vals = row_vals_rows[k].copy()
        for row in range(k + 1, n):
            var factor_value = _sparse_row_value(row_cols_rows[row], row_vals_rows[row], k)
            if factor_value == 0.0:
                continue
            var factor = factor_value / pivot_value
            _sparse_row_eliminate_with_pivot(
                k, factor, pivot_cols, pivot_vals, row_cols_rows[row], row_vals_rows[row]
            )
    _flatten_sparse_factor_rows(backend, row_cols_rows, row_vals_rows, row_permutation)
    return True


def _factorize_sparse_symmetric_loaded(mut backend: LinearSolverBackend) -> Bool:
    _ensure_sparse_col_permutation(backend)
    var row_cols_rows: List[List[Int]] = []
    var row_vals_rows: List[List[Float64]] = []
    _build_sparse_rows_from_csc(backend, row_cols_rows, row_vals_rows)
    var n = backend.free_count
    var row_permutation = _identity_permutation(n)
    var pivot_tol = 1.0e-14

    for k in range(n):
        var pivot_value = _sparse_row_value(row_cols_rows[k], row_vals_rows[k], k)
        if abs(pivot_value) <= pivot_tol:
            return False

        var pivot_cols = row_cols_rows[k].copy()
        var pivot_vals = row_vals_rows[k].copy()
        for row in range(k + 1, n):
            var factor_value = _sparse_row_value(row_cols_rows[row], row_vals_rows[row], k)
            if factor_value == 0.0:
                continue
            var factor = factor_value / pivot_value
            _sparse_row_eliminate_with_pivot(
                k, factor, pivot_cols, pivot_vals, row_cols_rows[row], row_vals_rows[row]
            )
    _flatten_sparse_factor_rows(backend, row_cols_rows, row_vals_rows, row_permutation)
    return True


def _solve_sparse_unsymmetric(
    mut backend: LinearSolverBackend, rhs: List[Float64], mut solution_out: List[Float64]
):
    var n = backend.free_count
    if len(solution_out) != n:
        solution_out.resize(n, 0.0)
    _ensure_vector_storage(backend.sparse_rhs_work, n)
    _ensure_vector_storage(backend.sparse_solution_work, n)
    if len(backend.sparse_lu) > 0 and backend.sparse_lu[0].active:
        backend.sparse_lu[0].solve(
            backend.sparse_col_permutation, rhs, backend.sparse_rhs_work, solution_out
        )
        return
    if len(backend.sparse_row_permutation) != n:
        backend.sparse_row_permutation = _identity_permutation(n)
    if len(backend.sparse_col_permutation) != n:
        backend.sparse_col_permutation = _identity_permutation(n)

    for row in range(n):
        backend.sparse_rhs_work[row] = rhs[backend.sparse_row_permutation[row]]

    for row in range(n):
        var sum = backend.sparse_rhs_work[row]
        var diag_idx = backend.sparse_factor_diag_indices[row]
        for idx in range(backend.sparse_factor_row_start[row], diag_idx):
            var col = backend.sparse_factor_col_indices[idx]
            sum -= backend.sparse_factor_values[idx] * backend.sparse_solution_work[col]
        backend.sparse_solution_work[row] = sum

    for row in range(n - 1, -1, -1):
        var diag_idx = backend.sparse_factor_diag_indices[row]
        var sum = backend.sparse_solution_work[row]
        for idx in range(diag_idx + 1, backend.sparse_factor_row_start[row + 1]):
            var col = backend.sparse_factor_col_indices[idx]
            sum -= backend.sparse_factor_values[idx] * backend.sparse_solution_work[col]
        var diag = backend.sparse_factor_values[diag_idx]
        if diag == 0.0:
            abort("singular sparse LU factor")
        backend.sparse_solution_work[row] = sum / diag

    for i in range(n):
        solution_out[i] = 0.0
    for perm_col in range(n):
        var src_col = backend.sparse_col_permutation[perm_col]
        if src_col < 0 or src_col >= n:
            abort("invalid sparse column permutation index")
        solution_out[src_col] = backend.sparse_solution_work[perm_col]


def _solve_sparse_symmetric(
    mut backend: LinearSolverBackend, rhs: List[Float64], mut solution_out: List[Float64]
):
    var n = backend.free_count
    if len(solution_out) != n:
        solution_out.resize(n, 0.0)
    _ensure_vector_storage(backend.sparse_rhs_work, n)
    _ensure_vector_storage(backend.sparse_solution_work, n)
    if len(backend.sparse_col_permutation) != n:
        backend.sparse_col_permutation = _identity_permutation(n)
    if not _is_valid_permutation(backend.sparse_col_permutation, n):
        backend.sparse_col_permutation = _identity_permutation(n)

    for perm_col in range(n):
        var src_col = backend.sparse_col_permutation[perm_col]
        backend.sparse_rhs_work[perm_col] = rhs[src_col]
    if len(backend.sparse_row_permutation) != n:
        backend.sparse_row_permutation = _identity_permutation(n)
    for row in range(n):
        backend.sparse_solution_work[row] = backend.sparse_rhs_work[
            backend.sparse_row_permutation[row]
        ]

    for row in range(n):
        var diag_idx = backend.sparse_factor_diag_indices[row]
        var sum = backend.sparse_solution_work[row]
        for idx in range(backend.sparse_factor_row_start[row], diag_idx):
            var col = backend.sparse_factor_col_indices[idx]
            sum -= backend.sparse_factor_values[idx] * backend.sparse_solution_work[col]
        backend.sparse_solution_work[row] = sum
    for row in range(n - 1, -1, -1):
        var diag_idx = backend.sparse_factor_diag_indices[row]
        var sum = backend.sparse_solution_work[row]
        for idx in range(diag_idx + 1, backend.sparse_factor_row_start[row + 1]):
            var col = backend.sparse_factor_col_indices[idx]
            sum -= backend.sparse_factor_values[idx] * backend.sparse_solution_work[col]
        var diag = backend.sparse_factor_values[diag_idx]
        if diag == 0.0:
            abort("singular sparse symmetric factor")
        backend.sparse_solution_work[row] = sum / diag
    for i in range(n):
        solution_out[i] = 0.0
    for perm_col in range(n):
        var src_col = backend.sparse_col_permutation[perm_col]
        solution_out[src_col] = backend.sparse_solution_work[perm_col]


def _validate_full_matrix_and_free(K_full: List[List[Float64]], free: List[Int], free_count: Int):
    if len(free) != free_count:
        abort("linear solver backend free index size mismatch")
    var total_dofs = len(K_full)
    for row in range(total_dofs):
        if len(K_full[row]) != total_dofs:
            abort("linear solver backend full matrix must be square")
    for i in range(free_count):
        var dof = free[i]
        if dof < 0 or dof >= total_dofs:
            abort("linear solver backend free index out of range")


def _free_matrix_entry(K_full: List[List[Float64]], free: List[Int], row: Int, col: Int) -> Float64:
    return K_full[free[row]][free[col]]


def _detect_band_half_width_from_elem_free_map(
    elem_free_offsets: List[Int], elem_free_pool: List[Int]
) -> Int:
    if len(elem_free_offsets) == 0:
        return 0
    if len(elem_free_pool) != elem_free_offsets[len(elem_free_offsets) - 1]:
        abort("linear solver backend invalid elem_free_pool size")
    var max_bw = 0
    var elem_count = len(elem_free_offsets) - 1
    for e in range(elem_count):
        var start = elem_free_offsets[e]
        var end = elem_free_offsets[e + 1]
        for a in range(start, end):
            var ia = elem_free_pool[a]
            if ia < 0:
                continue
            for b in range(a + 1, end):
                var ib = elem_free_pool[b]
                if ib < 0:
                    continue
                var diff = ia - ib
                if diff < 0:
                    diff = -diff
                if diff > max_bw:
                    max_bw = diff
    return max_bw


def _build_profile_symbolic_from_elem_free_map(
    free_count: Int,
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    mut col_start: List[Int],
    mut first_row: List[Int],
):
    first_row.resize(free_count, 0)
    for col in range(free_count):
        first_row[col] = col
    var elem_count = len(elem_free_offsets) - 1
    for e in range(elem_count):
        var start = elem_free_offsets[e]
        var end = elem_free_offsets[e + 1]
        for a in range(start, end):
            var ia = elem_free_pool[a]
            if ia < 0:
                continue
            for b in range(start, end):
                var ib = elem_free_pool[b]
                if ib < 0:
                    continue
                var row = ia
                var col = ib
                if row > col:
                    row = ib
                    col = ia
                if row < first_row[col]:
                    first_row[col] = row
    col_start.resize(free_count + 1, 0)
    col_start[0] = 0
    for col in range(free_count):
        col_start[col + 1] = col_start[col] + (col - first_row[col] + 1)


def _build_csc_pattern_from_elem_free_map(
    free_count: Int,
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    symmetric_only: Bool,
    mut col_start: List[Int],
    mut row_indices: List[Int],
):
    var rows_by_col: List[List[Int]] = []
    for col in range(free_count):
        var rows: List[Int] = []
        rows.append(col)
        rows_by_col.append(rows^)

    var elem_count = len(elem_free_offsets) - 1
    for e in range(elem_count):
        var start = elem_free_offsets[e]
        var end = elem_free_offsets[e + 1]
        for a in range(start, end):
            var ia = elem_free_pool[a]
            if ia < 0:
                continue
            for b in range(start, end):
                var ib = elem_free_pool[b]
                if ib < 0:
                    continue
                if symmetric_only:
                    var row = ia
                    var col = ib
                    if row < col:
                        row = ib
                        col = ia
                    _insert_sorted_unique_int(rows_by_col[col], row)
                else:
                    _insert_sorted_unique_int(rows_by_col[ib], ia)
    col_start.resize(free_count + 1, 0)
    col_start[0] = 0
    for col in range(free_count):
        col_start[col + 1] = col_start[col] + len(rows_by_col[col])

    row_indices.resize(col_start[free_count], 0)
    var write_idx = 0
    for col in range(free_count):
        for i in range(len(rows_by_col[col])):
            row_indices[write_idx] = rows_by_col[col][i]
            write_idx += 1


def initialize_symbolic_from_element_free_map(
    mut backend: LinearSolverBackend,
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    minimum_band_half_width: Int = 0,
):
    if not backend.initialized:
        abort("linear solver backend not initialized")
    if len(elem_free_offsets) == 0:
        abort("linear solver backend invalid elem_free_offsets size")
    if len(elem_free_pool) != elem_free_offsets[len(elem_free_offsets) - 1]:
        abort("linear solver backend invalid elem_free_pool size")
    backend.reuse.reset()
    backend.pattern_symmetry_verified = False

    if backend.system_tag == AnalysisSystemTag.BandGeneral:
        backend.band_general_half_bandwidth = max(
            minimum_band_half_width,
            _detect_band_half_width_from_elem_free_map(elem_free_offsets, elem_free_pool),
        )
        _ensure_banded_general_storage(
            backend, backend.free_count, backend.band_general_half_bandwidth
        )
        backend.band_general_dense_fallback = False
        return

    if backend.system_tag == AnalysisSystemTag.BandSPD:
        backend.band_spd_half_bandwidth = _detect_band_half_width_from_elem_free_map(
            elem_free_offsets, elem_free_pool
        )
        _ensure_banded_spd_storage(backend, backend.free_count, backend.band_spd_half_bandwidth)
        return

    if backend.system_tag == AnalysisSystemTag.ProfileSPD:
        _build_profile_symbolic_from_elem_free_map(
            backend.free_count,
            elem_free_offsets,
            elem_free_pool,
            backend.profile_col_start,
            backend.profile_first_row,
        )
        backend.profile_values.resize(backend.profile_col_start[backend.free_count], 0.0)
        _prepare_profile_back_substitution(backend)
        backend.profile_symbolic_ready = True
        return

    if (
        backend.system_tag == AnalysisSystemTag.SuperLU
        or backend.system_tag == AnalysisSystemTag.UmfPack
        or backend.system_tag == AnalysisSystemTag.SparseSYM
    ):
        _build_csc_pattern_from_elem_free_map(
            backend.free_count,
            elem_free_offsets,
            elem_free_pool,
            backend.system_tag == AnalysisSystemTag.SparseSYM,
            backend.sparse_col_start,
            backend.sparse_row_indices,
        )
        backend.sparse_col_permutation.clear()
        backend.sparse_values.resize(len(backend.sparse_row_indices), 0.0)
        backend.sparse_symbolic_ready = True
        _reset_sparse_factors(backend)


def initialize_symbolic_from_element_dof_map(
    mut backend: LinearSolverBackend,
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    free_index: List[Int],
    minimum_band_half_width: Int = 0,
):
    var elem_free_pool: List[Int] = []
    elem_free_pool.resize(len(elem_dof_pool), -1)
    for i in range(len(elem_dof_pool)):
        var dof = elem_dof_pool[i]
        if dof >= 0 and dof < len(free_index):
            elem_free_pool[i] = free_index[dof]
    initialize_symbolic_from_element_free_map(
        backend, elem_dof_offsets, elem_free_pool, minimum_band_half_width
    )


def _force_refactor_every_solve(backend: LinearSolverBackend) -> Bool:
    if backend.system_tag == AnalysisSystemTag.UmfPack:
        return not backend.umfpack_factor_once
    return False


def initialize_structure(
    mut backend: LinearSolverBackend, analysis: AnalysisInput, free_count: Int
) raises:
    if analysis.gpu_requested and free_count < GPU_SPARSE_MIN_DOFS:
        raise Error("GPU backend requires at least " + String(GPU_SPARSE_MIN_DOFS) + " free DOFs")
    backend.system_tag = analysis.system_tag
    # Diagonal inverts in place, and GPU factors are not kept on the host.
    backend.reuse.reset()
    backend.pattern_symmetry_verified = False
    backend.reuse.enabled = (
        backend.system_tag != AnalysisSystemTag.Diagonal and not analysis.gpu_requested
    )
    backend.diagonal.clear()
    backend.diagonal_lumped = analysis.diagonal_lumped()
    if backend.system_tag == AnalysisSystemTag.Diagonal:
        backend.diagonal.resize(free_count, 0.0)
        backend.diagonal_tolerance_checked = analysis.system != "MPIDiagonal"
    backend.profile_single_precision = analysis.system == "SProfileSPD"
    backend.sparse_ldlt.gpu_requested = analysis.gpu_requested
    backend.gpu_required = analysis.gpu_requested
    backend.free_count = free_count
    backend.initialized = True
    backend.factorized = False
    backend.superlu_prefer_symmetric = analysis.superlu_prefer_symmetric
    backend.superlu_enable_pivot = analysis.superlu_enable_pivot
    backend.superlu_np_row = analysis.superlu_np_row
    backend.superlu_np_col = analysis.superlu_np_col
    backend.superlu_perm_spec = analysis.superlu_perm_spec
    backend.umfpack_factor_once = analysis.umfpack_factor_once
    backend.umfpack_print_time = analysis.umfpack_print_time
    backend.umfpack_lvalue_fact = analysis.umfpack_lvalue_fact
    backend.sparse_sym_ordering = analysis.sparse_sym_ordering
    backend.chol_matrix.clear()
    if backend.system_tag == AnalysisSystemTag.FullGeneral:
        _ensure_dense_flat_storage(backend.dense_matrix_flat, free_count)
        if len(backend.lu_pivots) != free_count:
            backend.lu_pivots.resize(free_count, 0)
    else:
        backend.dense_matrix_flat.clear()
        backend.dense_factors_flat.clear()
        backend.lu_pivots.clear()
    _ensure_vector_storage(backend.solve_work, free_count)

    backend.sparse_symbolic_ready = False
    _reset_sparse_factors(backend)
    backend.sparse_col_start.clear()
    backend.sparse_row_indices.clear()
    backend.sparse_values.clear()
    backend.sparse_col_permutation.clear()
    _ensure_vector_storage(backend.sparse_rhs_work, free_count)
    _ensure_vector_storage(backend.sparse_solution_work, free_count)
    backend.sparse_factor_row_start.clear()
    backend.sparse_factor_col_indices.clear()
    backend.sparse_factor_values.clear()
    backend.sparse_factor_diag_indices.clear()
    backend.sparse_row_permutation = _identity_permutation(free_count)

    backend.band_general_half_bandwidth = 0
    backend.band_general_values.clear()
    backend.band_general_factors.clear()
    backend.band_general_dense_fallback = False
    backend.band_general_pivoted = False
    backend.band_general_expect_pivot = False
    backend.band_lu_values.clear()
    backend.band_lu_lower.clear()
    backend.band_lu_pivots.clear()
    backend.band_spd_half_bandwidth = 0
    backend.band_spd_values.clear()
    backend.band_spd_factors.clear()
    backend.profile_symbolic_ready = False
    backend.profile_col_start.clear()
    backend.profile_first_row.clear()
    backend.profile_next_column.clear()
    backend.profile_values.clear()
    backend.profile_factors.clear()
    backend.pattern_nnz = -1
    backend.pattern_slot_map.clear()
    backend.pattern_transpose.clear()


def _extract_free_submatrix(K_full: List[List[Float64]], free: List[Int]) -> List[List[Float64]]:
    var n = len(free)
    var A: List[List[Float64]] = []
    for i in range(n):
        var row: List[Float64] = []
        row.resize(n, 0.0)
        var src_row = free[i]
        for j in range(n):
            row[j] = K_full[src_row][free[j]]
        A.append(row^)
    return A^


def _update_banded_general_values_from_full_matrix(
    mut backend: LinearSolverBackend,
    K_full: List[List[Float64]],
    free: List[Int],
):
    var n = backend.free_count
    var half_bw = backend.band_general_half_bandwidth
    _zero_banded_general_storage(backend)
    for row in range(n):
        var col0 = row - half_bw
        if col0 < 0:
            col0 = 0
        var col1 = row + half_bw
        if col1 > n - 1:
            col1 = n - 1
        var src_row = free[row]
        for col in range(col0, col1 + 1):
            var slot = _band_general_slot(half_bw, row, col)
            backend.band_general_values[slot] = K_full[src_row][free[col]]


def _update_banded_spd_values_from_full_matrix(
    mut backend: LinearSolverBackend,
    K_full: List[List[Float64]],
    free: List[Int],
):
    var n = backend.free_count
    var half_bw = backend.band_spd_half_bandwidth
    _zero_banded_spd_storage(backend)
    for row in range(n):
        var col0 = row - half_bw
        if col0 < 0:
            col0 = 0
        var src_row = free[row]
        for col in range(col0, row + 1):
            var slot = _band_spd_slot(half_bw, row, col)
            var lower = K_full[src_row][free[col]]
            var upper = K_full[free[col]][src_row]
            if abs(lower - upper) > 1.0e-10:
                abort("BandSPD matrix is not symmetric")
            backend.band_spd_values[slot] = lower


def _update_profile_values_from_full_matrix(
    mut backend: LinearSolverBackend,
    K_full: List[List[Float64]],
    free: List[Int],
):
    var n = backend.free_count
    if len(backend.profile_col_start) != n + 1 or len(backend.profile_first_row) != n:
        abort("profile symbolic layout mismatch")
    backend.profile_values.resize(backend.profile_col_start[n], 0.0)
    for col in range(n):
        var first = backend.profile_first_row[col]
        var src_col = free[col]
        for row in range(first, col + 1):
            var idx = backend.profile_col_start[col] + (row - first)
            var lower = K_full[src_col][free[row]]
            var upper = K_full[free[row]][src_col]
            if abs(lower - upper) > 1.0e-10:
                abort("ProfileSPD matrix is not symmetric")
            backend.profile_values[idx] = lower


def _update_sparse_values_from_full_matrix(
    mut backend: LinearSolverBackend,
    K_full: List[List[Float64]],
    free: List[Int],
):
    var n = backend.free_count
    if len(backend.sparse_col_start) != n + 1:
        abort("sparse symbolic layout mismatch")
    if len(backend.sparse_row_indices) != backend.sparse_col_start[n]:
        abort("sparse symbolic layout mismatch")
    backend.sparse_values.resize(len(backend.sparse_row_indices), 0.0)
    if backend.system_tag == AnalysisSystemTag.SparseSYM:
        for col in range(n):
            var src_col = free[col]
            for idx in range(backend.sparse_col_start[col], backend.sparse_col_start[col + 1]):
                var row = backend.sparse_row_indices[idx]
                var src_row = free[row]
                var lower = K_full[src_row][src_col]
                var upper = K_full[src_col][src_row]
                if abs(lower - upper) > 1.0e-10:
                    abort("SparseSYM matrix is not symmetric")
                backend.sparse_values[idx] = lower
        return
    for col in range(n):
        var src_col = free[col]
        for idx in range(backend.sparse_col_start[col], backend.sparse_col_start[col + 1]):
            var row = backend.sparse_row_indices[idx]
            backend.sparse_values[idx] = K_full[free[row]][src_col]


def _load_from_full_matrix(
    mut backend: LinearSolverBackend, K_full: List[List[Float64]], free: List[Int]
):
    if backend.system_tag == AnalysisSystemTag.Diagonal:
        for i in range(backend.free_count):
            var col = free[i]
            backend.diagonal[i] = K_full[col][col]
            if backend.diagonal_lumped:
                for row in range(len(K_full)):
                    if row != col:
                        backend.diagonal[i] += K_full[row][col]
    elif backend.system_tag == AnalysisSystemTag.BandGeneral:
        if len(backend.band_general_values) == 0:
            abort("linear solver backend missing BandGeneral symbolic storage")
        _update_banded_general_values_from_full_matrix(backend, K_full, free)
        backend.band_general_dense_fallback = False
    elif backend.system_tag == AnalysisSystemTag.BandSPD:
        if len(backend.band_spd_values) == 0:
            abort("linear solver backend missing BandSPD symbolic storage")
        _update_banded_spd_values_from_full_matrix(backend, K_full, free)
    elif backend.system_tag == AnalysisSystemTag.ProfileSPD:
        if not backend.profile_symbolic_ready:
            abort("linear solver backend missing ProfileSPD symbolic storage")
        _update_profile_values_from_full_matrix(backend, K_full, free)
    elif backend.system_tag == AnalysisSystemTag.SuperLU:
        if not backend.sparse_symbolic_ready:
            abort("linear solver backend missing sparse symbolic storage")
        _update_sparse_values_from_full_matrix(backend, K_full, free)
    elif backend.system_tag == AnalysisSystemTag.UmfPack:
        if not backend.sparse_symbolic_ready:
            abort("linear solver backend missing sparse symbolic storage")
        _update_sparse_values_from_full_matrix(backend, K_full, free)
    elif backend.system_tag == AnalysisSystemTag.SparseSYM:
        if not backend.sparse_symbolic_ready:
            abort("linear solver backend missing SparseSYM symbolic storage")
        _update_sparse_values_from_full_matrix(backend, K_full, free)
    elif backend.system_tag == AnalysisSystemTag.FullGeneral:
        _load_dense_flat_from_full_matrix(
            backend.dense_matrix_flat, K_full, free, backend.free_count
        )
    else:
        abort("unsupported analysis system tag")
    backend.factorized = False


def load_reduced_matrix(mut backend: LinearSolverBackend, A: List[List[Float64]]):
    if not backend.initialized:
        abort("linear solver backend not initialized")
    _validate_square_matrix_shape(A, backend.free_count)

    if backend.system_tag == AnalysisSystemTag.Diagonal:
        for i in range(backend.free_count):
            backend.diagonal[i] = A[i][i]
            if backend.diagonal_lumped:
                for row in range(backend.free_count):
                    if row != i:
                        backend.diagonal[i] += A[row][i]
    elif backend.system_tag == AnalysisSystemTag.BandGeneral:
        if len(backend.band_general_values) == 0:
            backend.band_general_half_bandwidth = _detect_general_band_half_width(A)
            _ensure_banded_general_storage(
                backend, backend.free_count, backend.band_general_half_bandwidth
            )
        _update_banded_general_values_from_dense(backend, A)
        backend.band_general_dense_fallback = False
    elif backend.system_tag == AnalysisSystemTag.BandSPD:
        if len(backend.band_spd_values) == 0:
            backend.band_spd_half_bandwidth = _detect_symmetric_band_half_width(A)
            _ensure_banded_spd_storage(backend, backend.free_count, backend.band_spd_half_bandwidth)
        _update_banded_spd_values_from_dense(backend, A)
    elif backend.system_tag == AnalysisSystemTag.ProfileSPD:
        _ensure_profile_symbolic(backend, A)
        _update_profile_values_from_dense(backend, A)
    elif backend.system_tag == AnalysisSystemTag.SuperLU:
        _ensure_sparse_symbolic(backend, A)
        _update_sparse_values_from_dense(backend, A)
    elif backend.system_tag == AnalysisSystemTag.UmfPack:
        _ensure_sparse_symbolic(backend, A)
        _update_sparse_values_from_dense(backend, A)
    elif backend.system_tag == AnalysisSystemTag.SparseSYM:
        _ensure_sparse_symbolic(backend, A)
        _update_sparse_values_from_dense(backend, A)
    elif backend.system_tag == AnalysisSystemTag.FullGeneral:
        _load_dense_flat_from_square_matrix(backend.dense_matrix_flat, A, backend.free_count)
    else:
        abort("unsupported analysis system tag")
    backend.factorized = False


def add_reduced_matrix(
    mut backend: LinearSolverBackend, A: List[List[Float64]], scale: Float64 = 1.0
):
    if not backend.initialized:
        abort("linear solver backend not initialized")
    _validate_square_matrix_shape(A, backend.free_count)
    if scale == 0.0:
        return

    var n = backend.free_count
    if backend.system_tag == AnalysisSystemTag.Diagonal:
        for i in range(n):
            backend.diagonal[i] += scale * A[i][i]
            if backend.diagonal_lumped:
                for row in range(n):
                    if row != i:
                        backend.diagonal[i] += scale * A[row][i]
    elif backend.system_tag == AnalysisSystemTag.BandGeneral:
        var half_bw = backend.band_general_half_bandwidth
        for row in range(n):
            var col0 = row - half_bw
            if col0 < 0:
                col0 = 0
            var col1 = row + half_bw
            if col1 > n - 1:
                col1 = n - 1
            for col in range(col0, col1 + 1):
                var slot = _band_general_slot(half_bw, row, col)
                backend.band_general_values[slot] += scale * A[row][col]
    elif backend.system_tag == AnalysisSystemTag.BandSPD:
        var half_bw = backend.band_spd_half_bandwidth
        for row in range(n):
            var col0 = row - half_bw
            if col0 < 0:
                col0 = 0
            for col in range(col0, row + 1):
                var lower = A[row][col]
                var upper = A[col][row]
                if abs(lower - upper) > 1.0e-10:
                    abort("BandSPD matrix is not symmetric")
                var slot = _band_spd_slot(half_bw, row, col)
                backend.band_spd_values[slot] += scale * lower
    elif backend.system_tag == AnalysisSystemTag.ProfileSPD:
        for col in range(n):
            var first = backend.profile_first_row[col]
            for row in range(first, col + 1):
                var lower = A[col][row]
                var upper = A[row][col]
                if abs(lower - upper) > 1.0e-10:
                    abort("ProfileSPD matrix is not symmetric")
                var idx = backend.profile_col_start[col] + (row - first)
                _add_profile_value(backend, idx, scale * lower)
    elif (
        backend.system_tag == AnalysisSystemTag.SuperLU
        or backend.system_tag == AnalysisSystemTag.UmfPack
    ):
        for col in range(n):
            for idx in range(backend.sparse_col_start[col], backend.sparse_col_start[col + 1]):
                var row = backend.sparse_row_indices[idx]
                backend.sparse_values[idx] += scale * A[row][col]
    elif backend.system_tag == AnalysisSystemTag.SparseSYM:
        for col in range(n):
            for idx in range(backend.sparse_col_start[col], backend.sparse_col_start[col + 1]):
                var row = backend.sparse_row_indices[idx]
                var lower = A[row][col]
                var upper = A[col][row]
                if abs(lower - upper) > 1.0e-10:
                    abort("SparseSYM matrix is not symmetric")
                backend.sparse_values[idx] += scale * lower
    elif backend.system_tag == AnalysisSystemTag.FullGeneral:
        for row in range(n):
            for col in range(n):
                var slot = _dense_flat_index(n, row, col)
                backend.dense_matrix_flat[slot] += scale * A[row][col]
    else:
        abort("unsupported analysis system tag")
    backend.factorized = False


def zero_loaded_matrix(mut backend: LinearSolverBackend):
    if not backend.initialized:
        abort("linear solver backend not initialized")
    if backend.system_tag == AnalysisSystemTag.Diagonal:
        for i in range(backend.free_count):
            backend.diagonal[i] = 0.0
    elif backend.system_tag == AnalysisSystemTag.BandGeneral:
        _zero_banded_general_storage(backend)
        backend.band_general_dense_fallback = False
    elif backend.system_tag == AnalysisSystemTag.BandSPD:
        _zero_banded_spd_storage(backend)
    elif backend.system_tag == AnalysisSystemTag.ProfileSPD:
        _zero_profile_storage(backend)
    elif (
        backend.system_tag == AnalysisSystemTag.SuperLU
        or backend.system_tag == AnalysisSystemTag.UmfPack
        or backend.system_tag == AnalysisSystemTag.SparseSYM
    ):
        _zero_sparse_storage(backend)
    elif backend.system_tag == AnalysisSystemTag.FullGeneral:
        _zero_dense_flat_storage(backend.dense_matrix_flat, backend.free_count)
    else:
        abort("unsupported analysis system tag")
    backend.factorized = False


@always_inline
def _element_entry[
    flat: Bool
](
    k_elem: List[List[Float64]], k_flat: Pointer[Float64, _], dof_count: Int, a: Int, b: Int
) -> Float64:
    comptime if flat:
        return k_flat[unsafe_offset=a * dof_count + b]
    else:
        return k_elem[a][b]


def add_element_matrix_from_pool(
    mut backend: LinearSolverBackend,
    elem_free_pool: List[Int],
    offset: Int,
    dof_count: Int,
    k_elem: List[List[Float64]],
    scale: Float64 = 1.0,
):
    if len(k_elem) != dof_count:
        abort("linear solver backend element matrix row count mismatch")
    for row in range(dof_count):
        if len(k_elem[row]) != dof_count:
            abort("linear solver backend element matrix column count mismatch")
    _add_element_matrix_impl[False](
        backend,
        elem_free_pool,
        offset,
        dof_count,
        k_elem,
        Pointer[Float64, MutUntrackedOrigin].unsafe_dangling(),
        scale,
    )


def add_element_matrix_flat_from_pool(
    mut backend: LinearSolverBackend,
    elem_free_pool: List[Int],
    offset: Int,
    dof_count: Int,
    k_flat: List[Float64],
    scale: Float64 = 1.0,
    k_offset: Int = 0,
):
    if k_offset < 0 or k_offset > len(k_flat):
        abort("linear solver backend flat element matrix offset out of bounds")
    _add_element_matrix_borrowed_from_pool(
        backend,
        elem_free_pool,
        offset,
        dof_count,
        k_flat.unsafe_ptr().unsafe_offset(k_offset),
        len(k_flat) - k_offset,
        scale,
    )


def _add_element_matrix_borrowed_from_pool(
    mut backend: LinearSolverBackend,
    elem_free_pool: List[Int],
    offset: Int,
    dof_count: Int,
    matrix: Pointer[Float64, _],
    matrix_size: Int,
    scale: Float64,
):
    if matrix_size < dof_count * dof_count:
        abort("linear solver backend flat element matrix size mismatch")
    var empty_rows: List[List[Float64]] = []
    _add_element_matrix_impl[True](
        backend,
        elem_free_pool,
        offset,
        dof_count,
        empty_rows,
        matrix,
        scale,
    )


def _add_element_matrix_impl[
    flat: Bool
](
    mut backend: LinearSolverBackend,
    elem_free_pool: List[Int],
    offset: Int,
    dof_count: Int,
    k_elem: List[List[Float64]],
    k_flat: Pointer[Float64, _],
    scale: Float64,
):
    if not backend.initialized:
        abort("linear solver backend not initialized")
    if scale == 0.0:
        return
    if offset < 0 or offset + dof_count > len(elem_free_pool):
        abort("linear solver backend element free map range out of bounds")

    if backend.system_tag == AnalysisSystemTag.Diagonal:
        for a in range(dof_count):
            var row = elem_free_pool[offset + a]
            if row >= 0:
                backend.diagonal[row] += scale * _element_entry[flat](
                    k_elem, k_flat, dof_count, a, a
                )
                if backend.diagonal_lumped:
                    for b in range(dof_count):
                        if b != a:
                            backend.diagonal[row] += scale * _element_entry[flat](
                                k_elem, k_flat, dof_count, b, a
                            )
    elif backend.system_tag == AnalysisSystemTag.BandGeneral:
        var half_bw = backend.band_general_half_bandwidth
        for a in range(dof_count):
            var row = elem_free_pool[offset + a]
            if row < 0:
                continue
            for b in range(dof_count):
                var col = elem_free_pool[offset + b]
                if col < 0:
                    continue
                var slot = _band_general_slot(half_bw, row, col)
                if slot < 0:
                    abort("BandGeneral entry outside the symbolic band")
                backend.band_general_values[slot] += scale * _element_entry[flat](
                    k_elem, k_flat, dof_count, a, b
                )
        backend.band_general_dense_fallback = False
    elif backend.system_tag == AnalysisSystemTag.BandSPD:
        var half_bw = backend.band_spd_half_bandwidth
        for a in range(dof_count):
            var row = elem_free_pool[offset + a]
            if row < 0:
                continue
            for b in range(dof_count):
                var col = elem_free_pool[offset + b]
                if col < 0:
                    continue
                var value = _element_entry[flat](k_elem, k_flat, dof_count, a, b)
                if row < col:
                    if _entries_asymmetric(
                        value,
                        _element_entry[flat](k_elem, k_flat, dof_count, b, a),
                        _element_entry[flat](k_elem, k_flat, dof_count, a, a),
                        _element_entry[flat](k_elem, k_flat, dof_count, b, b),
                    ):
                        abort("BandSPD matrix is not symmetric")
                    continue
                var slot = _band_spd_slot(half_bw, row, col)
                if slot < 0:
                    abort("BandSPD entry outside the symbolic band")
                backend.band_spd_values[slot] += scale * value
        backend.band_general_dense_fallback = False
    elif backend.system_tag == AnalysisSystemTag.ProfileSPD:
        for a in range(dof_count):
            var row = elem_free_pool[offset + a]
            if row < 0:
                continue
            for b in range(dof_count):
                var col = elem_free_pool[offset + b]
                if col < 0:
                    continue
                var value = _element_entry[flat](k_elem, k_flat, dof_count, a, b)
                if row < col:
                    if _entries_asymmetric(
                        value,
                        _element_entry[flat](k_elem, k_flat, dof_count, b, a),
                        _element_entry[flat](k_elem, k_flat, dof_count, a, a),
                        _element_entry[flat](k_elem, k_flat, dof_count, b, b),
                    ):
                        abort("ProfileSPD matrix is not symmetric")
                    continue
                var idx = _profile_value_index(
                    backend.profile_col_start, backend.profile_first_row, row, col
                )
                _add_profile_value(backend, idx, scale * value)
        backend.band_general_dense_fallback = False
    elif (
        backend.system_tag == AnalysisSystemTag.SuperLU
        or backend.system_tag == AnalysisSystemTag.UmfPack
    ):
        for a in range(dof_count):
            var row = elem_free_pool[offset + a]
            if row < 0:
                continue
            for b in range(dof_count):
                var col = elem_free_pool[offset + b]
                if col < 0:
                    continue
                var idx = _sparse_value_index(backend, row, col)
                backend.sparse_values[idx] += scale * _element_entry[flat](
                    k_elem, k_flat, dof_count, a, b
                )
        backend.band_general_dense_fallback = False
    elif backend.system_tag == AnalysisSystemTag.SparseSYM:
        for a in range(dof_count):
            var row = elem_free_pool[offset + a]
            if row < 0:
                continue
            for b in range(dof_count):
                var col = elem_free_pool[offset + b]
                if col < 0:
                    continue
                var value = _element_entry[flat](k_elem, k_flat, dof_count, a, b)
                if row < col:
                    if _entries_asymmetric(
                        value,
                        _element_entry[flat](k_elem, k_flat, dof_count, b, a),
                        _element_entry[flat](k_elem, k_flat, dof_count, a, a),
                        _element_entry[flat](k_elem, k_flat, dof_count, b, b),
                    ):
                        abort("SparseSYM matrix is not symmetric")
                    continue
                var idx = _sparse_value_index(backend, row, col)
                backend.sparse_values[idx] += scale * value
        backend.band_general_dense_fallback = False
    elif backend.system_tag == AnalysisSystemTag.FullGeneral:
        var n = backend.free_count
        for a in range(dof_count):
            var row = elem_free_pool[offset + a]
            if row < 0:
                continue
            for b in range(dof_count):
                var col = elem_free_pool[offset + b]
                if col < 0:
                    continue
                var slot = _dense_flat_index(n, row, col)
                backend.dense_matrix_flat[slot] += scale * _element_entry[flat](
                    k_elem, k_flat, dof_count, a, b
                )
        backend.band_general_dense_fallback = False
    else:
        abort("unsupported analysis system tag")
    backend.factorized = False


def add_diagonal(mut backend: LinearSolverBackend, diag: List[Float64], scale: Float64 = 1.0):
    if not backend.initialized:
        abort("linear solver backend not initialized")
    if len(diag) != backend.free_count:
        abort("linear solver backend diagonal size mismatch")
    if scale == 0.0:
        return

    var n = backend.free_count
    if backend.system_tag == AnalysisSystemTag.Diagonal:
        for i in range(n):
            backend.diagonal[i] += scale * diag[i]
    elif backend.system_tag == AnalysisSystemTag.BandGeneral:
        var half_bw = backend.band_general_half_bandwidth
        for row in range(n):
            var slot = _band_general_slot(half_bw, row, row)
            backend.band_general_values[slot] += scale * diag[row]
    elif backend.system_tag == AnalysisSystemTag.BandSPD:
        var half_bw = backend.band_spd_half_bandwidth
        for row in range(n):
            var slot = _band_spd_slot(half_bw, row, row)
            backend.band_spd_values[slot] += scale * diag[row]
    elif backend.system_tag == AnalysisSystemTag.ProfileSPD:
        for row in range(n):
            var idx = _profile_value_index(
                backend.profile_col_start, backend.profile_first_row, row, row
            )
            _add_profile_value(backend, idx, scale * diag[row])
    elif (
        backend.system_tag == AnalysisSystemTag.SuperLU
        or backend.system_tag == AnalysisSystemTag.UmfPack
        or backend.system_tag == AnalysisSystemTag.SparseSYM
    ):
        for col in range(n):
            var found = False
            for idx in range(backend.sparse_col_start[col], backend.sparse_col_start[col + 1]):
                if backend.sparse_row_indices[idx] == col:
                    backend.sparse_values[idx] += scale * diag[col]
                    found = True
                    break
            if not found:
                abort("sparse symbolic layout missing diagonal entry")
    elif backend.system_tag == AnalysisSystemTag.FullGeneral:
        for row in range(n):
            var slot = _dense_flat_index(n, row, row)
            backend.dense_matrix_flat[slot] += scale * diag[row]
    else:
        abort("unsupported analysis system tag")
    backend.factorized = False


def _dump_lower_csc_pattern(path: String, n: Int, col_start: List[Int], rows: List[Int]):
    """Write a lower-triangular CSC pattern as text for offline ordering studies.

    Format: one line `n nnz`, then n + 1 column pointers (one per line), then
    nnz row indices (one per line). Enabled with STRUT_DUMP_SPARSE_PATTERN=<path>.
    """
    var text = String()
    text += String(n) + " " + String(len(rows)) + "\n"
    for j in range(n + 1):
        text += String(col_start[j]) + "\n"
    for p in range(len(rows)):
        text += String(rows[p]) + "\n"
    try:
        with open(path, "w") as handle:
            handle.write(text)
    except:
        print("warning: could not write sparse pattern to " + path)


def _report_sparse_ldlt(backend: LinearSolverBackend, lower_nnz: Int):
    if getenv("STRUT_VERBOSE") != "1":
        return
    print(
        "sparse LDLT analysis: n="
        + String(backend.free_count)
        + " nnz(A lower)="
        + String(lower_nnz)
        + " nnz(L)="
        + String(backend.sparse_ldlt.factor_nnz())
        + " supernodes="
        + String(backend.sparse_ldlt.supernode_count())
        + " largest_front="
        + String(backend.sparse_ldlt.largest_front())
        + " flops="
        + String(backend.sparse_ldlt.factor_flops())
    )


def _report_sparse_ldlt_rejection(
    backend: LinearSolverBackend, lower_values: List[Float64], sparse_sym_layout: Bool
):
    """Explain why LDL^T declined a matrix (STRUT_VERBOSE=1): the fallback
    elimination is far slower, so this is the first thing to check."""
    if getenv("STRUT_VERBOSE") != "1":
        return
    var n = backend.free_count
    var zero_diagonals = 0
    var negative_diagonals = 0
    var non_finite = 0
    var first_zero = -1
    var min_abs = 0.0
    var max_abs = 0.0
    for col in range(n):
        var diag_index = backend.sparse_col_start[col]
        if not sparse_sym_layout:
            diag_index = backend.sparse_ldlt_col_start[col]
        var diag = lower_values[diag_index]
        if diag != diag or diag - diag != 0.0:
            non_finite += 1
            continue
        var magnitude = abs(diag)
        if col == 0 or magnitude < min_abs:
            min_abs = magnitude
        if magnitude > max_abs:
            max_abs = magnitude
        if diag == 0.0:
            zero_diagonals += 1
            if first_zero < 0:
                first_zero = col
        elif diag < 0.0:
            negative_diagonals += 1
    print(
        "sparse LDLT rejected the matrix (zero, tiny, or non-finite pivot): n="
        + String(n)
        + " zero_diagonals="
        + String(zero_diagonals)
        + " first_zero_equation="
        + String(first_zero)
        + " negative_diagonals="
        + String(negative_diagonals)
        + " non_finite_diagonals="
        + String(non_finite)
        + " min|diag|="
        + String(min_abs)
        + " max|diag|="
        + String(max_abs)
        + "; falling back to sparse elimination"
    )


def _analyze_sparse_ldlt(mut backend: LinearSolverBackend) -> Bool:
    """Run the one-time symbolic phase for the current sparse structure."""
    var n = backend.free_count
    if backend.system_tag == AnalysisSystemTag.SparseSYM:
        # SparseSYM storage already is the lower triangle in CSC.
        var dump_path = getenv("STRUT_DUMP_SPARSE_PATTERN")
        if dump_path != "":
            _dump_lower_csc_pattern(
                dump_path, n, backend.sparse_col_start, backend.sparse_row_indices
            )
        try:
            backend.sparse_ldlt.analyze(n, backend.sparse_col_start, backend.sparse_row_indices)
        except error:
            if backend.gpu_required:
                abort("GPU backend setup failed. " + String(error))
            return False
        _report_sparse_ldlt(backend, len(backend.sparse_row_indices))
        return True

    # General CSC: the lower triangle is the part of each column from its
    # diagonal down. LDL^T needs every lower entry to have a stored mirror.
    var nnz = len(backend.sparse_row_indices)
    var has_transpose = backend.pattern_nnz == nnz and len(backend.pattern_transpose) == nnz
    backend.sparse_ldlt_col_start.resize(n + 1, 0)
    backend.sparse_ldlt_rows.clear()
    backend.sparse_ldlt_source.clear()
    backend.sparse_ldlt_mirror.clear()
    var lower_cap = (nnz + n) // 2
    reserve_huge(backend.sparse_ldlt_rows, lower_cap)
    reserve_huge(backend.sparse_ldlt_source, lower_cap)
    reserve_huge(backend.sparse_ldlt_mirror, lower_cap)
    backend.sparse_ldlt_col_start[0] = 0
    for col in range(n):
        var found_diagonal = False
        for idx in range(backend.sparse_col_start[col], backend.sparse_col_start[col + 1]):
            var row = backend.sparse_row_indices[idx]
            if row < col:
                continue
            if row == col:
                found_diagonal = True
            var mirror = -1
            if has_transpose:
                mirror = backend.pattern_transpose[idx]
            else:
                for other in range(
                    backend.sparse_col_start[row], backend.sparse_col_start[row + 1]
                ):
                    if backend.sparse_row_indices[other] == col:
                        mirror = other
                        break
            if mirror < 0:
                return False
            backend.sparse_ldlt_rows.append(row)
            backend.sparse_ldlt_source.append(idx)
            backend.sparse_ldlt_mirror.append(mirror)
        if not found_diagonal:
            return False
        backend.sparse_ldlt_col_start[col + 1] = len(backend.sparse_ldlt_rows)
    resize_huge(backend.sparse_ldlt_values, len(backend.sparse_ldlt_rows), 0.0)
    var dump_path = getenv("STRUT_DUMP_SPARSE_PATTERN")
    if dump_path != "":
        _dump_lower_csc_pattern(
            dump_path, n, backend.sparse_ldlt_col_start, backend.sparse_ldlt_rows
        )
    try:
        backend.sparse_ldlt.analyze(n, backend.sparse_ldlt_col_start, backend.sparse_ldlt_rows)
    except error:
        if backend.gpu_required:
            abort("GPU backend setup failed. " + String(error))
        return False
    _report_sparse_ldlt(backend, len(backend.sparse_ldlt_rows))
    return True


def _try_factorize_sparse_ldlt(
    mut backend: LinearSolverBackend, first_rhs: LDLTFirstRHSRequest = None
) -> Bool:
    """Factor the loaded sparse matrix with supernodal LDL^T when it applies.

    Returns False when the structure cannot be analyzed, the matrix is not
    numerically symmetric, or a pivot is zero, tiny, or non-finite. The caller
    then falls back to the general elimination path.
    """
    backend.sparse_ldlt_active = False
    if backend.sparse_ldlt_state < 0 or not backend.sparse_symbolic_ready:
        return False
    if backend.sparse_ldlt_state == 0:
        var start = Int(perf_counter_ns())
        var analyzed = _analyze_sparse_ldlt(backend)
        backend.stats.symbolic_analyses += 1
        backend.stats.symbolic_ns += Int(perf_counter_ns()) - start
        if not analyzed:
            backend.sparse_ldlt_state = -1
            return False
        backend.sparse_ldlt_state = 1

    if backend.system_tag == AnalysisSystemTag.SparseSYM:
        backend.sparse_ldlt_active = backend.sparse_ldlt.factorize(backend.sparse_values, first_rhs)
        if not backend.sparse_ldlt_active:
            _report_sparse_ldlt_rejection(backend, backend.sparse_values, True)
        return backend.sparse_ldlt_active

    # SuperLU / UmfPack: only valid when the values are symmetric.
    var n = backend.free_count
    for col in range(n):
        var diag_col = backend.sparse_values[
            backend.sparse_ldlt_source[backend.sparse_ldlt_col_start[col]]
        ]
        for k in range(backend.sparse_ldlt_col_start[col], backend.sparse_ldlt_col_start[col + 1]):
            var idx = backend.sparse_ldlt_source[k]
            var lower = backend.sparse_values[idx]
            var row = backend.sparse_ldlt_rows[k]
            var diag_row = backend.sparse_values[
                backend.sparse_ldlt_source[backend.sparse_ldlt_col_start[row]]
            ]
            if _entries_asymmetric(
                lower, backend.sparse_values[backend.sparse_ldlt_mirror[k]], diag_row, diag_col
            ):
                return False
            backend.sparse_ldlt_values[k] = lower
    backend.sparse_ldlt_active = backend.sparse_ldlt.factorize(backend.sparse_ldlt_values)
    if not backend.sparse_ldlt_active:
        _report_sparse_ldlt_rejection(backend, backend.sparse_ldlt_values, False)
    return backend.sparse_ldlt_active


def _loaded_count(backend: LinearSolverBackend) -> Int:
    var tag = backend.system_tag
    if tag == AnalysisSystemTag.BandGeneral:
        return len(backend.band_general_values)
    elif tag == AnalysisSystemTag.BandSPD:
        return len(backend.band_spd_values)
    elif tag == AnalysisSystemTag.ProfileSPD:
        return len(backend.profile_values)
    elif tag == AnalysisSystemTag.FullGeneral:
        return len(backend.dense_matrix_flat)
    return len(backend.sparse_values)


def _hash_loaded(backend: LinearSolverBackend) -> UInt64:
    var tag = backend.system_tag
    if tag == AnalysisSystemTag.BandGeneral:
        return hash_values(backend.band_general_values)
    elif tag == AnalysisSystemTag.BandSPD:
        return hash_values(backend.band_spd_values)
    elif tag == AnalysisSystemTag.ProfileSPD:
        return hash_values(backend.profile_values)
    elif tag == AnalysisSystemTag.FullGeneral:
        return hash_values(backend.dense_matrix_flat)
    return hash_values(backend.sparse_values)


def _loaded_matches_kept(backend: LinearSolverBackend) -> Bool:
    """True when the loaded matrix has the bits of the remembered one."""
    var tag = backend.system_tag
    if tag == AnalysisSystemTag.BandGeneral:
        return _same_bits(backend.band_general_values, backend.reuse.values)
    elif tag == AnalysisSystemTag.BandSPD:
        return _same_bits(backend.band_spd_values, backend.reuse.values)
    elif tag == AnalysisSystemTag.ProfileSPD:
        return _same_bits(backend.profile_values, backend.reuse.values)
    elif tag == AnalysisSystemTag.FullGeneral:
        return _same_bits(backend.dense_matrix_flat, backend.reuse.values)
    return _same_bits(backend.sparse_values, backend.reuse.values)


def _keep_loaded_values(mut backend: LinearSolverBackend):
    var tag = backend.system_tag
    if tag == AnalysisSystemTag.BandGeneral:
        _copy_values(backend.band_general_values, backend.reuse.values)
    elif tag == AnalysisSystemTag.BandSPD:
        _copy_values(backend.band_spd_values, backend.reuse.values)
    elif tag == AnalysisSystemTag.ProfileSPD:
        _copy_values(backend.profile_values, backend.reuse.values)
    elif tag == AnalysisSystemTag.FullGeneral:
        _copy_values(backend.dense_matrix_flat, backend.reuse.values)
    else:
        _copy_values(backend.sparse_values, backend.reuse.values)


def _keep_factors(mut backend: LinearSolverBackend, mut metrics: RuntimeProfileMetrics):
    """Solve with the current factors, which belong to the remembered matrix.
    That factorization succeeded with a usable pivot at every step."""
    backend.factorized = True
    backend.dense_failed_pivot = -1
    backend.lapack_rhs_unchanged = False
    backend.reuse.note_hit()
    if metrics.enabled:
        metrics.tangent_factorizations_skipped += 1


def reuse_hashing(mut backend: LinearSolverBackend) -> Bool:
    """True when the next factorization should hash its matrix to look for
    reusable factors. False while reuse is off, or while hashing backs off
    after misses; such a call counts toward the pause. Call it once per
    factorization. A driver that folds the hash into forming its matrix calls
    it first, then `try_factorize_pattern_hashed` or `factorize_pattern_now`.
    """
    return backend.reuse.enabled and not backend.reuse.bypass()


def try_factorize_loaded(
    mut backend: LinearSolverBackend,
    mut metrics: RuntimeProfileMetrics,
    minimum_dense_pivot: Float64 = 0.0,
) -> Bool:
    """Factor the loaded matrix. Keeps the current factors instead when they
    were made from a loaded matrix with the same bits."""
    if not backend.initialized:
        abort("linear solver backend not initialized")
    if not reuse_hashing(backend):
        return _factorize_loaded_now(backend, metrics, minimum_dense_pivot)
    var pivot_bits = bitcast[DType.uint64, 1](minimum_dense_pivot)
    var hash = _hash_loaded(backend)
    var compared = backend.reuse.source == _REUSE_LOADED and backend.reuse.pivot_bits == pivot_bits
    var same_hash = compared and backend.reuse.hash == hash
    var hash_only = same_hash and not backend.reuse.has_values
    if same_hash and backend.reuse.has_values and _loaded_matches_kept(backend):
        _keep_factors(backend, metrics)
        return True
    if not _factorize_loaded_now(backend, metrics, minimum_dense_pivot):
        return False
    if backend.lapack_rhs_unchanged:
        return True
    # A large matrix that only kept its hash repeats now; keep its values.
    if not hash_only and backend.reuse.back_off_after_miss(compared):
        return True
    var keep_values = same_hash or _loaded_count(backend) <= FACTOR_REUSE_KEEP_LIMIT
    backend.reuse.keep(_REUSE_LOADED, hash, pivot_bits, keep_values)
    if keep_values:
        _keep_loaded_values(backend)
    return True


def _keep_pattern_factors(
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    values: List[Float64],
    hash: UInt64,
    mut metrics: RuntimeProfileMetrics,
) -> Bool:
    """True when the current factors were made from pattern values with the
    bits of `values`. They then become the active factorization."""
    if not (
        backend.reuse.source == _REUSE_PATTERN
        and backend.reuse.hash == hash
        and backend.reuse.has_values
        and _same_bits(values, backend.reuse.values)
    ):
        return False
    if not backend.factorized:
        # The loaded matrix changed since then. Load these values again so
        # that it matches the factors.
        load_pattern_values(backend, pattern, values)
    _keep_factors(backend, metrics)
    return True


def factorize_pattern_now(
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    values: List[Float64],
    mut metrics: RuntimeProfileMetrics,
    first_rhs: LDLTFirstRHSRequest = None,
) -> Bool:
    """Load `values` over `pattern` and factor them without looking for
    reusable factors, for a factorization that `reuse_hashing` turned away."""
    load_pattern_values(backend, pattern, values)
    return _factorize_loaded_now(backend, metrics, 0.0, first_rhs)


def _factorize_pattern_or_keep(
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    values: List[Float64],
    hash: UInt64,
    mut metrics: RuntimeProfileMetrics,
    mut keep_values: Bool,
    first_rhs: LDLTFirstRHSRequest = None,
) -> Bool:
    """Keep the current factors when they were made from pattern values with
    the bits of `values`, whose hash is `hash`. Otherwise load and factor
    `values`, and set `keep_values` when the caller must store them as the
    remembered matrix."""
    keep_values = False
    if not backend.reuse.enabled:
        return factorize_pattern_now(backend, pattern, values, metrics, first_rhs)
    var compared = backend.reuse.source == _REUSE_PATTERN
    var same_hash = compared and backend.reuse.hash == hash
    var hash_only = same_hash and not backend.reuse.has_values
    if _keep_pattern_factors(backend, pattern, values, hash, metrics):
        # Identical factors say nothing about the current residual.
        if first_rhs:
            first_rhs.value()[].forwarded = False
        return True
    if not factorize_pattern_now(backend, pattern, values, metrics, first_rhs):
        return False
    if backend.lapack_rhs_unchanged:
        return True
    # A large matrix that only kept its hash repeats now; keep its values.
    if not hash_only and backend.reuse.back_off_after_miss(compared):
        return True
    keep_values = same_hash or len(values) <= FACTOR_REUSE_KEEP_LIMIT
    backend.reuse.keep(_REUSE_PATTERN, hash, 0, keep_values)
    return True


def try_factorize_pattern(
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    values: List[Float64],
    mut metrics: RuntimeProfileMetrics,
    first_rhs: LDLTFirstRHSRequest = None,
) -> Bool:
    """Load `values` over `pattern` and factor them. Keeps the current factors,
    and skips the load, when they were made from pattern values with the same
    bits."""
    if not reuse_hashing(backend):
        return factorize_pattern_now(backend, pattern, values, metrics, first_rhs)
    var keep_values = False
    if not _factorize_pattern_or_keep(
        backend, pattern, values, hash_values(values), metrics, keep_values, first_rhs
    ):
        return False
    if keep_values:
        _copy_values(values, backend.reuse.values)
    return True


def try_factorize_pattern_hashed(
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    mut values: List[Float64],
    hash: UInt64,
    mut metrics: RuntimeProfileMetrics,
    first_rhs: LDLTFirstRHSRequest = None,
) -> Bool:
    """`try_factorize_pattern` for values whose `hash_values` hash the caller
    computed while forming them, once `reuse_hashing` returned True. To keep
    the values it swaps them out of `values`, which then holds stale values
    of any length."""
    var keep_values = False
    if not _factorize_pattern_or_keep(
        backend, pattern, values, hash, metrics, keep_values, first_rhs
    ):
        return False
    if keep_values:
        swap(values, backend.reuse.values)
    return True


def _factorize_loaded_now(
    mut backend: LinearSolverBackend,
    mut metrics: RuntimeProfileMetrics,
    minimum_dense_pivot: Float64,
    first_rhs: LDLTFirstRHSRequest = None,
) -> Bool:
    """Factor the loaded matrix, replacing the current factors, and record
    the factorization in `backend.stats`."""
    if first_rhs:
        first_rhs.value()[].forwarded = False
    var factored: Bool
    if backend.free_count < LINEAR_TIMING_MIN_EQUATIONS:
        factored = _factorize_loaded_unmeasured(backend, metrics, minimum_dense_pivot, first_rhs)
    else:
        var start = Int(perf_counter_ns())
        var symbolic_before = backend.stats.symbolic_ns
        factored = _factorize_loaded_unmeasured(backend, metrics, minimum_dense_pivot, first_rhs)
        var elapsed = Int(perf_counter_ns()) - start
        backend.stats.factor_ns += elapsed - (backend.stats.symbolic_ns - symbolic_before)
    if factored:
        backend.stats.factorizations += 1
        _note_factor_structure(backend)
    return factored


def _factorize_loaded_unmeasured(
    mut backend: LinearSolverBackend,
    mut metrics: RuntimeProfileMetrics,
    minimum_dense_pivot: Float64,
    first_rhs: LDLTFirstRHSRequest = None,
) -> Bool:
    """Factor the loaded matrix, replacing the current factors."""
    if not backend.initialized:
        abort("linear solver backend not initialized")

    backend.reuse.source = _REUSE_NONE
    backend.factorized = False
    backend.dense_failed_pivot = -1
    # OpenSees LAPACK wrappers return 1 - INFO. INFO == 1 leaves X = B.
    backend.lapack_rhs_unchanged = False
    if backend.gpu_required:
        if not _try_factorize_sparse_ldlt(backend) or not (
            backend.sparse_ldlt.uses_gpu() or backend.sparse_ldlt.calibrated_cpu()
        ):
            return False
    elif backend.system_tag == AnalysisSystemTag.Diagonal:
        if backend.diagonal_tolerance_checked:
            for pivot in backend.diagonal:
                if abs(pivot) <= 1.0e-18:
                    return False
        for i in range(backend.free_count):
            backend.diagonal[i] = 1.0 / backend.diagonal[i]
    elif backend.system_tag == AnalysisSystemTag.BandGeneral:
        if backend.use_band_lapack:
            try:
                var status = backend.band_lapack.factorize(
                    backend.band_general_values,
                    backend.free_count,
                    backend.band_general_half_bandwidth,
                )
                if status != 0:
                    backend.dense_failed_pivot = status - 1
                    if status != 1:
                        return False
                    backend.lapack_rhs_unchanged = True
            except:
                return False
        elif not _try_factorize_band_general_loaded(backend):
            if backend.dense_failed_pivot != 0:
                return False
            backend.lapack_rhs_unchanged = True
    elif backend.system_tag == AnalysisSystemTag.BandSPD:
        if not _factorize_band_spd_loaded(backend):
            if backend.dense_failed_pivot != 0:
                return False
            backend.lapack_rhs_unchanged = True
    elif backend.system_tag == AnalysisSystemTag.ProfileSPD:
        if not _factorize_profile_spd_loaded(backend):
            return False
    elif backend.system_tag == AnalysisSystemTag.SuperLU:
        if backend.use_superlu:
            try:
                if not backend.superlu.factorize(
                    backend.free_count,
                    backend.sparse_col_start,
                    backend.sparse_row_indices,
                    backend.sparse_values,
                    backend.superlu_perm_spec,
                ):
                    return False
            except:
                return False
        elif not _try_factorize_sparse_ldlt(backend) and not _factorize_sparse_unsymmetric_loaded(
            backend
        ):
            return False
    elif backend.system_tag == AnalysisSystemTag.UmfPack:
        if backend.use_rocking_umfpack:
            try:
                if not backend.rocking_umfpack.factorize(
                    backend.free_count,
                    backend.sparse_col_start,
                    backend.sparse_row_indices,
                    backend.sparse_values,
                ):
                    return False
            except:
                return False
        elif not _try_factorize_sparse_ldlt(backend) and not _factorize_sparse_unsymmetric_loaded(
            backend
        ):
            return False
    elif backend.system_tag == AnalysisSystemTag.SparseSYM:
        if not _try_factorize_sparse_ldlt(
            backend, first_rhs
        ) and not _factorize_sparse_symmetric_loaded(backend):
            return False
    elif backend.system_tag == AnalysisSystemTag.FullGeneral:
        if not _try_factorize_dense_unsymmetric_loaded(backend, minimum_dense_pivot):
            if backend.dense_failed_pivot != 0:
                return False
            backend.lapack_rhs_unchanged = True
    else:
        abort("unsupported analysis system tag")

    backend.factorized = True
    if backend.sparse_ldlt_active and backend.sparse_ldlt.uses_gpu():
        metrics.gpu_factorizations += 1
    elif backend.sparse_ldlt_active and backend.sparse_ldlt.calibrated_cpu():
        metrics.calibrated_cpu_factorizations += 1
    if metrics.enabled:
        metrics.tangent_factorizations += 1
    _update_active_structure_metrics(backend, metrics)
    return True


def factorize_loaded(mut backend: LinearSolverBackend, mut metrics: RuntimeProfileMetrics) raises:
    if not try_factorize_loaded(backend, metrics):
        raise analysis_failure("linear system factorization failed")


def factorize_from_full_matrix(
    mut backend: LinearSolverBackend,
    K_full: List[List[Float64]],
    free: List[Int],
    mut metrics: RuntimeProfileMetrics,
) raises:
    if not backend.initialized:
        abort("linear solver backend not initialized")
    _validate_full_matrix_and_free(K_full, free, backend.free_count)

    if (
        backend.system_tag != AnalysisSystemTag.FullGeneral
        and backend.system_tag != AnalysisSystemTag.BandGeneral
        and backend.system_tag != AnalysisSystemTag.BandSPD
        and backend.system_tag != AnalysisSystemTag.ProfileSPD
        and backend.system_tag != AnalysisSystemTag.SuperLU
        and backend.system_tag != AnalysisSystemTag.UmfPack
        and backend.system_tag != AnalysisSystemTag.SparseSYM
    ):
        var A_fallback = _extract_free_submatrix(K_full, free)
        factorize(backend, A_fallback, metrics)
        return
    _load_from_full_matrix(backend, K_full, free)
    factorize_loaded(backend, metrics)


def refactor_from_full_matrix_if_needed(
    mut backend: LinearSolverBackend,
    K_full: List[List[Float64]],
    free: List[Int],
    matrix_changed: Bool,
    mut metrics: RuntimeProfileMetrics,
    force_refactor: Bool = False,
) raises -> Bool:
    var needs_refactor = force_refactor or not backend.factorized or matrix_changed
    if _force_refactor_every_solve(backend):
        needs_refactor = True
    if needs_refactor:
        factorize_from_full_matrix(backend, K_full, free, metrics)
    return needs_refactor


def _note_factor_structure(mut backend: LinearSolverBackend):
    """Record which kernel factored the system and the size of its factor."""
    ref stats = backend.stats
    var n = backend.free_count
    var tag = backend.system_tag
    stats.set_structure(tag, LinearKernel.Unknown, n, 0)
    if backend.sparse_ldlt_active:
        ref ldlt = backend.sparse_ldlt
        stats.kernel = LinearKernel.SparseLDLTGPU if ldlt.uses_gpu() else LinearKernel.SparseLDLT
        stats.factor_nnz = ldlt.factor_nnz()
        stats.factor_flops = ldlt.factor_flops()
        stats.supernodes = ldlt.supernode_count()
        stats.largest_supernode = ldlt.largest_supernode()
        stats.largest_front = ldlt.largest_front()
        stats.etree_height = ldlt.panel_tree_height()
        stats.etree_leaves = ldlt.panel_tree_leaves()
        stats.etree_roots = ldlt.panel_tree_roots()
    elif tag == AnalysisSystemTag.Diagonal:
        stats.kernel = LinearKernel.Diagonal
        stats.factor_nnz = n
    elif tag == AnalysisSystemTag.BandGeneral:
        var half_bw = backend.band_general_half_bandwidth
        if backend.band_general_dense_fallback:
            stats.kernel = LinearKernel.DenseLU
            stats.factor_nnz = n * n
        elif backend.band_general_pivoted or backend.use_band_lapack:
            stats.kernel = LinearKernel.BandLUPivoted
            stats.factor_nnz = n * _band_lu_layout(n, half_bw).width
        else:
            stats.kernel = LinearKernel.BandLU
            stats.factor_nnz = n * (2 * half_bw + 1)
    elif tag == AnalysisSystemTag.BandSPD:
        stats.kernel = LinearKernel.BandSPD
        stats.factor_nnz = n * (backend.band_spd_half_bandwidth + 1)
    elif tag == AnalysisSystemTag.ProfileSPD:
        stats.kernel = LinearKernel.ProfileSPD
        stats.factor_nnz = len(backend.profile_values)
    elif tag == AnalysisSystemTag.FullGeneral:
        stats.kernel = LinearKernel.DenseLU
        stats.factor_nnz = n * n
    elif tag == AnalysisSystemTag.SuperLU or tag == AnalysisSystemTag.UmfPack:
        stats.kernel = LinearKernel.SparseLU
        if len(backend.sparse_lu) != 0 and backend.sparse_lu[0].active:
            stats.factor_nnz = backend.sparse_lu[0].factor_nnz
        else:
            stats.factor_nnz = len(backend.sparse_factor_col_indices)
    elif tag == AnalysisSystemTag.SparseSYM:
        stats.kernel = LinearKernel.SparseSymmetricElimination
        stats.factor_nnz = len(backend.sparse_factor_col_indices)


def collect_linear_solver_stats(
    mut backend: LinearSolverBackend, mut metrics: RuntimeProfileMetrics
):
    """Move the backend's linear solver statistics into the run metrics.

    Call before the backend is cleared, saved to the stage cache, or dropped.
    """
    metrics.linear.take_from(backend.stats)


def _update_active_structure_metrics(
    backend: LinearSolverBackend, mut metrics: RuntimeProfileMetrics
):
    if not metrics.enabled:
        return
    metrics.active_bandwidth = 0
    metrics.active_nnz = 0
    metrics.active_profile_size = 0
    if backend.system_tag == AnalysisSystemTag.Diagonal:
        metrics.active_nnz = backend.free_count
    elif backend.system_tag == AnalysisSystemTag.BandGeneral:
        metrics.active_bandwidth = backend.band_general_half_bandwidth * 2 + 1
    elif backend.system_tag == AnalysisSystemTag.BandSPD:
        metrics.active_bandwidth = backend.band_spd_half_bandwidth * 2 + 1
    elif backend.system_tag == AnalysisSystemTag.ProfileSPD:
        metrics.active_profile_size = len(backend.profile_values)
    elif (
        backend.system_tag == AnalysisSystemTag.SuperLU
        or backend.system_tag == AnalysisSystemTag.UmfPack
        or backend.system_tag == AnalysisSystemTag.SparseSYM
    ):
        metrics.active_nnz = len(backend.sparse_row_indices)


def factorize(
    mut backend: LinearSolverBackend,
    A: List[List[Float64]],
    mut metrics: RuntimeProfileMetrics,
) raises:
    if not backend.initialized:
        abort("linear solver backend not initialized")
    load_reduced_matrix(backend, A)
    factorize_loaded(backend, metrics)


def solve(
    mut backend: LinearSolverBackend,
    rhs: List[Float64],
    mut solution_out: List[Float64],
    forwarded: Bool = False,
):
    backend.stats.solves += 1
    if backend.free_count < LINEAR_TIMING_MIN_EQUATIONS:
        _solve(backend, rhs, solution_out, forwarded)
        return
    var start = Int(perf_counter_ns())
    _solve(backend, rhs, solution_out, forwarded)
    backend.stats.solve_ns += Int(perf_counter_ns()) - start


def _solve(
    mut backend: LinearSolverBackend,
    rhs: List[Float64],
    mut solution_out: List[Float64],
    forwarded: Bool = False,
):
    if not backend.initialized:
        abort("linear solver backend not initialized")
    if not backend.factorized:
        abort("linear solver backend has no active factorization")
    if len(rhs) != backend.free_count:
        abort("linear solver backend rhs size mismatch")
    if backend.lapack_rhs_unchanged:
        solution_out.resize(len(rhs), 0.0)
        for i in range(len(rhs)):
            solution_out[i] = rhs[i]
        return

    if (
        backend.use_superlu
        and not backend.gpu_required
        and backend.system_tag == AnalysisSystemTag.SuperLU
    ):
        _ensure_vector_storage(solution_out, backend.free_count)
        try:
            if not backend.superlu.solve(rhs, solution_out):
                abort("SuperLU solve failed")
        except error:
            abort(String(error))
        return

    if (
        backend.use_rocking_umfpack
        and not backend.gpu_required
        and backend.system_tag == AnalysisSystemTag.UmfPack
    ):
        _ensure_vector_storage(solution_out, backend.free_count)
        try:
            if not backend.rocking_umfpack.solve(rhs, solution_out):
                abort("RockingBC UMFPACK solve failed")
        except error:
            abort(String(error))
        return

    if backend.system_tag == AnalysisSystemTag.Diagonal:
        _ensure_vector_storage(solution_out, backend.free_count)
        for i in range(backend.free_count):
            solution_out[i] = backend.diagonal[i] * rhs[i]
    elif backend.system_tag == AnalysisSystemTag.BandGeneral:
        if backend.use_band_lapack:
            try:
                if not backend.band_lapack.solve(rhs, solution_out):
                    abort("BandGeneral LAPACK solve failed")
            except error:
                abort(String(error))
        elif backend.band_general_dense_fallback:
            _solve_dense_unsymmetric(backend, rhs, solution_out)
        elif backend.band_general_pivoted:
            _solve_band_general_pivoted(backend, rhs, solution_out)
        else:
            _solve_band_general(backend, rhs, solution_out)
    elif backend.system_tag == AnalysisSystemTag.BandSPD:
        _solve_band_spd(backend, rhs, solution_out)
    elif backend.system_tag == AnalysisSystemTag.ProfileSPD:
        _solve_profile_spd(backend, rhs, solution_out)
    elif backend.sparse_ldlt_active and (
        backend.system_tag == AnalysisSystemTag.SuperLU
        or backend.system_tag == AnalysisSystemTag.UmfPack
        or backend.system_tag == AnalysisSystemTag.SparseSYM
    ):
        _ensure_vector_storage(solution_out, backend.free_count)
        backend.sparse_ldlt.solve(rhs, solution_out, forwarded)
    elif backend.system_tag == AnalysisSystemTag.SuperLU:
        _solve_sparse_unsymmetric(backend, rhs, solution_out)
    elif backend.system_tag == AnalysisSystemTag.UmfPack:
        _solve_sparse_unsymmetric(backend, rhs, solution_out)
    elif backend.system_tag == AnalysisSystemTag.FullGeneral:
        _solve_dense_unsymmetric(backend, rhs, solution_out)
    elif backend.system_tag == AnalysisSystemTag.SparseSYM:
        _solve_sparse_symmetric(backend, rhs, solution_out)
    else:
        abort("unsupported analysis system tag")


def refactor_if_needed(
    mut backend: LinearSolverBackend,
    A: List[List[Float64]],
    matrix_changed: Bool,
    mut metrics: RuntimeProfileMetrics,
    force_refactor: Bool = False,
) raises -> Bool:
    var needs_refactor = force_refactor or not backend.factorized or matrix_changed
    if _force_refactor_every_solve(backend):
        needs_refactor = True
    if needs_refactor:
        factorize(backend, A, metrics)
    return needs_refactor


def refactor_loaded_if_needed(
    mut backend: LinearSolverBackend,
    matrix_changed: Bool,
    mut metrics: RuntimeProfileMetrics,
    force_refactor: Bool = False,
) -> Bool:
    # OpenSees' UmfPack factors before every solve (UmfpackGenLinSolver::solve).
    # A factorized backend still holds the factors of exactly the loaded
    # matrix, and factoring it again would give the same bits, so they stay
    # unless reuse is off.
    var needs_refactor = force_refactor or not backend.factorized or matrix_changed
    if not backend.reuse.enabled and _force_refactor_every_solve(backend):
        needs_refactor = True
    if needs_refactor:
        return try_factorize_loaded(backend, metrics)
    return True


def clear(mut backend: LinearSolverBackend):
    backend.system_tag = AnalysisSystemTag.Unknown
    backend.free_count = 0
    backend.initialized = False
    backend.factorized = False
    backend.reuse.reset()
    backend.pattern_symmetry_verified = False
    backend.reuse.enabled = False
    backend.reuse.values.clear()
    backend.diagonal.clear()
    backend.lu_matrix.clear()
    backend.chol_matrix.clear()
    backend.dense_matrix_flat.clear()
    backend.dense_factors_flat.clear()
    backend.lu_pivots.clear()
    backend.solve_work.clear()
    backend.sparse_symbolic_ready = False
    _reset_sparse_factors(backend)
    backend.sparse_col_start.clear()
    backend.sparse_row_indices.clear()
    backend.sparse_values.clear()
    backend.sparse_col_permutation.clear()
    backend.sparse_rhs_work.clear()
    backend.sparse_solution_work.clear()
    backend.sparse_factor_row_start.clear()
    backend.sparse_factor_col_indices.clear()
    backend.sparse_factor_values.clear()
    backend.sparse_factor_diag_indices.clear()
    backend.sparse_row_permutation.clear()
    backend.band_general_half_bandwidth = 0
    backend.band_general_values.clear()
    backend.band_general_factors.clear()
    backend.band_general_dense_fallback = False
    backend.band_general_pivoted = False
    backend.band_general_expect_pivot = False
    backend.band_lu_values.clear()
    backend.band_lu_lower.clear()
    backend.band_lu_pivots.clear()
    backend.band_spd_half_bandwidth = 0
    backend.band_spd_values.clear()
    backend.band_spd_factors.clear()
    backend.profile_symbolic_ready = False
    backend.profile_col_start.clear()
    backend.profile_first_row.clear()
    backend.profile_next_column.clear()
    backend.profile_values.clear()
    backend.profile_factors.clear()
    backend.pattern_nnz = -1
    backend.pattern_slot_map.clear()
    backend.pattern_transpose.clear()


def _pattern_system_is_symmetric(system_tag: Int) -> Bool:
    return (
        system_tag == AnalysisSystemTag.BandSPD
        or system_tag == AnalysisSystemTag.ProfileSPD
        or system_tag == AnalysisSystemTag.SparseSYM
    )


struct _SparseStageCache(Movable):
    """Retain one LDLT workspace for consecutive stages of a model.

    A GPU workspace also keeps its device context, buffers and schedules.
    """

    var factor: Optional[SparseLDLT]
    var gpu: Bool
    var pattern: SparsePattern
    var slot_map: List[Int]
    var transpose: List[Int]
    var col_start: List[Int]
    var rows: List[Int]
    var threads: Int

    def __init__(out self):
        self.factor = None
        self.pattern = SparsePattern()
        self.slot_map = []
        self.transpose = []
        self.col_start = []
        self.rows = []
        self.threads = 0
        self.gpu = False

    def release_gpu(mut self):
        """Free a kept device context that the next stage cannot reuse."""
        if self.gpu:
            self = _SparseStageCache()

    def restore(mut self, mut backend: LinearSolverBackend, pattern: SparsePattern) -> Bool:
        if not self.factor:
            return False
        if (
            self.threads != solver_thread_count()
            or self.gpu != backend.gpu_required
            or self.pattern.n != pattern.n
            or not _same_indices(self.pattern.row_start, pattern.row_start)
            or not _same_indices(self.pattern.col_index, pattern.col_index)
            or not _same_indices(self.pattern.diag_slot, pattern.diag_slot)
        ):
            self = _SparseStageCache()
            return False
        backend.pattern_nnz = pattern.nnz()
        swap(self.slot_map, backend.pattern_slot_map)
        swap(self.transpose, backend.pattern_transpose)
        swap(self.col_start, backend.sparse_col_start)
        swap(self.rows, backend.sparse_row_indices)
        resize_huge(backend.sparse_values, len(backend.sparse_row_indices), 0.0)
        backend.sparse_col_permutation.clear()
        _ensure_vector_storage(backend.sparse_rhs_work, pattern.n)
        _ensure_vector_storage(backend.sparse_solution_work, pattern.n)
        backend.sparse_symbolic_ready = True
        _reset_sparse_factors(backend)
        backend.sparse_ldlt = self.factor.take()
        # The new stage still needs its own numeric factorization.
        backend.sparse_ldlt_state = 1
        _report_sparse_ldlt(backend, len(backend.sparse_row_indices))
        if self.gpu and getenv("STRUT_VERBOSE") == "1":
            print("sparse LDLT GPU analysis reused from the previous stage")
        return True

    def save(mut self, mut backend: LinearSolverBackend, mut pattern: SparsePattern):
        # The backend gives its symbolic structure and factors to the cache.
        backend.reuse.reset()
        backend.pattern_symmetry_verified = False
        self.threads = solver_thread_count()
        self.gpu = backend.gpu_required
        swap(self.pattern, pattern)
        swap(self.slot_map, backend.pattern_slot_map)
        swap(self.transpose, backend.pattern_transpose)
        swap(self.col_start, backend.sparse_col_start)
        swap(self.rows, backend.sparse_row_indices)
        var saved = SparseLDLT(self.threads)
        swap(saved, backend.sparse_ldlt)
        self.factor = saved^


def _destroy_sparse_stage_cache(pointer: SparseStageCachePointer):
    var cache = pointer.unsafe_bitcast[_SparseStageCache]()
    cache.unsafe_deinit_pointee()
    cache.unsafe_free()


def save_sparse_stage(
    mut storage: SparseStageStorage, mut backend: LinearSolverBackend, mut pattern: SparsePattern
):
    if backend.sparse_ldlt_state != 1 or not _can_reuse_sparse_stage(backend, pattern):
        return
    if not storage.pointer:
        var cache = unsafe_alloc[_SparseStageCache](1)
        cache.unsafe_write(_SparseStageCache())
        storage.pointer = cache.unsafe_bitcast[UInt8]()
        storage.destroy = _destroy_sparse_stage_cache
    storage.pointer.unsafe_value().unsafe_bitcast[_SparseStageCache]()[].save(backend, pattern)


def _same_indices(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _can_reuse_sparse_stage(backend: LinearSolverBackend, pattern: SparsePattern) -> Bool:
    return (
        backend.system_tag == AnalysisSystemTag.SparseSYM
        # Device setup dominates a GPU stage at any size.
        and (backend.gpu_required or pattern.nnz() >= SPARSE_REUSE_MIN_NNZ)
        and getenv("STRUT_LDLT_NESDIS") == ""
        and getenv("STRUT_LINEAR_TRACE") == ""
        and getenv("STRUT_DUMP_SPARSE_PATTERN") == ""
    )


def initialize_symbolic_from_pattern(
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    mut stage_cache: SparseStageStorage,
    minimum_band_half_width: Int = 0,
):
    """Build the backend's symbolic storage from the shared reduced pattern.

    Every pattern slot gets a storage index in `pattern_slot_map` (computed
    once), so `load_pattern_values` / `add_pattern_values` never search and
    never drop entries: the band, profile, or CSC structure is sized from the
    pattern itself (including MPC-expanded couplings).
    """
    if not backend.initialized:
        abort("linear solver backend not initialized")
    if pattern.n != backend.free_count:
        abort("linear solver backend pattern size mismatch")
    # The same pattern values can load into a different layout now.
    backend.reuse.reset()
    backend.pattern_symmetry_verified = False
    if stage_cache.pointer:
        var cache = stage_cache.pointer.unsafe_value().unsafe_bitcast[_SparseStageCache]()
        if not _can_reuse_sparse_stage(backend, pattern):
            # Free the device before this stage builds its own context.
            cache[].release_gpu()
        elif cache[].restore(backend, pattern):
            return
    var n = pattern.n
    var nnz = pattern.nnz()
    backend.pattern_nnz = nnz
    var tag = backend.system_tag
    if tag == AnalysisSystemTag.Diagonal:
        backend.pattern_slot_map.clear()
        backend.pattern_transpose.clear()
        return
    resize_huge(backend.pattern_slot_map, nnz, -1)
    if (
        _pattern_system_is_symmetric(tag)
        or tag == AnalysisSystemTag.SuperLU
        or tag == AnalysisSystemTag.UmfPack
    ):
        backend.pattern_transpose = build_transpose_slots(pattern)
    else:
        backend.pattern_transpose.clear()

    if tag == AnalysisSystemTag.BandGeneral:
        var half_bw = minimum_band_half_width
        for i in range(n):
            for s in range(pattern.row_start[i], pattern.row_start[i + 1]):
                var diff = pattern.col_index[s] - i
                if diff < 0:
                    diff = -diff
                if diff > half_bw:
                    half_bw = diff
        backend.band_general_half_bandwidth = half_bw
        _ensure_banded_general_storage(backend, n, half_bw)
        backend.band_general_dense_fallback = False
        for i in range(n):
            for s in range(pattern.row_start[i], pattern.row_start[i + 1]):
                backend.pattern_slot_map[s] = _band_general_slot(half_bw, i, pattern.col_index[s])
        return

    if tag == AnalysisSystemTag.BandSPD:
        var half_bw = 0
        for i in range(n):
            var diff = i - pattern.col_index[pattern.row_start[i]]
            if diff > half_bw:
                half_bw = diff
        backend.band_spd_half_bandwidth = half_bw
        _ensure_banded_spd_storage(backend, n, half_bw)
        for i in range(n):
            for s in range(pattern.row_start[i], pattern.row_start[i + 1]):
                var col = pattern.col_index[s]
                if col <= i:
                    backend.pattern_slot_map[s] = _band_spd_slot(half_bw, i, col)
        return

    if tag == AnalysisSystemTag.ProfileSPD:
        backend.profile_first_row.resize(n, 0)
        backend.profile_col_start.resize(n + 1, 0)
        backend.profile_col_start[0] = 0
        for c in range(n):
            var first = pattern.col_index[pattern.row_start[c]]
            if first > c:
                first = c
            backend.profile_first_row[c] = first
            backend.profile_col_start[c + 1] = backend.profile_col_start[c] + (c - first + 1)
        resize_huge(backend.profile_values, backend.profile_col_start[n], 0.0)
        _prepare_profile_back_substitution(backend)
        backend.profile_symbolic_ready = True
        for i in range(n):
            for s in range(pattern.row_start[i], pattern.row_start[i + 1]):
                var col = pattern.col_index[s]
                if col <= i:
                    backend.pattern_slot_map[s] = backend.profile_col_start[i] + (
                        col - backend.profile_first_row[i]
                    )
        return

    if (
        tag == AnalysisSystemTag.SuperLU
        or tag == AnalysisSystemTag.UmfPack
        or tag == AnalysisSystemTag.SparseSYM
    ):
        if tag == AnalysisSystemTag.SparseSYM:
            backend.sparse_col_start.resize(n + 1, 0)
            backend.sparse_col_start[0] = 0
            for j in range(n):
                backend.sparse_col_start[j + 1] = backend.sparse_col_start[j] + (
                    pattern.row_start[j + 1] - pattern.diag_slot[j]
                )
            resize_huge(backend.sparse_row_indices, backend.sparse_col_start[n], 0)
            var write = 0
            for j in range(n):
                for s in range(pattern.diag_slot[j], pattern.row_start[j + 1]):
                    backend.sparse_row_indices[write] = pattern.col_index[s]
                    write += 1
            for i in range(n):
                for s in range(pattern.row_start[i], pattern.row_start[i + 1]):
                    var col = pattern.col_index[s]
                    if col <= i:
                        backend.pattern_slot_map[s] = backend.sparse_col_start[col] + (
                            backend.pattern_transpose[s] - pattern.diag_slot[col]
                        )
        else:
            # Structural symmetry: CSC column j has the rows of CSR row j.
            backend.sparse_col_start = pattern.row_start.copy()
            backend.sparse_row_indices = copy_huge(pattern.col_index)
            for s in range(nnz):
                backend.pattern_slot_map[s] = backend.pattern_transpose[s]
        backend.sparse_col_permutation.clear()
        resize_huge(backend.sparse_values, len(backend.sparse_row_indices), 0.0)
        _ensure_vector_storage(backend.sparse_rhs_work, n)
        _ensure_vector_storage(backend.sparse_solution_work, n)
        backend.sparse_symbolic_ready = True
        _reset_sparse_factors(backend)
        return

    if tag == AnalysisSystemTag.FullGeneral:
        _ensure_dense_flat_storage(backend.dense_matrix_flat, n)
        for i in range(n):
            for s in range(pattern.row_start[i], pattern.row_start[i + 1]):
                backend.pattern_slot_map[s] = _dense_flat_index(n, i, pattern.col_index[s])
        return

    abort("unsupported analysis system tag")


def _load_sparse_symmetric_pattern(
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    values: List[Float64],
    scale: Float64,
):
    # Upper CSR rows enumerate the lower CSC columns in storage order. For
    # each entry use its lower value, as in add_pattern_values. Blocks of rows
    # load in parallel; each stops at its first asymmetric entry, and the
    # lowest such row is reported, as a serial pass would.
    var n = pattern.n
    var row_start = unsafe_untrack(pattern.row_start.unsafe_ptr())
    var diag_slot = unsafe_untrack(pattern.diag_slot.unsafe_ptr())
    var columns = unsafe_untrack(pattern.col_index.unsafe_ptr())
    var transpose = unsafe_untrack(backend.pattern_transpose.unsafe_ptr())
    var csc_start = unsafe_untrack(backend.sparse_col_start.unsafe_ptr())
    var src = unsafe_untrack(values.unsafe_ptr())
    var dst = unsafe_untrack(backend.sparse_values.unsafe_ptr())
    var workers = bulk_workers(len(values))
    if (
        backend.symmetric_tangents
        and backend.pattern_symmetry_verified
        and getenv("STRUT_SYMMETRIC_LOAD") != "0"
    ):

        def load_sym(worker: Int) {imm}:
            for i in range(bulk_begin(n, worker, workers), bulk_begin(n, worker + 1, workers)):
                var diag = diag_slot[unsafe_offset=i]
                var end = row_start[unsafe_offset=i + 1]
                var out_slot = csc_start[unsafe_offset=i]
                for s in range(diag, end):
                    dst[unsafe_offset=out_slot] = 0.0 + scale * src[unsafe_offset=s]
                    out_slot += 1

        strut_parallelize(load_sym, workers)
        backend.factorized = False
        return
    var first_bad = List[Int](length=workers, fill=-1)
    var bad_out = unsafe_untrack(first_bad.unsafe_ptr())

    def load(worker: Int) {imm}:
        for i in range(bulk_begin(n, worker, workers), bulk_begin(n, worker + 1, workers)):
            var diag = diag_slot[unsafe_offset=i]
            var end = row_start[unsafe_offset=i + 1]
            var out_slot = csc_start[unsafe_offset=i]
            var diagonal = src[unsafe_offset=diag]
            dst[unsafe_offset=out_slot] = 0.0 + scale * diagonal
            for s in range(diag + 1, end):
                var lower = src[unsafe_offset=transpose[unsafe_offset=s]]
                var upper = src[unsafe_offset=s]
                var col = columns[unsafe_offset=s]
                var mirror_diagonal = src[unsafe_offset=diag_slot[unsafe_offset=col]]
                if _entries_asymmetric(lower, upper, diagonal, mirror_diagonal):
                    bad_out[unsafe_offset=worker] = s
                    return
                out_slot += 1
                dst[unsafe_offset=out_slot] = 0.0 + scale * lower

    strut_parallelize(load, workers)
    for worker in range(workers):
        var s = first_bad[worker]
        if s >= 0:
            var i = bulk_begin(n, worker, workers)
            while pattern.row_start[i + 1] <= s:
                i += 1
            var col = pattern.col_index[s]
            abort(
                _pattern_asymmetry_detail(
                    "SparseSYM",
                    i,
                    col,
                    values[s],
                    values[backend.pattern_transpose[s]],
                    values[pattern.diag_slot[i]],
                    values[pattern.diag_slot[col]],
                )
            )
    backend.pattern_symmetry_verified = True
    backend.factorized = False


def _pattern_asymmetry_detail(
    system: String,
    row: Int,
    col: Int,
    upper: Float64,
    lower: Float64,
    diag_row: Float64,
    diag_col: Float64,
) -> String:
    return (
        system
        + " matrix is not symmetric: entry ("
        + String(row)
        + ", "
        + String(col)
        + ") = "
        + String(upper)
        + " but its mirror = "
        + String(lower)
        + " (diagonals "
        + String(diag_row)
        + ", "
        + String(diag_col)
        + ")"
    )


def can_load_sparse_symmetric_pattern(
    backend: LinearSolverBackend, pattern: SparsePattern, count: Int
) -> Bool:
    return (
        backend.system_tag == AnalysisSystemTag.SparseSYM
        and backend.initialized
        and backend.pattern_nnz == pattern.nnz()
        and count == pattern.nnz()
        and count >= SPARSE_LOAD_MIN_VALUES
    )


# Pack the lower CSR index and the two independent mass-list membership
# flags into one word per CSC entry. The upper CSR index is implicit.
comptime EFFECTIVE_SLOT_LIMIT = 1 << 30
comptime _LOWER_SLOT_MASK: UInt32 = EFFECTIVE_SLOT_LIMIT - 1
comptime _LOWER_MASS: UInt32 = EFFECTIVE_SLOT_LIMIT
comptime _UPPER_MASS: UInt32 = 1 << 31


@always_inline
def pack_effective_source(lower: Int, lower_mass: Bool, upper_mass: Bool) -> UInt32:
    var packed = UInt32(lower)
    if lower_mass:
        packed |= _LOWER_MASS
    if upper_mass:
        packed |= _UPPER_MASS
    return packed


@inline(.never)
def _load_sparse_symmetric_pattern_formed[
    F: def(Int, Bool) -> Float64
](
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    effective_source: List[UInt32],
    form: F,
):
    """Form and load transient values in CSC order, with the usual symmetry check."""
    var n = pattern.n
    var diag_slot = unsafe_untrack(pattern.diag_slot.unsafe_ptr())
    var csc_start = unsafe_untrack(backend.sparse_col_start.unsafe_ptr())
    var columns = unsafe_untrack(pattern.col_index.unsafe_ptr())
    var source = unsafe_untrack(effective_source.unsafe_ptr())
    var dst = unsafe_untrack(backend.sparse_values.unsafe_ptr())
    var workers = bulk_workers(pattern.nnz())
    if (
        backend.symmetric_tangents
        and backend.pattern_symmetry_verified
        and getenv("STRUT_SYMMETRIC_LOAD") != "0"
    ):

        def load_sym(worker: Int) {imm}:
            for i in range(bulk_begin(n, worker, workers), bulk_begin(n, worker + 1, workers)):
                var start = csc_start[unsafe_offset=i]
                var end = csc_start[unsafe_offset=i + 1]
                var diag = diag_slot[unsafe_offset=i]
                for out_slot in range(start, end):
                    var s = diag + out_slot - start
                    var packed = source[unsafe_offset=out_slot]
                    dst[unsafe_offset=out_slot] = 0.0 + form(s, (packed & _UPPER_MASS) != 0)

        strut_parallelize(load_sym, workers)
        backend.factorized = False
        return
    var first_bad = List[Int](length=workers, fill=-1)
    var bad_out = unsafe_untrack(first_bad.unsafe_ptr())

    def load(worker: Int) {imm}:
        for i in range(bulk_begin(n, worker, workers), bulk_begin(n, worker + 1, workers)):
            var start = csc_start[unsafe_offset=i]
            var end = csc_start[unsafe_offset=i + 1]
            var diag = diag_slot[unsafe_offset=i]
            var diagonal = form(diag, (source[unsafe_offset=start] & _UPPER_MASS) != 0)
            dst[unsafe_offset=start] = 0.0 + diagonal
            for out_slot in range(start + 1, end):
                var s = diag + out_slot - start
                var packed = source[unsafe_offset=out_slot]
                var lower = form(Int(packed & _LOWER_SLOT_MASK), (packed & _LOWER_MASS) != 0)
                var upper = form(s, (packed & _UPPER_MASS) != 0)
                # The diagonals can only increase the tolerance. Fetch the
                # mirror diagonal only if the entries alone fail the check.
                if _entries_asymmetric(lower, upper, 0.0, 0.0):
                    var col = columns[unsafe_offset=s]
                    var mirror_start = csc_start[unsafe_offset=col]
                    var mirror_diagonal = form(
                        diag_slot[unsafe_offset=col],
                        (source[unsafe_offset=mirror_start] & _UPPER_MASS) != 0,
                    )
                    if _entries_asymmetric(lower, upper, diagonal, mirror_diagonal):
                        bad_out[unsafe_offset=worker] = s
                        return
                dst[unsafe_offset=out_slot] = 0.0 + lower

    strut_parallelize(load, workers)
    for worker in range(workers):
        var s = first_bad[worker]
        if s >= 0:
            var i = bulk_begin(n, worker, workers)
            while pattern.row_start[i + 1] <= s:
                i += 1
            var col = pattern.col_index[s]
            var packed = effective_source[backend.sparse_col_start[i] + s - pattern.diag_slot[i]]
            abort(
                _pattern_asymmetry_detail(
                    "SparseSYM",
                    i,
                    col,
                    form(s, (packed & _UPPER_MASS) != 0),
                    form(Int(packed & _LOWER_SLOT_MASK), (packed & _LOWER_MASS) != 0),
                    form(
                        pattern.diag_slot[i],
                        (effective_source[backend.sparse_col_start[i]] & _UPPER_MASS) != 0,
                    ),
                    form(
                        pattern.diag_slot[col],
                        (effective_source[backend.sparse_col_start[col]] & _UPPER_MASS) != 0,
                    ),
                )
            )
    backend.pattern_symmetry_verified = True
    backend.factorized = False


def factorize_formed_sparse_symmetric_pattern[
    F: def(Int, Bool) -> Float64
](
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    effective_source: List[UInt32],
    form: F,
    mut metrics: RuntimeProfileMetrics,
    first_rhs: LDLTFirstRHSRequest = None,
) -> Bool:
    """Form and load transient values, then factor without reuse hashing."""
    _load_sparse_symmetric_pattern_formed(backend, pattern, effective_source, form)
    return _factorize_loaded_now(backend, metrics, 0.0, first_rhs)


def load_pattern_values(
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    values: List[Float64],
    scale: Float64 = 1.0,
):
    """Replace the loaded matrix with `scale * values` (values over `pattern`)."""
    if can_load_sparse_symmetric_pattern(backend, pattern, len(values)) and scale != 0.0:
        _load_sparse_symmetric_pattern(backend, pattern, values, scale)
        return
    zero_loaded_matrix(backend)
    add_pattern_values(backend, pattern, values, scale)


def add_pattern_values(
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    values: List[Float64],
    scale: Float64 = 1.0,
):
    """Accumulate `scale * values` (values over `pattern`) into the loaded matrix."""
    if not backend.initialized:
        abort("linear solver backend not initialized")
    if backend.pattern_nnz != pattern.nnz() or len(values) != pattern.value_count():
        abort("linear solver backend pattern values size mismatch")
    if scale == 0.0:
        return
    var tag = backend.system_tag
    if tag == AnalysisSystemTag.Diagonal:
        if backend.diagonal_lumped:
            for s in range(pattern.nnz()):
                backend.diagonal[pattern.col_index[s]] += scale * values[s]
            if pattern.lump_columns:
                for i in range(pattern.n):
                    backend.diagonal[i] += scale * values[pattern.nnz() + i]
        else:
            for i in range(pattern.n):
                backend.diagonal[i] += scale * values[pattern.diag_slot[i]]
    elif _pattern_system_is_symmetric(tag):
        for i in range(pattern.n):
            for s in range(pattern.row_start[i], pattern.row_start[i + 1]):
                var col_s = pattern.col_index[s]
                if col_s > i:
                    if _entries_asymmetric(
                        values[backend.pattern_transpose[s]],
                        values[s],
                        values[pattern.diag_slot[i]],
                        values[pattern.diag_slot[col_s]],
                    ):
                        var system = "SparseSYM"
                        if tag == AnalysisSystemTag.BandSPD:
                            system = "BandSPD"
                        elif tag == AnalysisSystemTag.ProfileSPD:
                            system = "ProfileSPD"
                        abort(
                            _pattern_asymmetry_detail(
                                system,
                                i,
                                col_s,
                                values[s],
                                values[backend.pattern_transpose[s]],
                                values[pattern.diag_slot[i]],
                                values[pattern.diag_slot[col_s]],
                            )
                        )
                    continue
                var idx = backend.pattern_slot_map[s]
                if idx < 0:
                    abort("linear solver backend pattern slot has no storage")
                if tag == AnalysisSystemTag.BandSPD:
                    backend.band_spd_values[idx] += scale * values[s]
                elif tag == AnalysisSystemTag.ProfileSPD:
                    var source = backend.pattern_transpose[s] if backend.profile_uses_ldlt else s
                    _add_profile_value(backend, idx, scale * values[source])
                else:
                    backend.sparse_values[idx] += scale * values[s]
    elif tag == AnalysisSystemTag.BandGeneral:
        for s in range(len(values)):
            var idx = backend.pattern_slot_map[s]
            if idx < 0:
                abort("BandGeneral entry outside the symbolic band")
            backend.band_general_values[idx] += scale * values[s]
        backend.band_general_dense_fallback = False
    elif tag == AnalysisSystemTag.SuperLU or tag == AnalysisSystemTag.UmfPack:
        for s in range(len(values)):
            backend.sparse_values[backend.pattern_slot_map[s]] += scale * values[s]
    elif tag == AnalysisSystemTag.FullGeneral:
        for s in range(len(values)):
            backend.dense_matrix_flat[backend.pattern_slot_map[s]] += scale * values[s]
    else:
        abort("unsupported analysis system tag")
    backend.factorized = False


def refactor_from_pattern_if_needed(
    mut backend: LinearSolverBackend,
    pattern: SparsePattern,
    values: List[Float64],
    matrix_changed: Bool,
    mut metrics: RuntimeProfileMetrics,
    force_refactor: Bool = False,
) -> Bool:
    """Pattern counterpart of `refactor_if_needed`: load `values` and factor
    only when a refactorization is required."""
    var needs_refactor = force_refactor or not backend.factorized or matrix_changed
    # UmfPack factors before every solve, as OpenSees does. The caller's
    # values may differ from the loaded ones, so they are compared.
    if _force_refactor_every_solve(backend):
        needs_refactor = True
    if needs_refactor:
        return try_factorize_pattern(backend, pattern, values, metrics)
    return True
