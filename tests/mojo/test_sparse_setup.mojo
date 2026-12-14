"""Large models build their sparse pattern and fill their matrices on blocks
of rows, elements or slots in parallel. No result may depend on the thread
count: the pattern and element slots, the value helpers, K_eff and the
SparseSYM load all match a single-threaded run bit for bit.
"""

from std.memory import bitcast
from std.os import getenv, setenv, unsetenv
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from solver.assembly.context import SparseStageStorage
from solver.superlu import SuperLUFactors, has_superlu
from solver.profile import RuntimeProfileMetrics
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.run_case.input_types import AnalysisInput
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    initialize_structure,
    initialize_symbolic_from_pattern,
    load_pattern_values,
    solve,
    try_factorize_loaded,
)
from solver.sparse_pattern import (
    ElementScatterMap,
    SparseAssembler,
    SparsePattern,
    build_sparse_assembler,
    copy_values,
    link_filtered_values,
    zero_values,
)
from tag_types import AnalysisSystemTag


def _use_threads(threads: Int):
    _ = setenv("STRUT_THREADS", String(threads))


def _restore_threads(previous: String):
    if previous == "":
        _ = unsetenv("STRUT_THREADS")
    else:
        _ = setenv("STRUT_THREADS", previous)


# One assert per list: an assert per element makes large comparisons slow.


def _same_bits(a: List[Float64], b: List[Float64]) raises:
    assert_equal(len(a), len(b))
    var first = -1
    for i in range(len(a)):
        if bitcast[DType.uint64](a[i]) != bitcast[DType.uint64](b[i]):
            first = i
            break
    assert_equal(first, -1)


def _same_ints(a: List[Int], b: List[Int]) raises:
    assert_equal(len(a), len(b))
    var first = -1
    for i in range(len(a)):
        if a[i] != b[i]:
            first = i
            break
    assert_equal(first, -1)


def _same_slots(a: List[Int32], b: List[Int32]) raises:
    assert_equal(len(a), len(b))
    var first = -1
    for i in range(len(a)):
        if a[i] != b[i]:
            first = i
            break
    assert_equal(first, -1)


def _fraction(i: Int, seed: Int) -> Float64:
    """Non-terminating values that differ from slot to slot."""
    return Float64((i * 7919 + seed * 104_729) % 100_003 + 1) / 997.0


struct _Mesh(Movable):
    var elem_dof_offsets: List[Int]
    var elem_dof_pool: List[Int]
    var free_index: List[Int]
    var free_count: Int
    var mpc_row_offsets: List[Int]
    var mpc_dof_pool: List[Int]
    var mpc_coeff_pool: List[Float64]
    var mass_diag: List[Float64]

    def __init__(out self, nx: Int, ny: Int, nz: Int):
        # Hexahedral cells couple their 8 corner nodes, 3 DOFs each, and the
        # bottom layer is fixed. Every top-layer x DOF but the first in its
        # row also carries half of its left neighbour's x DOF through an MPC
        # term, and has mass, so some mass rows couple two equations too.
        var px = nx + 1
        var py = ny + 1
        var nodes = px * py * (nz + 1)
        self.free_index = List[Int](length=3 * nodes, fill=-1)
        self.free_count = 0
        for node in range(nodes):
            if node >= px * py:
                for d in range(3):
                    self.free_index[3 * node + d] = self.free_count
                    self.free_count += 1
        self.mpc_row_offsets = [0]
        self.mpc_dof_pool = []
        self.mpc_coeff_pool = []
        self.mass_diag = List[Float64](length=3 * nodes, fill=0.0)
        for node in range(nodes):
            for d in range(3):
                self.mpc_dof_pool.append(3 * node + d)
                self.mpc_coeff_pool.append(1.0)
                if node >= px * py * nz and d == 0 and node % px != 0:
                    self.mpc_dof_pool.append(3 * (node - 1))
                    self.mpc_coeff_pool.append(0.5)
                    self.mass_diag[3 * node] = 2.0
                self.mpc_row_offsets.append(len(self.mpc_dof_pool))
        self.elem_dof_offsets = [0]
        self.elem_dof_pool = []
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    var corner = i + px * (j + py * k)
                    for dz in range(2):
                        for dy in range(2):
                            for dx in range(2):
                                var node = corner + dx + px * (dy + py * dz)
                                for d in range(3):
                                    self.elem_dof_pool.append(3 * node + d)
                    self.elem_dof_offsets.append(len(self.elem_dof_pool))

    def build(self, mut pattern: SparsePattern) -> SparseAssembler:
        return build_sparse_assembler(
            self.elem_dof_offsets,
            self.elem_dof_pool,
            self.free_index,
            self.free_count,
            True,
            self.mpc_row_offsets,
            self.mpc_dof_pool,
            self.mpc_coeff_pool,
            self.mass_diag,
            [],
            pattern,
        )


def test_pattern_and_slots_match_at_every_thread_count() raises:
    # Big enough for blocks of rows and of elements.
    var mesh = _Mesh(12, 12, 10)
    assert_true(mesh.free_count >= 4096)
    assert_true(len(mesh.elem_dof_offsets) - 1 >= 1024)
    var previous = getenv("STRUT_THREADS")
    _use_threads(1)
    var serial = SparsePattern()
    var serial_assembler = mesh.build(serial)
    var serial_slots = serial_assembler.scatter.slots.copy()
    for threads in [2, 3, 8]:
        _use_threads(threads)
        var pattern = SparsePattern()
        var assembler = mesh.build(pattern)
        assert_equal(pattern.n, serial.n)
        _same_ints(pattern.row_start, serial.row_start)
        _same_ints(pattern.col_index, serial.col_index)
        _same_ints(pattern.diag_slot, serial.diag_slot)
        _same_ints(assembler.scatter.elem_slot_start, serial_assembler.scatter.elem_slot_start)
        _same_slots(assembler.scatter.slots, serial_slots)
        assert_equal(len(assembler.values), pattern.value_count())
    _restore_threads(previous)


def test_value_helpers_match_at_every_thread_count() raises:
    # Above the parallel minimum, and odd, so blocks and SIMD tails both end
    # off a boundary.
    var count = 300_001
    var k = List[Float64](capacity=count)
    var link_all = List[Float64](capacity=count)
    var link_rayleigh = List[Float64](capacity=count)
    var expected = List[Float64](capacity=count)
    for s in range(count):
        k.append(_fraction(s, 1) * 1.0e6)
        link_all.append(_fraction(s, 2))
        link_rayleigh.append(-_fraction(s, 3) / 3.0)
        expected.append(k[s] - link_all[s] + link_rayleigh[s])
    var previous = getenv("STRUT_THREADS")
    for threads in [1, 3, 8]:
        _use_threads(threads)
        var filtered = List[Float64](length=5, fill=-1.0)
        link_filtered_values(filtered, k, link_all, link_rayleigh)
        _same_bits(filtered, expected)
        var copied = List[Float64](length=count + 9, fill=-1.0)
        copy_values(copied, k)
        _same_bits(copied, k)
        var zeroed = k.copy()
        zero_values(zeroed, count + 3)
        _same_bits(zeroed, List[Float64](length=count + 3, fill=0.0))
    _restore_threads(previous)


def _tridiagonal(n: Int) -> SparsePattern:
    var pattern = SparsePattern()
    pattern.n = n
    for row in range(n):
        for col in range(max(0, row - 1), min(n, row + 2)):
            if row == col:
                pattern.diag_slot.append(len(pattern.col_index))
            pattern.col_index.append(col)
        pattern.row_start.append(len(pattern.col_index))
    return pattern^


def _symmetric_values(pattern: SparsePattern, seed: Int) -> List[Float64]:
    """Diagonally dominant symmetric values with non-terminating fractions."""
    var values = List[Float64](capacity=pattern.nnz())
    for row in range(pattern.n):
        for slot in range(pattern.row_start[row], pattern.row_start[row + 1]):
            var col = pattern.col_index[slot]
            if row == col:
                values.append(10.0 + _fraction(row, seed))
            else:
                values.append(-_fraction(min(row, col), seed + 1))
    return values^


def _sparse_sym_backend(pattern: SparsePattern) raises -> LinearSolverBackend:
    var analysis = AnalysisInput()
    analysis.system_tag = AnalysisSystemTag.SparseSYM
    var backend = LinearSolverBackend()
    initialize_structure(backend, analysis, pattern.n)
    var stage = SparseStageStorage()
    initialize_symbolic_from_pattern(backend, pattern, stage)
    return backend^


def test_effective_matrix_and_sparse_load_match_at_every_thread_count() raises:
    # 269,998 values: K_eff is formed, and SparseSYM loads it, on blocks.
    var n = 90_000
    var pattern = _tridiagonal(n)
    assert_true(pattern.nnz() >= 262_144)
    var mats = TransientSparseMatrices(pattern.copy(), SparseAssembler(ElementScatterMap(), 0))
    mats.mass = _symmetric_values(pattern, 1)
    mats.k_tangent = _symmetric_values(pattern, 2)
    mats.mass_rayleigh = _symmetric_values(pattern, 3)
    mats.alpha_m = 0.25
    mats.beta_k = 0.125
    mats.has_effective_damping = True
    var a0 = 3.0 / 7.0
    var a1 = 2.0 / 9.0
    # The hashed pass forms K_eff on the caller at any thread count.
    _ = mats.form_effective_hashed(a0, a1, False)
    var expected = mats.k_effective.copy()
    var rhs = List[Float64](capacity=n)
    for i in range(n):
        rhs.append(_fraction(i, 4) - 50.0)
    var previous = getenv("STRUT_THREADS")
    var loaded: List[Float64] = []
    var solution: List[Float64] = []
    for threads in [1, 3, 8]:
        _use_threads(threads)
        mats.form_effective(a0, a1, False)
        _same_bits(mats.k_effective, expected)
        var backend = _sparse_sym_backend(pattern)
        load_pattern_values(backend, pattern, mats.k_effective)
        var metrics = RuntimeProfileMetrics()
        assert_true(try_factorize_loaded(backend, metrics))
        var x: List[Float64] = []
        solve(backend, rhs, x)
        if threads == 1:
            loaded = backend.sparse_values.copy()
            solution = x^
        else:
            _same_bits(backend.sparse_values, loaded)
            _same_bits(x, solution)
    _restore_threads(previous)


def test_superlu_reuses_factors_and_recovers_from_singular_matrix() raises:
    if not has_superlu():
        return
    var factors = SuperLUFactors()
    var cols: List[Int] = [0, 2, 4]
    var rows: List[Int] = [0, 1, 0, 1]
    var x: List[Float64] = [0.0, 0.0]
    for order in range(4):
        assert_true(factors.factorize(2, cols, rows, [1.0, 3.0, 2.0, 4.0], order))
        assert_true(factors.solve([5.0, 11.0], x))
        assert_true(abs(x[0] - 1.0) < 1e-13 and abs(x[1] - 2.0) < 1e-13)
        assert_true(factors.solve([4.0, 10.0], x))
        assert_true(abs(x[0] - 2.0) < 1e-13 and abs(x[1] - 1.0) < 1e-13)
        assert_false(factors.factorize(2, cols, rows, [1.0, 2.0, 2.0, 4.0], order))


def test_superlu_retains_valid_elimination_tree_after_shrink() raises:
    if not has_superlu():
        return
    var factors = SuperLUFactors()
    var old_columns: List[Int] = [0, 4, 8, 12, 16]
    var old_rows: List[Int] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    var old_values: List[Float64] = [
        6.0,
        1.0,
        1.0,
        1.0,
        1.0,
        6.0,
        1.0,
        1.0,
        1.0,
        1.0,
        6.0,
        1.0,
        1.0,
        1.0,
        1.0,
        6.0,
    ]
    assert_true(factors.factorize(4, old_columns, old_rows, old_values, 0))
    var columns: List[Int] = [0, 2, 3, 5]
    var rows: List[Int] = [0, 2, 1, 0, 2]
    var values: List[Float64] = [4.0, 2.0, 3.0, 1.0, 5.0]
    var rhs: List[Float64] = [7.0, 6.0, 17.0]
    var x: List[Float64] = [0.0, 0.0, 0.0]
    assert_true(factors.factorize(3, columns, rows, values, 0))
    assert_equal(len(factors.elimination_tree), 3)
    assert_equal(Int(factors.perm_c[0]), 1)
    assert_equal(Int(factors.perm_c[1]), 0)
    assert_true(factors.solve(rhs, x))
    for i in range(3):
        assert_true(abs(x[i] - Float64(i + 1)) < 1e-13)

    factors.retain_elimination_tree = True
    assert_true(factors.factorize(4, old_columns, old_rows, old_values, 0))
    assert_true(factors.factorize(3, columns, rows, values, 0))
    assert_equal(len(factors.elimination_tree), 4)
    for i in range(3):
        assert_equal(Int(factors.perm_c[i]), i)
    assert_true(factors.solve(rhs, x))
    for i in range(3):
        assert_true(abs(x[i] - Float64(i + 1)) < 1e-13)

    # A parent in the old range can be outside the smaller system.
    factors.elimination_tree[1] = 4
    assert_true(factors.factorize(3, columns, rows, values, 0))
    assert_equal(len(factors.elimination_tree), 3)
    assert_equal(Int(factors.perm_c[0]), 1)
    assert_equal(Int(factors.perm_c[1]), 0)
    assert_true(factors.solve(rhs, x))
    for i in range(3):
        assert_true(abs(x[i] - Float64(i + 1)) < 1e-13)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
