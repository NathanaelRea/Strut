"""Large models build their sparse pattern and fill their matrices on blocks
of rows, elements or slots in parallel. No result may depend on the thread
count: the pattern and element slots, the value helpers, K_eff and the
SparseSYM load all match a single-threaded run bit for bit.
"""

from std.memory import bitcast
from std.os import getenv, setenv, unsetenv
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from solver.parallel import bulk_workers, unsafe_untrack
from solver.sparse_ldlt import LDLTFirstRHS
from solver.threads import assembly_batch_capacity
from tuning.sparse import SCATTER_BATCH_MINIMUM_VALUES
from tuning.gpu import gpu_material_budget_bytes
from solver.assembly.shell_plan import ShellPlan
from solver.assembly.context import SparseStageStorage
from solver.assembly.stiffness_internal_frame3d import _FiberLayout, FiberThresholds
from sections.fiber3d import FiberSection3dDef
from solver.superlu import SuperLUFactors, has_superlu
from solver.profile import RuntimeProfileMetrics
from solver.run_case.analysis.transient_nonlinear import (
    _can_filter_committed_links_in_place,
    _filter_committed_links,
)
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.run_case.input_types import AnalysisInput
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    initialize_structure,
    initialize_symbolic_from_pattern,
    load_pattern_values,
    solve,
    try_factorize_loaded,
    try_factorize_pattern,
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


def test_flat_constrained_scatter_matches_dof_pair_scatter() raises:
    # Top-layer cells hold a constrained x DOF and the neighbour it follows,
    # so one slot accumulates several term pairs and their order shows up in
    # the low bits.
    var mesh = _Mesh(4, 3, 2)
    var pattern = SparsePattern()
    var assembler = mesh.build(pattern)
    var elem_count = len(mesh.elem_dof_offsets) - 1
    var flat_count = 0
    for e in range(elem_count):
        if assembler.scatter.elem_flat_terms[e]:
            assert_false(assembler.scatter.elem_unit_terms[e])
            flat_count += 1
    assert_true(flat_count > 0)
    var matrix = List[Float64](capacity=24 * 24)
    for i in range(24 * 24):
        matrix.append(_fraction(i, 5))
    for e in range(elem_count):
        assembler.add_element_matrix_flat(
            e, mesh.elem_dof_pool, mesh.elem_dof_offsets[e], 24, matrix
        )
    var flat_values = assembler.values.copy()
    # Without the flags every constrained element takes the DOF-pair loop.
    assembler.scatter.elem_flat_terms.clear()
    assembler.zero_matrix()
    for e in range(elem_count):
        assembler.add_element_matrix_flat(
            e, mesh.elem_dof_pool, mesh.elem_dof_offsets[e], 24, matrix
        )
    _same_bits(flat_values, assembler.values)


def test_parallel_scatter_preserves_slot_order() raises:
    var mesh = _Mesh(14, 12, 10)
    var pattern = SparsePattern()
    var assembler = mesh.build(pattern)
    var n = len(mesh.elem_dof_offsets) - 1
    var matrices = List[Float64](capacity=n * 576)
    for i in range(n * 576):
        matrices.append(_fraction(i, 7))
    for e in range(n):
        assembler.add_element_matrix_flat(
            e, mesh.elem_dof_pool, mesh.elem_dof_offsets[e], 24, matrices, e * 576
        )
    var reference = assembler.values.copy()
    var previous = getenv("STRUT_THREADS")
    # A partially supported joint has non-unit coefficients while the plans
    # are first prepared, then recovers its original unit mapping.
    _use_threads(3)
    assembler.scatter.elem_unit_terms[0] = False
    assembler.scatter.term_coeff[0] = 0.5
    assembler.zero_matrix()
    assembler.begin_scatter_batch()
    for e in range(512):
        assembler.add_element_matrix_flat(
            e, mesh.elem_dof_pool, mesh.elem_dof_offsets[e], 24, matrices, e * 576
        )
    assembler.flush_scatter_batch()
    assembler.scatter.elem_unit_terms[0] = True
    assembler.scatter.term_coeff[0] = 1.0
    for threads in [1, 3, 8]:
        _use_threads(threads)
        assembler.zero_matrix()
        for start in range(0, n, 512):
            assembler.begin_scatter_batch()
            assert_true(assembler.batch_active)
            for e in range(start, min(start + 512, n)):
                assembler.add_element_matrix_flat(
                    e, mesh.elem_dof_pool, mesh.elem_dof_offsets[e], 24, matrices, e * 576
                )
            assembler.flush_scatter_batch()
        _same_bits(assembler.values, reference)
    _restore_threads(previous)


def test_scatter_plan_reuses_only_matching_rows() raises:
    # Every element joins the same six equations to a different six.
    # Swapping elements within a batch changes the row owners, even
    # though the first element and the number of matrices stay the same.
    comptime count = 128
    var offsets: List[Int] = [0]
    var dofs: List[Int] = []
    var free: List[Int] = []
    for i in range(6 * (count + 1)):
        free.append(i)
    for e in range(count):
        for i in range(6):
            dofs.append(i)
        for i in range(6):
            dofs.append(6 * (e + 1) + i)
        offsets.append(len(dofs))
    var pattern = SparsePattern()
    var assembler = build_sparse_assembler(
        offsets, dofs, free, len(free), False, [], [], [], [], [], pattern
    )
    # Exercise the parallel path without building a tower-sized mesh.
    assembler.values.resize(SCATTER_BATCH_MINIMUM_VALUES, 0.0)
    var previous = getenv("STRUT_THREADS")
    for trial in range(4):
        var workers = 2 if trial < 3 else 4
        _use_threads(workers)
        var matrices = List[Float64](capacity=count * 144)
        for i in range(count * 144):
            matrices.append(_fraction(i, trial))
        var reference: List[Float64] = []
        for deferred in [False, True]:
            assembler.zero_matrix()
            if deferred:
                assembler.begin_scatter_batch()
            for i in range(count):
                var e = count - i if trial >= 2 and i != 0 else i
                assembler.add_element_matrix_flat(e, dofs, offsets[e], 12, matrices, i * 144)
            if deferred:
                assembler.flush_scatter_batch()
                _same_bits(assembler.values, reference)
            else:
                reference = assembler.values.copy()
        assert_equal(len(assembler.scatter_plans), 1)
        assert_equal(len(assembler.scatter_plans[0].rows), workers)
        assert_equal(assembler.scatter_plans[0].elements[1], count - 1 if trial >= 2 else 1)
        assert_equal(len(assembler.scatter.contiguous_slots), count * 144 // 6)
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
        link_filtered_values(filtered, k, link_all, [])
        var full: List[Float64] = []
        link_filtered_values(full, k, link_all, List[Float64](length=count, fill=0.0))
        _same_bits(filtered, full)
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


def test_reusing_factors_still_requires_a_new_forward_solve() raises:
    var pattern = _tridiagonal(19)
    var values = _symmetric_values(pattern, 2)
    var backend = _sparse_sym_backend(pattern)
    var metrics = RuntimeProfileMetrics()
    metrics.enabled = True
    var rhs = List[Float64](length=pattern.n, fill=1.0)
    var actual: List[Float64] = []
    var expected: List[Float64] = []
    assert_true(try_factorize_pattern(backend, pattern, values, metrics))
    solve(backend, rhs, actual)
    rhs[3] = -2.0
    # Even a caller carrying the previous result flag must solve the new RHS.
    var request = LDLTFirstRHS(unsafe_untrack(rhs.unsafe_ptr()), pattern.n, True)
    assert_true(
        try_factorize_pattern(
            backend, pattern, values, metrics, unsafe_untrack(Pointer(to=request))
        )
    )
    assert_equal(metrics.tangent_factorizations_skipped, 1)
    assert_false(request.forwarded)
    solve(backend, rhs, actual, request.forwarded)
    solve(backend, rhs, expected)
    _same_bits(actual, expected)


def test_assembled_effective_restores_tangent_buffers() raises:
    var pattern = _tridiagonal(19)
    var count = pattern.nnz()
    var mats = TransientSparseMatrices(pattern.copy(), SparseAssembler(ElementScatterMap(), count))
    mats.mass = _symmetric_values(pattern, 1)
    mats.k_tangent = _symmetric_values(pattern, 2)
    mats.assembler.values = _symmetric_values(pattern, 3)
    var frozen = mats.k_tangent.copy()
    var assembled = mats.assembler.values.copy()
    var backend = _sparse_sym_backend(pattern)
    var reference = _sparse_sym_backend(pattern)
    var metrics = RuntimeProfileMetrics()
    var rhs = List[Float64](length=pattern.n, fill=1.0)
    var expected: List[Float64] = []
    var actual: List[Float64] = []
    assert_true(mats.factorize_assembled_effective(backend, 0.75, 0.5, False, metrics, 1.0))
    _same_bits(mats.k_tangent, frozen)
    _same_bits(mats.assembler.values, assembled)
    solve(backend, rhs, actual)
    mats.k_tangent = assembled.copy()
    assert_true(mats.factorize_effective(reference, 0.75, 0.5, False, metrics, 1.0))
    solve(reference, rhs, expected)
    _same_bits(actual, expected)

    # A failed factorization must restore the buffers as well.
    mats.k_tangent = frozen.copy()
    zero_values(mats.assembler.values, count)
    var zero = mats.assembler.values.copy()
    assert_false(mats.factorize_assembled_effective(backend, 0.0, 0.0, False, metrics, 1.0))
    _same_bits(mats.k_tangent, frozen)
    _same_bits(mats.assembler.values, zero)


def test_committed_link_filter_clears_overlapping_slots() raises:
    var pattern = _tridiagonal(3)
    var count = pattern.nnz()
    var scatter = ElementScatterMap()
    scatter.elem_count = 2
    scatter.elem_slot_start = [0, 2, 4]
    scatter.slots = [Int32(0), Int32(3), Int32(3), Int32(5)]
    var mats = TransientSparseMatrices(pattern.copy(), SparseAssembler(scatter^, count))
    mats.use_k_comm_damp = True
    mats.k_comm_damp = List[Float64](length=count, fill=0.0)
    for step in range(3):
        mats.k_comm = _symmetric_values(pattern, step + 1)
        mats.k_link_all = List[Float64](length=count, fill=0.0)
        mats.assembler.tracked_elements = [0, 1] if step % 2 == 0 else [1]
        if step % 2 == 0:
            mats.k_link_all[0] = 0.5
        mats.k_link_all[3] = 0.125
        mats.k_link_all[5] = -0.25
        var expected: List[Float64] = []
        link_filtered_values(expected, mats.k_comm, mats.k_link_all, [])
        assert_true(_can_filter_committed_links_in_place(mats))
        _filter_committed_links(mats, True)
        _same_bits(mats.k_comm_damp, expected)
        _same_bits(mats.k_link_all, List[Float64](length=count, fill=0.0))
        assert_true(mats.link_all_clean)


def test_sparse_mass_matches_full_newmark() raises:
    var n = 90_001
    var pattern = _tridiagonal(n)
    var mats = TransientSparseMatrices(pattern.copy(), SparseAssembler(ElementScatterMap(), 0))
    mats.mass = List[Float64](length=pattern.nnz(), fill=0.0)
    mats.mass_rayleigh = mats.mass.copy()
    mats.k_tangent = _symmetric_values(pattern, 2)
    mats.alpha_m = -0.25
    mats.beta_k = 0.125
    mats.has_effective_damping = True
    var free = List[Int](capacity=n)
    var v = List[Float64](capacity=n)
    var a = List[Float64](capacity=n)
    for i in range(n):
        free.append(i)
        v.append(_fraction(i, 7))
        a.append(-_fraction(i, 3))
        if i % 3 == 0:
            mats.mass[pattern.diag_slot[i]] = _fraction(i, 9)
        if i % 5 == 0:
            mats.mass_rayleigh[pattern.row_start[i]] = _fraction(i, 4)
    mats.mass[1] = -0.0
    var zeros = List[Float64](length=n, fill=0.0)
    var residual = zeros.copy()
    mats.newmark_residual(zeros, zeros, free, zeros, v, a, residual)
    var expected = residual.copy()
    var inertia = mats.inertia_force.copy()
    mats.form_effective(3.0 / 7.0, 2.0 / 9.0, False)
    var effective = mats.k_effective.copy()
    mats.prepare_sparse_mass()
    assert_true(mats.sparse_mass)
    assert_equal(mats.mass_slots[1], 1)
    var previous = getenv("STRUT_THREADS")
    for threads in [1, 3, 8]:
        _use_threads(threads)
        mats.newmark_residual(zeros, zeros, free, zeros, v, a, residual)
        _same_bits(residual, expected)
        _same_bits(mats.inertia_force, inertia)
        mats.form_effective(3.0 / 7.0, 2.0 / 9.0, False)
        _same_bits(mats.k_effective, effective)
    _restore_threads(previous)
    mats.mass = mats.k_tangent.copy()
    mats.prepare_sparse_mass()
    assert_false(mats.sparse_mass)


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


def test_streamed_committed_newmark_matches_materialized_matrix() raises:
    var n = 90_001
    var pattern = _tridiagonal(n)
    var mats = TransientSparseMatrices(pattern.copy(), SparseAssembler(ElementScatterMap(), 0))
    mats.mass = List[Float64](length=pattern.nnz(), fill=0.0)
    mats.mass_rayleigh = mats.mass.copy()
    mats.k_tangent = _symmetric_values(pattern, 2)
    mats.k_comm_damp = _symmetric_values(pattern, 3)
    mats.use_k_comm_damp = True
    mats.inertia_mass_correction = _symmetric_values(pattern, 4)
    mats.alpha_m = -0.25
    mats.beta_k_comm = 0.125
    mats.has_effective_damping = True
    var free = List[Int](capacity=n)
    var v = List[Float64](capacity=n)
    var a = List[Float64](capacity=n)
    for i in range(n):
        free.append(i)
        v.append(_fraction(i, 7))
        a.append(-_fraction(i, 3))
        mats.k_tangent[pattern.diag_slot[i]] += 500.0
        if i % 3 == 0:
            mats.mass[pattern.diag_slot[i]] = _fraction(i, 9)
        if i % 5 == 0:
            mats.mass_rayleigh[pattern.diag_slot[i]] = _fraction(i, 4)
    # Independently listed lower and upper entries. The first difference
    # is accepted only when the symmetry check includes the diagonals.
    mats.mass[pattern.diag_slot[1] - 1] = 3.0e-7
    mats.mass_rayleigh[pattern.diag_slot[2] + 1] = 1.0e-8
    mats.mass[pattern.diag_slot[3] + 1] = -0.0
    var zeros = List[Float64](length=n, fill=0.0)
    var residual = zeros.copy()
    mats.newmark_residual(zeros, zeros, free, zeros, v, a, residual)
    var expected = residual.copy()
    var inertia = mats.inertia_force.copy()
    var a0 = 3.0 / 7.0
    var a1 = 2.0 / 9.0
    var scale = 5.0 / 6.0
    mats.form_effective(a0, a1, False, scale)
    var reference = _sparse_sym_backend(pattern)
    load_pattern_values(reference, pattern, mats.k_effective)
    mats.k_effective.clear()
    mats.prepare_sparse_mass()
    assert_equal(len(mats.compact_columns), pattern.nnz())
    var metrics = RuntimeProfileMetrics()
    var previous = getenv("STRUT_THREADS")
    for threads in [1, 3, 8]:
        _use_threads(threads)
        mats.newmark_residual(zeros, zeros, free, zeros, v, a, residual)
        _same_bits(residual, expected)
        _same_bits(mats.inertia_force, inertia)
        var backend = _sparse_sym_backend(pattern)
        backend.reuse.enabled = False
        assert_true(mats.factorize_effective(backend, a0, a1, False, metrics, scale))
        assert_equal(len(mats.k_effective), 0)
        assert_equal(len(mats.effective_source), len(reference.sparse_values))
        _same_bits(backend.sparse_values, reference.sparse_values)
    _restore_threads(previous)

    # A second damping term disqualifies the cached committed-only mapping.
    mats.beta_k = 0.125
    reference.reuse.enabled = False
    assert_true(mats.factorize_effective(reference, a0, a1, False, metrics, scale))
    assert_equal(len(mats.k_effective), pattern.nnz())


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


def test_gpu_fiber_placement() raises:
    var floors = FiberThresholds(2_000_000, 4_000_000, 4_000_000, 250_000)
    var sec = FiberSection3dDef()
    sec.steel02_group_padded_counts = [56, 16]
    sec.concrete01_group_padded_counts = [64]
    var mixed = _FiberLayout(sec)
    mixed.instances = 3720
    mixed.slots = 136 * mixed.instances
    assert_false(mixed.eligible("auto", False, floors))
    assert_true(mixed.eligible("auto", True, floors))
    floors.overlap = 500_000
    assert_false(mixed.eligible("auto", True, floors))
    assert_false(mixed.eligible("steel", True, floors))
    assert_true(mixed.eligible("all", False, floors))
    sec.steel02_group_padded_counts = []
    var concrete = _FiberLayout(sec)
    concrete.instances = 8192
    concrete.slots = 64 * concrete.instances
    assert_false(concrete.eligible("auto", True, floors))
    concrete.instances = 65536
    concrete.slots = 64 * concrete.instances
    assert_true(concrete.eligible("auto", False, floors))
    var measured = FiberThresholds(100_000, 500_000, 8_000_001, 100_000)
    assert_true(mixed.eligible("auto", False, measured))
    measured.concrete01 = 8_000_001
    assert_false(mixed.eligible("auto", True, measured))
    assert_false(concrete.eligible("auto", True, measured))
    assert_true(concrete.eligible("all", False, measured))
    # A complete layout above the old fixed cap fits a larger pool. A
    # no-win floor must still keep it on the CPU in automatic mode.
    concrete.instances = 131072
    concrete.slots = 64 * concrete.instances
    concrete.sections.append(0)
    assert_true(concrete.eligible("all", True, floors))
    assert_false(concrete.eligible("auto", True, measured))

    var name = String("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE")
    var previous = String(getenv(name))
    _ = unsetenv(name)
    var missing = gpu_material_budget_bytes()
    _ = setenv(name, String(2 << 30))
    var small = gpu_material_budget_bytes()
    _ = setenv(name, String(4 << 30))
    var large = gpu_material_budget_bytes()
    if previous == "":
        _ = unsetenv(name)
    else:
        _ = setenv(name, previous)
    assert_false(Bool(missing))
    assert_true(concrete.device_bytes() > small.value())
    assert_true(concrete.device_bytes() <= large.value())
    assert_false(ShellPlan.fits(500000, 2, 12, 6, small.value()))
    assert_true(ShellPlan.fits(500000, 2, 12, 6, large.value()))


def test_calibrated_memory_passes_and_assembly_batches() raises:
    var names: List[String] = [
        "STRUT_BULK_MIN_ELEMENTS",
        "STRUT_BULK_ELEMENTS_PER_WORKER",
        "STRUT_BULK_WORKERS",
        "STRUT_ASSEMBLY_CACHE_BYTES",
    ]
    var previous: List[String] = []
    for name in names:
        previous.append(String(getenv(name)))
    _ = setenv(names[0], "65536")
    _ = unsetenv(names[1])
    _ = setenv(names[2], "3")
    _ = setenv(names[3], "32768")
    var below = bulk_workers(65535, 8)
    var at = bulk_workers(65536, 8)
    _ = setenv(names[1], "32768")
    var capped = bulk_workers(131072, 8)
    var batch = assembly_batch_capacity(512, 64)
    for i in range(len(names)):
        if previous[i] == "":
            _ = unsetenv(names[i])
        else:
            _ = setenv(names[i], previous[i])
    assert_equal(below, 1)
    assert_equal(at, 2)
    assert_equal(capped, 3)
    assert_equal(batch, 32)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
