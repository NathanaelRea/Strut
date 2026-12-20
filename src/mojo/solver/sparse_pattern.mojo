"""Shared sparse storage for reduced (free-DOF) global matrices.

Every global matrix of a transient analysis (current tangent, initial and
committed tangents, mass, link-filtered Rayleigh variants, zero-length damping)
shares one `SparsePattern`. A matrix is then just a flat `List[Float64]` of
`pattern.nnz()` values, indexed by pattern slot.

Reduced space
-------------
The pattern lives in the reduced equation space used by the linear solver:
single-point constraints are removed and multi-point constraints
(Transformation handler) are already applied. A full-space DOF `d` expands to
the reduced terms `(free_index[mpc_dof_pool[t]], mpc_coeff_pool[t])` for
`t in [mpc_row_offsets[d], mpc_row_offsets[d + 1])` (terms whose retained DOF
is constrained are dropped). Without MPCs a free DOF expands to itself with
coefficient 1.0 and a constrained DOF to nothing.

`SparsePattern` layout (CSR, structurally symmetric)
----------------------------------------------------
- `n`: number of reduced equations.
- `row_start[n + 1]`: row `i` owns slots `[row_start[i], row_start[i + 1])`.
- `col_index[nnz]`: column of each slot, strictly increasing inside a row.
- `diag_slot[n]`: slot of `(i, i)`; every row stores its diagonal.
The pattern is the union of element couplings, reduced mass couplings and the
diagonal, all symmetric, so `(i, j)` is stored iff `(j, i)` is stored.

Lower-triangular CSC view (seam for a sparse LDL^T solver)
---------------------------------------------------------
Because the pattern is structurally symmetric, the lower triangle in CSC form
is the upper triangle of the CSR rows: column `j` of the lower CSC holds rows
`col_index[s]` for `s in [diag_slot[j], row_start[j + 1])` (diagonal first,
rows ascending). For a symmetric matrix the value of lower entry `(i, j)` is
`values[s]` for that same slot `s` (it equals the CSR entry `(j, i)`).
`build_lower_csc` materializes `col_start`, `row_index` and the matching
pattern slots, so a factorization can read `values[slot[p]]` directly.
"""

from tuning.sparse import (
    SCATTER_BATCH_ELEMENTS_PER_WORKER,
    SCATTER_BATCH_MINIMUM_VALUES,
    PATTERN_PARALLEL_MIN_ROWS,
    PATTERN_ROWS_PER_WORKER,
    PATTERN_PARALLEL_MIN_ELEMENTS,
    PATTERN_ELEMENTS_PER_WORKER,
    PATTERN_PARALLEL_MIN_SLOTS,
)
from solver.huge_pages import reserve_huge_growth, resize_huge
from solver.parallel import (
    bulk_begin,
    bulk_workers,
    parallel_memcpy,
    parallel_memset_zero,
    strut_parallelize,
    unsafe_untrack,
)
from solver.threads import solver_thread_count
from std.collections import List
from std.os import abort
from std.sys import simd_width_of


# Fully active 3D nodes have six DOFs. Verify that each such group maps to
# consecutive columns before storing a single slot index for it.
comptime _SCATTER_CONTIGUOUS_COLUMNS = 6


@fieldwise_init
struct _ScatterRows(ImplicitlyCopyable):
    var matrix_index: Int
    var first: Int
    var stop: Int


struct _ScatterPlan(Movable):
    # Only structural indices survive the flush. Matrix pointers, destination
    # values and transformation coefficients are borrowed anew each time.
    var elements: List[Int]
    var rows: List[List[_ScatterRows]]

    def __init__(out self, elements: List[Int], workers: Int):
        self.elements = elements.copy()
        self.rows = []
        for _ in range(workers):
            self.rows.append(List[_ScatterRows]())


trait ElementMatrixSink:
    """Target that element routines scatter their global matrices into.

    `elem_index` identifies the element; `elem_free_pool[free_offset + a]` is
    the reduced equation of local DOF `a` (-1 when constrained) for sinks that
    address storage by equation number. Sinks with precomputed slot maps use
    only `elem_index`.
    """

    def accepts_element_matrices(self) -> Bool:
        ...

    def begin_element_assembly(mut self):
        pass

    def finish_element_assembly(mut self, elem_dof_offsets: List[Int], elem_free_pool: List[Int]):
        pass

    def begin_scatter_batch(mut self):
        """Allow the sink to hold the matrices added until `flush_scatter_batch`.

        Their storage must stay unchanged until that call, which must come
        before anything else reads or writes the sink.
        """
        pass

    def flush_scatter_batch(mut self):
        pass

    def configure_copies(mut self, pairs: List[Tuple[Int, Int]], offsets: List[Int]):
        ...

    def zero_matrix(mut self):
        ...

    def add_element_matrix(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        k_elem: List[List[Float64]],
    ):
        ...

    def add_element_matrix_flat(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        k_flat: List[Float64],
        k_offset: Int = 0,
    ):
        """`k_flat[k_offset + a * dof_count + b]` is local entry (a, b)."""
        ...

    def add_element_matrix_borrowed(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        matrix: Pointer[Float64, _],
        matrix_size: Int,
    ):
        """Scatter a row-major tangent synchronously, without retaining its storage."""
        ...


struct SparsePattern(Copyable, Movable):
    var n: Int
    var row_start: List[Int]
    var col_index: List[Int]
    var diag_slot: List[Int]
    var lump_columns: Bool

    def __init__(out self):
        self.n = 0
        self.row_start = [0]
        self.col_index = []
        self.diag_slot = []
        self.lump_columns = False

    @always_inline
    def nnz(self) -> Int:
        return len(self.col_index)

    @always_inline
    def value_count(self) -> Int:
        # Only the SOE reads the extra constrained-row column sums. Physical
        # matrix-vector products still traverse the unmodified CSR rows.
        return self.nnz() + (self.n if self.lump_columns else 0)

    def find_slot(self, row: Int, col: Int) -> Int:
        """Binary search for `(row, col)`; returns -1 when not stored."""
        var lo = self.row_start[row]
        var hi = self.row_start[row + 1] - 1
        while lo <= hi:
            var mid = (lo + hi) // 2
            var c = self.col_index[mid]
            if c == col:
                return mid
            if c < col:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    def require_slot(self, row: Int, col: Int) -> Int:
        var slot = self.find_slot(row, col)
        if slot < 0:
            abort("sparse pattern missing structural entry")
        return slot


def build_transpose_slots(pattern: SparsePattern) -> List[Int]:
    """`out[s]` is the slot of `(j, i)` for slot `s` at `(i, j)`. O(nnz)."""
    var n = pattern.n
    var cursor: List[Int] = []
    cursor.resize(n, 0)
    for i in range(n):
        cursor[i] = pattern.row_start[i]
    var out: List[Int] = []
    resize_huge(out, pattern.nnz(), -1)
    for i in range(n):
        for s in range(pattern.row_start[i], pattern.row_start[i + 1]):
            var j = pattern.col_index[s]
            var t = cursor[j]
            if t >= pattern.row_start[j + 1] or pattern.col_index[t] != i:
                abort("sparse pattern is not structurally symmetric")
            out[s] = t
            cursor[j] = t + 1
    return out^


def build_lower_csc(
    pattern: SparsePattern,
    mut col_start: List[Int],
    mut row_index: List[Int],
    mut slot: List[Int],
):
    """Materialize the lower-triangular CSC view described in the module doc."""
    var n = pattern.n
    col_start.resize(n + 1, 0)
    col_start[0] = 0
    for j in range(n):
        col_start[j + 1] = col_start[j] + (pattern.row_start[j + 1] - pattern.diag_slot[j])
    var total = col_start[n]
    resize_huge(row_index, total, 0)
    resize_huge(slot, total, 0)
    var p = 0
    for j in range(n):
        for s in range(pattern.diag_slot[j], pattern.row_start[j + 1]):
            row_index[p] = pattern.col_index[s]
            slot[p] = s
            p += 1


struct ElementScatterMap(Movable):
    """Precomputed element-to-pattern scatter.

    For element `e` with local DOFs at `elem_dof_pool[elem_dof_start[e] + a]`:
    - local DOF `a` expands to reduced terms `t` in
      `[dof_term_start[elem_dof_start[e] + a], dof_term_start[... + a + 1])`
      with equation `term_free[t]` and coefficient `term_coeff[t]`;
    - the element's terms are contiguous, `T_e` of them starting at
      `t_base = dof_term_start[elem_dof_start[e]]`;
    - term pair `(p, q)` (element-relative term indices) lands in pattern slot
      `slots[elem_slot_start[e] + p * T_e + q]`.
    `unit_terms` is True when every DOF has at most one term with coefficient
    1.0 (no MPC expansion), which enables a multiply-free scatter.
    `elem_unit_terms[e]` says the same for one element, so a model with a few
    constrained nodes still scatters its unconstrained elements that way.
    `term_local_dof[t]` is the element-local DOF index that owns term `t`.
    `elem_flat_terms[e]` is True when no local DOF of a constrained element
    repeats an equation among its own terms. The scatter may then walk the
    element's term pairs row-major without changing the order in which any
    pattern slot accumulates its contributions. Both lists are empty on a
    scatter map that was not built by `build_sparse_assembler`.
    """

    var elem_count: Int
    var elem_dof_start: List[Int]
    var dof_term_start: List[Int]
    var term_free: List[Int]
    var term_coeff: List[Float64]
    var elem_slot_start: List[Int]
    var slots: List[Int32]
    var unit_terms: Bool
    var elem_unit_terms: List[Bool]
    var elem_column_order: List[Bool]
    var term_local_dof: List[Int32]
    var elem_flat_terms: List[Bool]
    # Parallel workers can read one index per six consecutive slots. Keep
    # the full map for other consumers of the same pattern.
    var elem_contiguous_start: List[Int]
    var contiguous_slots: List[Int32]

    def __init__(out self):
        self.elem_count = 0
        self.elem_dof_start = [0]
        self.dof_term_start = [0]
        self.term_free = []
        self.term_coeff = []
        self.elem_slot_start = [0]
        self.slots = []
        self.unit_terms = True
        self.elem_unit_terms = []
        self.elem_column_order = []
        self.term_local_dof = []
        self.elem_flat_terms = []
        self.elem_contiguous_start = []
        self.contiguous_slots = []

    def prepare_scatter_rows(mut self):
        """Prepare local DOF indices for partial rows and compressed slots for full rows."""
        resize_huge(self.term_local_dof, len(self.term_free), Int32(0))
        self.elem_contiguous_start.resize(self.elem_count, -1)
        for e in range(self.elem_count):
            var dof0 = self.elem_dof_start[e]
            var dof1 = self.elem_dof_start[e + 1]
            var t0 = self.dof_term_start[dof0]
            var t1 = self.dof_term_start[dof1]
            if t0 == t1:
                continue
            # A joint can change coefficients between sweeps. Local DOFs
            # depend only on the expansion, even for temporarily non-unit rows.
            var count = t1 - t0
            if self.elem_unit_terms[e] and count == dof1 - dof0:
                if count % _SCATTER_CONTIGUOUS_COLUMNS == 0:
                    self._prepare_contiguous_slots(e, count)
                continue
            for d in range(dof0, dof1):
                for term in range(self.dof_term_start[d], self.dof_term_start[d + 1]):
                    self.term_local_dof[term] = Int32(d - dof0)

    def _prepare_contiguous_slots(mut self, e: Int, count: Int):
        comptime width = _SCATTER_CONTIGUOUS_COLUMNS
        var old_length = len(self.contiguous_slots)
        var groups = count * count // width
        reserve_huge_growth(self.contiguous_slots, old_length + groups)
        var slots = self.slots.unsafe_ptr().unsafe_offset(self.elem_slot_start[e])
        for i in range(0, count * count, width):
            var first = slots[unsafe_offset=i]
            for j in range(1, width):
                if Int(slots[unsafe_offset=i + j]) != Int(first) + j:
                    self.contiguous_slots.resize(old_length, Int32(0))
                    return
            self.contiguous_slots.append(first)
        self.elem_contiguous_start[e] = old_length


struct NullMatrixSink(ElementMatrixSink, Movable):
    """Sink that discards element matrices.

    Residual-only sweeps (line search, Krylov residuals, reactions) need the
    internal forces and the material state update but no tangent. Assembling
    into this sink keeps them on the same element code path as the tangent
    assembly without allocating or filling a global matrix.
    """

    def __init__(out self):
        pass

    def accepts_element_matrices(self) -> Bool:
        return False

    def configure_copies(mut self, pairs: List[Tuple[Int, Int]], offsets: List[Int]):
        pass

    def zero_matrix(mut self):
        pass

    def add_element_matrix(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        k_elem: List[List[Float64]],
    ):
        pass

    def add_element_matrix_flat(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        k_flat: List[Float64],
        k_offset: Int = 0,
    ):
        pass

    def add_element_matrix_borrowed(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        matrix: Pointer[Float64, _],
        matrix_size: Int,
    ):
        pass


struct SparseAssembler(ElementMatrixSink, Movable):
    """Scatters element matrices into `values` (one value array over the pattern).

    To assemble into another value array over the same pattern, `swap` it with
    `values`, assemble, and swap back.
    """

    var scatter: ElementScatterMap
    var values: List[Float64]
    var constrained_column_offset: Int
    var support_columns: List[Int]
    var support_values: List[Float64]
    var support_count: Int
    var frame_damping_index: List[Int]
    var frame_damping_elements: List[Int]
    var frame_damping_tangent: List[List[Float64]]
    var generic_copies: List[Tuple[Int, Int]]
    var copy_offsets: List[Int]
    var capture_tangent_scratch: Bool
    var element_rayleigh_index: List[Int]
    var element_rayleigh_tangents: List[List[Float64]]
    var capture_element_rayleigh: Bool
    var tangent_scratch_owner: List[Int]
    var tangent_scratch: List[List[Float64]]
    var element_assembly_order: List[Int]
    var buffer_element_assembly: Bool
    # While `track_elements` is set, every element scattered into `values` is
    # appended to `tracked_elements`, so a caller can visit the slots it wrote.
    var track_elements: Bool
    var tracked_elements: List[Int]
    # Set by a caller that knows every value is already +0.0. The next
    # `zero_matrix` then leaves `values` alone and clears the flag.
    var values_are_zero: Bool
    var batch_active: Bool
    """Between begin_scatter_batch and flush_scatter_batch, when the batch is deferred."""
    var batch_elems: List[Int]
    var batch_matrices: List[Pointer[Float64, ImmUntrackedOrigin]]
    var scatter_plans: List[_ScatterPlan]
    var scatter_plan_index: List[Int]
    var planned_matrices: Int

    def __init__(out self, var scatter: ElementScatterMap, nnz: Int):
        self.scatter = scatter^
        self.values = []
        zero_values(self.values, nnz)
        self.constrained_column_offset = -1
        self.support_columns = []
        self.support_values = []
        self.support_count = 0
        self.frame_damping_index = []
        self.frame_damping_elements = []
        self.frame_damping_tangent = []
        self.generic_copies = []
        self.copy_offsets = []
        self.capture_tangent_scratch = False
        self.element_rayleigh_index = []
        self.element_rayleigh_tangents = []
        self.capture_element_rayleigh = False
        self.tangent_scratch_owner = []
        self.tangent_scratch = []
        self.element_assembly_order = []
        self.buffer_element_assembly = False
        self.track_elements = False
        self.tracked_elements = []
        self.values_are_zero = False
        self.batch_active = False
        self.batch_elems = []
        self.batch_matrices = []
        self.scatter_plans = []
        self.scatter_plan_index = []
        self.planned_matrices = 0

    def begin_scatter_batch(mut self):
        """Defer the pattern-value scatter of the matrices added from here on.

        Everything else an added matrix updates (captures, support columns) is
        still done as it is added. Sinks that buffer whole element matrices or
        keep constrained columns in `values` scatter immediately as before.
        """
        if (
            self.batch_active
            or self.buffer_element_assembly
            or self.constrained_column_offset >= 0
            or len(self.values) < SCATTER_BATCH_MINIMUM_VALUES
        ):
            return
        self.batch_active = True

    def flush_scatter_batch(mut self):
        """Scatter the deferred matrices, on several workers when it pays.

        Each worker owns whole reduced rows and visits its spans in the order
        the matrices were added. Call it with the element worker pool idle.
        """
        self._flush_scatter_batch(True)

    def _flush_scatter_batch(mut self, parallel: Bool):
        if not self.batch_active:
            return
        self.batch_active = False
        var count = len(self.batch_elems)
        if count == 0:
            return
        var workers = min(
            solver_thread_count(), count // SCATTER_BATCH_ELEMENTS_PER_WORKER
        ) if parallel else 1
        var plan_id = self._scatter_batch_plan(workers) if workers > 1 else -1
        var elems = unsafe_untrack(self.batch_elems.unsafe_ptr())
        var matrices = unsafe_untrack(self.batch_matrices.unsafe_ptr())
        var values = unsafe_untrack(self.values.unsafe_ptr())
        var dof_start = unsafe_untrack(self.scatter.elem_dof_start.unsafe_ptr())
        var scatter = unsafe_untrack(Pointer(to=self.scatter))
        if plan_id < 0:
            for i in range(count):
                var e = elems[unsafe_offset=i]
                _scatter_element_values(
                    scatter[],
                    e,
                    dof_start[unsafe_offset=e + 1] - dof_start[unsafe_offset=e],
                    matrices[unsafe_offset=i],
                    values,
                )
        else:
            var batch_rows = unsafe_untrack(self.scatter_plans[plan_id].rows.unsafe_ptr())

            def run(worker: Int) {imm}:
                ref spans = batch_rows[unsafe_offset=worker]
                var rows = spans.unsafe_ptr()
                for j in range(len(spans)):
                    var span = rows[unsafe_offset=j]
                    var i = span.matrix_index
                    var e = elems[unsafe_offset=i]
                    _scatter_row_span(
                        scatter[],
                        e,
                        dof_start[unsafe_offset=e + 1] - dof_start[unsafe_offset=e],
                        matrices[unsafe_offset=i],
                        values,
                        span.first,
                        span.stop,
                    )

            strut_parallelize(run, workers)
        self.batch_elems.clear()
        self.batch_matrices.clear()

    def _scatter_batch_plan(mut self, workers: Int) -> Int:
        """Return an ordered row plan for this batch, or -1 for serial scatter."""
        if not self.scatter_plan_index:
            self.scatter.prepare_scatter_rows()
            self.scatter_plan_index.resize(self.scatter.elem_count, -1)

        # The first element is a lookup hint. A changed sequence, including
        # copies or omissions, must never reuse the old spans. Joint constraints
        # may refresh unit coefficients without changing the destinations.
        var key = self.batch_elems[0]
        var index = self.scatter_plan_index[key]
        var previous = len(self.scatter_plans[index].elements) if index >= 0 else 0
        var reuse = (
            index >= 0
            and previous == len(self.batch_elems)
            and len(self.scatter_plans[index].rows) == workers
        )
        for i in range(len(self.batch_elems)):
            var e = self.batch_elems[i]
            if len(self.scatter.elem_column_order) > 0 and self.scatter.elem_column_order[e]:
                return -1
            if not self.scatter.elem_unit_terms[e] and (
                e >= len(self.scatter.elem_flat_terms) or not self.scatter.elem_flat_terms[e]
            ):
                return -1
            if reuse and self.scatter_plans[index].elements[i] != e:
                reuse = False
        if reuse:
            return index

        # Bound retained batches to one sweep even for changing element lists.
        var retained = self.planned_matrices - previous + len(self.batch_elems)
        if retained > self.scatter.elem_count:
            return -1
        # Batches omit elements without reduced terms. Only the destinations
        # of the current batch need entries in the temporary cost table.
        var low = Int.MAX
        var high = -1
        for e in self.batch_elems:
            var start = self.scatter.dof_term_start[self.scatter.elem_dof_start[e]]
            var end = self.scatter.dof_term_start[self.scatter.elem_dof_start[e + 1]]
            for t in range(start, end):
                low = min(low, self.scatter.term_free[t])
                high = max(high, self.scatter.term_free[t])
        if low >= high:
            return -1

        # Balance by the work arriving at each destination row. A constrained
        # pair needs two multiplications in addition to the slot addition.
        var owners = List[Int](length=high - low + 1, fill=0)
        var total = 0
        for e in self.batch_elems:
            var start = self.scatter.dof_term_start[self.scatter.elem_dof_start[e]]
            var end = self.scatter.dof_term_start[self.scatter.elem_dof_start[e + 1]]
            var weight = (end - start) * (1 if self.scatter.elem_unit_terms[e] else 3)
            for t in range(start, end):
                owners[self.scatter.term_free[t] - low] += weight
            total += weight * (end - start)
        # Assign each row by the midpoint of its interval in the prefix sum.
        # Contiguous ownership limits shared cache lines to worker boundaries.
        var prefix = 0
        for r in range(len(owners)):
            var weight = owners[r]
            if weight > 0:
                owners[r] = (prefix + weight // 2) * workers // total
                prefix += weight

        var plan = _ScatterPlan(self.batch_elems, workers)
        for i in range(len(self.batch_elems)):
            var e = self.batch_elems[i]
            var t0 = self.scatter.dof_term_start[self.scatter.elem_dof_start[e]]
            var count = self.scatter.dof_term_start[self.scatter.elem_dof_start[e + 1]] - t0
            var worker = owners[self.scatter.term_free[t0] - low]
            var begin = 0
            for p in range(1, count):
                var next_worker = owners[self.scatter.term_free[t0 + p] - low]
                if worker != next_worker:
                    plan.rows[worker].append(_ScatterRows(i, begin, p))
                    worker = next_worker
                    begin = p
            plan.rows[worker].append(_ScatterRows(i, begin, count))

        self.planned_matrices = retained
        if index < 0:
            index = len(self.scatter_plans)
            self.scatter_plan_index[key] = index
            self.scatter_plans.append(plan^)
        else:
            self.scatter_plans[index] = plan^
        return index

    def exclude_frame_from_damping(mut self, e: Int, width: Int):
        if len(self.frame_damping_index) == 0:
            self.frame_damping_index.resize(self.scatter.elem_count, -1)
        self.frame_damping_index[e] = len(self.frame_damping_elements)
        self.frame_damping_elements.append(e)
        var stiffness: List[Float64] = []
        stiffness.resize(width * width, 0.0)
        self.frame_damping_tangent.append(stiffness^)

    def add_excluded_frame_tangents(
        mut self, elem_dof_offsets: List[Int], elem_free_pool: List[Int]
    ):
        var indices: List[Int] = []
        swap(indices, self.frame_damping_index)
        var values: List[List[Float64]] = []
        swap(values, self.frame_damping_tangent)
        for i in range(len(self.frame_damping_elements)):
            var e = self.frame_damping_elements[i]
            var offset = elem_dof_offsets[e]
            var width = elem_dof_offsets[e + 1] - offset
            self.add_element_matrix_flat(e, elem_free_pool, offset, width, values[i])
        swap(values, self.frame_damping_tangent)
        swap(indices, self.frame_damping_index)

    def prepare_tangent_scratch(mut self, elem_dof_offsets: List[Int], elem_ids: List[Int]):
        # OpenSees FE_Element shares scratch matrices by local DOF count.
        # The domain's element iterator visits tags in ascending order.
        var last_by_size: List[Int] = []
        last_by_size.resize(65, -1)
        for e in range(len(elem_ids)):
            var size = elem_dof_offsets[e + 1] - elem_dof_offsets[e]
            if size < len(last_by_size):
                var last = last_by_size[size]
                if last < 0 or elem_ids[last] < elem_ids[e]:
                    last_by_size[size] = e
        for e in range(len(elem_ids)):
            var size = elem_dof_offsets[e + 1] - elem_dof_offsets[e]
            self.tangent_scratch_owner.append(last_by_size[size] if size < 65 else e)
            self.tangent_scratch.append(List[Float64]())
            if self.tangent_scratch_owner[e] == e:
                self.tangent_scratch[e].resize(size * size, 0.0)

    def prepare_individual_tangent_scratch(mut self, elem_dof_offsets: List[Int]):
        for e in range(len(elem_dof_offsets) - 1):
            var width = elem_dof_offsets[e + 1] - elem_dof_offsets[e]
            self.tangent_scratch_owner.append(e)
            self.tangent_scratch.append(List[Float64](length=width * width, fill=0.0))

    def prepare_element_assembly_order(mut self, var order: List[Int], elem_dof_offsets: List[Int]):
        if len(order) > 0:
            self.prepare_individual_tangent_scratch(elem_dof_offsets)
            self.element_assembly_order = order^

    def begin_element_assembly(mut self):
        self.buffer_element_assembly = len(self.element_assembly_order) > 0
        if self.buffer_element_assembly:
            for e in self.element_assembly_order:
                ref matrix = self.tangent_scratch[e]
                for i in range(len(matrix)):
                    matrix[i] = 0.0

    def finish_element_assembly(mut self, elem_dof_offsets: List[Int], elem_free_pool: List[Int]):
        if self.buffer_element_assembly:
            self.buffer_element_assembly = False
            var capture = self.capture_tangent_scratch
            self.capture_tangent_scratch = False
            var scratch: List[List[Float64]] = []
            swap(self.tangent_scratch, scratch)
            for i in range(len(self.element_assembly_order)):
                var e = self.element_assembly_order[i]
                var offset = elem_dof_offsets[e]
                var width = elem_dof_offsets[e + 1] - offset
                self._add_element_matrix_borrowed(
                    e, elem_free_pool, offset, width, scratch[e].unsafe_ptr(), width * width
                )
            swap(self.tangent_scratch, scratch)
            self.capture_tangent_scratch = capture

    def assemble_tangent_scratch(mut self, elem_dof_offsets: List[Int], elem_free_pool: List[Int]):
        self.capture_tangent_scratch = False
        self.zero_matrix()
        var scratch: List[List[Float64]] = []
        swap(self.tangent_scratch, scratch)
        for e in range(len(self.tangent_scratch_owner)):
            var offset = elem_dof_offsets[e]
            var size = elem_dof_offsets[e + 1] - offset
            self.add_element_matrix_flat(
                e, elem_free_pool, offset, size, scratch[self.tangent_scratch_owner[e]]
            )
        swap(self.tangent_scratch, scratch)

    def prepare_support_columns(
        mut self, elem_dof_pool: List[Int], dofs: List[Int], free_count: Int
    ):
        self.support_count = len(dofs)
        self.support_columns.resize(len(elem_dof_pool), -1)
        self.support_values.resize(free_count * len(dofs), 0.0)
        for i in range(len(elem_dof_pool)):
            for j in range(len(dofs)):
                if elem_dof_pool[i] == dofs[j]:
                    self.support_columns[i] = j
                    break

    def add_support_entry(mut self, dof: Int, col: Int, value: Float64):
        for term in range(self.scatter.dof_term_start[dof], self.scatter.dof_term_start[dof + 1]):
            var row = self.scatter.term_free[term]
            self.support_values[row * self.support_count + col] += (
                self.scatter.term_coeff[term] * value
            )

    def accepts_element_matrices(self) -> Bool:
        return True

    def configure_copies(mut self, pairs: List[Tuple[Int, Int]], offsets: List[Int]):
        self.generic_copies = pairs.copy()
        self.copy_offsets = offsets.copy() if len(pairs) != 0 else List[Int]()

    def zero_matrix(mut self):
        if self.values_are_zero:
            self.values_are_zero = False
        else:
            zero_values(self.values, len(self.values))
        if self.capture_element_rayleigh:
            for i in range(len(self.element_rayleigh_tangents)):
                ref target = self.element_rayleigh_tangents[i]
                for j in range(len(target)):
                    target[j] = 0.0
        for i in range(len(self.support_values)):
            self.support_values[i] = 0.0

    @always_inline
    def _check(self, elem_index: Int, dof_count: Int):
        if elem_index < 0 or elem_index >= self.scatter.elem_count:
            abort("sparse assembler element index out of range")
        if (
            self.scatter.elem_dof_start[elem_index + 1] - self.scatter.elem_dof_start[elem_index]
            != dof_count
        ):
            abort("sparse assembler element dof count mismatch")

    def add_element_matrix(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        k_elem: List[List[Float64]],
    ):
        if self.batch_active:
            # Preserve element order without re-entering the worker pool.
            # Workers may already be evaluating the following batch.
            self._flush_scatter_batch(False)
            self.batch_active = True
        self._add_element_matrix(elem_index, elem_free_pool, free_offset, dof_count, k_elem)
        for i in range(len(self.generic_copies)):
            var pair = self.generic_copies[i]
            if pair[0] == elem_index:
                self._add_element_matrix(
                    pair[1], elem_free_pool, self.copy_offsets[pair[1]], dof_count, k_elem
                )

    def _add_constrained_column(mut self, local_dof: Int, value: Float64):
        for term in range(
            self.scatter.dof_term_start[local_dof], self.scatter.dof_term_start[local_dof + 1]
        ):
            self.values[self.constrained_column_offset + self.scatter.term_free[term]] += (
                value * self.scatter.term_coeff[term]
            )

    def _add_element_matrix(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        k_elem: List[List[Float64]],
    ):
        self._check(elem_index, dof_count)
        if self.buffer_element_assembly:
            for row in range(dof_count):
                for col in range(dof_count):
                    self.tangent_scratch[elem_index][row * dof_count + col] += k_elem[row][col]
            return
        if self.track_elements:
            self.tracked_elements.append(elem_index)
        if len(self.frame_damping_index) != 0:
            var storage = self.frame_damping_index[elem_index]
            if storage >= 0:
                for row in range(dof_count):
                    for col in range(dof_count):
                        self.frame_damping_tangent[storage][row * dof_count + col] = k_elem[row][
                            col
                        ]
        if self.capture_element_rayleigh:
            var slot = self.element_rayleigh_index[elem_index]
            if slot >= 0:
                ref target = self.element_rayleigh_tangents[slot]
                for row in range(dof_count):
                    for col in range(dof_count):
                        target[row * dof_count + col] += k_elem[row][col]
        if self.capture_tangent_scratch and self.tangent_scratch_owner[elem_index] == elem_index:
            for row in range(dof_count):
                for col in range(dof_count):
                    self.tangent_scratch[elem_index][row * dof_count + col] = k_elem[row][col]
        var dof0 = self.scatter.elem_dof_start[elem_index]
        if self.constrained_column_offset >= 0:
            for a in range(dof_count):
                if (
                    self.scatter.dof_term_start[dof0 + a]
                    == self.scatter.dof_term_start[dof0 + a + 1]
                ):
                    for b in range(dof_count):
                        self._add_constrained_column(dof0 + b, k_elem[a][b])
        if self.support_count > 0:
            for b in range(dof_count):
                var col = self.support_columns[dof0 + b]
                if col >= 0:
                    for a in range(dof_count):
                        self.add_support_entry(dof0 + a, col, k_elem[a][b])
        var t_base = self.scatter.dof_term_start[dof0]
        var t_count = self.scatter.dof_term_start[dof0 + dof_count] - t_base
        var slot_base = self.scatter.elem_slot_start[elem_index] - t_base * t_count - t_base
        if self.scatter.elem_unit_terms[elem_index]:
            if (
                len(self.scatter.elem_column_order) > 0
                and self.scatter.elem_column_order[elem_index]
            ):
                for b in range(dof_count):
                    var tb = self.scatter.dof_term_start[dof0 + b]
                    if tb == self.scatter.dof_term_start[dof0 + b + 1]:
                        continue
                    for a in range(dof_count):
                        var ta = self.scatter.dof_term_start[dof0 + a]
                        if ta != self.scatter.dof_term_start[dof0 + a + 1]:
                            self.values[
                                Int(self.scatter.slots[slot_base + ta * t_count + tb])
                            ] += k_elem[a][b]
                return
            for a in range(dof_count):
                var ta = self.scatter.dof_term_start[dof0 + a]
                if ta == self.scatter.dof_term_start[dof0 + a + 1]:
                    continue
                var row_base = slot_base + ta * t_count
                for b in range(dof_count):
                    var tb = self.scatter.dof_term_start[dof0 + b]
                    if tb == self.scatter.dof_term_start[dof0 + b + 1]:
                        continue
                    self.values[Int(self.scatter.slots[row_base + tb])] += k_elem[a][b]
            return
        for a in range(dof_count):
            var ta0 = self.scatter.dof_term_start[dof0 + a]
            var ta1 = self.scatter.dof_term_start[dof0 + a + 1]
            if ta0 == ta1:
                continue
            for b in range(dof_count):
                var tb0 = self.scatter.dof_term_start[dof0 + b]
                var tb1 = self.scatter.dof_term_start[dof0 + b + 1]
                if tb0 == tb1:
                    continue
                var value = k_elem[a][b]
                for ta in range(ta0, ta1):
                    var ca_value = self.scatter.term_coeff[ta] * value
                    var row_base = slot_base + ta * t_count
                    for tb in range(tb0, tb1):
                        self.values[Int(self.scatter.slots[row_base + tb])] += (
                            ca_value * self.scatter.term_coeff[tb]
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
        if k_offset < 0 or k_offset > len(k_flat):
            abort("sparse assembler flat element matrix offset out of bounds")
        self.add_element_matrix_borrowed(
            elem_index,
            elem_free_pool,
            free_offset,
            dof_count,
            k_flat.unsafe_ptr().unsafe_offset(k_offset),
            len(k_flat) - k_offset,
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
        self._add_element_matrix_borrowed(
            elem_index, elem_free_pool, free_offset, dof_count, matrix, matrix_size
        )
        for i in range(len(self.generic_copies)):
            var pair = self.generic_copies[i]
            if pair[0] == elem_index:
                self._add_element_matrix_borrowed(
                    pair[1],
                    elem_free_pool,
                    self.copy_offsets[pair[1]],
                    dof_count,
                    matrix,
                    matrix_size,
                )

    def _add_element_matrix_borrowed(
        mut self,
        elem_index: Int,
        elem_free_pool: List[Int],
        free_offset: Int,
        dof_count: Int,
        matrix: Pointer[Float64, _],
        matrix_size: Int,
    ):
        self._check(elem_index, dof_count)
        if matrix_size < dof_count * dof_count:
            abort("sparse assembler flat element matrix size mismatch")
        if self.buffer_element_assembly:
            for i in range(dof_count * dof_count):
                self.tangent_scratch[elem_index][i] += matrix[unsafe_offset=i]
            return
        if self.track_elements:
            self.tracked_elements.append(elem_index)
        if len(self.frame_damping_index) != 0:
            var storage = self.frame_damping_index[elem_index]
            if storage >= 0:
                for slot in range(dof_count * dof_count):
                    self.frame_damping_tangent[storage][slot] = matrix[unsafe_offset=slot]
        if self.capture_element_rayleigh:
            var slot = self.element_rayleigh_index[elem_index]
            if slot >= 0:
                ref target = self.element_rayleigh_tangents[slot]
                for j in range(dof_count * dof_count):
                    target[j] += matrix[unsafe_offset=j]
        if self.capture_tangent_scratch and self.tangent_scratch_owner[elem_index] == elem_index:
            for slot in range(dof_count * dof_count):
                self.tangent_scratch[elem_index][slot] = matrix[unsafe_offset=slot]
        var dof0 = self.scatter.elem_dof_start[elem_index]
        if self.constrained_column_offset >= 0:
            for a in range(dof_count):
                if (
                    self.scatter.dof_term_start[dof0 + a]
                    == self.scatter.dof_term_start[dof0 + a + 1]
                ):
                    for b in range(dof_count):
                        self._add_constrained_column(
                            dof0 + b, matrix[unsafe_offset=a * dof_count + b]
                        )
        var t_base = self.scatter.dof_term_start[dof0]
        var t_count = self.scatter.dof_term_start[dof0 + dof_count] - t_base
        if self.support_count > 0:
            for b in range(dof_count):
                var col = self.support_columns[dof0 + b]
                if col >= 0:
                    for a in range(dof_count):
                        self.add_support_entry(
                            dof0 + a, col, matrix[unsafe_offset=a * dof_count + b]
                        )
        if self.batch_active:
            # The matrix stays in place until flush_scatter_batch.
            if t_count > 0:
                self.batch_elems.append(elem_index)
                self.batch_matrices.append(matrix.as_imm().unsafe_origin_cast[ImmUntrackedOrigin]())
            return
        _scatter_element_values(
            self.scatter,
            elem_index,
            dof_count,
            matrix,
            unsafe_untrack(self.values.unsafe_ptr()),
        )


@always_inline
def _scatter_element_values(
    scatter: ElementScatterMap,
    elem_index: Int,
    dof_count: Int,
    matrix: Pointer[Float64, _],
    values: Pointer[Float64, MutUntrackedOrigin],
):
    """Add one row-major element matrix to the pattern values."""
    var dof0 = scatter.elem_dof_start[elem_index]
    var terms = scatter.dof_term_start.unsafe_ptr().unsafe_offset(dof0)
    var t_base = terms[unsafe_offset=0]
    var t_count = terms[unsafe_offset=dof_count] - t_base
    var slots = scatter.slots.unsafe_ptr().unsafe_offset(scatter.elem_slot_start[elem_index])
    if scatter.elem_unit_terms[elem_index]:
        if len(scatter.elem_column_order) > 0 and scatter.elem_column_order[elem_index]:
            for b in range(dof_count):
                var tb = terms[unsafe_offset=b]
                if tb == terms[unsafe_offset=b + 1]:
                    continue
                for a in range(dof_count):
                    var ta = terms[unsafe_offset=a]
                    if ta != terms[unsafe_offset=a + 1]:
                        var slot = Int(slots[unsafe_offset=(ta - t_base) * t_count + tb - t_base])
                        values[unsafe_offset=slot] += matrix[unsafe_offset=a * dof_count + b]
            return

        if t_count == dof_count:
            # Every local DOF is active. The row-major slots and matrix
            # entries have the same layout, including repeated equations.
            for i in range(dof_count * dof_count):
                values[unsafe_offset=Int(slots[unsafe_offset=i])] += matrix[unsafe_offset=i]
            return
        for a in range(dof_count):
            var ta = terms[unsafe_offset=a]
            if ta == terms[unsafe_offset=a + 1]:
                continue

            var row_slots = slots.unsafe_offset((ta - t_base) * t_count)
            var row_values = matrix.unsafe_offset(a * dof_count)
            for b in range(dof_count):
                var tb = terms[unsafe_offset=b]
                if tb != terms[unsafe_offset=b + 1]:
                    var slot = Int(row_slots[unsafe_offset=tb - t_base])
                    values[unsafe_offset=slot] += row_values[unsafe_offset=b]
        return

    # Constrained element: expand each local DOF into its reduced terms.
    if elem_index < len(scatter.elem_flat_terms) and scatter.elem_flat_terms[elem_index]:
        # Term pairs in row-major order. A slot's contributions arrive in
        # the same order as in the DOF-pair loop below because no DOF
        # repeats an equation, and each product keeps its association.
        _scatter_row_span(scatter, elem_index, dof_count, matrix, values, 0, t_count)
        return
    var coeff = scatter.term_coeff.unsafe_ptr()
    for a in range(dof_count):
        var ta0 = terms[unsafe_offset=a]
        var ta1 = terms[unsafe_offset=a + 1]
        if ta0 == ta1:
            continue
        var row_values = matrix.unsafe_offset(a * dof_count)
        for b in range(dof_count):
            var tb0 = terms[unsafe_offset=b]
            var tb1 = terms[unsafe_offset=b + 1]
            if tb0 == tb1:
                continue
            var value = row_values[unsafe_offset=b]
            for ta in range(ta0, ta1):
                var ca_value = coeff[unsafe_offset=ta] * value
                var row_slots = slots.unsafe_offset((ta - t_base) * t_count).unsafe_offset(
                    -(t_base)
                )
                for tb in range(tb0, tb1):
                    var slot = Int(row_slots[unsafe_offset=tb])
                    values[unsafe_offset=slot] += ca_value * coeff[unsafe_offset=tb]


@always_inline
def _scatter_row_span(
    scatter: ElementScatterMap,
    elem_index: Int,
    dof_count: Int,
    matrix: Pointer[Float64, _],
    values: Pointer[Float64, MutUntrackedOrigin],
    first: Int,
    stop: Int,
):
    var dof0 = scatter.elem_dof_start[elem_index]
    var terms = scatter.dof_term_start.unsafe_ptr().unsafe_offset(dof0)
    var t_base = terms[unsafe_offset=0]
    var t_count = terms[unsafe_offset=dof_count] - t_base
    var slots = scatter.slots.unsafe_ptr().unsafe_offset(scatter.elem_slot_start[elem_index])
    var term_dof = scatter.term_local_dof.unsafe_ptr().unsafe_offset(t_base)
    if scatter.elem_unit_terms[elem_index]:
        if t_count == dof_count:
            var compact_start = scatter.elem_contiguous_start[elem_index]
            if compact_start >= 0:
                comptime width = _SCATTER_CONTIGUOUS_COLUMNS
                var compact = scatter.contiguous_slots.unsafe_ptr().unsafe_offset(compact_start)
                var groups_per_row = dof_count // width
                for group in range(first * groups_per_row, stop * groups_per_row):
                    var dst = values.unsafe_offset(Int(compact[unsafe_offset=group]))
                    var src = matrix.unsafe_offset(group * width)
                    dst.unsafe_store[width=4, alignment=8](
                        0,
                        dst.unsafe_load[width=4, alignment=8](0)
                        + src.unsafe_load[width=4, alignment=8](0),
                    )
                    dst.unsafe_store[width=2, alignment=8](
                        4,
                        dst.unsafe_load[width=2, alignment=8](4)
                        + src.unsafe_load[width=2, alignment=8](4),
                    )
                return
            # With one term per local DOF the span is contiguous in both arrays.
            for i in range(first * dof_count, stop * dof_count):
                values[unsafe_offset=Int(slots[unsafe_offset=i])] += matrix[unsafe_offset=i]
            return
        for p in range(first, stop):
            var row_values = matrix.unsafe_offset(Int(term_dof[unsafe_offset=p]) * dof_count)
            var row_slots = slots.unsafe_offset(p * t_count)
            for q in range(t_count):
                var slot = Int(row_slots[unsafe_offset=q])
                values[unsafe_offset=slot] += row_values[
                    unsafe_offset=Int(term_dof[unsafe_offset=q])
                ]
        return
    var coeff = scatter.term_coeff.unsafe_ptr().unsafe_offset(t_base)
    for p in range(first, stop):
        var ca = coeff[unsafe_offset=p]
        var row_values = matrix.unsafe_offset(Int(term_dof[unsafe_offset=p]) * dof_count)
        var row_slots = slots.unsafe_offset(p * t_count)
        for q in range(t_count):
            var slot = Int(row_slots[unsafe_offset=q])
            var ca_value = ca * row_values[unsafe_offset=Int(term_dof[unsafe_offset=q])]
            values[unsafe_offset=slot] += ca_value * coeff[unsafe_offset=q]


def _build_flat_terms(mut scatter: ElementScatterMap, elem_dof_offsets: List[Int]):
    """Fill `term_local_dof` and `elem_flat_terms` for the constrained elements."""
    var elem_count = len(elem_dof_offsets) - 1
    resize_huge(scatter.term_local_dof, len(scatter.term_free), Int32(0))
    scatter.elem_flat_terms.resize(elem_count, False)
    for e in range(elem_count):
        if scatter.elem_unit_terms[e]:
            continue
        var dof0 = elem_dof_offsets[e]
        var flat = True
        for p in range(dof0, elem_dof_offsets[e + 1]):
            var t0 = scatter.dof_term_start[p]
            var t1 = scatter.dof_term_start[p + 1]
            for t in range(t0, t1):
                scatter.term_local_dof[t] = Int32(p - dof0)
                for other in range(t0, t):
                    if scatter.term_free[other] == scatter.term_free[t]:
                        flat = False
        scatter.elem_flat_terms[e] = flat


@always_inline
def _append_dof_terms(
    dof: Int,
    use_mpc: Bool,
    free_index: List[Int],
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    mpc_coeff_pool: List[Float64],
    mut term_free: List[Int],
    mut term_coeff: List[Float64],
):
    if use_mpc:
        var mpc_start = mpc_row_offsets[dof]
        var mpc_end = mpc_row_offsets[dof + 1]
        reserve_huge_growth(term_free, len(term_free) + (mpc_end - mpc_start))
        reserve_huge_growth(term_coeff, len(term_coeff) + (mpc_end - mpc_start))
        for t in range(mpc_start, mpc_end):
            var reduced = free_index[mpc_dof_pool[t]]
            if reduced < 0:
                continue
            term_free.append(reduced)
            term_coeff.append(mpc_coeff_pool[t])
        return
    var reduced = free_index[dof]
    if reduced >= 0:
        reserve_huge_growth(term_free, len(term_free) + 1)
        reserve_huge_growth(term_coeff, len(term_coeff) + 1)
        term_free.append(reduced)
        term_coeff.append(1.0)


def build_sparse_assembler(
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    free_index: List[Int],
    free_count: Int,
    use_mpc: Bool,
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    mpc_coeff_pool: List[Float64],
    mass_diag: List[Float64],
    mass_diag_secondary: List[Float64],
    mut pattern: SparsePattern,
    lump_columns: Bool = False,
    band_general_column_order: Bool = False,
) -> SparseAssembler:
    """Build the shared reduced pattern and the element scatter map.

    The pattern is the union of the diagonal, every element's reduced term
    couplings, and the reduced couplings of every full DOF with nonzero mass in
    `mass_diag` or `mass_diag_secondary` (MPC expansion makes these non-diagonal).
    """
    var elem_count = len(elem_dof_offsets) - 1
    if elem_count < 0 or len(elem_dof_pool) != elem_dof_offsets[elem_count]:
        abort("sparse pattern invalid element dof map")
    var total_dofs = len(free_index)
    if use_mpc and len(mpc_row_offsets) != total_dofs + 1:
        abort("sparse pattern invalid mpc row offsets")

    var scatter = ElementScatterMap()
    scatter.elem_count = elem_count
    scatter.elem_dof_start = elem_dof_offsets.copy()
    resize_huge(scatter.dof_term_start, len(elem_dof_pool) + 1, 0)
    for p in range(len(elem_dof_pool)):
        scatter.dof_term_start[p] = len(scatter.term_free)
        _append_dof_terms(
            elem_dof_pool[p],
            use_mpc,
            free_index,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            scatter.term_free,
            scatter.term_coeff,
        )
        if scatter.dof_term_start[p] + 1 < len(scatter.term_free):
            scatter.unit_terms = False
    scatter.dof_term_start[len(elem_dof_pool)] = len(scatter.term_free)
    for t in range(len(scatter.term_coeff)):
        if scatter.term_coeff[t] != 1.0:
            scatter.unit_terms = False
            break
    scatter.elem_unit_terms.resize(elem_count, True)
    if not scatter.unit_terms:
        for e in range(elem_count):
            var unit = True
            for p in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                var t0 = scatter.dof_term_start[p]
                var t1 = scatter.dof_term_start[p + 1]
                if t1 - t0 > 1 or (t1 - t0 == 1 and scatter.term_coeff[t0] != 1.0):
                    unit = False
                    break
            scatter.elem_unit_terms[e] = unit
        _build_flat_terms(scatter, elem_dof_offsets)

    if band_general_column_order and use_mpc:
        # BandGenLinSOE::addA visits local columns first. Only repeated unit
        # equations can accumulate multiple contributions in a different order.
        var equation_owner: List[Int] = []
        equation_owner.resize(free_count, -1)
        scatter.elem_column_order.resize(elem_count, False)
        for e in range(elem_count):
            if not scatter.elem_unit_terms[e]:
                continue
            var t0 = scatter.dof_term_start[elem_dof_offsets[e]]
            var t1 = scatter.dof_term_start[elem_dof_offsets[e + 1]]
            for term in range(t0, t1):
                var equation = scatter.term_free[term]
                if equation_owner[equation] == e:
                    scatter.elem_column_order[e] = True
                    break
                equation_owner[equation] = e

    # Coupling groups: elements first, then MPC-expanded mass rows.
    var group_start: List[Int] = []
    var group_member: List[Int] = []
    for e in range(elem_count):
        group_start.append(len(group_member))
        var t0 = scatter.dof_term_start[elem_dof_offsets[e]]
        var t1 = scatter.dof_term_start[elem_dof_offsets[e + 1]]
        reserve_huge_growth(group_member, len(group_member) + (t1 - t0))
        for t in range(t0, t1):
            group_member.append(scatter.term_free[t])
    var mass_free: List[Int] = []
    var mass_coeff: List[Float64] = []
    for d in range(total_dofs):
        var has_mass = False
        if d < len(mass_diag) and mass_diag[d] != 0.0:
            has_mass = True
        if d < len(mass_diag_secondary) and mass_diag_secondary[d] != 0.0:
            has_mass = True
        if not has_mass:
            continue
        mass_free.clear()
        mass_coeff.clear()
        _append_dof_terms(
            d,
            use_mpc,
            free_index,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            mass_free,
            mass_coeff,
        )
        if len(mass_free) < 2:
            continue
        group_start.append(len(group_member))
        for i in range(len(mass_free)):
            group_member.append(mass_free[i])
    var group_count = len(group_start)
    group_start.append(len(group_member))

    # Equation -> group incidence (CSR).
    var inc_start: List[Int] = []
    inc_start.resize(free_count + 1, 0)
    for m in range(len(group_member)):
        inc_start[group_member[m] + 1] += 1
    for i in range(free_count):
        inc_start[i + 1] += inc_start[i]
    var inc_fill = inc_start.copy()
    var inc_group: List[Int] = []
    resize_huge(inc_group, len(group_member), 0)
    for g in range(group_count):
        for m in range(group_start[g], group_start[g + 1]):
            var r = group_member[m]
            inc_group[inc_fill[r]] = g
            inc_fill[r] += 1

    pattern.n = free_count
    pattern.lump_columns = lump_columns
    pattern.row_start.resize(free_count + 1, 0)
    pattern.row_start[0] = 0
    pattern.col_index.clear()
    pattern.diag_slot.resize(free_count, 0)
    # Rows and element slots do not depend on each other, so large models
    # build them on blocks of rows and elements in parallel.
    var threads = (
        solver_thread_count() if free_count >= PATTERN_PARALLEL_MIN_ROWS
        or elem_count >= PATTERN_PARALLEL_MIN_ELEMENTS else 1
    )
    var row_workers = (
        min(threads, free_count // PATTERN_ROWS_PER_WORKER) if free_count
        >= PATTERN_PARALLEL_MIN_ROWS else 1
    )
    if row_workers > 1:
        _fill_rows_parallel(pattern, inc_start, inc_group, group_start, group_member, row_workers)
    else:
        var marker: List[Int] = []
        marker.resize(free_count, -1)
        var row_cols: List[Int] = []
        for r in range(free_count):
            row_cols.clear()
            row_cols.append(r)
            marker[r] = r
            for k in range(inc_start[r], inc_start[r + 1]):
                var g = inc_group[k]
                for m in range(group_start[g], group_start[g + 1]):
                    var c = group_member[m]
                    if marker[c] != r:
                        marker[c] = r
                        row_cols.append(c)
            sort(row_cols)
            reserve_huge_growth(pattern.col_index, len(pattern.col_index) + len(row_cols))
            for k in range(len(row_cols)):
                if row_cols[k] == r:
                    pattern.diag_slot[r] = len(pattern.col_index)
                pattern.col_index.append(row_cols[k])
            pattern.row_start[r + 1] = len(pattern.col_index)

    # Element slot blocks.
    resize_huge(scatter.elem_slot_start, elem_count + 1, 0)
    var slot_total = 0
    for e in range(elem_count):
        scatter.elem_slot_start[e] = slot_total
        var count = (
            scatter.dof_term_start[elem_dof_offsets[e + 1]]
            - scatter.dof_term_start[elem_dof_offsets[e]]
        )
        slot_total += count * count
    scatter.elem_slot_start[elem_count] = slot_total
    var slot_workers = 1
    if elem_count >= PATTERN_PARALLEL_MIN_ELEMENTS and slot_total >= PATTERN_PARALLEL_MIN_SLOTS:
        slot_workers = min(threads, elem_count // PATTERN_ELEMENTS_PER_WORKER)
    if slot_workers > 1:
        _fill_slots_parallel(scatter, pattern, elem_dof_offsets, slot_total, slot_workers)
    else:
        resize_huge(scatter.slots, slot_total, Int32(-1))
        for e in range(elem_count):
            var t0 = scatter.dof_term_start[elem_dof_offsets[e]]
            var t1 = scatter.dof_term_start[elem_dof_offsets[e + 1]]
            var count = t1 - t0
            var base = scatter.elem_slot_start[e]
            for p in range(count):
                var row = scatter.term_free[t0 + p]
                for q in range(count):
                    var col = scatter.term_free[t0 + q]
                    scatter.slots[base + p * count + q] = Int32(pattern.require_slot(row, col))

    var assembler = SparseAssembler(scatter^, pattern.value_count())
    if lump_columns:
        assembler.constrained_column_offset = pattern.nnz()
    return assembler^


def _fill_rows_parallel(
    mut pattern: SparsePattern,
    inc_start: List[Int],
    inc_group: List[Int],
    group_start: List[Int],
    group_member: List[Int],
    workers: Int,
):
    """Fill the CSR rows of `pattern` on blocks of rows, in two passes: count
    each row's columns, then write them in place and sort them. A row gets the
    sorted union of its groups' members, as in the serial pass, with no copy
    of the columns on the side."""
    var n = pattern.n
    var row_start = unsafe_untrack(pattern.row_start.unsafe_ptr())
    var incidence = unsafe_untrack(inc_start.unsafe_ptr())
    var groups = unsafe_untrack(inc_group.unsafe_ptr())
    var group_begin = unsafe_untrack(group_start.unsafe_ptr())
    var members = unsafe_untrack(group_member.unsafe_ptr())

    # A column is marked with the last row of the block that reached it.
    def count_rows(worker: Int) {imm}:
        var marker = List[Int32](length=n, fill=Int32(-1))
        var mark = marker.unsafe_ptr()
        for r in range(bulk_begin(n, worker, workers), bulk_begin(n, worker + 1, workers)):
            var tag = Int32(r)
            mark[unsafe_offset=r] = tag
            var count = 1
            for k in range(incidence[unsafe_offset=r], incidence[unsafe_offset=r + 1]):
                var g = groups[unsafe_offset=k]
                for m in range(group_begin[unsafe_offset=g], group_begin[unsafe_offset=g + 1]):
                    var c = members[unsafe_offset=m]
                    if mark[unsafe_offset=c] != tag:
                        mark[unsafe_offset=c] = tag
                        count += 1
            row_start[unsafe_offset=r + 1] = count

    strut_parallelize(count_rows, workers)
    for r in range(n):
        pattern.row_start[r + 1] += pattern.row_start[r]
    var total = pattern.row_start[n]
    reserve_huge_growth(pattern.col_index, total)
    pattern.col_index.resize(unsafe_uninit_length=total)
    var columns = unsafe_untrack(pattern.col_index.unsafe_ptr())
    var diag_slot = unsafe_untrack(pattern.diag_slot.unsafe_ptr())

    def write_rows(worker: Int) {imm}:
        var marker = List[Int32](length=n, fill=Int32(-1))
        var mark = marker.unsafe_ptr()
        for r in range(bulk_begin(n, worker, workers), bulk_begin(n, worker + 1, workers)):
            var tag = Int32(r)
            mark[unsafe_offset=r] = tag
            var begin = row_start[unsafe_offset=r]
            var end = begin
            columns[unsafe_offset=end] = r
            end += 1
            for k in range(incidence[unsafe_offset=r], incidence[unsafe_offset=r + 1]):
                var g = groups[unsafe_offset=k]
                for m in range(group_begin[unsafe_offset=g], group_begin[unsafe_offset=g + 1]):
                    var c = members[unsafe_offset=m]
                    if mark[unsafe_offset=c] != tag:
                        mark[unsafe_offset=c] = tag
                        columns[unsafe_offset=end] = c
                        end += 1
            sort(Span(unsafe_ptr=columns.unsafe_offset(begin), length=end - begin))
            var slot = begin
            while columns[unsafe_offset=slot] != r:
                slot += 1
            diag_slot[unsafe_offset=r] = slot

    strut_parallelize(write_rows, workers)


def _fill_slots_parallel(
    mut scatter: ElementScatterMap,
    pattern: SparsePattern,
    elem_dof_offsets: List[Int],
    slot_total: Int,
    workers: Int,
):
    """Find every element term pair's pattern slot, on blocks of elements."""
    var elem_count = len(elem_dof_offsets) - 1
    reserve_huge_growth(scatter.slots, slot_total)
    scatter.slots.resize(unsafe_uninit_length=slot_total)
    var slots = unsafe_untrack(scatter.slots.unsafe_ptr())
    var missing = List[Bool](length=workers, fill=False)
    var missing_out = unsafe_untrack(missing.unsafe_ptr())

    def fill(worker: Int) {imm}:
        for e in range(
            bulk_begin(elem_count, worker, workers), bulk_begin(elem_count, worker + 1, workers)
        ):
            var t0 = scatter.dof_term_start[elem_dof_offsets[e]]
            var count = scatter.dof_term_start[elem_dof_offsets[e + 1]] - t0
            var base = scatter.elem_slot_start[e]
            for p in range(count):
                var row = scatter.term_free[t0 + p]
                for q in range(count):
                    var slot = pattern.find_slot(row, scatter.term_free[t0 + q])
                    if slot < 0:
                        missing_out[unsafe_offset=worker] = True
                        return
                    slots[unsafe_offset=base + p * count + q] = Int32(slot)

    strut_parallelize(fill, workers)
    for worker in range(workers):
        if missing[worker]:
            abort("sparse pattern missing structural entry")


def build_reduced_mass_values(
    pattern: SparsePattern,
    mass_diag: List[Float64],
    free_index: List[Int],
    use_mpc: Bool,
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    mpc_coeff_pool: List[Float64],
) -> List[Float64]:
    """Reduced mass `T^T diag(m) T` as values over `pattern`."""
    var values: List[Float64] = []
    resize_huge(values, pattern.value_count(), 0.0)
    var term_free: List[Int] = []
    var term_coeff: List[Float64] = []
    for d in range(len(mass_diag)):
        var mass = mass_diag[d]
        if mass == 0.0:
            continue
        term_free.clear()
        term_coeff.clear()
        _append_dof_terms(
            d,
            use_mpc,
            free_index,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
            term_free,
            term_coeff,
        )
        for i in range(len(term_free)):
            var mass_ci = mass * term_coeff[i]
            for j in range(len(term_free)):
                var slot = pattern.require_slot(term_free[i], term_free[j])
                values[slot] += mass_ci * term_coeff[j]
    return values^


def sparse_values_any_nonzero(values: List[Float64]) -> Bool:
    for i in range(len(values)):
        if values[i] != 0.0:
            return True
    return False


def sparse_matvec(
    pattern: SparsePattern, values: List[Float64], x: List[Float64], mut y: List[Float64]
):
    """y = A x."""
    for i in range(pattern.n):
        var sum = 0.0
        for s in range(pattern.row_start[i], pattern.row_start[i + 1]):
            sum += values[s] * x[pattern.col_index[s]]
        y[i] = sum


def _resize_uninit(mut values: List[Float64], length: Int):
    """Resize for a caller that then writes every element."""
    if len(values) != length:
        reserve_huge_growth(values, length)
        values.resize(unsafe_uninit_length=length)


def copy_values(mut dst: List[Float64], src: List[Float64]):
    var count = len(src)
    _resize_uninit(dst, count)
    parallel_memcpy(unsafe_untrack(dst.unsafe_ptr()), unsafe_untrack(src.unsafe_ptr()), count)


def zero_values(mut values: List[Float64], nnz: Int):
    _resize_uninit(values, nnz)
    parallel_memset_zero(unsafe_untrack(values.unsafe_ptr()), nnz)


def link_filtered_values(
    mut dst: List[Float64],
    k_values: List[Float64],
    link_all: List[Float64],
    link_rayleigh: List[Float64],
):
    """dst = K - K_link_all + K_link_rayleigh. An empty addend means +0.0."""
    var count = len(k_values)
    if len(link_all) < count or (len(link_rayleigh) != 0 and len(link_rayleigh) < count):
        abort("link-filtered values need a value for every slot")
    _resize_uninit(dst, count)
    comptime width = simd_width_of[DType.float64]()
    var out = unsafe_untrack(dst.unsafe_ptr())
    var k = unsafe_untrack(k_values.unsafe_ptr())
    var removed = unsafe_untrack(link_all.unsafe_ptr())
    var added = unsafe_untrack(link_rayleigh.unsafe_ptr())
    var workers = bulk_workers(count)

    # Each slot is (K - K_link_all) + K_link_rayleigh, at any SIMD width.
    def filter_block(worker: Int) {imm}:
        var s = bulk_begin(count, worker, workers, width)
        var end = bulk_begin(count, worker + 1, workers, width)
        if len(link_rayleigh) == 0:
            while s < end:
                out[unsafe_offset=s] = (k[unsafe_offset=s] - removed[unsafe_offset=s]) + 0.0
                s += 1
            return
        while s + width <= end:
            var value = k.unsafe_load[width=width](s) - removed.unsafe_load[width=width](s)
            out.unsafe_store(s, value + added.unsafe_load[width=width](s))
            s += width
        while s < end:
            out[unsafe_offset=s] = (k[unsafe_offset=s] - removed[unsafe_offset=s]) + added[
                unsafe_offset=s
            ]
            s += 1

    strut_parallelize(filter_block, workers)


def build_elem_free_pool(elem_dof_pool: List[Int], free_index: List[Int]) -> List[Int]:
    """Element DOF pool mapped to reduced equations (-1 when not free)."""
    var out: List[Int] = []
    out.resize(len(elem_dof_pool), -1)
    for i in range(len(elem_dof_pool)):
        var dof = elem_dof_pool[i]
        if dof >= 0 and dof < len(free_index):
            out[i] = free_index[dof]
    return out^
