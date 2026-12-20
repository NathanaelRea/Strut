"""Sparse matrix set shared by the transient drivers.

`TransientSparseMatrices` owns the reduced `SparsePattern` and every value
array a Newmark driver needs; each array is a flat `List[Float64]` indexed by
pattern slot (see `solver.sparse_pattern` for the CSR layout and the
lower-triangular CSC view used by symmetric factorizations).

The Rayleigh damping matrix C is never stored. Its value at slot `s` is formed
on the fly from the arrays exactly as the dense drivers formed `C_ff[i][j]`:

    C = alphaM * M_rayleigh
      + betaK     * (k_damp      if use_k_damp      else k_tangent)
      + betaKInit * (k_init_damp if use_k_init_damp else k_init)
      + betaKComm * (k_comm_damp if use_k_comm_damp else k_comm)
      + c_zero_length

and the effective Newmark matrix is

    K_eff = k_tangent (+ k_zero_length_damp) (+ a1 * C) + a0 * mass.

Most slots of `mass` and `mass_rayleigh` hold +0.0. `prepare_sparse_mass` lists
the others, so the residual and K_eff skip both arrays: a listed slot uses its
stored values, and every other slot uses the same products formed with +0.0.
"""

from tuning.sparse import SPARSE_LOAD_MIN_VALUES, TRANSIENT_NNZ_PER_WORKER
from std.collections import Array, List
from std.sys import simd_width_of
from std.memory import bitcast
from elements.shell4 import SHELL4_MATRIX_SIZE

from solver.run_case.analysis.penalty import PenaltyConstraints
from solver.run_case.analysis.ssp_quad_up_rayleigh import SSPQuadUPRayleigh
from solver.run_case.analysis.support_motion import SupportKinematics
from std.os import abort

from solver.profile import RuntimeProfileMetrics
from solver.sparse_ldlt import LDLTFirstRHSRequest
from solver.run_case.linear_solver_backend import (
    EFFECTIVE_SLOT_LIMIT,
    HASH_WIDTH,
    LinearSolverBackend,
    can_load_sparse_symmetric_pattern,
    factorize_formed_sparse_symmetric_pattern,
    pack_effective_source,
    factorize_pattern_now,
    hash_add,
    hash_lanes_add,
    hash_lanes_finish,
    hash_lanes_start,
    reuse_hashing,
    try_factorize_pattern_hashed,
)
from solver.huge_pages import advise_huge_pages, resize_huge
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.parallel import bulk_begin, bulk_workers, strut_parallelize, unsafe_untrack
from solver.threads import element_worker_count
from solver.sparse_pattern import SparseAssembler, SparsePattern
from elements.shell_mass import ShellMass


@always_inline
def _load_slots[width: Int](values: List[Float64], slot: Int) -> SIMD[DType.float64, width]:
    comptime if width == 1:
        return values[slot]
    else:
        return values.unsafe_ptr().unsafe_load[width=width](slot)


@always_inline
def _not_plus_zero(value: Float64) -> Bool:
    """True unless `value` is +0.0. A -0.0 or a NaN counts as a value."""
    return bitcast[DType.uint64](value) != 0


def _all_finite(values: List[Float64], count: Int) -> Bool:
    # x - x is +0.0 for a finite x and NaN otherwise.
    var spread = 0.0
    for i in range(count):
        spread += values[i] - values[i]
    return spread == 0.0


struct TransientSparseMatrices(Movable):
    var pattern: SparsePattern
    # Assembly target: the current (MPC-reduced) tangent of the latest assembly.
    var assembler: SparseAssembler
    # Tangent used for K_eff (frozen per algorithm mode) and its link-filtered
    # Rayleigh variant.
    var k_tangent: List[Float64]
    var k_damp: List[Float64]
    var k_current_damp: List[Float64]
    var k_init: List[Float64]
    var asd_t3_initial_tangents: List[Array[Float64, 18 * 18]]
    var asd_initial_tangents: List[Array[Float64, SHELL4_MATRIX_SIZE]]
    var k_init_damp: List[Float64]
    var k_comm: List[Float64]
    var k_comm_damp: List[Float64]
    var mass: List[Float64]
    var inertia_mass_correction: List[Float64]
    var mass_rayleigh: List[Float64]
    var updating_shell_masses: List[ShellMass]
    var c_matrix_link_tangent: List[Float64]
    var m_matrix_link_tangent: List[Float64]
    var c_zero_length: List[Float64]
    var c_boundary: List[Float64]
    var support_c_boundary: List[Float64]
    var c_coupled: List[Float64]
    var lysmer_tangent_damping: List[Float64]
    var lysmer_stiffness: List[Float64]
    var support_lysmer_stiffness: List[Float64]
    var ssp_quad_up_rayleigh: SSPQuadUPRayleigh
    var penalty: PenaltyConstraints
    var supports: SupportKinematics
    var support_k_current: List[Float64]
    var support_k_init: List[Float64]
    var support_k_comm: List[Float64]
    var support_c_material: List[Float64]
    var support_mass: List[Float64]
    var support_inertia_correction: List[Float64]
    var support_mass_rayleigh: List[Float64]
    var regional_damping: List[Float64]
    var has_trial_element_rayleigh: Bool
    var has_committed_element_rayleigh: Bool
    var element_rayleigh: List[Tuple[Int, SIMD[DType.float64, 4]]]
    var element_rayleigh_fixed: List[Float64]
    var element_rayleigh_support_fixed: List[Float64]
    var element_rayleigh_trial: List[Float64]
    var element_rayleigh_support_trial: List[Float64]
    var element_rayleigh_committed: List[Float64]
    var element_rayleigh_support_committed: List[Float64]
    var modal_damping_matrix: Bool
    var modal_damping: List[Float64]
    var c_trial_material: List[Float64]
    var c_pile_toe_tangent: List[Float64]
    var k_zero_length_damp: List[Float64]
    var k_link_all: List[Float64]
    # True when the previous committed-link filter cleared every written slot.
    var link_all_clean: Bool
    var k_link_rayleigh: List[Float64]
    # C, formed once by `freeze_damping` for analyses whose matrices stay fixed.
    var frozen_damping: List[Float64]
    # Scratch. `factorize_effective` may swap it with the backend's copy of
    # the last factored matrix, so it is formed again before every use.
    var source_ordered_elements: List[Int]
    var force_beam_committed_tangent: List[Float64]
    var local_quad_newmark: Bool
    var local_quad_full_rates: Bool
    var local_standard_quad_up: Bool
    var local_quad_excitation: List[Tuple[Int, Float64]]
    var local_quad_dashpots: List[Tuple[Int, Int, Float64]]
    var local_quad_nodal_mass: List[Float64]
    var local_quad_equations: List[Int]
    var k_effective: List[Float64]
    # M a from the last `newmark_residual`, for integrators that reweight it.
    var inertia_force: List[Float64]
    # Damping definition.
    var alpha_m: Float64
    var beta_k: Float64
    var beta_k_init: Float64
    var beta_k_comm: Float64
    var use_k_damp: Bool
    var use_current_k_damp: Bool
    var use_k_init_damp: Bool
    var use_k_comm_damp: Bool
    var has_c_zero_length: Bool
    var has_effective_damping: Bool
    var nodal_inertia_only: Bool
    # Slots whose mass or Rayleigh mass is not +0.0, in slot order, from
    # `prepare_sparse_mass`. `mass_row_start` splits the CSR part by row; the
    # other three lists hold each listed slot's column and two values.
    var sparse_mass: Bool
    var sparse_mass_lists_rayleigh: Bool
    var mass_slots: List[Int]
    var mass_row_start: List[Int]
    var mass_entry_col: List[Int]
    var mass_entry_value: List[Float64]
    var mass_entry_rayleigh: List[Float64]
    var compact_columns: List[UInt32]
    # One lower CSR slot per CSC entry. The high bits indicate listed mass
    # at that lower slot and at the matching upper slot.
    var effective_source: List[UInt32]
    # 0.0 the compiler cannot fold, so a product with it is formed at run time
    # exactly as the product with a stored +0.0 is.
    var plus_zero: Float64

    @inline(.never)
    def __deinit__(deinit self):
        # Share matrix cleanup across the transient drivers' error paths.
        pass

    def __init__(out self, var pattern: SparsePattern, var assembler: SparseAssembler):
        self.pattern = pattern^
        self.assembler = assembler^
        self.k_tangent = []
        self.k_damp = []
        self.k_current_damp = []
        self.k_init = []
        self.asd_initial_tangents = []
        self.asd_t3_initial_tangents = []
        self.k_init_damp = []
        self.k_comm = []
        self.k_comm_damp = []
        self.mass = []
        self.inertia_mass_correction = []
        self.mass_rayleigh = []
        self.updating_shell_masses = []
        self.c_matrix_link_tangent = []
        self.m_matrix_link_tangent = []
        self.c_zero_length = []
        self.c_boundary = []
        self.support_c_boundary = []
        self.c_coupled = []
        self.lysmer_tangent_damping = []
        self.lysmer_stiffness = []
        self.support_lysmer_stiffness = []
        self.ssp_quad_up_rayleigh = SSPQuadUPRayleigh()
        self.penalty = PenaltyConstraints()
        self.supports = SupportKinematics([], [], [], 0, [])
        self.support_k_current = []
        self.support_k_init = []
        self.support_k_comm = []
        self.support_c_material = []
        self.support_mass = []
        self.support_inertia_correction = []
        self.support_mass_rayleigh = []
        self.regional_damping = []
        self.has_trial_element_rayleigh = False
        self.has_committed_element_rayleigh = False
        self.element_rayleigh = []
        self.element_rayleigh_fixed = []
        self.element_rayleigh_support_fixed = []
        self.element_rayleigh_trial = []
        self.element_rayleigh_support_trial = []
        self.element_rayleigh_committed = []
        self.element_rayleigh_support_committed = []
        self.modal_damping_matrix = True
        self.modal_damping = []
        self.c_trial_material = []
        self.c_pile_toe_tangent = []
        self.k_zero_length_damp = []
        self.k_link_all = []
        self.link_all_clean = False
        self.k_link_rayleigh = []
        self.frozen_damping = []
        self.source_ordered_elements = []
        self.force_beam_committed_tangent = []
        self.local_quad_newmark = False
        self.local_quad_full_rates = False
        self.local_standard_quad_up = False
        self.local_quad_excitation = []
        self.local_quad_dashpots = []
        self.local_quad_nodal_mass = []
        self.local_quad_equations = []
        self.k_effective = []
        self.inertia_force = []
        self.alpha_m = 0.0
        self.beta_k = 0.0
        self.beta_k_init = 0.0
        self.beta_k_comm = 0.0
        self.use_k_damp = False
        self.use_current_k_damp = False
        self.use_k_init_damp = False
        self.use_k_comm_damp = False
        self.has_c_zero_length = False
        self.has_effective_damping = False
        self.nodal_inertia_only = False
        self.sparse_mass = False
        self.sparse_mass_lists_rayleigh = False
        self.mass_slots = []
        self.mass_row_start = []
        self.mass_entry_col = []
        self.mass_entry_value = []
        self.mass_entry_rayleigh = []
        self.compact_columns = []
        self.effective_source = []
        self.plus_zero = 0.0
        self.inertia_force.resize(self.pattern.n, 0.0)

    def prepare_sparse_mass(mut self):
        """List the slots whose mass or Rayleigh mass is not +0.0.

        Call it once `mass` and `mass_rayleigh` are final. It leaves the sparse
        path off when the masses change during the analysis, or when more
        than a quarter of the slots would be listed."""
        self.sparse_mass = False
        self.mass_slots.clear()
        self.mass_row_start.clear()
        self.mass_entry_col.clear()
        self.mass_entry_value.clear()
        self.mass_entry_rayleigh.clear()
        self.compact_columns.clear()
        self.effective_source.clear()
        var count = len(self.mass)
        var has_rayleigh = len(self.mass_rayleigh) == count
        if (
            count != self.pattern.value_count()
            or len(self.updating_shell_masses) > 0
            or not (has_rayleigh or len(self.mass_rayleigh) == 0)
        ):
            return
        var n = self.pattern.n
        var limit = count // 4
        self.mass_row_start.resize(n + 1, 0)
        for i in range(n):
            self.mass_row_start[i] = len(self.mass_slots)
            for s in range(self.pattern.row_start[i], self.pattern.row_start[i + 1]):
                var rayleigh = self.mass_rayleigh[s] if has_rayleigh else 0.0
                if _not_plus_zero(self.mass[s]) or _not_plus_zero(rayleigh):
                    self.mass_slots.append(s)
                    self.mass_entry_col.append(self.pattern.col_index[s])
                    self.mass_entry_value.append(self.mass[s])
                    self.mass_entry_rayleigh.append(rayleigh)
            if len(self.mass_slots) > limit:
                break
        self.mass_row_start[n] = len(self.mass_slots)
        # Slots past the CSR rows belong to no row, so only K_eff reads them.
        for s in range(self.pattern.nnz(), count):
            var rayleigh = self.mass_rayleigh[s] if has_rayleigh else 0.0
            if _not_plus_zero(self.mass[s]) or _not_plus_zero(rayleigh):
                self.mass_slots.append(s)
        if len(self.mass_slots) > limit:
            self.mass_slots.clear()
            self.mass_row_start.clear()
            self.mass_entry_col.clear()
            self.mass_entry_value.clear()
            self.mass_entry_rayleigh.clear()
            return
        self.sparse_mass = True
        self.sparse_mass_lists_rayleigh = has_rayleigh
        # Only the committed-stiffness kernels use a second, narrower copy of the columns.
        if (
            self._committed_rayleigh_only()
            and self.pattern.nnz() >= SPARSE_LOAD_MIN_VALUES
            and self.pattern.n < (1 << 32)
        ):
            self.compact_columns = List[UInt32](capacity=self.pattern.nnz())
            advise_huge_pages(self.compact_columns)
            for col in self.pattern.col_index:
                self.compact_columns.append(UInt32(col))

    @always_inline
    def _committed_rayleigh_only(self) -> Bool:
        return (
            self.has_effective_damping
            and self.beta_k_comm != 0.0
            and (len(self.k_comm_damp) if self.use_k_comm_damp else len(self.k_comm)) == self.nnz()
            and self.beta_k == 0.0
            and self.beta_k_init == 0.0
            and not self.has_c_zero_length
            and len(self.c_boundary) == 0
            and len(self.c_coupled) == 0
            and len(self.lysmer_stiffness) == 0
            and len(self.ssp_quad_up_rayleigh.values) == 0
            and len(self.regional_damping) == 0
            and len(self.element_rayleigh_fixed) == 0
            and len(self.modal_damping) == 0
        )

    @always_inline
    def _sparse_mass_usable(self) -> Bool:
        return (
            self.sparse_mass
            and len(self.updating_shell_masses) == 0
            and len(self.mass) == self.pattern.value_count()
            and (
                self.alpha_m == 0.0
                or (self.sparse_mass_lists_rayleigh and len(self.mass_rayleigh) == len(self.mass))
            )
        )

    @always_inline
    def _rayleigh_mass_term(self, mass: Float64) -> Float64:
        """The mass-proportional term that starts C, for one Rayleigh mass."""
        if self.alpha_m != 0.0:
            return self.alpha_m * mass
        return 0.0

    def _first_mass_slot(self, slot: Int) -> Int:
        """Index of the first listed slot at or after `slot`."""
        var low = 0
        var high = len(self.mass_slots)
        while low < high:
            var middle = (low + high) // 2
            if self.mass_slots[middle] < slot:
                low = middle + 1
            else:
                high = middle
        return low

    @always_inline
    def nnz(self) -> Int:
        return self.pattern.value_count()

    @always_inline
    def damping_value(
        self, s: Int, use_trial_stiffness: Bool = False, include_modal: Bool = True
    ) -> Float64:
        return self._damping_slots[1](s, use_trial_stiffness, include_modal)

    @always_inline
    def _damping_slots[
        width: Int
    ](self, s: Int, use_trial_stiffness: Bool, include_modal: Bool) -> SIMD[DType.float64, width]:
        var c = SIMD[DType.float64, width](0.0)
        if self.alpha_m != 0.0:
            c = self.alpha_m * _load_slots[width](self.mass_rayleigh, s)
        return self._damping_after_mass[width](c, s, use_trial_stiffness, include_modal)

    @always_inline
    def _damping_after_mass[
        width: Int
    ](
        self,
        mass_term: SIMD[DType.float64, width],
        s: Int,
        use_trial_stiffness: Bool,
        include_modal: Bool,
    ) -> SIMD[DType.float64, width]:
        """C at slot `s`, given its mass-proportional term."""
        var c = mass_term
        if self.beta_k != 0.0:
            if use_trial_stiffness and self.use_current_k_damp:
                c += self.beta_k * _load_slots[width](self.k_current_damp, s)
            elif self.use_k_damp:
                c += self.beta_k * _load_slots[width](self.k_damp, s)
            else:
                c += self.beta_k * _load_slots[width](self.k_tangent, s)
        if self.beta_k_init != 0.0:
            if self.use_k_init_damp:
                c += self.beta_k_init * _load_slots[width](self.k_init_damp, s)
            else:
                c += self.beta_k_init * _load_slots[width](self.k_init, s)
        if self.beta_k_comm != 0.0:
            if self.use_k_comm_damp:
                c += self.beta_k_comm * _load_slots[width](self.k_comm_damp, s)
            else:
                c += self.beta_k_comm * _load_slots[width](self.k_comm, s)
        if self.has_c_zero_length:
            c += _load_slots[width](self.c_zero_length, s)
        if len(self.c_boundary) > 0:
            c += _load_slots[width](self.c_boundary, s)
        if len(self.c_coupled) > 0:
            c += _load_slots[width](self.c_coupled, s)
        if len(self.lysmer_stiffness) > 0:
            c -= (self.beta_k + self.beta_k_init + self.beta_k_comm) * _load_slots[width](
                self.lysmer_stiffness, s
            )
        if len(self.ssp_quad_up_rayleigh.values) > 0:
            c += _load_slots[width](self.ssp_quad_up_rayleigh.values, s)
        if len(self.regional_damping) > 0:
            c += _load_slots[width](self.regional_damping, s)
        if len(self.element_rayleigh_fixed) > 0:
            c += _load_slots[width](self.element_rayleigh_fixed, s)
            c += _load_slots[width](self.element_rayleigh_trial, s)
            c += _load_slots[width](self.element_rayleigh_committed, s)
        if include_modal and len(self.modal_damping) > 0:
            c += _load_slots[width](self.modal_damping, s)
        return c

    def newmark_residual(
        mut self,
        P_ext: List[Float64],
        F_int: List[Float64],
        free: List[Int],
        F_damper: List[Float64],
        v: List[Float64],
        a: List[Float64],
        mut residual: List[Float64],
    ):
        var n = self.pattern.n
        if self.nodal_inertia_only:
            # Node::getUnbalancedLoadIncInertia adds mass-proportional
            # damping to the nodal load before it reaches the global RHS.
            for i in range(n):
                var mass = self.mass[self.pattern.diag_slot[i]]
                var inertia = mass * a[i]
                self.inertia_force[i] = inertia
                var nodal = P_ext[i] - inertia
                nodal -= mass * (self.alpha_m * v[i])
                residual[i] = nodal - (F_int[free[i]] + F_damper[i])
            return
        var threads = 0
        var workers = element_worker_count(n, self.pattern.nnz(), TRANSIENT_NNZ_PER_WORKER, threads)
        var out_ptr = unsafe_untrack(residual.unsafe_ptr())
        var inertia_ptr = unsafe_untrack(self.inertia_force.unsafe_ptr())
        # A skipped slot adds mass * a = ±0.0 to a sum that is never -0.0, so
        # skipping it changes nothing while every acceleration is finite.
        var sparse = self._sparse_mass_usable() and _all_finite(a, n)
        if sparse and len(self.compact_columns) != 0 and self._committed_rayleigh_only():
            self._newmark_residual_committed(P_ext, F_int, free, F_damper, v, a, residual, workers)
            return

        def assemble(worker: Int) {imm}:
            var has_damping = self.has_effective_damping
            var has_correction = len(self.inertia_mass_correction) > 0
            var unlisted_mass_term = self._rayleigh_mass_term(self.plus_zero)
            for i in range(n * worker // workers, n * (worker + 1) // workers):
                var damping = 0.0
                var inertia = 0.0
                var begin = self.pattern.row_start[i]
                var end = self.pattern.row_start[i + 1]
                if sparse:
                    var first = self.mass_row_start[i]
                    var last = self.mass_row_start[i + 1]
                    if has_damping:
                        var entry = first
                        var listed = self.mass_slots[entry] if entry < last else end
                        for s in range(begin, end):
                            var mass_term = unlisted_mass_term
                            if s == listed:
                                mass_term = self._rayleigh_mass_term(
                                    self.mass_entry_rayleigh[entry]
                                )
                                entry += 1
                                listed = self.mass_slots[entry] if entry < last else end
                            damping += (
                                self._damping_after_mass[1](mass_term, s, True, True)
                                * v[self.pattern.col_index[s]]
                            )
                    for entry in range(first, last):
                        inertia += self.mass_entry_value[entry] * a[self.mass_entry_col[entry]]
                else:
                    for s in range(begin, end):
                        var col = self.pattern.col_index[s]
                        if has_damping:
                            damping += self.damping_value(s, True) * v[col]
                        inertia += self.mass[s] * a[col]
                # Corrections follow every main mass contribution to this row.
                if has_correction:
                    for s in range(begin, end):
                        inertia += self.inertia_mass_correction[s] * a[self.pattern.col_index[s]]
                inertia_ptr[unsafe_offset=i] = inertia
                out_ptr[unsafe_offset=i] = (
                    P_ext[i] - F_int[free[i]] - F_damper[i] - damping - inertia
                )

        strut_parallelize(assemble, workers)

    def _newmark_residual_committed(
        mut self,
        P_ext: List[Float64],
        F_int: List[Float64],
        free: List[Int],
        F_damper: List[Float64],
        v: List[Float64],
        a: List[Float64],
        mut residual: List[Float64],
        workers: Int,
    ):
        var n = self.pattern.n
        var out_ptr = unsafe_untrack(residual.unsafe_ptr())
        var inertia_ptr = unsafe_untrack(self.inertia_force.unsafe_ptr())
        var row_start = unsafe_untrack(self.pattern.row_start.unsafe_ptr())
        var columns = unsafe_untrack(self.compact_columns.unsafe_ptr())
        var velocity = unsafe_untrack(v.unsafe_ptr())
        var stiffness = unsafe_untrack(
            self.k_comm_damp.unsafe_ptr() if self.use_k_comm_damp else self.k_comm.unsafe_ptr()
        )
        var beta = self.beta_k_comm
        var unlisted_mass = self._rayleigh_mass_term(self.plus_zero)
        var has_correction = len(self.inertia_mass_correction) != 0

        def assemble(worker: Int) {imm}:
            for i in range(n * worker // workers, n * (worker + 1) // workers):
                var s = row_start[unsafe_offset=i]
                var end = row_start[unsafe_offset=i + 1]
                var damping = 0.0
                var inertia = 0.0
                for entry in range(self.mass_row_start[i], self.mass_row_start[i + 1]):
                    var listed = self.mass_slots[entry]
                    while s < listed:
                        var c = unlisted_mass + beta * stiffness[unsafe_offset=s]
                        damping += c * velocity[unsafe_offset=Int(columns[unsafe_offset=s])]
                        s += 1
                    var col = self.mass_entry_col[entry]
                    var c = (
                        self._rayleigh_mass_term(self.mass_entry_rayleigh[entry])
                        + beta * stiffness[unsafe_offset=s]
                    )
                    damping += c * velocity[unsafe_offset=col]
                    inertia += self.mass_entry_value[entry] * a[col]
                    s += 1
                while s < end:
                    var c = unlisted_mass + beta * stiffness[unsafe_offset=s]
                    damping += c * velocity[unsafe_offset=Int(columns[unsafe_offset=s])]
                    s += 1
                if has_correction:
                    for slot in range(row_start[unsafe_offset=i], end):
                        inertia += (
                            self.inertia_mass_correction[slot] * a[Int(columns[unsafe_offset=slot])]
                        )
                inertia_ptr[unsafe_offset=i] = inertia
                out_ptr[unsafe_offset=i] = (
                    P_ext[i] - F_int[free[i]] - F_damper[i] - damping - inertia
                )

        strut_parallelize(assemble, workers)

    def freeze_damping(mut self):
        """Form C slot-wise once, for `newmark_residual_frozen`."""
        var nnz = self.pattern.value_count()
        resize_huge(self.frozen_damping, nnz, 0.0)
        for s in range(nnz):
            self.frozen_damping[s] = self.damping_value(
                s, True
            ) if self.has_effective_damping else 0.0

    def newmark_residual_frozen(
        self,
        free: List[Int],
        F_ext: List[Float64],
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
        mut residual: List[Float64],
    ):
        """residual = F_ext[free] - K u - C v - M a in one pass over the pattern.

        C comes from `freeze_damping` instead of being rebuilt per slot.
        """
        for i in range(self.pattern.n):
            var resisting = 0.0
            var damping = 0.0
            var inertia = 0.0
            for s in range(self.pattern.row_start[i], self.pattern.row_start[i + 1]):
                var col = self.pattern.col_index[s]
                resisting += self.k_tangent[s] * u[col]
                damping += self.frozen_damping[s] * v[col]
                inertia += self.mass[s] * a[col]
            residual[i] = F_ext[free[i]] - resisting - damping - inertia

    def subtract_stiffness_force(
        self,
        displacement: List[Float64],
        scale: Float64,
        mut residual: List[Float64],
    ):
        for i in range(self.pattern.n):
            var force = 0.0
            for s in range(self.pattern.row_start[i], self.pattern.row_start[i + 1]):
                force += self.k_tangent[s] * displacement[self.pattern.col_index[s]]
            residual[i] -= scale * force

    @always_inline
    def effective_value(
        self,
        s: Int,
        mass_scale: Float64,
        damping_scale: Float64,
        include_zero_length_damp: Bool,
        stiffness_scale: Float64,
    ) -> Float64:
        return self._effective_slots[1](
            s, mass_scale, damping_scale, include_zero_length_damp, stiffness_scale
        )

    @always_inline
    def _effective_slots[
        width: Int
    ](
        self,
        s: Int,
        mass_scale: Float64,
        damping_scale: Float64,
        include_zero_length_damp: Bool,
        stiffness_scale: Float64,
    ) -> SIMD[DType.float64, width]:
        var rayleigh_term = SIMD[DType.float64, width](0.0)
        if self.has_effective_damping and self.alpha_m != 0.0:
            rayleigh_term = self.alpha_m * _load_slots[width](self.mass_rayleigh, s)
        return self._effective_after_mass[width](
            s,
            rayleigh_term,
            mass_scale * _load_slots[width](self.mass, s),
            mass_scale,
            damping_scale,
            include_zero_length_damp,
            stiffness_scale,
        )

    @always_inline
    def _effective_after_mass[
        width: Int
    ](
        self,
        s: Int,
        rayleigh_term: SIMD[DType.float64, width],
        mass_term: SIMD[DType.float64, width],
        mass_scale: Float64,
        damping_scale: Float64,
        include_zero_length_damp: Bool,
        stiffness_scale: Float64,
    ) -> SIMD[DType.float64, width]:
        """K_eff at slot `s`, given `alphaM * mass_rayleigh` and
        `mass_scale * mass` there."""
        var value = stiffness_scale * _load_slots[width](self.k_tangent, s)
        if include_zero_length_damp:
            value += stiffness_scale * _load_slots[width](self.k_zero_length_damp, s)
        if self.has_effective_damping:
            value += damping_scale * self._damping_after_mass[width](
                rayleigh_term, s, False, self.modal_damping_matrix
            )
        if damping_scale != 0.0 and len(self.c_trial_material) != 0:
            value += damping_scale * _load_slots[width](self.c_trial_material, s)
        if len(self.lysmer_tangent_damping) > 0:
            value += damping_scale * _load_slots[width](self.lysmer_tangent_damping, s)
        # PileToe3D inherits getDamp() but excludes it from its resisting force.
        if len(self.c_pile_toe_tangent) > 0:
            value += damping_scale * _load_slots[width](self.c_pile_toe_tangent, s)
        if len(self.m_matrix_link_tangent) != 0:
            value += mass_scale * _load_slots[width](self.m_matrix_link_tangent, s)
            value += damping_scale * _load_slots[width](self.c_matrix_link_tangent, s)
        value += mass_term
        if len(self.penalty.stiffness) > 0:
            value += _load_slots[width](self.penalty.stiffness, s)
        return value

    def prepare_pile_toe_damping(
        mut self,
        surface: SurfaceAssemblyCache,
        free_pool: List[Int],
        dof_offsets: List[Int],
        beta_sum: Float64,
    ):
        if len(surface.pile_toe_elements) == 0 or beta_sum == 0.0:
            return
        var support = self.assembler.support_values.copy()
        resize_huge(self.c_pile_toe_tangent, self.nnz(), 0.0)
        swap(self.assembler.values, self.c_pile_toe_tangent)
        for e in surface.pile_toe_elements:
            self.assembler.add_element_matrix_flat(
                e,
                free_pool,
                dof_offsets[e],
                6,
                surface.penalty_matrices[surface.penalty_matrix_index[e]],
            )
        swap(self.assembler.values, self.c_pile_toe_tangent)
        swap(self.assembler.support_values, support)
        for i in range(len(self.c_pile_toe_tangent)):
            self.c_pile_toe_tangent[i] *= beta_sum

    def factorize_effective(
        mut self,
        mut backend: LinearSolverBackend,
        a0: Float64,
        a1: Float64,
        include_zero_length_damp: Bool,
        mut metrics: RuntimeProfileMetrics,
        stiffness_scale: Float64 = 1.0,
        first_rhs: LDLTFirstRHSRequest = None,
    ) -> Bool:
        """Form K_eff and factor it. The backend keeps its factors, and skips
        the load, when they were made from a K_eff with the same bits. While
        the backend pauses hashing after misses, K_eff is formed without it."""
        if not reuse_hashing(backend):
            if (
                can_load_sparse_symmetric_pattern(backend, self.pattern, self.nnz())
                and self.nnz() < EFFECTIVE_SLOT_LIMIT
                and len(self.compact_columns) != 0
                and len(self.k_tangent) == self.nnz()
                and self._sparse_mass_usable()
                and self._committed_rayleigh_only()
                and not include_zero_length_damp
                and len(self.c_trial_material) == 0
                and len(self.lysmer_tangent_damping) == 0
                and len(self.c_pile_toe_tangent) == 0
                and len(self.m_matrix_link_tangent) == 0
                and len(self.penalty.stiffness) == 0
            ):
                return self._factorize_effective_committed(
                    backend, a0, a1, stiffness_scale, metrics, first_rhs
                )
            self.form_effective(a0, a1, include_zero_length_damp, stiffness_scale)
            return factorize_pattern_now(
                backend, self.pattern, self.k_effective, metrics, first_rhs
            )
        var hash = self.form_effective_hashed(a0, a1, include_zero_length_damp, stiffness_scale)
        return try_factorize_pattern_hashed(
            backend, self.pattern, self.k_effective, hash, metrics, first_rhs
        )

    def _factorize_effective_committed(
        mut self,
        mut backend: LinearSolverBackend,
        a0: Float64,
        a1: Float64,
        stiffness_scale: Float64,
        mut metrics: RuntimeProfileMetrics,
        first_rhs: LDLTFirstRHSRequest = None,
    ) -> Bool:
        if len(self.effective_source) == 0:
            var listed = List[Bool](length=self.nnz(), fill=False)
            for s in self.mass_slots:
                listed[s] = True
            self.effective_source = List[UInt32](capacity=len(backend.sparse_values))
            advise_huge_pages(self.effective_source)
            for i in range(self.pattern.n):
                for s in range(self.pattern.diag_slot[i], self.pattern.row_start[i + 1]):
                    var lower = backend.pattern_transpose[s]
                    self.effective_source.append(
                        pack_effective_source(lower, listed[lower], listed[s])
                    )

        var tangent = unsafe_untrack(self.k_tangent.unsafe_ptr())
        var committed = unsafe_untrack(
            self.k_comm_damp.unsafe_ptr() if self.use_k_comm_damp else self.k_comm.unsafe_ptr()
        )
        var mass = unsafe_untrack(self.mass.unsafe_ptr())
        var rayleigh = unsafe_untrack(self.mass_rayleigh.unsafe_ptr())
        var alpha = self.alpha_m
        var beta = self.beta_k_comm
        var unlisted_rayleigh = self._rayleigh_mass_term(self.plus_zero)
        var unlisted_mass = a0 * self.plus_zero

        @always_inline
        def form_effective(s: Int, listed: Bool) {imm} -> Float64:
            var rayleigh_term = unlisted_rayleigh
            var mass_term = unlisted_mass
            if listed:
                if alpha != 0.0:
                    rayleigh_term = alpha * rayleigh[unsafe_offset=s]
                mass_term = a0 * mass[unsafe_offset=s]
            var value = stiffness_scale * tangent[unsafe_offset=s]
            var c = rayleigh_term + beta * committed[unsafe_offset=s]
            value += a1 * c
            value += mass_term
            return value

        return factorize_formed_sparse_symmetric_pattern(
            backend,
            self.pattern,
            self.effective_source,
            form_effective,
            metrics,
            first_rhs,
        )

    def factorize_assembled_effective(
        mut self,
        mut backend: LinearSolverBackend,
        a0: Float64,
        a1: Float64,
        include_zero_length_damp: Bool,
        mut metrics: RuntimeProfileMetrics,
        stiffness_scale: Float64,
        first_rhs: LDLTFirstRHSRequest = None,
    ) -> Bool:
        """Factor with the freshly assembled tangent, then restore both buffers."""
        swap(self.k_tangent, self.assembler.values)
        var success = self.factorize_effective(
            backend, a0, a1, include_zero_length_damp, metrics, stiffness_scale, first_rhs
        )
        swap(self.k_tangent, self.assembler.values)
        return success

    def form_effective(
        mut self,
        a0: Float64,
        a1: Float64,
        include_zero_length_damp: Bool,
        stiffness_scale: Float64 = 1.0,
    ):
        """Form K_eff slot-wise into `k_effective`, on blocks of slots for
        large models. Each slot is formed on its own, so neither the blocks
        nor the SIMD width change it. With `prepare_sparse_mass`, every slot
        is first formed with +0.0 for both masses, without reading them, and
        the listed slots are then formed again from their stored values."""
        var nnz = self.pattern.value_count()
        if len(self.k_effective) != nnz:
            resize_huge(self.k_effective, nnz, 0.0)
        if len(self.k_tangent) != nnz or len(self.mass) != nnz:
            abort("transient sparse matrices not initialized")
        comptime width = simd_width_of[DType.float64]()
        var effective = unsafe_untrack(self.k_effective.unsafe_ptr())
        var workers = bulk_workers(nnz)
        var sparse = self._sparse_mass_usable()
        var unlisted_rayleigh_term = self._rayleigh_mass_term(self.plus_zero)
        var unlisted_mass_term = a0 * self.plus_zero

        def form(worker: Int) {imm}:
            var s = bulk_begin(nnz, worker, workers, width)
            var end = bulk_begin(nnz, worker + 1, workers, width)
            if sparse:
                var entry = self._first_mass_slot(s)
                while s + width <= end:
                    effective.unsafe_store(
                        s,
                        self._effective_after_mass[width](
                            s,
                            SIMD[DType.float64, width](unlisted_rayleigh_term),
                            SIMD[DType.float64, width](unlisted_mass_term),
                            a0,
                            a1,
                            include_zero_length_damp,
                            stiffness_scale,
                        ),
                    )
                    s += width
                while s < end:
                    effective.unsafe_store(
                        s,
                        self._effective_after_mass[1](
                            s,
                            unlisted_rayleigh_term,
                            unlisted_mass_term,
                            a0,
                            a1,
                            include_zero_length_damp,
                            stiffness_scale,
                        ),
                    )
                    s += 1
                while entry < len(self.mass_slots) and self.mass_slots[entry] < end:
                    var slot = self.mass_slots[entry]
                    effective.unsafe_store(
                        slot,
                        self._effective_slots[1](
                            slot, a0, a1, include_zero_length_damp, stiffness_scale
                        ),
                    )
                    entry += 1
                return
            while s + width <= end:
                effective.unsafe_store(
                    s,
                    self._effective_slots[width](
                        s, a0, a1, include_zero_length_damp, stiffness_scale
                    ),
                )
                s += width
            while s < end:
                effective.unsafe_store(
                    s,
                    self._effective_slots[1](s, a0, a1, include_zero_length_damp, stiffness_scale),
                )
                s += 1

        strut_parallelize(form, workers)

    def form_effective_hashed(
        mut self,
        a0: Float64,
        a1: Float64,
        include_zero_length_damp: Bool,
        stiffness_scale: Float64 = 1.0,
    ) -> UInt64:
        """`form_effective` that also returns the `hash_values` hash of K_eff,
        folded into the same pass."""
        var nnz = self.pattern.value_count()
        if len(self.k_effective) != nnz:
            resize_huge(self.k_effective, nnz, 0.0)
        if len(self.k_tangent) != nnz or len(self.mass) != nnz:
            abort("transient sparse matrices not initialized")
        var effective = self.k_effective.unsafe_ptr()
        # Each slot is formed on its own, so the SIMD width does not change it.
        var lanes = hash_lanes_start()
        var s = 0
        while s + HASH_WIDTH <= nnz:
            var value = self._effective_slots[HASH_WIDTH](
                s, a0, a1, include_zero_length_damp, stiffness_scale
            )
            effective.unsafe_store(s, value)
            lanes = hash_lanes_add(lanes, value)
            s += HASH_WIDTH
        var hash = hash_lanes_finish(lanes, nnz)
        while s < nnz:
            var value = self._effective_slots[1](
                s, a0, a1, include_zero_length_damp, stiffness_scale
            )
            effective.unsafe_store(s, value)
            hash = hash_add(hash, value)
            s += 1
        return hash
