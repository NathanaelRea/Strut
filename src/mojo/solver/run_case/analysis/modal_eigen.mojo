from solver.generalized_eigen import (
    dense_generalized_modes,
    full_gen_lapack_modes,
    has_full_gen_lapack,
    sorted_eigen_indices,
)
from solver.rocking_arpack import has_band_arpack, has_rocking_arpack, solve_rocking_arpack
from solver.reorder import single_rank_equations
from tag_types import AnalysisSystemTag, NumbererTag
from std.collections import Dict
from elements import ForceBeamColumn2dScratch, reset_force_beam_column2d_scratch
from solver.run_case.recorder import RecorderTarget, recorder_filename
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel
from solver.assembly.frame3d_scratch import (
    Frame3dAssemblyScratch,
    reset_frame3d_assembly_scratch,
)
from solver.assembly.frame_mass import add_frame_mass_reduced, add_frame_mass_sparse
from solver.assembly.shell_mass import add_shell_mass_reduced, add_shell_mass_sparse
from std.algorithm import vectorize
from std.collections import List
from std.math import sqrt
from std.os import abort, getenv

from solver.assembly import (
    assemble_global_stiffness_and_internal_native_soa,
    assemble_global_stiffness_typed,
)
from solver.dof import node_dof_index, require_dof_in_range
from solver.eigen import jacobi_symmetric_eigen
from solver.parallel import unsafe_untrack
from solver.profile import AnalysisProfile
from solver.run_case.input_types import RecorderInput
from solver.assembly.context import ActiveElementLoadState, AssemblyScratch
from solver.run_case.session import SessionModes
from solver.run_case.linear_solver_backend import _detect_band_half_width_from_elem_free_map

from solver.run_case.helpers import (
    _append_output,
    _build_reduced_diagonal_matrix_by_mpc,
    _collapse_matrix_by_mpc,
    _enforce_mpc_values,
    _format_values_line,
)
from solver.simd_contiguous import FLOAT64_SIMD_WIDTH
from solver.sparse_eigen import SparseEigenModes, sparse_pattern_eigen
from solver.sparse_pattern import (
    SparsePattern,
    build_elem_free_pool,
    build_reduced_mass_values,
    build_sparse_assembler,
    build_transpose_slots,
    sparse_values_any_nonzero,
)
from tag_types import ElementTypeTag, RecorderTypeTag


# Below this size the dense solver costs milliseconds and its mode-shape
# signs are the ones existing results were captured with.
comptime SPARSE_EIGEN_MIN_DOFS = 64
# A mode this far above the first one has too little of `K^-1 M` left for
# shift-and-invert to resolve its eigenvalue.
comptime _SPARSE_EIGEN_MAX_SPREAD = 1.0e9


def sparse_eigen_applies(n: Int, num_modes: Int) -> Bool:
    """Whether the sparse solver handles `num_modes` modes of an `n`-equation system.

    `STRUT_EIGEN_SOLVER=dense` or `sparse` overrides the size rule.
    """
    var choice = getenv("STRUT_EIGEN_SOLVER")
    if choice == "dense" or num_modes < 1 or 4 * num_modes > n:
        return False
    return choice == "sparse" or n >= SPARSE_EIGEN_MIN_DOFS


def _sparse_assembly_matches_dense(elem_type_tags: List[Int]) -> Bool:
    """Whether the sparse assembly reproduces the dense tangent for every element.

    These are the element types whose two assemblies were compared entry by
    entry. Models with any other type keep the dense assembly.
    """
    for e in range(len(elem_type_tags)):
        var tag = elem_type_tags[e]
        if not (
            tag == ElementTypeTag.ElasticBeamColumn2d
            or tag == ElementTypeTag.ForceBeamColumn2d
            or tag == ElementTypeTag.DispBeamColumn2d
            or tag == ElementTypeTag.ElasticBeamColumn3d
            or tag == ElementTypeTag.ForceBeamColumn3d
            or tag == ElementTypeTag.DispBeamColumn3d
            or tag == ElementTypeTag.Truss
            or tag == ElementTypeTag.ZeroLength
            or tag == ElementTypeTag.FourNodeQuad
            or tag == ElementTypeTag.Shell
        ):
            return False
    return True


def _assemble_sparse_modal_matrices(
    model: AnalysisModel,
    mut domain: AnalysisDomain,
    active_element_loads: ActiveElementLoadState,
    free: List[Int],
    floor_mass: Bool,
    mut pattern: SparsePattern,
    mut stiffness: List[Float64],
    mut mass: List[Float64],
) raises:
    """Assemble the reduced stiffness and mass as values over `pattern`.

    `floor_mass` gives every massless equation the small mass the dense solver
    adds before it factors the mass matrix.
    """
    ref elem_dof_offsets = model.assembly.elem_dof_offsets
    ref elem_dof_pool = model.assembly.elem_dof_pool
    ref shell_cache = domain.assembly.shell_cache
    var total_dofs = model.total_dofs
    var free_count = len(free)
    var free_index: List[Int] = []
    free_index.resize(total_dofs, -1)
    for i in range(free_count):
        free_index[free[i]] = i
    var elem_free_pool = build_elem_free_pool(elem_dof_pool, free_index)
    var no_secondary_mass: List[Float64] = []
    var assembler = build_sparse_assembler(
        elem_dof_offsets,
        elem_dof_pool,
        free_index,
        free_count,
        model.has_transformation_mpc,
        model.mpc_row_offsets,
        model.mpc_dof_pool,
        model.mpc_coeff_pool,
        model.M_total,
        no_secondary_mass,
        pattern,
    )
    mass = build_reduced_mass_values(
        pattern,
        model.M_total,
        free_index,
        model.has_transformation_mpc,
        model.mpc_row_offsets,
        model.mpc_dof_pool,
        model.mpc_coeff_pool,
    )
    shell_cache.continuum.add_consistent_mass(assembler, mass, elem_dof_offsets, elem_free_pool)
    add_shell_mass_sparse(shell_cache.shell.masses, assembler, mass)
    add_frame_mass_sparse(shell_cache.frame_masses, assembler, mass)
    if not sparse_values_any_nonzero(mass):
        raise Error("modal_eigen requires masses on free dofs")

    var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
    var force_beam_column3d_scratch = Frame3dAssemblyScratch()
    reset_force_beam_column2d_scratch(force_beam_column2d_scratch)
    reset_frame3d_assembly_scratch(force_beam_column3d_scratch)
    force_beam_column3d_scratch.main.corotational_states = (
        domain.frame3d_scratch.main.corotational_states.copy()
    )
    # ForceBeamColumn2d::getTangentStiff reads the stored basic tangent.
    force_beam_column2d_scratch.reuse_trial_state = True
    var assembly_scratch = AssemblyScratch()
    var profile = AnalysisProfile()
    var internal_force: List[Float64] = []
    internal_force.resize(total_dofs, 0.0)
    assemble_global_stiffness_and_internal_native_soa[use_cached_frame3d_tangent=True](
        model.assembly,
        domain.assembly,
        profile,
        active_element_loads,
        elem_dof_offsets,
        elem_free_pool,
        model.assembly.frame2d_elem_indices,
        model.assembly.quad_elem_indices,
        1.0,
        domain.u,
        force_beam_column2d_scratch,
        force_beam_column3d_scratch,
        assembly_scratch,
        assembler,
        internal_force,
        record_events=False,
    )
    swap(stiffness, assembler.values)

    if floor_mass:
        var max_mass = 0.0
        for i in range(free_count):
            max_mass = max(max_mass, mass[pattern.diag_slot[i]])
        var mass_floor = max_mass * 1.0e-12
        if mass_floor <= 0.0:
            mass_floor = 1.0e-12
        for i in range(free_count):
            var slot = pattern.diag_slot[i]
            if mass[slot] == 0.0:
                mass[slot] = stiffness[slot] * 1.0e-10
            if mass[slot] <= 0.0:
                mass[slot] = mass_floor


def _sparse_modes(
    model: AnalysisModel,
    mut domain: AnalysisDomain,
    active_element_loads: ActiveElementLoadState,
    num_modes: Int,
    free: List[Int],
    floor_mass: Bool,
) raises -> SparseEigenModes:
    """Solve from sparsely assembled matrices.

    An unsymmetric stiffness returns an unusable result.
    """
    var pattern = SparsePattern()
    var stiffness: List[Float64] = []
    var mass: List[Float64] = []
    _assemble_sparse_modal_matrices(
        model, domain, active_element_loads, free, floor_mass, pattern, stiffness, mass
    )
    return _solve_assembled_sparse_modes(pattern, stiffness, mass, num_modes)


def _solve_assembled_sparse_modes(
    pattern: SparsePattern,
    mut stiffness: List[Float64],
    mass: List[Float64],
    num_modes: Int,
) raises -> SparseEigenModes:
    var transpose = build_transpose_slots(pattern)
    for i in range(pattern.n):
        for s in range(pattern.diag_slot[i] + 1, pattern.row_start[i + 1]):
            var value = stiffness[s]
            var mirrored = stiffness[transpose[s]]
            if abs(value - mirrored) <= 1.0e-9 * max(abs(value), abs(mirrored)):
                continue
            # Symmetric element contributions can cancel almost completely.
            # Bound roundoff in diagonally scaled coordinates, so translation
            # and rotation rows need no shared absolute stiffness tolerance.
            var j = pattern.col_index[s]
            var kii = stiffness[pattern.diag_slot[i]]
            var kjj = stiffness[pattern.diag_slot[j]]
            if (
                kii <= 0.0
                or kjj <= 0.0
                or not (abs(value - mirrored) <= 1.0e-13 * sqrt(kii) * sqrt(kjj))
            ):
                return SparseEigenModes()
            # Lower CSC is packed from upper CSR. Use the same entry as the
            # lower-triangle Cholesky path for these cancellation residuals.
            stiffness[s] = mirrored
    return sparse_pattern_eigen(pattern, stiffness, mass, num_modes)


def _zero_dense_matrix(rows: Int, cols: Int) -> List[List[Float64]]:
    var out: List[List[Float64]] = []
    for _ in range(rows):
        var row: List[Float64] = []
        row.resize(cols, 0.0)
        out.append(row^)
    return out^


@always_inline
def _divide_dense_row(mut row: List[Float64], start: Int, divisor: Float64):
    var ptr = row.unsafe_ptr()

    def divide[width: Int](i: Int) {imm}:
        var offset = start + i
        var value = ptr.unsafe_load[width=width](offset)
        ptr.unsafe_store(offset, value / SIMD[DType.float64, width](divisor))

    vectorize[FLOAT64_SIMD_WIDTH](len(row) - start, divide)


@always_inline
def _update_dense_row[
    subtract: Bool, scale_first: Bool = True
](
    dst_ptr: MutPointer[Float64, _],
    src_ptr: Pointer[Float64, _],
    start: Int,
    end: Int,
    scale: Float64,
):
    def update[width: Int](i: Int) {imm}:
        var offset = start + i
        var current = dst_ptr.unsafe_load[width=width](offset)
        var values = src_ptr.unsafe_load[width=width](offset)
        var scales = SIMD[DType.float64, width](scale)
        var product: SIMD[DType.float64, width]
        comptime if scale_first:
            product = scales * values
        else:
            product = values * scales
        comptime if subtract:
            dst_ptr.unsafe_store(offset, current - product)
        else:
            dst_ptr.unsafe_store(offset, current + product)

    vectorize[FLOAT64_SIMD_WIDTH](end - start, update)


def _cholesky_factor_dense_spd(matrix: List[List[Float64]]) raises -> List[List[Float64]]:
    # Store L transposed so independent rows of a column update are contiguous.
    var n = len(matrix)
    var factor_t = _zero_dense_matrix(n, n)
    for i in range(n):
        for j in range(i + 1):
            factor_t[j][i] = matrix[i][j]

    for k in range(n):
        var value = factor_t[k][k]
        if value <= 1.0e-18:
            raise Error("modal_eigen matrix is not positive definite")
        var diagonal = sqrt(value)
        factor_t[k][k] = diagonal
        _divide_dense_row(factor_t[k], k + 1, diagonal)
        # Each pending entry still subtracts its products in ascending k order.
        var rows = factor_t.unsafe_ptr()
        # The source column k and each destination column j > k are disjoint.
        var source = unsafe_untrack(rows[unsafe_offset=k].unsafe_ptr())
        for j in range(k + 1, n):
            _update_dense_row[True, False](
                rows[unsafe_offset=j].unsafe_ptr(), source, j, n, source[unsafe_offset=j]
            )
    # The modal damping caller also consumes this factor in lower-triangular form.
    for i in range(n):
        for j in range(i):
            factor_t[i][j] = factor_t[j][i]
            factor_t[j][i] = 0.0
    return factor_t^


def _invert_lower_triangular(lower: List[List[Float64]]) -> List[List[Float64]]:
    var n = len(lower)
    var inverse = _zero_dense_matrix(n, n)
    var rows = inverse.unsafe_ptr()
    for i in range(n):
        rows[unsafe_offset=i][i] = 1.0
        # Solve all identity right-hand sides, in SIMD lanes across columns.
        var factor_row = lower[i].unsafe_ptr()
        var destination = rows[unsafe_offset=i].unsafe_ptr()
        for k in range(i):
            # Previously solved row k is disjoint from destination row i.
            _update_dense_row[True](
                destination,
                unsafe_untrack(rows[unsafe_offset=k].unsafe_ptr()),
                0,
                n,
                factor_row[unsafe_offset=k],
            )
        _divide_dense_row(rows[unsafe_offset=i], 0, factor_row[unsafe_offset=i])
    return inverse^


def _solve_lower_triangular(lower: List[List[Float64]], rhs: List[Float64]) -> List[Float64]:
    var n = len(lower)
    var solution: List[Float64] = []
    solution.resize(n, 0.0)
    for i in range(n):
        var value = rhs[i]
        for j in range(i):
            value -= lower[i][j] * solution[j]
        solution[i] = value / lower[i][i]
    return solution^


def _solve_upper_from_lower_transpose(
    lower: List[List[Float64]], rhs: List[Float64]
) -> List[Float64]:
    var n = len(lower)
    var solution: List[Float64] = []
    solution.resize(n, 0.0)
    for i in range(n - 1, -1, -1):
        var value = rhs[i]
        for j in range(i + 1, n):
            value -= lower[j][i] * solution[j]
        solution[i] = value / lower[i][i]
    return solution^


def _multiply_dense_matrices(
    left: List[List[Float64]], right: List[List[Float64]]
) -> List[List[Float64]]:
    var rows = len(left)
    var inner = len(right)
    var cols = len(right[0]) if inner > 0 else 0
    var out = _zero_dense_matrix(rows, cols)
    for i in range(rows):
        var destination = out[i].unsafe_ptr()
        for k in range(inner):
            var left_ik = left[i][k]
            if left_ik == 0.0:
                continue
            _update_dense_row[False](destination, right[k].unsafe_ptr(), 0, cols, left_ik)
    return out^


def _multiply_dense_by_transpose(
    left: List[List[Float64]], right: List[List[Float64]]
) -> List[List[Float64]]:
    comptime width = FLOAT64_SIMD_WIDTH
    comptime block = 4 * width
    var cols = len(right)
    var inner = len(right[0]) if cols > 0 else 0
    var blocks = (cols + block - 1) // block
    var packed: List[Float64] = []
    packed.resize(blocks * inner * block, 0.0)
    var packed_ptr = packed.unsafe_ptr()
    # Pack each tile of output columns together for contiguous SIMD loads.
    for j in range(cols):
        var offset = (j // block) * inner * block + j % block
        var src = right[j].unsafe_ptr()
        for k in range(inner):
            packed_ptr[unsafe_offset=offset + k * block] = src[unsafe_offset=k]

    var out = _zero_dense_matrix(len(left), blocks * block)
    for i in range(len(left)):
        var dst = out[i].unsafe_ptr()
        var src = left[i].unsafe_ptr()
        for b in range(blocks):
            var tile = packed_ptr.unsafe_offset(b * inner * block)
            var sum0 = SIMD[DType.float64, width](0.0)
            var sum1 = SIMD[DType.float64, width](0.0)
            var sum2 = SIMD[DType.float64, width](0.0)
            var sum3 = SIMD[DType.float64, width](0.0)
            # A lane holds one output's entire sum, in the original k order.
            for k in range(inner):
                var x = SIMD[DType.float64, width](src[unsafe_offset=k])
                var offset = k * block
                sum0 += x * tile.unsafe_load[width=width](offset)
                sum1 += x * tile.unsafe_load[width=width](offset + width)
                sum2 += x * tile.unsafe_load[width=width](offset + 2 * width)
                sum3 += x * tile.unsafe_load[width=width](offset + 3 * width)
            var offset = b * block
            dst.unsafe_store(offset, sum0)
            dst.unsafe_store(offset + width, sum1)
            dst.unsafe_store(offset + 2 * width, sum2)
            dst.unsafe_store(offset + 3 * width, sum3)
        out[i].resize(cols, 0.0)
    return out^


def run_modal_eigen(
    model: AnalysisModel,
    mut domain: AnalysisDomain,
    modal_num_modes: Int,
    active_element_loads: ActiveElementLoadState,
    recorders: List[RecorderInput],
    mut static_output_files: List[String],
    mut static_output_buffers: List[String],
    finite_modes: Bool = False,
    standard: Bool = False,
    largest: Bool = False,
    session_result: Optional[Pointer[SessionModes, MutUntrackedOrigin]] = None,
    stage_free: Optional[Pointer[List[Int], ImmUntrackedOrigin]] = None,
    stage_constrained: Optional[Pointer[List[Bool], ImmUntrackedOrigin]] = None,
    rocking_arpack: Bool = False,
    arpack_selection: Bool = True,
    full_gen_lapack: Bool = False,
    system_tag: Int = AnalysisSystemTag.Unknown,
    numberer_tag: Int = NumbererTag.Plain,
) raises -> List[Float64]:
    ref id_to_index = model.assembly.id_to_index
    var ndf = model.assembly.ndf
    var ndm = model.assembly.ndm
    var total_dofs = model.total_dofs
    ref u = domain.u
    ref shell_cache = domain.assembly.shell_cache
    ref M_total = model.M_total
    ref constrained = (
        stage_constrained.value() if stage_constrained else (
            Pointer(to=model.constrained).unsafe_origin_cast[ImmUntrackedOrigin]()
        )
    )[]
    ref free = (
        stage_free.value() if stage_free else Pointer(to=model.free).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
    )[]
    var has_transformation_mpc = model.has_transformation_mpc
    ref mpc_slave_dof = model.mpc_slave_dof
    ref mpc_row_offsets = model.mpc_row_offsets
    ref mpc_dof_pool = model.mpc_dof_pool
    ref mpc_coeff_pool = model.mpc_coeff_pool
    ref recorder_nodes_pool = model.recorder_nodes_pool
    ref recorder_dofs_pool = model.recorder_dofs_pool
    ref recorder_modes_pool = model.recorder_modes_pool
    var free_count = len(free)
    var eigvals_raw: List[Float64] = []
    var eigvecs: List[List[Float64]] = []
    var factor: List[List[Float64]] = []
    var order: List[Int] = []
    var reciprocal_eigenvalues = not standard and (
        ndm == 3 or finite_modes or len(shell_cache.quads) > 0
    )
    var sparse_modes = SparseEigenModes()
    var solved_modes: List[List[Float64]] = []
    var planar_force_frame = (
        ndm == 2
        and not has_transformation_mpc
        and len(model.assembly.frame2d_elem_indices) == len(model.assembly.typed_elements)
        and ElementTypeTag.ForceBeamColumn2d in model.assembly.elem_type_tags
    )
    var spatial_force_frame = (
        ndm == 3 and ElementTypeTag.ForceBeamColumn3d in model.assembly.elem_type_tags
    )
    var band_arpack = (
        arpack_selection
        and system_tag == AnalysisSystemTag.BandGeneral
        and (planar_force_frame or spatial_force_frame)
        and not standard
        and not largest
        and not stage_free
        and modal_num_modes < free_count
        and has_band_arpack()
    )
    if band_arpack:
        for element in model.assembly.typed_elements:
            if element.rho != 0.0:
                band_arpack = False
                break
    var use_rocking_arpack = (
        rocking_arpack
        and not standard
        and not largest
        and not has_transformation_mpc
        and not stage_free
        and modal_num_modes < free_count
        and len(shell_cache.continuum.rocking_entries) > 0
        and has_rocking_arpack()
    )
    var use_reference_arpack = use_rocking_arpack or band_arpack
    var use_full_gen_lapack = full_gen_lapack and not standard and has_full_gen_lapack()
    var use_sparse = False
    if (
        not use_reference_arpack
        and not use_full_gen_lapack
        and not standard
        and not largest
        and sparse_eigen_applies(free_count, modal_num_modes)
        and _sparse_assembly_matches_dense(model.assembly.elem_type_tags)
    ):
        sparse_modes = _sparse_modes(
            model, domain, active_element_loads, modal_num_modes, free, not reciprocal_eigenvalues
        )
        use_sparse = sparse_modes.usable()
        if use_sparse and reciprocal_eigenvalues and sparse_modes.count < modal_num_modes:
            raise Error("modal_eigen num_modes exceeds the number of finite modes")
        # With a floor mass on every DOF all modes are finite. The dense
        # solver resolves the ones the floor creates.
        if use_sparse and not reciprocal_eigenvalues:
            use_sparse = sparse_modes.count == modal_num_modes and (
                sparse_modes.eigenvalues[modal_num_modes - 1]
                <= _SPARSE_EIGEN_MAX_SPREAD * sparse_modes.eigenvalues[0]
            )
    if use_sparse:
        eigvals_raw = sparse_modes.eigenvalues.copy()
        order = []
        for i in range(modal_num_modes):
            order.append(i)
    else:
        if use_rocking_arpack:
            shell_cache.continuum.use_committed_rocking_tangent(True)
        var K = assemble_global_stiffness_typed[
            use_cached_frame2d_tangent=True,
            use_sfi_mvlem_current_tangent=True,
            use_corot_truss_tangent=True,
        ](
            model.assembly,
            domain.assembly,
            u,
            active_element_loads,
            1.0,
            corotational_states=domain.frame3d_scratch.main.corotational_states,
        )
        if use_rocking_arpack:
            shell_cache.continuum.use_committed_rocking_tangent(False)
        if has_transformation_mpc:
            K = _collapse_matrix_by_mpc(K, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool)

        if modal_num_modes > free_count:
            raise Error("modal_eigen num_modes exceeds free dof count")

        var K_ff = _zero_dense_matrix(free_count, free_count)
        for i in range(free_count):
            for j in range(free_count):
                K_ff[i][j] = K[free[i]][free[j]]
        if standard:
            var scale = 0.0
            for i in range(free_count):
                for j in range(free_count):
                    scale = max(scale, abs(K_ff[i][j]))
            jacobi_symmetric_eigen(
                K_ff, eigvals_raw, eigvecs, 8 * free_count * free_count, scale * 1.0e-15
            )
            order = sorted_eigen_indices(eigvals_raw)
        else:
            var M_f: List[Float64] = []
            M_f.resize(free_count, 0.0)
            var free_index: List[Int] = []
            free_index.resize(total_dofs, -1)
            var max_mass = 0.0
            for i in range(free_count):
                free_index[free[i]] = i
            var M_ff = _build_reduced_diagonal_matrix_by_mpc(
                M_total,
                free_index,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
            )
            shell_cache.continuum.add_modal_mass(
                free_index,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                M_ff,
            )
            add_shell_mass_reduced(
                shell_cache.shell.masses,
                free_index,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                M_ff,
            )
            add_frame_mass_reduced(
                shell_cache.frame_masses,
                free_index,
                mpc_row_offsets,
                mpc_dof_pool,
                mpc_coeff_pool,
                M_ff,
            )
            var has_mass = False
            var mass_is_diagonal = True
            for i in range(free_count):
                M_f[i] = M_ff[i][i]
                if M_f[i] > max_mass:
                    max_mass = M_f[i]
                for j in range(free_count):
                    if M_ff[i][j] != 0.0:
                        has_mass = True
                        if band_arpack and mass_is_diagonal and i != j:
                            # Symmetric slave masses can leave roundoff after projection.
                            # Scale it by the Cauchy bound for the two mass coordinates.
                            var roundoff = 2.220446049250313e-16 * sqrt(abs(M_ff[i][i]))
                            roundoff *= sqrt(abs(M_ff[j][j]))
                            mass_is_diagonal = abs(M_ff[i][j]) <= roundoff
            if not has_mass:
                raise Error("modal_eigen requires masses on free dofs")
            if use_reference_arpack or use_full_gen_lapack:
                var numbering = free.copy()
                var numbers = free_index.copy()
                if use_rocking_arpack or numberer_tag == NumbererTag.RCM:
                    var graph_order = single_rank_equations(
                        NumbererTag.ParallelRCM if use_rocking_arpack else numberer_tag,
                        model.assembly.typed_nodes,
                        model.assembly.typed_elements,
                        ndf,
                        free_index,
                        False,
                        [],
                    )
                    numbering = graph_order[0].copy()
                    numbers = graph_order[1].copy()
                var k_ordered = _zero_dense_matrix(free_count, free_count)
                var m_ordered = _zero_dense_matrix(free_count, free_count)
                for i in range(free_count):
                    var row = free_index[numbering[i]]
                    for j in range(free_count):
                        var col = free_index[numbering[j]]
                        k_ordered[i][j] = K_ff[row][col]
                        m_ordered[i][j] = M_ff[row][col]
                try:
                    var modes: Tuple[List[Float64], List[List[Float64]]]
                    if use_full_gen_lapack:
                        modes = full_gen_lapack_modes(k_ordered, m_ordered, modal_num_modes)
                    elif band_arpack:
                        var width = _detect_band_half_width_from_elem_free_map(
                            model.assembly.elem_dof_offsets,
                            build_elem_free_pool(model.assembly.elem_dof_pool, numbers),
                        )
                        width = max(
                            width,
                            model.assembly.truss_equation_half_width(
                                numbers, has_transformation_mpc, mpc_row_offsets, mpc_dof_pool
                            ),
                        )
                        if has_transformation_mpc:
                            # Condensed slave rows can couple retained equations
                            # outside the original elements' equation spans.
                            for i in range(free_count):
                                for j in range(free_count):
                                    if k_ordered[i][j] != 0.0:
                                        width = max(width, abs(i - j))
                        modes = solve_rocking_arpack[banded=True](
                            k_ordered, m_ordered, modal_num_modes, width, mass_is_diagonal
                        )
                    else:
                        modes = solve_rocking_arpack(k_ordered, m_ordered, modal_num_modes)
                    eigvals_raw = modes[0].copy()
                    order = []
                    for k in range(modal_num_modes):
                        order.append(k)
                        var shape = List[Float64](length=free_count, fill=0.0)
                        for i in range(free_count):
                            shape[free_index[numbering[i]]] = modes[1][k][i]
                        solved_modes.append(shape^)
                except error:
                    if not band_arpack and not use_full_gen_lapack:
                        raise error^
            if len(solved_modes) == 0 and not reciprocal_eigenvalues:
                var msmall = 1.0e-10
                var mass_floor = max_mass * 1.0e-12
                if mass_floor <= 0.0:
                    mass_floor = 1.0e-12
                for i in range(free_count):
                    if M_f[i] == 0.0:
                        M_f[i] = K_ff[i][i] * msmall
                    if M_f[i] <= 0.0:
                        M_f[i] = mass_floor
                    M_ff[i][i] = M_f[i]
            if len(solved_modes) == 0:
                try:
                    if reciprocal_eigenvalues:
                        factor = _cholesky_factor_dense_spd(K_ff)
                except:
                    var fallback_modes = dense_generalized_modes(
                        K_ff, M_ff, modal_num_modes, arpack_selection, largest
                    )
                    eigvals_raw = fallback_modes[0].copy()
                    solved_modes = fallback_modes[1].copy()
                    for k in range(modal_num_modes):
                        order.append(k)
            if len(solved_modes) == 0:
                var matrix: List[List[Float64]]
                if reciprocal_eigenvalues:
                    # Factor K instead of M so massless DOFs need no artificial mass.
                    # The largest eigenvalues of L_K^-1 M L_K^-T are the reciprocals
                    # of the smallest finite eigenvalues of K v = lambda M v.
                    matrix = M_ff^
                else:
                    factor = _cholesky_factor_dense_spd(M_ff)
                    matrix = K_ff^
                var inverse_factor = _invert_lower_triangular(factor)

                var A = _multiply_dense_matrices(inverse_factor, matrix)
                A = _multiply_dense_by_transpose(A, inverse_factor)

                if reciprocal_eigenvalues:
                    var scale = 0.0
                    for i in range(free_count):
                        scale = max(scale, abs(A[i][i]))
                    jacobi_symmetric_eigen(
                        A, eigvals_raw, eigvecs, 8 * free_count * free_count, scale * 1.0e-13
                    )
                else:
                    jacobi_symmetric_eigen(A, eigvals_raw, eigvecs)
                order = sorted_eigen_indices(eigvals_raw)
                if reciprocal_eigenvalues:
                    for i in range(free_count // 2):
                        var j = free_count - i - 1
                        var col = order[i]
                        order[i] = order[j]
                        order[j] = col
                    var threshold = eigvals_raw[order[0]] * 1.0e-12
                    var finite = 0
                    while finite < free_count and eigvals_raw[order[finite]] > threshold:
                        var col = order[finite]
                        eigvals_raw[col] = 1.0 / eigvals_raw[col]
                        finite += 1
                    if finite < modal_num_modes:
                        raise Error("modal_eigen num_modes exceeds the number of finite modes")
                    order.resize(finite, 0)

    # GenBandArpack returns the selected subset in increasing eigenvalue order.
    if largest and len(solved_modes) == 0:
        var first = len(order) - modal_num_modes
        for i in range(modal_num_modes):
            order[i] = order[first + i]

    def mode_shape(mode_index: Int) {imm} -> List[Float64]:
        var col = order[mode_index]
        var reduced_mode: List[Float64] = []
        if len(solved_modes):
            reduced_mode = solved_modes[mode_index].copy()
        elif use_sparse:
            # Already mass-normalized in the reduced coordinates.
            reduced_mode = sparse_modes.mode(mode_index)
        else:
            reduced_mode.resize(free_count, 0.0)
            for i in range(free_count):
                reduced_mode[i] = eigvecs[i][col]
            if not standard:
                reduced_mode = _solve_upper_from_lower_transpose(factor, reduced_mode)
            if reciprocal_eigenvalues:
                var scale = sqrt(eigvals_raw[col])
                for i in range(free_count):
                    reduced_mode[i] *= scale
        var full_mode: List[Float64] = []
        full_mode.resize(total_dofs, 0.0)
        for i in range(free_count):
            full_mode[free[i]] = reduced_mode[i]
        _enforce_mpc_values(
            full_mode,
            constrained,
            mpc_slave_dof,
            mpc_row_offsets,
            mpc_dof_pool,
            mpc_coeff_pool,
        )
        return full_mode^

    if session_result:
        ref result = session_result.unsafe_value()[]
        result.eigenvalues.clear()
        result.mode_shapes.clear()
        for i in range(modal_num_modes):
            result.eigenvalues.append(eigvals_raw[order[i]])
            result.mode_shapes.append(mode_shape(i))
    var values: List[Float64] = []
    for i in range(modal_num_modes):
        values.append(eigvals_raw[order[i]])

    var output_indices = Dict[String, Int]()
    for i in range(len(static_output_files)):
        output_indices[static_output_files[i]] = i
    var wrote_eigenvalues = False
    for r in range(len(recorders)):
        var rec = recorders[r]
        if rec.type_tag != RecorderTypeTag.ModalEigen:
            continue
        var output = rec.output
        if not wrote_eigenvalues:
            var eig_lines = String()
            for i in range(modal_num_modes):
                var col = order[i]
                eig_lines += String(eigvals_raw[col]) + "\n"
            _append_output(
                static_output_files,
                static_output_buffers,
                output_indices,
                recorder_filename[RecorderTarget.Eigenvalues](output),
                eig_lines,
            )
            wrote_eigenvalues = True

        if rec.mode_count == 0:
            abort("modal_eigen recorder requires non-empty modes")

        for m in range(rec.mode_count):
            var mode_no = recorder_modes_pool[rec.mode_offset + m]
            if mode_no < 1 or mode_no > modal_num_modes:
                abort("modal_eigen recorder mode out of range")
            var full_mode = mode_shape(mode_no - 1)
            for nidx in range(rec.node_count):
                var node_id = recorder_nodes_pool[rec.node_offset + nidx]
                if node_id >= len(id_to_index) or id_to_index[node_id] < 0:
                    abort("modal_eigen recorder node not found")
                var node_idx = id_to_index[node_id]
                var values: List[Float64] = []
                values.resize(rec.dof_count, 0.0)
                for j in range(rec.dof_count):
                    var dof = recorder_dofs_pool[rec.dof_offset + j]
                    require_dof_in_range(dof, ndf, "modal_eigen recorder")
                    values[j] = full_mode[node_dof_index(node_idx, dof, ndf)]
                var filename = recorder_filename[RecorderTarget.ModeShape](output, mode_no, node_id)
                _append_output(
                    static_output_files,
                    static_output_buffers,
                    output_indices,
                    filename,
                    _format_values_line(values),
                )
    return values^
