from solver.assembly.frame_mass import add_frame_mass_reduced
from solver.assembly.shell_mass import add_shell_mass_reduced
from std.algorithm import vectorize
from std.collections import List
from std.math import sqrt
from std.os import abort

from materials import UniMaterialDef, UniMaterialState
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.assembly import assemble_global_stiffness_typed
from solver.dof import node_dof_index, require_dof_in_range
from solver.eigen import jacobi_symmetric_eigen
from solver.parallel import unsafe_untrack
from solver.run_case.input_types import (
    ElementInput,
    MaterialInput,
    NodeInput,
    RecorderInput,
    SectionInput,
)
from solver.run_case.load_state import ActiveElementLoadState
from solver.run_case.session import SessionModes
from sections import FiberCell, FiberSection2dDef, FiberSection3dDef, LayeredShellSectionDef

from solver.run_case.helpers import (
    _append_output,
    _build_reduced_diagonal_matrix_by_mpc,
    _collapse_matrix_by_mpc,
    _enforce_mpc_values,
    _format_values_line,
)
from solver.simd_contiguous import FLOAT64_SIMD_WIDTH
from tag_types import RecorderTypeTag


def _sorted_indices_ascending(values: List[Float64]) -> List[Int]:
    var n = len(values)
    var idx: List[Int] = []
    idx.resize(n, 0)
    for i in range(n):
        idx[i] = i
    for i in range(n):
        var min_i = i
        var min_v = values[idx[i]]
        for j in range(i + 1, n):
            var v = values[idx[j]]
            if v < min_v:
                min_v = v
                min_i = j
        if min_i != i:
            var tmp = idx[i]
            idx[i] = idx[min_i]
            idx[min_i] = tmp
    return idx^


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
    modal_num_modes: Int,
    typed_nodes: List[NodeInput],
    typed_elements: List[ElementInput],
    typed_sections_by_id: List[SectionInput],
    typed_materials_by_id: List[MaterialInput],
    id_to_index: List[Int],
    node_count: Int,
    ndf: Int,
    ndm: Int,
    total_dofs: Int,
    mut u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_state_defs: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut fiber_section_defs: List[FiberSection2dDef],
    fiber_section_cells: List[FiberCell],
    fiber_section_index_by_id: List[Int],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    layered_shell_section_defs: List[LayeredShellSectionDef],
    mut shell_cache: SurfaceAssemblyCache,
    active_element_loads: ActiveElementLoadState,
    M_total: List[Float64],
    constrained: List[Bool],
    free: List[Int],
    has_transformation_mpc: Bool,
    mpc_slave_dof: List[Bool],
    mpc_row_offsets: List[Int],
    mpc_dof_pool: List[Int],
    mpc_coeff_pool: List[Float64],
    recorders: List[RecorderInput],
    recorder_nodes_pool: List[Int],
    recorder_dofs_pool: List[Int],
    recorder_modes_pool: List[Int],
    mut static_output_files: List[String],
    mut static_output_buffers: List[String],
    finite_modes: Bool = False,
    standard: Bool = False,
    session_result: Optional[Pointer[SessionModes, MutUntrackedOrigin]] = None,
) raises -> List[Float64]:
    var K = assemble_global_stiffness_typed(
        typed_nodes,
        typed_elements,
        active_element_loads.element_loads,
        active_element_loads.elem_load_offsets,
        active_element_loads.elem_load_pool,
        1.0,
        typed_sections_by_id,
        typed_materials_by_id,
        id_to_index,
        node_count,
        ndf,
        ndm,
        u,
        uniaxial_defs,
        uniaxial_state_defs,
        uniaxial_states,
        elem_uniaxial_offsets,
        elem_uniaxial_counts,
        elem_uniaxial_state_ids,
        force_basic_offsets,
        force_basic_counts,
        force_basic_q,
        fiber_section_defs,
        fiber_section_cells,
        fiber_section_index_by_id,
        fiber_section3d_defs,
        fiber_section3d_cells,
        fiber_section3d_index_by_id,
        layered_shell_section_defs,
        shell_cache,
    )
    if has_transformation_mpc:
        K = _collapse_matrix_by_mpc(K, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool)

    var free_count = len(free)
    if modal_num_modes > free_count:
        raise Error("modal_eigen num_modes exceeds free dof count")

    var K_ff = _zero_dense_matrix(free_count, free_count)
    for i in range(free_count):
        for j in range(free_count):
            K_ff[i][j] = K[free[i]][free[j]]
    var eigvals_raw: List[Float64] = []
    var eigvecs: List[List[Float64]] = []
    var factor: List[List[Float64]] = []
    var order: List[Int]
    var reciprocal_eigenvalues = not standard and (
        ndm == 3 or finite_modes or len(shell_cache.quads) > 0
    )
    if standard:
        var scale = 0.0
        for i in range(free_count):
            for j in range(free_count):
                scale = max(scale, abs(K_ff[i][j]))
        jacobi_symmetric_eigen(
            K_ff, eigvals_raw, eigvecs, 8 * free_count * free_count, scale * 1.0e-15
        )
        order = _sorted_indices_ascending(eigvals_raw)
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
        for i in range(free_count):
            M_f[i] = M_ff[i][i]
            if M_f[i] > max_mass:
                max_mass = M_f[i]
            for j in range(free_count):
                if M_ff[i][j] != 0.0:
                    has_mass = True
        if not has_mass:
            raise Error("modal_eigen requires masses on free dofs")
        var matrix: List[List[Float64]]
        if reciprocal_eigenvalues:
            # Factor K instead of M so massless DOFs need no artificial mass.
            # The largest eigenvalues of L_K^-1 M L_K^-T are the reciprocals
            # of the smallest finite eigenvalues of K v = lambda M v.
            factor = _cholesky_factor_dense_spd(K_ff)
            matrix = M_ff^
        else:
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
        order = _sorted_indices_ascending(eigvals_raw)
        if reciprocal_eigenvalues:
            for i in range(free_count // 2):
                var j = free_count - i - 1
                var col = order[i]
                order[i] = order[j]
                order[j] = col
            var threshold = eigvals_raw[order[0]] * 1.0e-12
            for i in range(modal_num_modes):
                var col = order[i]
                if eigvals_raw[col] <= threshold:
                    raise Error("modal_eigen num_modes exceeds the number of finite modes")
                eigvals_raw[col] = 1.0 / eigvals_raw[col]

    def mode_shape(mode_index: Int) {imm} -> List[Float64]:
        var col = order[mode_index]
        var reduced_mode: List[Float64] = []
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
                output + "_eigenvalues.out",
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
                var filename = (
                    output + "_mode" + String(mode_no) + "_node" + String(node_id) + ".out"
                )
                _append_output(
                    static_output_files,
                    static_output_buffers,
                    filename,
                    _format_values_line(values),
                )
    return values^
