from std.ffi import _Global, OwnedDLHandle, external_call
from std.math import isfinite, sqrt
from solver.eigen import jacobi_symmetric_eigen
from solver.profile import RuntimeProfileMetrics
from solver.rocking_numeric import lapack_handle
from solver.run_case.input_types import AnalysisInput
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    initialize_structure,
    load_reduced_matrix,
    solve,
    try_factorize_loaded,
)
from tag_types import AnalysisSystemTag


comptime _full_gen_lapack = _Global[
    StorageType=Optional[OwnedDLHandle],
    name="StrutFullGenLAPACK",
    init_fn=lapack_handle,
]


def has_full_gen_lapack() -> Bool:
    try:
        return Bool(_full_gen_lapack.get_or_create_ptr()[])
    except:
        return False


def full_gen_lapack_modes(
    stiffness: List[List[Float64]], mass: List[List[Float64]], count: Int
) raises -> Tuple[List[Float64], List[List[Float64]]]:
    # FullGenEigenSolver solves K phi = lambda M phi, including massless equations.
    var size = len(stiffness)
    var n = Int32(size)
    var stiffness_flat = List[Float64](length=size * size, fill=0.0)
    var mass_flat = List[Float64](length=size * size, fill=0.0)
    for col in range(size):
        for row in range(size):
            stiffness_flat[col * size + row] = stiffness[row][col]
            mass_flat[col * size + row] = mass[row][col]
    var alpha_real = List[Float64](length=size, fill=0.0)
    var alpha_imaginary = List[Float64](length=size, fill=0.0)
    var beta = List[Float64](length=size, fill=0.0)
    var vectors = List[Float64](length=size * size, fill=0.0)
    var workspace = List[Float64](length=72 * size, fill=0.0)
    var workspace_length = Int32(len(workspace))
    var unused_left = 0.0
    var left_rows = Int32(1)
    var status = Int32(0)
    ref library = _full_gen_lapack.get_or_create_ptr()[].value()
    library.call["dggev_", NoneType](
        "N".as_c_string_span().ptr(),
        "V".as_c_string_span().ptr(),
        Pointer(to=n).as_imm(),
        stiffness_flat.unsafe_ptr(),
        Pointer(to=n).as_imm(),
        mass_flat.unsafe_ptr(),
        Pointer(to=n).as_imm(),
        alpha_real.unsafe_ptr(),
        alpha_imaginary.unsafe_ptr(),
        beta.unsafe_ptr(),
        Pointer(to=unused_left),
        Pointer(to=left_rows),
        vectors.unsafe_ptr(),
        Pointer(to=n).as_imm(),
        workspace.unsafe_ptr(),
        Pointer(to=workspace_length),
        Pointer(to=status),
        Int(1),
        Int(1),
    )
    if status != 0:
        raise Error("fullGenLapack eigensolve failed")

    var values = List[Float64](length=size, fill=Float64.MAX_FINITE)
    for i in range(size):
        var ar = alpha_real[i]
        var ai = alpha_imaginary[i]
        var magnitude = sqrt(ar * ar + ai * ai)
        if magnitude * 2.220446049250313e-16 < abs(beta[i]):
            values[i] = (ar if ai == 0.0 else -magnitude) / beta[i]
    var order = List[Int](length=size, fill=0)
    for i in range(size):
        order[i] = i
    var gap = size
    var changed = True
    while changed or gap > 1:
        changed = False
        gap = (gap + 1) // 2
        for i in range(size - gap):
            if values[order[i + gap]] < values[order[i]]:
                var prior = order[i]
                order[i] = order[i + gap]
                order[i + gap] = prior
                changed = True
    var eigenvalues: List[Float64] = []
    var mode_shapes: List[List[Float64]] = []
    var weighted = List[Float64](length=size, fill=0.0)
    for k in range(count):
        var mode = order[k]
        if values[mode] == Float64.MAX_FINITE:
            var message = String(
                "FullGenEigenSolver::solve() - the eigenvalue ",
                k + 1,
                " is numerically undetermined or infinite\n",
            )
            _ = external_call["write", Int](
                Int32(2), message.as_c_string_span().ptr(), message.byte_length()
            )
        var shape = List[Float64](length=size, fill=0.0)
        for i in range(size):
            shape[i] = vectors[mode * size + i]
            weighted[i] = 0.0
        # FullGenEigenSolver uses the row component in its normalization loop.
        for col in range(size):
            for row in range(size):
                weighted[row] += mass[row][col] * shape[row]
        var norm_squared = 0.0
        for i in range(size):
            norm_squared += shape[i] * weighted[i]
        if norm_squared >= 0.0:
            var inverse_norm = 1.0 / sqrt(norm_squared)
            for i in range(size):
                shape[i] *= inverse_norm
        eigenvalues.append(values[mode])
        mode_shapes.append(shape^)
    return (eigenvalues^, mode_shapes^)


def dense_generalized_modes(
    stiffness: List[List[Float64]],
    mass: List[List[Float64]],
    count: Int,
    arpack_selection: Bool,
    largest: Bool,
) raises -> Tuple[List[Float64], List[List[Float64]]]:
    """Restrict the zero-shift eigen operator to the nonzero diagonal mass."""
    var n = len(stiffness)
    var active: List[Int] = []
    var mass_roots: List[Float64] = []
    for i in range(n):
        for j in range(n):
            if i != j and mass[i][j] != 0.0:
                raise Error("modal_eigen matrix is not positive definite")
        var value = mass[i][i]
        if value < 0.0 or not isfinite(value):
            raise Error("modal_eigen matrix is not positive definite")
        if value > 0.0:
            active.append(i)
            mass_roots.append(sqrt(value))

    var rank = len(active)
    if rank < count:
        raise Error("modal_eigen num_modes exceeds the number of finite modes")
    var backend = LinearSolverBackend()
    var analysis = AnalysisInput()
    analysis.system_tag = AnalysisSystemTag.FullGeneral
    initialize_structure(backend, analysis, n)
    load_reduced_matrix(backend, stiffness)
    var metrics = RuntimeProfileMetrics()
    if not try_factorize_loaded(backend, metrics) or backend.lapack_rhs_unchanged:
        raise Error("modal_eigen shift-invert stiffness factorization failed")

    # If M = B B^T, OpenSees' zero-shift operator K^-1 B B^T has the
    # same nonzero spectrum as B^T K^-1 B. With diagonal M the latter
    # has one row for each positive mass; massless equations remain in K.
    var responses: List[List[Float64]] = []
    var reduced: List[List[Float64]] = []
    var rhs = List[Float64](length=n, fill=0.0)
    var scale = 0.0
    for j in range(rank):
        var response = List[Float64](length=n, fill=0.0)
        rhs[active[j]] = mass_roots[j]
        solve(backend, rhs, response)
        rhs[active[j]] = 0.0
        var row = List[Float64](length=rank, fill=0.0)
        for i in range(rank):
            var value = mass_roots[i] * response[active[i]]
            if not isfinite(value):
                raise Error("modal_eigen shift-invert stiffness solve failed")
            row[i] = value
            scale = max(scale, abs(value))
        responses.append(response^)
        reduced.append(row^)
    for i in range(rank):
        for j in range(i):
            var left = reduced[i][j]
            var right = reduced[j][i]
            if not (abs(left - right) <= 1.0e-10 * scale):
                raise Error("modal_eigen shift-invert operator is not symmetric")
            var symmetric = 0.5 * (left + right)
            reduced[i][j] = symmetric
            reduced[j][i] = symmetric

    var reciprocals: List[Float64] = []
    var vectors: List[List[Float64]] = []
    var tolerance = scale * 1.0e-15
    jacobi_symmetric_eigen(reduced, reciprocals, vectors, 8 * rank * rank, tolerance)
    var finite_columns: List[Int] = []
    var values: List[Float64] = []
    var keys: List[Float64] = []
    for i in range(rank):
        var reciprocal = reciprocals[i]
        if abs(reciprocal) <= tolerance or not isfinite(1.0 / reciprocal):
            continue
        var value = 1.0 / reciprocal
        var key = abs(value) if arpack_selection else value
        keys.append(-key if largest else key)
        finite_columns.append(i)
        values.append(value)
    if len(values) < count:
        raise Error("modal_eigen num_modes exceeds the number of finite modes")

    var ranked = sorted_eigen_indices(keys)
    var selected: List[Float64] = []
    for k in range(count):
        selected.append(values[ranked[k]])
    var order = sorted_eigen_indices(selected)
    var eigenvalues: List[Float64] = []
    var shapes: List[List[Float64]] = []
    for k in range(count):
        var index = order[k]
        var value = selected[index]
        var col = finite_columns[ranked[index]]
        var shape = List[Float64](length=n, fill=0.0)
        # Recover v = K^-1 B w / theta. Its mass norm is ||w|| = 1.
        for j in range(rank):
            var weight = vectors[j][col] * value
            for i in range(n):
                shape[i] += responses[j][i] * weight
        eigenvalues.append(value)
        shapes.append(shape^)
    return (eigenvalues^, shapes^)


def sorted_eigen_indices(values: List[Float64]) -> List[Int]:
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
