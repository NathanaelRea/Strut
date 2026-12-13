from std.collections import List
from std.math import sqrt
from std.ffi import _Global, OwnedDLHandle
from solver.rocking_numeric import lapack_handle


comptime _lapack = _Global[
    StorageType=Optional[OwnedDLHandle],
    name="StrutKrylovLAPACK",
    init_fn=lapack_handle,
]


def _lapack_least_squares(
    directions: List[List[Float64]], update: List[Float64], mut rhs: List[Float64]
) -> Bool:
    if len(directions) > len(update):
        return False
    var rows = Int32(len(update))
    var columns = Int32(len(directions))
    var lda = rows
    var ldb = rows
    var matrix = List[Float64](length=Int(rows) * Int(columns), fill=0.0)
    for column in range(Int(columns)):
        for row in range(Int(rows)):
            matrix[column * Int(rows) + row] = directions[column][row]
    # OpenSees supplies the minimum workspace to DGELS.
    var workspace_size = 2 * columns
    var workspace = List[Float64](length=Int(workspace_size), fill=0.0)
    var transpose = UInt8(78)
    var right_hand_sides = Int32(1)
    var status = Int32(0)
    try:
        if not _lapack.get_or_create_ptr()[]:
            return False
        ref library = _lapack.get_or_create_ptr()[].value()
        rhs = update.copy()
        library.call["dgels_", NoneType](
            Pointer(to=transpose),
            Pointer(to=rows),
            Pointer(to=columns),
            Pointer(to=right_hand_sides),
            matrix.unsafe_ptr(),
            Pointer(to=lda),
            rhs.unsafe_ptr(),
            Pointer(to=ldb),
            workspace.unsafe_ptr(),
            Pointer(to=workspace_size),
            Pointer(to=status),
        )
        if status < 0:
            return False
        # Collinear correction vectors are common during axial loading.
        # Preserve the scalar QR path for numerically rank-deficient systems,
        # where BLAS rounding can turn a zero pivot into an enormous update.
        var largest = 0.0
        for j in range(Int(columns)):
            largest = max(largest, abs(matrix[j * (Int(rows) + 1)]))
        var threshold = largest * Float64(rows) * 2.220446049250313e-16
        for j in range(Int(columns)):
            if abs(matrix[j * (Int(rows) + 1)]) <= threshold:
                return False
        return True
    except:
        return False


def _apply_correction(
    mut update: List[Float64],
    history_v: List[List[Float64]],
    history_av: List[List[Float64]],
    rhs: List[Float64],
):
    for j in range(len(history_v)):
        for i in range(len(update)):
            update[i] += rhs[j] * history_v[j][i]
        for i in range(len(update)):
            update[i] -= rhs[j] * history_av[j][i]


def krylov_apply_qr_acceleration(
    mut update: List[Float64],
    history_v: List[List[Float64]],
    mut history_av: List[List[Float64]],
    mut columns: List[List[Float64]],
    mut rhs: List[Float64],
):
    """Solve the Krylov least-squares problem with Householder QR."""
    var dimension = len(history_v)
    if dimension == 0:
        return

    var count = len(update)
    for i in range(count):
        history_av[dimension - 1][i] -= update[i]

    if _lapack_least_squares(history_av, update, rhs):
        _apply_correction(update, history_v, history_av, rhs)
        return

    columns = history_av.copy()
    rhs = update.copy()
    var rank_deficient = False
    var has_nonzero_column = False
    for k in range(dimension):
        ref column = columns[k]
        var tail_sq = 0.0
        for i in range(k + 1, count):
            tail_sq += column[i] * column[i]
        if tail_sq == 0.0:
            rank_deficient = rank_deficient or column[k] == 0.0
            has_nonzero_column = has_nonzero_column or column[k] != 0.0
            continue

        has_nonzero_column = True
        var diagonal = column[k]
        var reflected = sqrt(diagonal * diagonal + tail_sq)
        if diagonal >= 0.0:
            reflected = -reflected
        var tau = (reflected - diagonal) / reflected
        var inverse_scale = 1.0 / (diagonal - reflected)
        for i in range(k + 1, count):
            column[i] *= inverse_scale
        column[k] = reflected

        for j in range(k + 1, dimension):
            ref target = columns[j]
            var projection = target[k]
            for i in range(k + 1, count):
                projection += column[i] * target[i]
            projection *= tau
            target[k] -= projection
            for i in range(k + 1, count):
                target[i] -= column[i] * projection

        var projection = rhs[k]
        for i in range(k + 1, count):
            projection += column[i] * rhs[i]
        projection *= tau
        rhs[k] -= projection
        for i in range(k + 1, count):
            rhs[i] -= column[i] * projection

    if not has_nonzero_column:
        return
    # DGELS returns Q^T b when the triangular solve detects a zero diagonal.
    # The OpenSees accelerator uses that result for singular systems.
    if not rank_deficient:
        for j in range(dimension - 1, -1, -1):
            rhs[j] /= columns[j][j]
            for i in range(j):
                rhs[i] -= columns[j][i] * rhs[j]
    _apply_correction(update, history_v, history_av, rhs)
