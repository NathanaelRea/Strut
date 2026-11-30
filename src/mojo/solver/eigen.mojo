from std.algorithm import vectorize
from std.collections import List
from std.ffi import external_call
from std.math import atan2, cos, sin

from solver.simd_contiguous import FLOAT64_SIMD_WIDTH


def _identity_matrix(n: Int) -> List[List[Float64]]:
    var out: List[List[Float64]] = []
    for i in range(n):
        var row: List[Float64] = []
        row.resize(n, 0.0)
        row[i] = 1.0
        out.append(row^)
    return out^


def jacobi_symmetric_eigen(
    mut A: List[List[Float64]],
    mut eigenvalues: List[Float64],
    mut eigenvectors: List[List[Float64]],
    max_sweeps: Int = 100,
    tol: Float64 = 1.0e-12,
    legacy: Bool = False,
):
    var n = len(A)
    # Store eigenvectors as contiguous rows during the rotations.
    var V = _identity_matrix(n)
    if n == 0:
        eigenvalues.resize(0, 0.0)
        eigenvectors.resize(0, [])
        return
    if n == 1:
        eigenvalues.resize(1, 0.0)
        eigenvalues[0] = A[0][0]
        eigenvectors = V^
        return

    for _ in range(max_sweeps):
        var p = 0
        var q = 1
        var max_off = abs(A[p][q])
        comptime width = FLOAT64_SIMD_WIDTH
        for i in range(n):
            var row = A[i].unsafe_ptr()
            var j = i + 1
            while j + width <= n:
                var values = abs(row.unsafe_load[width=width](j))
                if values.gt(SIMD[DType.float64, width](max_off)).reduce_or():
                    # A strict comparison in row order preserves the first pivot on ties.
                    for lane in range(width):
                        var v = values[lane]
                        if v > max_off:
                            max_off = v
                            p = i
                            q = j + lane
                j += width
            while j < n:
                var v = abs(row[unsafe_offset=j])
                if v > max_off:
                    max_off = v
                    p = i
                    q = j
                j += 1
        if max_off < tol or (not legacy and max_off == tol):
            break

        var app = A[p][p]
        var aqq = A[q][q]
        var apq = A[p][q]
        var phi = 0.5 * atan2(2.0 * apq, aqq - app)
        var c: Float64
        var s: Float64
        if legacy:
            # Python's batch converter calls the platform libm functions.
            phi = 0.7853981633974483 if abs(app - aqq) < tol else (
                0.5 * external_call["atan2", Float64](2.0 * apq, aqq - app)
            )
            c = external_call["cos", Float64](phi)
            s = external_call["sin", Float64](phi)
        else:
            c = cos(phi)
            s = sin(phi)

        for i in range(n):
            if i == p or i == q:
                continue
            var aip = A[i][p]
            var aiq = A[i][q]
            A[i][p] = c * aip - s * aiq
            A[p][i] = A[i][p]
            A[i][q] = s * aip + c * aiq
            A[q][i] = A[i][q]

        A[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        A[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        A[p][q] = 0.0
        A[q][p] = 0.0

        var columns = V.unsafe_ptr()
        var v_p = columns[unsafe_offset=p].unsafe_ptr()
        var v_q = columns[unsafe_offset=q].unsafe_ptr()

        def rotate[lanes: Int](i: Int) {imm}:
            var vip = v_p.unsafe_load[width=lanes](i)
            var viq = v_q.unsafe_load[width=lanes](i)
            var cv = SIMD[DType.float64, lanes](c)
            var sv = SIMD[DType.float64, lanes](s)
            v_p.unsafe_store(i, cv * vip - sv * viq)
            v_q.unsafe_store(i, sv * vip + cv * viq)

        vectorize[width](n, rotate)

    # Restore the column layout expected by callers.
    for i in range(n):
        for j in range(i):
            var value = V[i][j]
            V[i][j] = V[j][i]
            V[j][i] = value

    eigenvalues.resize(n, 0.0)
    for i in range(n):
        eigenvalues[i] = A[i][i]
    eigenvectors = V^
