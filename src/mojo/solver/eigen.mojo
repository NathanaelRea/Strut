from std.algorithm import vectorize
from std.collections import List
from std.ffi import external_call
from std.math import atan2, cos, sin, sqrt

from solver.simd_contiguous import FLOAT64_SIMD_WIDTH


def _identity_matrix(n: Int) -> List[List[Float64]]:
    var out: List[List[Float64]] = []
    for i in range(n):
        var row: List[Float64] = []
        row.resize(n, 0.0)
        row[i] = 1.0
        out.append(row^)
    return out^


@fieldwise_init
struct RowPivot(TrivialRegisterPassable):
    var column: Int
    var magnitude: Float64

    @always_inline
    def consider(mut self, column: Int, magnitude: Float64):
        if magnitude > self.magnitude or (magnitude == self.magnitude and column < self.column):
            self = RowPivot(column, magnitude)


def _row_pivot(row: List[Float64], start: Int) -> RowPivot:
    var best = RowPivot(start, -1.0)
    var values = row.unsafe_ptr()
    comptime width = FLOAT64_SIMD_WIDTH
    var j = start
    while j + width <= len(row):
        var magnitudes = abs(values.unsafe_load[width=width](j))
        if magnitudes.gt(SIMD[DType.float64, width](best.magnitude)).reduce_or():
            for lane in range(width):
                best.consider(j + lane, magnitudes[lane])
        j += width
    while j < len(row):
        best.consider(j, abs(values[unsafe_offset=j]))
        j += 1
    return best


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

    var pivots: List[RowPivot] = []
    pivots.resize(n, RowPivot(-1, -1.0))
    comptime width = FLOAT64_SIMD_WIDTH
    for _ in range(max_sweeps):
        var p = 0
        var q = 1
        var max_off = abs(A[p][q])
        for i in range(n - 1):
            ref pivot = pivots[i]
            if pivot.column < 0:
                pivot = _row_pivot(A[i], i + 1)
            # The first maximum in row-major order matches a full search.
            if pivot.magnitude > max_off:
                max_off = pivot.magnitude
                p = i
                q = pivot.column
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

        # Only rows p and q and columns p and q changed. An unaffected
        # row maximum remains valid unless one of those columns overtakes it.
        pivots[p].column = -1
        pivots[q].column = -1
        for i in range(q):
            if i == p:
                continue
            ref pivot = pivots[i]
            if pivot.column == p or pivot.column == q:
                pivot.column = -1
            else:
                if i < p:
                    pivot.consider(p, abs(A[i][p]))
                pivot.consider(q, abs(A[i][q]))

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


def symmetric_eigen_ql(mut a: List[Float64], n: Int, mut eigenvalues: List[Float64]) -> Bool:
    """Eigenvalues and eigenvectors of the symmetric row-major `a`.

    Householder tridiagonalization followed by implicit QL, after EISPACK
    `tred2` and `tql2`. On return `eigenvalues` ascends and row `j` of `a`
    holds eigenvector `j`. Returns False when QL does not converge.
    """
    eigenvalues.resize(n, 0.0)
    if n == 0:
        return True
    var off: List[Float64] = []
    off.resize(n, 0.0)
    var v = a.unsafe_ptr()
    var d = eigenvalues.unsafe_ptr()
    var e = off.unsafe_ptr()
    for j in range(n):
        d[unsafe_offset=j] = v[unsafe_offset=(n - 1) * n + j]
    for i in range(n - 1, 0, -1):
        var scale = 0.0
        var h = 0.0
        for k in range(i):
            scale += abs(d[unsafe_offset=k])
        if scale == 0.0:
            e[unsafe_offset=i] = d[unsafe_offset=i - 1]
            for j in range(i):
                d[unsafe_offset=j] = v[unsafe_offset=(i - 1) * n + j]
                v[unsafe_offset=i * n + j] = 0.0
                v[unsafe_offset=j * n + i] = 0.0
        else:
            for k in range(i):
                d[unsafe_offset=k] /= scale
                h += d[unsafe_offset=k] * d[unsafe_offset=k]
            var f = d[unsafe_offset=i - 1]
            var g = sqrt(h)
            if f > 0.0:
                g = -g
            e[unsafe_offset=i] = scale * g
            h -= f * g
            d[unsafe_offset=i - 1] = f - g
            for j in range(i):
                e[unsafe_offset=j] = 0.0
            for j in range(i):
                f = d[unsafe_offset=j]
                v[unsafe_offset=j * n + i] = f
                g = e[unsafe_offset=j] + v[unsafe_offset=j * n + j] * f
                for k in range(j + 1, i):
                    var vkj = v[unsafe_offset=k * n + j]
                    g += vkj * d[unsafe_offset=k]
                    e[unsafe_offset=k] += vkj * f
                e[unsafe_offset=j] = g
            f = 0.0
            for j in range(i):
                e[unsafe_offset=j] /= h
                f += e[unsafe_offset=j] * d[unsafe_offset=j]
            var hh = f / (h + h)
            for j in range(i):
                e[unsafe_offset=j] -= hh * d[unsafe_offset=j]
            for j in range(i):
                f = d[unsafe_offset=j]
                g = e[unsafe_offset=j]
                for k in range(j, i):
                    v[unsafe_offset=k * n + j] -= f * e[unsafe_offset=k] + g * d[unsafe_offset=k]
                d[unsafe_offset=j] = v[unsafe_offset=(i - 1) * n + j]
                v[unsafe_offset=i * n + j] = 0.0
        d[unsafe_offset=i] = h

    # Accumulate the Householder reflections.
    for i in range(n - 1):
        v[unsafe_offset=(n - 1) * n + i] = v[unsafe_offset=i * n + i]
        v[unsafe_offset=i * n + i] = 1.0
        var h = d[unsafe_offset=i + 1]
        if h != 0.0:
            for k in range(i + 1):
                d[unsafe_offset=k] = v[unsafe_offset=k * n + i + 1] / h
            for j in range(i + 1):
                var g = 0.0
                for k in range(i + 1):
                    g += v[unsafe_offset=k * n + i + 1] * v[unsafe_offset=k * n + j]
                for k in range(i + 1):
                    v[unsafe_offset=k * n + j] -= g * d[unsafe_offset=k]
        for k in range(i + 1):
            v[unsafe_offset=k * n + i + 1] = 0.0
    for j in range(n):
        d[unsafe_offset=j] = v[unsafe_offset=(n - 1) * n + j]
        v[unsafe_offset=(n - 1) * n + j] = 0.0
    v[unsafe_offset=(n - 1) * n + n - 1] = 1.0

    # Rows become eigenvectors so each QL rotation updates two contiguous rows.
    for i in range(n):
        for j in range(i):
            var value = v[unsafe_offset=i * n + j]
            v[unsafe_offset=i * n + j] = v[unsafe_offset=j * n + i]
            v[unsafe_offset=j * n + i] = value

    for i in range(1, n):
        e[unsafe_offset=i - 1] = e[unsafe_offset=i]
    e[unsafe_offset=n - 1] = 0.0
    var shift = 0.0
    var tst1 = 0.0
    var eps = 2.220446049250313e-16
    for l in range(n):
        tst1 = max(tst1, abs(d[unsafe_offset=l]) + abs(e[unsafe_offset=l]))
        var m = l
        while m < n - 1:
            if abs(e[unsafe_offset=m]) <= eps * tst1:
                break
            m += 1
        if m > l:
            var iterations = 0
            while True:
                iterations += 1
                if iterations > 64:
                    return False
                var g = d[unsafe_offset=l]
                var p = (d[unsafe_offset=l + 1] - g) / (2.0 * e[unsafe_offset=l])
                var r = sqrt(p * p + 1.0)
                if p < 0.0:
                    r = -r
                d[unsafe_offset=l] = e[unsafe_offset=l] / (p + r)
                d[unsafe_offset=l + 1] = e[unsafe_offset=l] * (p + r)
                var dl1 = d[unsafe_offset=l + 1]
                var h = g - d[unsafe_offset=l]
                for i in range(l + 2, n):
                    d[unsafe_offset=i] -= h
                shift += h
                p = d[unsafe_offset=m]
                var c = 1.0
                var c2 = c
                var c3 = c
                var el1 = e[unsafe_offset=l + 1]
                var s = 0.0
                var s2 = 0.0
                for i in range(m - 1, l - 1, -1):
                    c3 = c2
                    c2 = c
                    s2 = s
                    g = c * e[unsafe_offset=i]
                    h = c * p
                    var ei = e[unsafe_offset=i]
                    var scale = max(abs(p), abs(ei))
                    r = scale * sqrt((p / scale) * (p / scale) + (ei / scale) * (ei / scale))
                    e[unsafe_offset=i + 1] = s * r
                    s = ei / r
                    c = p / r
                    p = c * d[unsafe_offset=i] - s * g
                    d[unsafe_offset=i + 1] = h + s * (c * g + s * d[unsafe_offset=i])
                    var low = v.unsafe_offset(i * n)
                    var high = v.unsafe_offset((i + 1) * n)
                    for k in range(n):
                        var upper = high[unsafe_offset=k]
                        var lower = low[unsafe_offset=k]
                        high[unsafe_offset=k] = s * lower + c * upper
                        low[unsafe_offset=k] = c * lower - s * upper
                p = -s * s2 * c3 * el1 * e[unsafe_offset=l] / dl1
                e[unsafe_offset=l] = s * p
                d[unsafe_offset=l] = c * p
                if abs(e[unsafe_offset=l]) <= eps * tst1:
                    break
        d[unsafe_offset=l] += shift
        e[unsafe_offset=l] = 0.0

    for i in range(n - 1):
        var smallest = i
        for j in range(i + 1, n):
            if d[unsafe_offset=j] < d[unsafe_offset=smallest]:
                smallest = j
        if smallest != i:
            var value = d[unsafe_offset=i]
            d[unsafe_offset=i] = d[unsafe_offset=smallest]
            d[unsafe_offset=smallest] = value
            for k in range(n):
                var entry = v[unsafe_offset=i * n + k]
                v[unsafe_offset=i * n + k] = v[unsafe_offset=smallest * n + k]
                v[unsafe_offset=smallest * n + k] = entry
    return True
