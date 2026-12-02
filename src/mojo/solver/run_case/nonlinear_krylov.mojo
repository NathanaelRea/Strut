from std.collections import List
from solver.run_case.helpers import _copy_nonlinear_vector
from solver.run_case.nonlinear_krylov_qr import krylov_apply_qr_acceleration

from solver.simd_contiguous import dot_float64_contiguous


@always_inline
def default_krylov_max_dim(max_dim: Int) -> Int:
    if max_dim < 1:
        return 3
    return max_dim


@always_inline
def _dense_flat_index(size: Int, row: Int, col: Int) -> Int:
    return row * size + col


def _ensure_dense_flat_storage(mut values: List[Float64], size: Int):
    var count = size * size
    if len(values) != count:
        values.resize(count, 0.0)


def _solve_dense_flat_system(
    matrix_flat: List[Float64],
    rhs: List[Float64],
    mut solution_out: List[Float64],
    mut factor_work: List[Float64],
    mut rhs_work: List[Float64],
) -> Bool:
    var n = len(rhs)
    if len(matrix_flat) != n * n:
        return False
    solution_out.resize(n, 0.0)
    _ensure_dense_flat_storage(factor_work, n)
    rhs_work.resize(n, 0.0)
    for i in range(n * n):
        factor_work[i] = matrix_flat[i]
    for i in range(n):
        rhs_work[i] = rhs[i]

    var eps = 1.0e-18
    for i in range(n):
        var pivot = i
        var max_val = abs(factor_work[_dense_flat_index(n, i, i)])
        for row in range(i + 1, n):
            var candidate = abs(factor_work[_dense_flat_index(n, row, i)])
            if candidate > max_val:
                max_val = candidate
                pivot = row
        if max_val <= eps:
            return False
        if pivot != i:
            for col in range(n):
                var idx_a = _dense_flat_index(n, i, col)
                var idx_b = _dense_flat_index(n, pivot, col)
                var tmp = factor_work[idx_a]
                factor_work[idx_a] = factor_work[idx_b]
                factor_work[idx_b] = tmp
            var rhs_tmp = rhs_work[i]
            rhs_work[i] = rhs_work[pivot]
            rhs_work[pivot] = rhs_tmp

        var diag = factor_work[_dense_flat_index(n, i, i)]
        for row in range(i + 1, n):
            var factor = factor_work[_dense_flat_index(n, row, i)] / diag
            factor_work[_dense_flat_index(n, row, i)] = 0.0
            if factor == 0.0:
                continue
            for col in range(i + 1, n):
                factor_work[_dense_flat_index(n, row, col)] -= (
                    factor * factor_work[_dense_flat_index(n, i, col)]
                )
            rhs_work[row] -= factor * rhs_work[i]

    for i in range(n - 1, -1, -1):
        var sum = rhs_work[i]
        for col in range(i + 1, n):
            sum -= factor_work[_dense_flat_index(n, i, col)] * solution_out[col]
        var diag = factor_work[_dense_flat_index(n, i, i)]
        if abs(diag) <= eps:
            return False
        solution_out[i] = sum / diag
    return True


struct KrylovHistory(Movable):
    var updates: List[List[Float64]]
    var directions: List[List[Float64]]
    var recycled: List[List[Float64]]

    var normal_matrix_flat: List[Float64]
    var normal_rhs: List[Float64]
    var coeffs: List[Float64]
    var factor_work: List[Float64]
    var rhs_work: List[Float64]
    var qr_columns: List[List[Float64]]
    var qr_rhs: List[Float64]

    def __init__(out self):
        self.updates = []
        self.directions = []
        self.recycled = []
        self.normal_matrix_flat = []
        self.normal_rhs = []
        self.coeffs = []
        self.factor_work = []
        self.rhs_work = []
        self.qr_columns = []
        self.qr_rhs = []

    def reset(mut self):
        while len(self.updates) > 0:
            self.recycled.append(self.updates.pop())
        while len(self.directions) > 0:
            self.recycled.append(self.directions.pop())

    def _save(mut self, source: List[Float64], count: Int) -> List[Float64]:
        var row = List[Float64]()
        if len(self.recycled) > 0:
            row = self.recycled.pop()
        _copy_nonlinear_vector(row, source, count)
        return row^

    def push(mut self, direction: List[Float64], update: List[Float64], count: Int):
        var saved_update = self._save(update, count)
        var saved_direction = self._save(direction, count)
        self.updates.append(saved_update^)
        self.directions.append(saved_direction^)

    def accelerate(mut self, mut update: List[Float64], count: Int) -> Bool:
        var k = len(self.updates)
        if k == 0:
            return True
        if len(self.directions) != k:
            return False

        var latest = k - 1
        for i in range(count):
            self.directions[latest][i] -= update[i]

        _ensure_dense_flat_storage(self.normal_matrix_flat, k)
        self.normal_rhs.resize(k, 0.0)
        self.coeffs.resize(k, 0.0)
        for i in range(k * k):
            self.normal_matrix_flat[i] = 0.0

        var max_diag = 0.0
        for i in range(k):
            var rhs_value = dot_float64_contiguous(self.directions[i], update, count)
            self.normal_rhs[i] = rhs_value
            for j in range(i, k):
                var value = dot_float64_contiguous(self.directions[i], self.directions[j], count)
                self.normal_matrix_flat[_dense_flat_index(k, i, j)] = value
                self.normal_matrix_flat[_dense_flat_index(k, j, i)] = value
                if i == j and value > max_diag:
                    max_diag = value
            if max_diag < self.normal_matrix_flat[_dense_flat_index(k, i, i)]:
                max_diag = self.normal_matrix_flat[_dense_flat_index(k, i, i)]
        var regularization = 1.0e-18
        if max_diag > 0.0:
            regularization = max_diag * 1.0e-12
            if regularization < 1.0e-18:
                regularization = 1.0e-18
        for i in range(k):
            self.normal_matrix_flat[_dense_flat_index(k, i, i)] += regularization

        if not _solve_dense_flat_system(
            self.normal_matrix_flat,
            self.normal_rhs,
            self.coeffs,
            self.factor_work,
            self.rhs_work,
        ):
            return False

        for j in range(k):
            var coeff = self.coeffs[j]
            if coeff == 0.0:
                continue
            for i in range(count):
                update[i] += coeff * (self.updates[j][i] - self.directions[j][i])
        return True

    def accelerate_qr(mut self, mut update: List[Float64]):
        krylov_apply_qr_acceleration(
            update, self.updates, self.directions, self.qr_columns, self.qr_rhs
        )
