from std.collections import List
from std.math import cos, sqrt
from std.os import setenv, unsetenv
from std.tempfile import TemporaryDirectory
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from solver.eigen import symmetric_eigen_ql
from solver.sparse_eigen import SparseEigenModes, sparse_generalized_eigen


comptime PI = 3.141592653589793


struct _Lower(Movable):
    var n: Int
    var col_ptr: List[Int]
    var row_idx: List[Int]
    var stiffness: List[Float64]
    var mass: List[Float64]

    def __init__(out self, n: Int):
        self.n = n
        self.col_ptr = [0]
        self.row_idx = []
        self.stiffness = []
        self.mass = []

    def add(mut self, row: Int, stiffness: Float64, mass: Float64):
        self.row_idx.append(row)
        self.stiffness.append(stiffness)
        self.mass.append(mass)

    def end_column(mut self):
        self.col_ptr.append(len(self.row_idx))

    def times(self, values: List[Float64], x: List[Float64]) -> List[Float64]:
        var y: List[Float64] = []
        y.resize(self.n, 0.0)
        for j in range(self.n):
            for p in range(self.col_ptr[j], self.col_ptr[j + 1]):
                var i = self.row_idx[p]
                y[i] += values[p] * x[j]
                if i != j:
                    y[j] += values[p] * x[i]
        return y^

    def solve(self, modes: Int) raises -> SparseEigenModes:
        return sparse_generalized_eigen(
            self.n, self.col_ptr, self.row_idx, self.stiffness, self.mass, modes
        )


def _chains(count: Int, length: Int, mass: Float64) -> _Lower:
    """`count` uncoupled fixed-fixed spring chains of `length` unit springs."""
    var out = _Lower(count * length)
    for chain in range(count):
        for i in range(length):
            var j = chain * length + i
            out.add(j, 2.0, mass)
            if i + 1 < length:
                out.add(j + 1, -1.0, 0.0)
            out.end_column()
    return out^


def _chain_eigenvalue(length: Int, mode: Int) -> Float64:
    return 2.0 - 2.0 * cos(Float64(mode) * PI / Float64(length + 1))


def _check_pairs(matrix: _Lower, modes: SparseEigenModes, tolerance: Float64) raises:
    var n = matrix.n
    var mass_vectors: List[List[Float64]] = []
    for mode in range(modes.count):
        var x = modes.mode(mode)
        var kx = matrix.times(matrix.stiffness, x)
        var mx = matrix.times(matrix.mass, x)
        var residual = 0.0
        var scale = 0.0
        for i in range(n):
            var r = kx[i] - modes.eigenvalues[mode] * mx[i]
            residual += r * r
            scale += kx[i] * kx[i]
        assert_true(sqrt(residual) <= tolerance * sqrt(scale))
        for other in range(len(mass_vectors)):
            var product = 0.0
            for i in range(n):
                product += x[i] * mass_vectors[other][i]
            assert_true(abs(product) <= 1.0e-9)
        var norm = 0.0
        for i in range(n):
            norm += x[i] * mx[i]
        assert_true(abs(norm - 1.0) <= 1.0e-10)
        mass_vectors.append(mx^)
        if mode > 0:
            assert_true(modes.eigenvalues[mode] >= modes.eigenvalues[mode - 1])


def test_ql_matches_matrix() raises:
    var n = 37
    var a: List[Float64] = []
    a.resize(n * n, 0.0)
    for i in range(n):
        for j in range(i + 1):
            var value = Float64((7 * i + 3 * j) % 13 - 6) / 5.0
            if i == j:
                value += Float64(i % 4)
            a[i * n + j] = value
            a[j * n + i] = value
    var original = a.copy()
    var values: List[Float64] = []
    assert_true(symmetric_eigen_ql(a, n, values))
    for mode in range(n):
        if mode > 0:
            assert_true(values[mode] >= values[mode - 1])
        var norm = 0.0
        for i in range(n):
            var sum = 0.0
            for j in range(n):
                sum += original[i * n + j] * a[mode * n + j]
            var r = sum - values[mode] * a[mode * n + i]
            assert_true(abs(r) <= 1.0e-11)
            norm += a[mode * n + i] * a[mode * n + i]
        assert_true(abs(norm - 1.0) <= 1.0e-12)


def test_chain_matches_closed_form() raises:
    var length = 300
    var matrix = _chains(1, length, 1.0)
    var modes = matrix.solve(8)
    assert_true(modes.usable())
    assert_equal(modes.count, 8)
    for mode in range(8):
        var expected = _chain_eigenvalue(length, mode + 1)
        assert_true(abs(modes.eigenvalues[mode] - expected) <= 1.0e-10 * expected)
    _check_pairs(matrix, modes, 1.0e-9)


def test_repeated_eigenvalues_within_the_block() raises:
    # Each eigenvalue repeats six times and the block holds all six copies.
    var matrix = _chains(6, 40, 2.0)
    var modes = matrix.solve(12)
    assert_true(modes.usable())
    assert_equal(modes.count, 12)
    for mode in range(12):
        var expected = _chain_eigenvalue(40, mode // 6 + 1) / 2.0
        assert_true(abs(modes.eigenvalues[mode] - expected) <= 1.0e-10 * expected)
    _check_pairs(matrix, modes, 1.0e-9)


def test_repeated_eigenvalues_beyond_the_block() raises:
    # Forty copies of the lowest eigenvalue, more than one block can hold.
    var matrix = _chains(40, 12, 1.0)
    var modes = matrix.solve(30)
    assert_true(modes.usable())
    assert_equal(modes.count, 30)
    var expected = _chain_eigenvalue(12, 1)
    for mode in range(30):
        assert_true(abs(modes.eigenvalues[mode] - expected) <= 1.0e-10 * expected)
    _check_pairs(matrix, modes, 1.0e-9)

    modes = matrix.solve(50)
    assert_true(modes.usable())
    assert_equal(modes.count, 50)
    for mode in range(50):
        expected = _chain_eigenvalue(12, 1 if mode < 40 else 2)
        assert_true(abs(modes.eigenvalues[mode] - expected) <= 1.0e-10 * expected)


def test_repeated_eigenvalue_at_the_cutoff_keeps_the_search_narrow() raises:
    # Four hundred copies of the lowest eigenvalue and twenty wanted. The
    # copies left over are not missing modes, so one pass is enough.
    var matrix = _chains(400, 6, 1.0)
    var modes = matrix.solve(20)
    assert_true(modes.usable())
    assert_equal(modes.count, 20)
    var expected = _chain_eigenvalue(6, 1)
    for mode in range(20):
        assert_true(abs(modes.eigenvalues[mode] - expected) <= 1.0e-10 * expected)
    _check_pairs(matrix, modes, 1.0e-9)
    # Reaching all four hundred copies takes at least one solve for each.
    assert_true(modes.solves < 400)


def test_request_above_the_size_returns_every_mode() raises:
    var length = 20
    var matrix = _chains(1, length, 1.0)
    var modes = matrix.solve(length + 1)
    assert_true(modes.usable())
    assert_equal(modes.count, length)
    for mode in range(length):
        var expected = _chain_eigenvalue(length, mode + 1)
        assert_true(abs(modes.eigenvalues[mode] - expected) <= 1.0e-10 * expected)
    _check_pairs(matrix, modes, 1.0e-9)

    # Every mode of the identity pair is a copy of one eigenvalue.
    var identity = _Lower(length)
    for _ in range(length):
        identity.add(len(identity.row_idx), 1.0, 1.0)
        identity.end_column()
    modes = identity.solve(length + 1)
    assert_true(modes.usable())
    assert_equal(modes.count, length)
    for mode in range(length):
        assert_true(abs(modes.eigenvalues[mode] - 1.0) <= 1.0e-12)


def test_massless_dofs_limit_the_mode_count() raises:
    var length = 120
    var matrix = _chains(1, length, 0.0)
    var massive = 0
    for j in range(length):
        if j % 17 == 3:
            matrix.mass[matrix.col_ptr[j]] = 1.0 + Float64(j) / 50.0
            massive += 1
    var modes = matrix.solve(4)
    assert_true(modes.usable())
    assert_equal(modes.count, 4)
    _check_pairs(matrix, modes, 1.0e-9)

    modes = matrix.solve(massive + 5)
    assert_true(modes.usable())
    assert_equal(modes.count, massive)
    _check_pairs(matrix, modes, 1.0e-9)


def test_consistent_mass_and_sign() raises:
    var length = 90
    var matrix = _chains(1, length, 4.0)
    for j in range(length - 1):
        matrix.mass[matrix.col_ptr[j] + 1] = 1.0
    var modes = matrix.solve(5)
    assert_true(modes.usable())
    assert_equal(modes.count, 5)
    _check_pairs(matrix, modes, 1.0e-9)
    # The first mode of a chain has one sign throughout.
    var first = modes.mode(0)
    for i in range(length):
        assert_true(first[i] > 0.0)


def test_indefinite_stiffness_is_reported() raises:
    var matrix = _chains(1, 30, 1.0)
    matrix.stiffness[matrix.col_ptr[11]] = -2.0
    var modes = matrix.solve(3)
    assert_false(modes.positive_definite)
    assert_false(modes.usable())


def _trace_word(data: List[UInt8], index: Int) -> Int:
    var value = 0
    for b in range(8):
        value |= Int(data[8 * index + b]) << (8 * b)
    return value


def _trace_record_counts(data: List[UInt8]) raises -> List[Int]:
    """Count the pattern, tangent and solve records (tags 1, 2, 3) of a linear trace."""
    var counts: List[Int] = [0, 0, 0]
    var words = len(data) // 8
    assert_equal(len(data), 8 * words)
    var n = 0
    var nnz = 0
    var word = 0
    while word < words:
        var tag = _trace_word(data, word)
        assert_true(tag >= 1 and tag <= 3)
        counts[tag - 1] += 1
        if tag == 1:
            n = _trace_word(data, word + 1)
            nnz = _trace_word(data, word + 2)
            word += 3 + (n + 1) + nnz
        elif tag == 2:
            word += 1 + nnz
        else:
            word += 1 + 2 * n
    assert_equal(word, words)
    return counts^


def test_linear_trace_records_every_solve() raises:
    # Block Lanczos solves several right-hand sides per call. A linear
    # trace must still hold one solve record per solve, so a replay of the
    # capture covers all of them. Twelve modes use 8- and 4-wide batches.
    var matrix = _chains(6, 40, 2.0)
    var modes = SparseEigenModes()
    var traced = False
    var data: List[UInt8] = []
    # TemporaryDirectory swallows an error raised inside its block, so the
    # block only runs the traced solve and every check follows it.
    with TemporaryDirectory() as directory:
        var path = directory + "/trace.bin"
        traced = setenv("STRUT_LINEAR_TRACE", path)
        try:
            modes = matrix.solve(12)
        finally:
            _ = unsetenv("STRUT_LINEAR_TRACE")
        with open(path, "r") as file:
            data = file.read_bytes()
    assert_true(traced)
    assert_true(modes.usable())
    assert_equal(modes.count, 12)
    var counts = _trace_record_counts(data)
    assert_equal(counts[0], 1)
    assert_equal(counts[1], 1)
    assert_true(modes.solves > 12)
    assert_equal(counts[2], modes.solves)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
