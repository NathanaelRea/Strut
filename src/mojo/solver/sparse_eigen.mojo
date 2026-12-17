"""Lowest modes of `K x = lambda M x` for sparse symmetric `K` and `M`.

`K` must be positive definite and `M` positive semidefinite. The solver
factors `K` once and runs block Lanczos on `K^-1 M` in the `M` inner product,
with full reorthogonalization and thick restarts. The largest eigenvalues
`theta` of that operator are the reciprocals of the smallest `lambda`, so the
wanted modes converge first and massless DOFs need no artificial mass.

A block of `b` start vectors resolves an eigenvalue of multiplicity up to `b`.
When more modes are wanted than the block holds, the inertia of
`K - sigma M` just below the last mode confirms that no lower one was
skipped. Eigenvalues within the inertia margin of the last one count as
copies of it.
"""

from heuristics import (
    SPARSE_EIGEN_EXTRA_BLOCKS,
    SPARSE_EIGEN_BLOCK_MAX,
    SPARSE_EIGEN_MIN_CAPACITY,
)
from std.collections import List
from std.math import fma, sqrt

from solver.eigen import symmetric_eigen_ql
from solver.huge_pages import resize_huge
from solver.parallel import unsafe_untrack
from solver.simd_contiguous import FLOAT64_REDUCTION_WIDTH, FLOAT64_SIMD_WIDTH
from solver.sparse_ldlt import SparseLDLT
from solver.sparse_pattern import SparsePattern, build_lower_csc
from solver.threads import solver_thread_count


# A Ritz pair is accepted when its residual estimate is this small relative
# to its own value, or reaches the rounding floor of the operator.
comptime _RESIDUAL_RELATIVE = 1.0e-13
comptime _RESIDUAL_ABSOLUTE = 2.0e-15
# Modes this far below the largest `theta` count as infinite, as in the dense
# solver.
comptime _FINITE_RATIO = 1.0e-12
# A candidate basis vector that loses this much of its norm to the existing
# basis carries no new direction.
comptime _DROP_RATIO = 1.0e-10
comptime _MAX_EXPANSIONS = 500
comptime _INERTIA_MARGIN = 1.0e-6


comptime _Column = Pointer[Float64, MutUntrackedOrigin]


@always_inline
def _dot(lhs: _Column, rhs: _Column, count: Int) -> Float64:
    comptime lanes = FLOAT64_REDUCTION_WIDTH
    var total = SIMD[DType.float64, lanes](0.0)
    var i = 0
    while i + lanes <= count:
        total = fma(
            lhs.unsafe_load[width=lanes, alignment=1](i),
            rhs.unsafe_load[width=lanes, alignment=1](i),
            total,
        )
        i += lanes
    var value = total.reduce_add()
    for j in range(i, count):
        value += lhs[unsafe_offset=j] * rhs[unsafe_offset=j]
    return value


@always_inline
def _axpy(dst: _Column, src: _Column, alpha: Float64, count: Int):
    comptime width = FLOAT64_SIMD_WIDTH
    var scale = SIMD[DType.float64, width](alpha)
    var i = 0
    while i + width <= count:
        dst.unsafe_store[width=width, alignment=1](
            i,
            fma(
                scale,
                src.unsafe_load[width=width, alignment=1](i),
                dst.unsafe_load[width=width, alignment=1](i),
            ),
        )
        i += width
    for k in range(i, count):
        dst[unsafe_offset=k] += alpha * src[unsafe_offset=k]


@always_inline
def _scale(dst: _Column, alpha: Float64, count: Int):
    for k in range(count):
        dst[unsafe_offset=k] *= alpha


struct SparseEigenModes(Movable):
    """Modes in ascending `lambda`, `M`-normalized, one after another in `vectors`.

    `count` is below the request only when `K^-1 M` has fewer finite modes.
    """

    var positive_definite: Bool
    var converged: Bool
    var count: Int
    var eigenvalues: List[Float64]
    var vectors: List[Float64]
    var solves: Int
    var restarts: Int

    def __init__(out self):
        self.positive_definite = False
        self.converged = False
        self.count = 0
        self.eigenvalues = []
        self.vectors = []
        self.solves = 0
        self.restarts = 0

    def usable(self) -> Bool:
        return self.positive_definite and self.converged

    def mode(self, index: Int) -> List[Float64]:
        var n = len(self.vectors) // max(self.count, 1)
        var out: List[Float64] = []
        out.resize(n, 0.0)
        for i in range(n):
            out[i] = self.vectors[index * n + i]
        return out^


struct _SymmetricOperator(Movable):
    """A symmetric matrix as its diagonal plus the nonzero strict lower triangle."""

    var n: Int
    var diagonal: List[Float64]
    var col_start: List[Int]
    var rows: List[Int]
    var values: List[Float64]

    def __init__(out self, n: Int, col_ptr: List[Int], row_idx: List[Int], values: List[Float64]):
        self.n = n
        self.diagonal = []
        self.diagonal.resize(n, 0.0)
        self.col_start = []
        self.col_start.resize(n + 1, 0)
        self.rows = []
        self.values = []
        for j in range(n):
            for p in range(col_ptr[j], col_ptr[j + 1]):
                var i = row_idx[p]
                var value = values[p]
                if i == j:
                    self.diagonal[j] = value
                elif value != 0.0:
                    self.rows.append(i)
                    self.values.append(value)
            self.col_start[j + 1] = len(self.rows)

    def apply(self, x: List[Float64], x_start: Int, mut y: List[Float64], y_start: Int):
        var n = self.n
        for i in range(n):
            y[y_start + i] = self.diagonal[i] * x[x_start + i]
        if len(self.rows) == 0:
            return
        for j in range(n):
            var xj = x[x_start + j]
            var sum = 0.0
            for p in range(self.col_start[j], self.col_start[j + 1]):
                var i = self.rows[p]
                var value = self.values[p]
                y[y_start + i] += value * xj
                sum += value * x[x_start + i]
            y[y_start + j] += sum


struct _Random:
    """SplitMix64, so the start block is the same on every run and machine."""

    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed

    def next(mut self) -> Float64:
        self.state += 0x9E3779B97F4A7C15
        var z = self.state
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        z = z ^ (z >> 31)
        # 53 uniform bits mapped to (-1, 1).
        return (Float64(Int(z >> 11)) + 0.5) / 4503599627370496.0 - 1.0


def _sign_weight(index: Int) -> Float64:
    # Near-uniform weights with a fixed perturbation, so an antisymmetric
    # shape still has a weighted sum well away from zero.
    var z = UInt64(index) * 0x9E3779B97F4A7C15 + 0xD1B54A32D192ED03
    z = (z ^ (z >> 29)) * 0xBF58476D1CE4E5B9
    z = z ^ (z >> 32)
    return 0.75 + 0.5 * (Float64(Int(z >> 11)) / 9007199254740992.0)


struct _Lanczos(Movable):
    """Basis `V`, its mass products `M V`, and the projection `V^T M K^-1 M V`.

    Columns `[0, expanded)` have had the operator applied. Columns
    `[expanded, size)` are the newest block, which the next expansion consumes.
    """

    var n: Int
    var block: Int
    var columns: Int
    var basis: List[Float64]
    var mass_basis: List[Float64]
    var rhs: List[Float64]
    var solution: List[Float64]
    var block_rhs: List[Float64]
    var block_solution: List[Float64]
    var projected: List[Float64]
    var coefficients: List[Float64]
    var pass_coefficients: List[Float64]
    var coupling: List[Float64]
    var ritz: List[Float64]
    var theta: List[Float64]
    var scratch: List[Float64]
    var expanded: Int
    var size: Int
    var solves: Int

    def __init__(out self, n: Int, block: Int, capacity: Int):
        self.n = n
        self.block = block
        self.columns = capacity + block
        self.basis = []
        resize_huge(self.basis, n * self.columns, 0.0)
        self.mass_basis = []
        resize_huge(self.mass_basis, n * self.columns, 0.0)
        self.rhs = []
        self.rhs.resize(n, 0.0)
        self.solution = []
        self.solution.resize(n, 0.0)
        self.block_rhs = []
        self.block_rhs.resize(n * block, 0.0)
        self.block_solution = []
        self.block_solution.resize(n * block, 0.0)
        self.projected = []
        self.projected.resize(self.columns * self.columns, 0.0)
        self.coefficients = []
        self.coefficients.resize(self.columns, 0.0)
        self.pass_coefficients = []
        self.pass_coefficients.resize(self.columns, 0.0)
        self.coupling = []
        self.coupling.resize(block * block, 0.0)
        self.ritz = []
        self.ritz.resize(self.columns * self.columns, 0.0)
        self.theta = []
        self.scratch = []
        self.expanded = 0
        self.size = 0
        self.solves = 0

    @always_inline
    def _vector(mut self, column: Int) -> _Column:
        return unsafe_untrack(self.basis.unsafe_ptr()).unsafe_offset(column * self.n)

    @always_inline
    def _mass_vector(mut self, column: Int) -> _Column:
        return unsafe_untrack(self.mass_basis.unsafe_ptr()).unsafe_offset(column * self.n)

    def _solve_into(mut self, mut factor: SparseLDLT, column: Int):
        """Write `K^-1 rhs` to basis column `column`."""
        factor.solve(self.rhs, self.solution)
        self.solves += 1
        var destination = self._vector(column)
        for i in range(self.n):
            destination[unsafe_offset=i] = self.solution[i]

    def _orthogonalize(mut self, column: Int, against: Int) -> Float64:
        """Two classical Gram-Schmidt passes in the `M` inner product.

        Leaves the summed coefficients in `coefficients` and returns their
        squared norm.
        """
        var n = self.n
        var target = self._vector(column)
        for j in range(against):
            self.coefficients[j] = 0.0
        for _ in range(2):
            # Take every coefficient from the same vector before updating it.
            for j in range(against):
                self.pass_coefficients[j] = _dot(self._mass_vector(j), target, n)
            for j in range(against):
                var coefficient = self.pass_coefficients[j]
                self.coefficients[j] += coefficient
                _axpy(target, self._vector(j), -coefficient, n)
        var removed = 0.0
        for j in range(against):
            removed += self.coefficients[j] * self.coefficients[j]
        return removed

    def _accept(mut self, mass: _SymmetricOperator, column: Int, removed: Float64) -> Float64:
        """Normalize `column` and store its mass product.

        Returns its norm before scaling, or zero when the column added no
        direction and was left unnormalized.
        """
        var n = self.n
        mass.apply(self.basis, column * n, self.mass_basis, column * n)
        var squared = _dot(self._vector(column), self._mass_vector(column), n)
        if not (squared > 0.0) or squared <= _DROP_RATIO * _DROP_RATIO * (removed + squared):
            return 0.0
        var norm = sqrt(squared)
        _scale(self._vector(column), 1.0 / norm, n)
        _scale(self._mass_vector(column), 1.0 / norm, n)
        return norm

    def _add_random(
        mut self,
        mut factor: SparseLDLT,
        mass: _SymmetricOperator,
        mut random: _Random,
        column: Int,
    ) -> Bool:
        """Put `K^-1 M r` for a random `r` at `column`, orthonormal to the basis before it."""
        for i in range(self.n):
            self.solution[i] = random.next()
        mass.apply(self.solution, 0, self.rhs, 0)
        self._solve_into(factor, column)
        var removed = self._orthogonalize(column, column)
        return self._accept(mass, column, removed) > 0.0

    def _add_random_block(
        mut self,
        mut factor: SparseLDLT,
        mass: _SymmetricOperator,
        mut random: _Random,
        count: Int,
        start_column: Int,
    ) -> Int:
        """Generate `count` random vectors, solve them together, and orthonormalize in order."""
        var n = self.n
        for c in range(count):
            for i in range(n):
                self.solution[i] = random.next()
            mass.apply(self.solution, 0, self.block_rhs, c * n)
        factor.solve_block(self.block_rhs, self.block_solution, count)
        self.solves += count
        var accepted = 0
        var solved = self.block_solution.unsafe_ptr()
        for c in range(count):
            var target = start_column + accepted
            var destination = self._vector(target)
            var source = solved.unsafe_offset(c * n)
            for i in range(n):
                destination[unsafe_offset=i] = source[unsafe_offset=i]
            var removed = self._orthogonalize(target, target)
            if self._accept(mass, target, removed) > 0.0:
                accepted += 1
        return accepted

    def _expand(
        mut self, mut factor: SparseLDLT, mass: _SymmetricOperator, mut random: _Random
    ) -> Int:
        """Apply the operator to the newest block and orthonormalize the result.

        Fills that block's columns of the projection and its coupling to the
        candidate block, which lands in the columns from `size`. Returns the
        candidate count.
        """
        var n = self.n
        var columns = self.columns
        var first = self.expanded
        var count = self.size - first
        var accepted = 0
        for p in range(self.block * self.block):
            self.coupling[p] = 0.0
        if count > 0:
            factor.solve_block(
                self.mass_basis, self.block_solution, count, rhs_offset=first * n, x_offset=0
            )
            self.solves += count
        var solved = self.block_solution.unsafe_ptr()
        for c in range(count):
            var target = self.size + accepted
            var destination = self._vector(target)
            var source = solved.unsafe_offset(c * n)
            for i in range(n):
                destination[unsafe_offset=i] = source[unsafe_offset=i]
            var removed = self._orthogonalize(target, target)
            for j in range(self.size):
                self.projected[j * columns + first + c] = self.coefficients[j]
                self.projected[(first + c) * columns + j] = self.coefficients[j]
            for p in range(accepted):
                self.coupling[p * self.block + c] = self.coefficients[self.size + p]
            var norm = self._accept(mass, target, removed)
            if norm > 0.0:
                self.coupling[accepted * self.block + c] = norm
                accepted += 1
        self.expanded = self.size
        # Fresh directions keep the block full, so a subspace that closed
        # early still reaches every copy of a repeated eigenvalue.
        var missing = self.block - accepted
        if missing > 0:
            if self.expanded + self.block <= n:
                accepted += self._add_random_block(
                    factor, mass, random, missing, self.expanded + accepted
                )
            else:
                for _ in range(missing):
                    if self.expanded + accepted >= n:
                        break
                    if self._add_random(factor, mass, random, self.expanded + accepted):
                        accepted += 1
        return accepted

    def _ritz(mut self) -> Bool:
        var e = self.expanded
        var columns = self.columns
        for i in range(e):
            for j in range(e):
                self.ritz[i * e + j] = self.projected[i * columns + j]
        return symmetric_eigen_ql(self.ritz, e, self.theta)

    def _residual(self, mode: Int, block_start: Int, candidates: Int) -> Float64:
        """Residual estimate of the `mode`-th largest Ritz pair."""
        var e = self.expanded
        var row = (e - 1 - mode) * e
        var squared = 0.0
        for p in range(candidates):
            var sum = 0.0
            for c in range(e - block_start):
                sum += self.coupling[p * self.block + c] * self.ritz[row + block_start + c]
            squared += sum * sum
        return sqrt(squared)

    def _combine(mut self, mode: Int, mass_product: Bool, destination: _Column):
        """Write the `mode`-th largest Ritz vector, or its mass product."""
        var n = self.n
        var e = self.expanded
        var row = (e - 1 - mode) * e
        for i in range(n):
            destination[unsafe_offset=i] = 0.0
        for j in range(e):
            var source = self._mass_vector(j) if mass_product else self._vector(j)
            _axpy(destination, source, self.ritz[row + j], n)

    def _restart(mut self, keep: Int, candidates: Int):
        """Replace the expanded basis by its `keep` leading Ritz vectors."""
        var n = self.n
        var e = self.expanded
        var columns = self.columns
        resize_huge(self.scratch, n * keep, 0.0)
        var scratch = unsafe_untrack(self.scratch.unsafe_ptr())
        for pass_index in range(2):
            var mass_product = pass_index == 1
            for q in range(keep):
                self._combine(q, mass_product, scratch.unsafe_offset(q * n))
            var destination = self._mass_vector(0) if mass_product else self._vector(0)
            for p in range(n * keep):
                destination[unsafe_offset=p] = scratch[unsafe_offset=p]
        for c in range(candidates):
            var vector = self._vector(keep + c)
            var vector_source = self._vector(e + c)
            var mass_vector = self._mass_vector(keep + c)
            var mass_source = self._mass_vector(e + c)
            for i in range(n):
                vector[unsafe_offset=i] = vector_source[unsafe_offset=i]
                mass_vector[unsafe_offset=i] = mass_source[unsafe_offset=i]
        for p in range(columns * columns):
            self.projected[p] = 0.0
        for q in range(keep):
            self.projected[q * columns + q] = self.theta[e - 1 - q]
        self.expanded = keep


def _lanczos_modes(
    mut factor: SparseLDLT,
    mass: _SymmetricOperator,
    n: Int,
    target: Int,
    seed: UInt64,
    mut result: SparseEigenModes,
):
    var block = min(min(target, SPARSE_EIGEN_BLOCK_MAX), n)
    var capacity = min(
        n, max(target + SPARSE_EIGEN_EXTRA_BLOCKS * block, SPARSE_EIGEN_MIN_CAPACITY)
    )
    var keep = min(target + block, capacity - block)
    var state = _Lanczos(n, block, capacity)
    var random = _Random(seed)
    result.converged = False
    result.count = 0
    result.eigenvalues.clear()
    result.vectors.clear()

    state.size = state._add_random_block(factor, mass, random, block, 0)

    var found = 0
    var done = state.size == 0
    if not done:
        for _ in range(_MAX_EXPANSIONS):
            var block_start = state.expanded
            var candidates = state._expand(factor, mass, random)
            if not state._ritz():
                break
            var e = state.expanded
            var largest = state.theta[e - 1]
            found = 0
            if not (largest > 0.0):
                done = True
                break
            # Ritz values descend, so the first one that is unconverged or
            # not finite ends the count.
            var settled = True
            var available = min(target, e)
            for mode in range(available):
                var theta = state.theta[e - 1 - mode]
                if candidates > 0:
                    var bound = max(_RESIDUAL_RELATIVE * abs(theta), _RESIDUAL_ABSOLUTE * largest)
                    if state._residual(mode, block_start, candidates) > bound:
                        settled = False
                        break
                if theta <= _FINITE_RATIO * largest:
                    break
                found += 1
            # With no candidate the basis spans the range of the operator.
            # A settled count below the basis size means the next mode is
            # not finite.
            if candidates == 0 or (settled and (found == target or found < available)):
                done = True
                break
            if e + candidates > capacity:
                if keep >= target and keep < e:
                    state._restart(keep, candidates)
                    result.restarts += 1
                else:
                    break
            state.size = state.expanded + candidates

    result.solves += state.solves
    if not done:
        return

    # One more application of the operator removes the components outside
    # its range that rounding leaves in a Ritz vector.
    var mass_vector: List[Float64] = []
    mass_vector.resize(n, 0.0)
    result.vectors.resize(n * found, 0.0)
    var e = state.expanded
    var start_mode = 0
    while start_mode < found:
        var chunk = min(state.block, found - start_mode)
        var rhs_ptr = unsafe_untrack(state.block_rhs.unsafe_ptr())
        for c in range(chunk):
            state._combine(start_mode + c, True, rhs_ptr.unsafe_offset(c * n))
        factor.solve_block(state.block_rhs, state.block_solution, chunk)
        for c in range(chunk):
            var mode = start_mode + c
            var sol_base = c * n
            # Count each solve as it is consumed, so an early return reports
            # the same total as the one-solve-per-mode loop it replaces.
            result.solves += 1
            mass.apply(state.block_solution, sol_base, mass_vector, 0)
            var squared = 0.0
            var weighted = 0.0
            for i in range(n):
                var value = state.block_solution[sol_base + i]
                squared += value * mass_vector[i]
                weighted += _sign_weight(i) * value
            if not (squared > 0.0):
                return
            var scale = 1.0 / sqrt(squared)
            if weighted < 0.0:
                scale = -scale
            for i in range(n):
                result.vectors[mode * n + i] = scale * state.block_solution[sol_base + i]
            result.eigenvalues.append(1.0 / state.theta[e - 1 - mode])
        start_mode += chunk
    result.count = found
    result.converged = True


def _count_below(
    n: Int,
    col_ptr: List[Int],
    row_idx: List[Int],
    stiffness: List[Float64],
    mass: List[Float64],
    sigma: Float64,
    threads: Int,
) raises -> Int:
    """Number of eigenvalues below `sigma`, or -1 when the factorization fails."""
    var shifted: List[Float64] = []
    resize_huge(shifted, len(stiffness), 0.0)
    for p in range(len(stiffness)):
        shifted[p] = stiffness[p] - sigma * mass[p]
    var factor = SparseLDLT(threads)
    factor.analyze(n, col_ptr, row_idx)
    if not factor.factorize(shifted):
        return -1
    return factor.negative_pivots()


def sparse_generalized_eigen(
    n: Int,
    col_ptr: List[Int],
    row_idx: List[Int],
    stiffness: List[Float64],
    mass: List[Float64],
    num_modes: Int,
) raises -> SparseEigenModes:
    """Solve for the `num_modes` smallest finite `lambda`.

    `col_ptr` and `row_idx` describe the lower triangle by columns, with every
    diagonal entry present, and both value arrays follow that layout.
    `positive_definite` is False when `K` has a zero or negative pivot, and
    `converged` is False when the iteration stalls. The caller then needs
    another solver.
    """
    var result = SparseEigenModes()
    if n == 0 or num_modes <= 0:
        result.positive_definite = True
        result.converged = True
        return result^
    var threads = solver_thread_count()
    var factor = SparseLDLT(threads)
    factor.analyze(n, col_ptr, row_idx)
    if not factor.factorize(stiffness) or factor.negative_pivots() > 0:
        return result^
    result.positive_definite = True
    var mass_operator = _SymmetricOperator(n, col_ptr, row_idx, mass)

    var wanted = min(num_modes, n)
    var target = wanted
    var seed: UInt64 = 0x5DEECE66D
    for _ in range(3):
        _lanczos_modes(factor, mass_operator, n, target, seed, result)
        if not result.converged or result.count < target or wanted <= SPARSE_EIGEN_BLOCK_MAX:
            break
        # More modes than the block holds: count the eigenvalues below a
        # shift just under the last one. The shift sits below rather than
        # above so that further copies of the last eigenvalue, which are not
        # wanted, do not count as missing.
        var last = result.eigenvalues[wanted - 1]
        var sigma = last * (1.0 - _INERTIA_MARGIN)
        var below = _count_below(n, col_ptr, row_idx, stiffness, mass, sigma, threads)
        if below < 0:
            sigma = last * (1.0 - 0.5 * _INERTIA_MARGIN)
            below = _count_below(n, col_ptr, row_idx, stiffness, mass, sigma, threads)
        if below < 0:
            # Without an inertia count nothing confirms the modes.
            result.converged = False
            break
        var computed = 0
        for i in range(result.count):
            if result.eigenvalues[i] < sigma:
                computed += 1
        if below <= computed:
            break
        # Some lower mode is missing. Ask for that many more.
        result.converged = False
        target = min(n, target + below - computed)
        seed += 0x2545F4914F6CDD1D
    if result.converged and result.count > wanted:
        result.count = wanted
        result.eigenvalues.resize(wanted, 0.0)
        result.vectors.resize(n * wanted, 0.0)
    return result^


def sparse_pattern_eigen(
    pattern: SparsePattern, stiffness: List[Float64], mass: List[Float64], num_modes: Int
) raises -> SparseEigenModes:
    """`sparse_generalized_eigen` for two symmetric value arrays over `pattern`."""
    var col_start: List[Int] = []
    var row_index: List[Int] = []
    var slot: List[Int] = []
    build_lower_csc(pattern, col_start, row_index, slot)
    var k_values: List[Float64] = []
    var m_values: List[Float64] = []
    resize_huge(k_values, len(slot), 0.0)
    resize_huge(m_values, len(slot), 0.0)
    for p in range(len(slot)):
        k_values[p] = stiffness[slot[p]]
        m_values[p] = mass[slot[p]]
    return sparse_generalized_eigen(pattern.n, col_start, row_index, k_values, m_values, num_modes)
