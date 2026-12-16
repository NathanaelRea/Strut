"""Check repeated GPU factorizations, including failure and recovery."""

from std.math import nan
from std.os import getenv
from std.pathlib import Path
from std.testing import assert_true
from solver.sparse_ldlt import SparseLDLT
from sparse_ldlt_bench import SparseBenchMatrix, make_lattice, make_rhs, relative_residual


def check(mut matrix: SparseBenchMatrix, hybrid: Bool) raises:
    var solver = SparseLDLT(8)
    solver.gpu_requested = True
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows)
    var tuning = solver._gpu_tree_path != ""
    if not tuning:
        assert_true(solver.uses_gpu())
        assert_true(solver._gpu_end > 0)
        assert_true((solver._gpu_end < solver.supernode_count()) == hybrid)
    elif getenv("STRUT_GPU_TREE_WORKERS") == "8,6,10":
        assert_true(len(solver._factor_teams) == 3)
    var rhs = make_rhs(matrix.n)
    var x = rhs.copy()
    for step in range(4):
        # A stale graph fill or a missing update can pass the first solve.
        for j in range(matrix.n):
            matrix.values[matrix.col_ptr[j]] += 0.125
        assert_true(solver.factorize(matrix.values))
        if tuning:
            assert_true(solver.calibrated_cpu() == (solver._gpu_end == 0))
            assert_true(solver.uses_gpu() != solver.calibrated_cpu())
            assert_true(solver._factor_threads in solver._factor_teams)
            assert_true(len(solver._gpu_trials) == 0)
            assert_true(
                Path(solver._gpu_tree_path).read_text()
                == String(solver._gpu_end) + " " + String(solver._factor_threads)
            )
        solver.solve(rhs, x)
        assert_true(relative_residual(matrix, x, rhs) < 1e-10)
        var col = 0 if step % 2 == 0 else matrix.n - 1
        var index = matrix.col_ptr[col]
        var saved = matrix.values[index]
        matrix.values[index] = nan[DType.float64]()
        assert_true(not solver.factorize(matrix.values))
        matrix.values[index] = saved


def main() raises:
    var small = make_lattice(20, 17, 1)
    check(small, False)
    var large = make_lattice(14, 14, 15, 6, True)
    check(large, True)
    if getenv("STRUT_GPU_TREE_CACHE") != "":
        # A thin, lightly connected mesh typically favors the CPU.
        var thin = make_lattice(48, 32, 1, 6)
        check(thin, False)
    print("GPU LDLT repeated factorization checks passed")
