from std.testing import assert_true, TestSuite

from solver.profile import RuntimeProfileMetrics
from solver.run_case.input_types import AnalysisInput
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    factorize,
    initialize_structure,
    solve,
)
from tag_types import AnalysisSystemTag


def test_band_general_pivot_after_packed_columns() raises:
    var matrix: List[List[Float64]] = [
        [8.0, 2.0, 0.0, 0.0],
        [2.0, 8.0, 2.0, 0.0],
        [0.0, 2.0, 1.0, 1.0],
        [0.0, 0.0, 4.0, 4.0],
    ]
    var rhs: List[Float64] = [12.0, 24.0, 11.0, 28.0]
    var analysis = AnalysisInput()
    analysis.system_tag = AnalysisSystemTag.BandGeneral
    var backend = LinearSolverBackend()
    var metrics = RuntimeProfileMetrics()
    var solution: List[Float64] = []
    initialize_structure(backend, analysis, len(rhs))

    # Elimination can pack the first two columns before the third requires
    # pivoting. The fallback still needs the original, unfactored input.
    factorize(backend, matrix, metrics)
    assert_true(backend.band_general_pivoted)
    solve(backend, rhs, solution)
    for i in range(len(rhs)):
        assert_true(abs(solution[i] - Float64(i + 1)) < 1.0e-13)

    matrix[2][2] = 8.0
    rhs[2] = 32.0
    factorize(backend, matrix, metrics)
    assert_true(not backend.band_general_pivoted)
    solve(backend, rhs, solution)
    for i in range(len(rhs)):
        assert_true(abs(solution[i] - Float64(i + 1)) < 1.0e-13)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
