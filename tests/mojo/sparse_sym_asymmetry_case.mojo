"""Load a SparseSYM matrix whose asymmetric entries lie in several row blocks.

`tests/unit/test_sparse_sym_asymmetry_mojo.py` runs this at several values of
`STRUT_THREADS`. Each run must abort on the entry a serial pass meets first.

The matrix is tridiagonal with 180,000 rows, so its 539,998 values load on 3
blocks at 3 threads and on 8 blocks at 8. Rows 70,000, 100,000, 150,000 and
170,000 hold asymmetric entries. With 3 blocks of 60,000 rows the first two
share block 1 and the last two share block 2. With 8 blocks of 22,500 rows
they lie in blocks 3, 4, 6 and 7. Block 0 has none, and row 70,000 comes first.
"""

from solver.assembly.context import SparseStageStorage
from solver.parallel import bulk_workers
from solver.run_case.input_types import AnalysisInput
from solver.run_case.linear_solver_backend import (
    LinearSolverBackend,
    initialize_structure,
    initialize_symbolic_from_pattern,
    load_pattern_values,
)
from solver.sparse_pattern import SparsePattern
from tag_types import AnalysisSystemTag


comptime _ROWS = 180_000


def main() raises:
    var pattern = SparsePattern()
    pattern.n = _ROWS
    var values: List[Float64] = []
    for row in range(_ROWS):
        for col in range(max(0, row - 1), min(_ROWS, row + 2)):
            if row == col:
                pattern.diag_slot.append(len(pattern.col_index))
                values.append(10.0 + Float64(row % 7) / 8.0)
            else:
                values.append(-Float64(min(row, col) % 5 + 1) / 16.0)
            pattern.col_index.append(col)
        pattern.row_start.append(len(pattern.col_index))
    # Entry (row, row + 1) no longer matches its mirror (row + 1, row).
    for row in [170_000, 100_000, 150_000, 70_000]:
        values[pattern.require_slot(row, row + 1)] += 1.0

    var analysis = AnalysisInput()
    analysis.system_tag = AnalysisSystemTag.SparseSYM
    var backend = LinearSolverBackend()
    initialize_structure(backend, analysis, pattern.n)
    var stage = SparseStageStorage()
    initialize_symbolic_from_pattern(backend, pattern, stage)
    print("load blocks:", bulk_workers(len(values)), flush=True)
    load_pattern_values(backend, pattern, values)
    print("loaded without an asymmetry error")
