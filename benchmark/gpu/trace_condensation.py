"""Screen exact static condensation on a CPU sparse linear trace.

Examples (from the repository root)
    uv run benchmark/gpu/linear_trace.py trace.bin
    uv run benchmark/gpu/trace_condensation.py trace.bin --pattern 2

Work one pattern at a time. The boundary cliques are counted, never built.
Both unchanged entries and observed zeros describe this trace only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from linear_trace import Pattern, Tangent, read_trace
from scipy import sparse


def boundary_stats(graph: sparse.csr_matrix, active: np.ndarray) -> dict[str, int]:
    """Eliminating a connected interior induces a clique on its neighbors."""
    interior_rows = graph[~active]
    count, labels = sparse.csgraph.connected_components(
        interior_rows[:, ~active], directed=False
    )
    membership = sparse.csr_matrix(
        (np.ones(labels.size, dtype=bool), (labels, np.arange(labels.size))),
        shape=(count, labels.size),
    )
    # Boolean product takes the union of neighbors in each component.
    boundary = membership @ interior_rows[:, active]
    widths = np.diff(boundary.indptr)
    largest = int(widths.max(initial=0))
    # Distinct components can have overlapping boundaries. Only charge
    # the largest clique, with Strut's sum(count**2 - 1) convention.
    return {
        "components": count,
        "largest_boundary": largest,
        "minimum_lower_entries": largest * (largest + 1) // 2,
        "minimum_factor_flops": largest * (largest + 1) * (2 * largest + 1) // 6
        - largest,
    }


def analyze(path: Path, pattern_number: int) -> dict:
    pattern_id = matrices = 0
    for record in read_trace(path):
        if isinstance(record, Pattern):
            pattern_id += 1
            if pattern_id > pattern_number:
                break
            pattern = record
        elif pattern_id == pattern_number and isinstance(record, Tangent):
            if not np.isfinite(record.values).all():
                raise ValueError("nonfinite tangent in selected pattern")
            bits = record.values.view("<u8")
            if matrices == 0:
                first = bits
                changed = np.zeros(bits.size, dtype=bool)
                seen = np.zeros(bits.size, dtype=bool)
            else:
                changed |= bits != first
            seen |= record.values != 0
            matrices += 1
    if matrices < 2:
        raise ValueError("select a pattern containing at least two tangents")

    n = len(pattern.columns) - 1
    rows = pattern.rows
    columns = np.repeat(np.arange(n), np.diff(pattern.columns))
    if np.any(rows < columns) or np.any(rows >= n):
        raise ValueError("expected lower triangular CSC")
    active = np.zeros(n, dtype=bool)
    active[rows[changed]] = True
    active[columns[changed]] = True
    result = {
        "matrices": matrices,
        "equations": n,
        "lower_entries": len(rows),
        "ever_nonzero": int(seen.sum()),
        "changed_entries": int(changed.sum()),
        "invariant_equations": int((~active).sum()),
    }
    for name, mask in (("structural", slice(None)), ("observed_nonzero", seen)):
        lower = sparse.csr_matrix(
            (np.ones(len(rows[mask]), dtype=bool), (rows[mask], columns[mask])),
            shape=(n, n),
        )
        result[name] = boundary_stats(lower + lower.T, active)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--pattern", type=int, default=1, help="1-based pattern index")
    args = parser.parse_args()
    print(json.dumps(analyze(args.trace, args.pattern), indent=2))


if __name__ == "__main__":
    main()
