"""Structural screening for recorded lower CSC matrices."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "benchmark/gpu/trace_condensation.py"


def _pattern(file, columns, rows, matrices):
    np.asarray([1, len(columns) - 1, len(rows), *columns, *rows], "<u8").tofile(file)
    for values in matrices:
        np.asarray([2], "<u8").tofile(file)
        np.asarray(values, "<f8").tofile(file)


def test_condensation_uses_all_tangents_and_both_endpoints(tmp_path):
    trace = tmp_path / "trace.bin"
    with trace.open("wb") as file:
        _pattern(file, [0, 1], [0], [[1], [2]])
        # 0 and 1 are invariant. Structural edge 0-1 joins their boundaries,
        # but it is zero throughout. The changed 2-3 edge marks both endpoints.
        a = [2, 0, 1, 2, 1, 2, 1, 2]
        b = [2, 0, 1, 2, 1, 2, 0, 2]
        _pattern(file, [0, 3, 5, 7, 8], [0, 1, 2, 1, 3, 2, 3, 3], [a, b, a])
    data = json.loads(
        subprocess.check_output([sys.executable, SCRIPT, trace, "--pattern", "2"])
    )
    assert data["matrices"] == 3
    assert data["changed_entries"] == 1
    assert data["invariant_equations"] == 2
    assert data["ever_nonzero"] == 7
    assert data["structural"] == {
        "components": 1,
        "largest_boundary": 2,
        "minimum_lower_entries": 3,
        "minimum_factor_flops": 3,
    }
    assert data["observed_nonzero"]["components"] == 2
    assert data["observed_nonzero"]["largest_boundary"] == 1


def test_signed_zero_change_and_empty_interior(tmp_path):
    trace = tmp_path / "trace.bin"
    with trace.open("wb") as file:
        _pattern(file, [0, 2, 3], [0, 1, 1], [[1, -0.0, 1], [1, 0.0, 1]])
    data = json.loads(subprocess.check_output([sys.executable, SCRIPT, trace]))
    assert data["invariant_equations"] == 0
    assert data["ever_nonzero"] == 2
    assert data["structural"]["largest_boundary"] == 0


def test_constant_components_without_retained_neighbors(tmp_path):
    trace = tmp_path / "trace.bin"
    with trace.open("wb") as file:
        _pattern(file, [0, 2, 3], [0, 1, 1], [[2, 0, 3], [2, 0, 3]])
    data = json.loads(subprocess.check_output([sys.executable, SCRIPT, trace]))
    assert data["invariant_equations"] == 2
    assert data["structural"]["components"] == 1
    assert data["observed_nonzero"]["components"] == 2
    assert data["structural"]["minimum_factor_flops"] == 0
