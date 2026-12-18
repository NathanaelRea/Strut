"""Contracts for experiments with multiple observables and independent oracles."""

from dataclasses import dataclass

import numpy as np

from .audit import compare


@dataclass(frozen=True)
class Experiment:
    name: str
    kind: str
    family: str
    properties: tuple[str, ...]
    parameters: dict

    def __post_init__(self):
        if not self.properties or len(set(self.properties)) != len(self.properties):
            raise ValueError("An experiment must declare distinct properties")


def check(actual, expected, *, atol=1e-9, rtol=1e-7):
    """Compare corresponding entries. Reject broadcasting, including scalar vs vector."""
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Observation shape {a.shape} differs from target {b.shape}")
    if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError("Expected finite nonnegative tolerances")
    return {
        "shape": list(a.shape),
        **compare(
            a.ravel().tolist(), b.ravel().tolist(), atol=float(atol), rtol=float(rtol)
        ),
    }
