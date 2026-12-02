"""Pore pressure and settlement from the split recorders of the consolidation case."""

from pathlib import Path

import numpy as np

LAYERS = 10  # 9_4_QuadUP elements, 1 m square.
HEIGHT_M = 10.0
SURCHARGE_KPA = 1000.0  # 1,000 kN on the 1 m wide drained surface.
UNIT_WEIGHT_WATER = 9.81  # kN/m^3, from the fluid density 1.0 Mg/m^3.
STEPS, DT_S = 800, 0.25
# Corner nodes on the left edge carry pore pressure, base (y=0) to surface.
EDGE_NODES = [1 + 6 * level for level in range(LAYERS + 1)]


def data(directory: Path) -> dict[str, np.ndarray]:
    def series(stem: str, tag: int, width: int) -> np.ndarray:
        path = directory / f"{stem}_node{tag}.out"
        values = np.loadtxt(path, ndmin=2)
        if values.shape != (STEPS, width):
            raise ValueError(f"{path}: expected {STEPS} rows of {width} components")
        return values

    pore = np.column_stack([series("porepressure", n, 1)[:, 0] for n in EDGE_NODES])
    return {
        "time_s": DT_S * np.arange(1, STEPS + 1),
        "elevation_m": np.arange(LAYERS + 1, dtype=float),
        "pore_kpa": pore,
        "settlement_mm": -1000 * series("displacement", EDGE_NODES[-1], 2)[:, 1],
    }


def step(time_s: float) -> int:
    """Recorder row at a time on the 0.25 s step grid."""
    return round(time_s / DT_S) - 1
