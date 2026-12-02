"""Transient response from the frame's normalized, time-column-free recorders."""

from pathlib import Path

import numpy as np

COLUMN_X_IN = (0.0, 360.0, 720.0)  # Third line is the leaning column.
FLOOR_Y_IN = (0.0, 180.0, 324.0)
MOTION_DURATION_S = 24.95


def data(directory: Path) -> dict[str, np.ndarray]:
    def series(filename: str, width: int = 1, column: int = 0) -> np.ndarray:
        path = directory / filename
        values = np.loadtxt(path, ndmin=2)
        if values.shape != (34950, width):
            raise ValueError(
                f"{path}: expected 34,950 transient rows of {width} components"
            )
        return values[:, column]

    return {
        "time_s": 0.001 * np.arange(1, 34951),
        "story1_pct": 100 * series("Drift-Story1_i11_j12.out"),
        "story2_pct": 100 * series("Drift-Story2_i12_j13.out"),
        "roof_disp_in": series("Disp_node13.out"),
        "base_shear_kip": sum(series(f"Vbase_node{tag}.out") for tag in (117, 217, 31)),
        # Rotation and conjugate j-end moment at the left end of the first beam.
        "hinge_rad": series("MRFbeam-Rot-Hist_ele4121.out"),
        "hinge_kip_ft": series("MRFbeam-Mom-Hist_ele4121.out", 6, 5) / 12,
    }
