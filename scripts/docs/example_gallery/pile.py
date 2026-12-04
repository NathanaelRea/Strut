"""Lateral pile response from the split recorders in the validation harness."""

from pathlib import Path

import numpy as np

EMBEDDED_LENGTH_M = 20.0
EXPOSED_LENGTH_M = 1.0
DIAMETER_M = 1.0
ELEMENT_COUNT = 84
ELEMENT_LENGTH_M = (EMBEDDED_LENGTH_M + EXPOSED_LENGTH_M) / ELEMENT_COUNT


def data(directory: Path) -> dict[str, np.ndarray]:
    """Extract x displacement and i-end moment about global y, tip to head."""

    def profile(pattern: str, count: int, width: int, column: int) -> np.ndarray:
        columns = []
        for i in range(count):
            path = directory / pattern.format(201 + i)
            values = np.loadtxt(path, ndmin=2)
            if values.shape != (21, width):
                raise ValueError(f"{path}: expected 21 samples of {width} components")
            columns.append(values[:, column])
        return np.column_stack(columns)

    displacement = profile("pileDisp_node{}.out", ELEMENT_COUNT + 1, 3, 0)
    moment = profile("pileForce_ele{}.out", ELEMENT_COUNT, 12, 4)
    depth = EMBEDDED_LENGTH_M - ELEMENT_LENGTH_M * np.arange(ELEMENT_COUNT + 1)
    # LoadControl advances from 10 by 0.05. Record at the first commit
    # and every 0.5 after it. The Tcl's load factor reaches one at 20.
    sample_time = 10.05 + 0.5 * np.arange(displacement.shape[0])
    return {
        "head_load_kn": 3500.0 * np.clip((sample_time - 10) / 10, 0, 1),
        "head_disp_m": displacement[:, -1],
        "node_depth_m": depth,
        "final_disp_m": displacement[-1],
        "element_i_depth_m": depth[:-1],
        "element_i_moment_kn_m": moment,
    }
