"""Horizontal Ferndale City Hall accelerograms from the pinned OpenSeesPy examples."""

from pathlib import Path

import numpy as np

_RECORDS = Path(__file__).resolve().parents[1] / "tests/fixtures/opensees/OpenSeesPyDoc"
_DT = 0.005


def _record(component: int) -> np.ndarray:
    if component not in (0, 1):
        raise ValueError(
            "expected horizontal component 0 (44 degrees) or 1 (314 degrees)"
        )
    name = ("GM11.AT2", "GM21.AT2")[component]
    paths = list(_RECORDS.glob(f"OpenSeesPyDoc-*/pyExamples/GM/{name}"))
    if len(paths) != 1:
        raise FileNotFoundError(
            f"Expected one {name}. Run uv run scripts/setup_reference_data.py"
        )
    lines = paths[0].read_text().splitlines()
    values = np.array(" ".join(lines[4:]).split(), dtype=float)
    if (
        "Ferndale City Hall" not in lines[1]
        or lines[3].split() != ["NPTS=", "8000,", "DT=", ".0050"]
        or values.shape != (8000,)
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Unexpected Ferndale accelerogram: {paths[0]}")
    return values * 9.80665


def _sample(values: np.ndarray, steps: int, dt: float) -> list[float]:
    if (
        steps < 1
        or not np.isfinite(dt)
        or dt <= 0
        or steps * dt > (len(values) - 1) * _DT
    ):
        raise ValueError(
            "requested duration must be positive and within the 39.995 s record"
        )
    return np.interp(
        np.arange(steps + 1) * dt, np.arange(len(values)) * _DT, values
    ).tolist()


def acceleration(steps: int, dt: float, component: int = 0) -> list[float]:
    """Return m/s² at t=0 through steps*dt, linearly interpolated."""
    return _sample(_record(component), steps, dt)


def velocity(steps: int, dt: float) -> list[float]:
    """Integrate the 44-degree record at its native spacing before resampling (m/s)."""
    a = _record(0)
    v = np.cumsum((a[:-1] + a[1:]) * (0.5 * _DT))
    return _sample(np.r_[0.0, v], steps, dt)
