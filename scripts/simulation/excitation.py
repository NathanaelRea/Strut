"""Scaled El Centro excerpts from the committed OpenSeesPy example (0.02 s)."""

from functools import cache
from itertools import pairwise
from pathlib import Path

from .seed import stream

RECORD = (
    Path(__file__).resolve().parents[2]
    / "tests/fixtures/openseespy/references/doc_rcframeearthquake/elCentro.dat"
)


@cache
def _record() -> list[float]:
    raw = [
        float(v) for v in RECORD.read_text().partition("*** End Data ***")[0].split()
    ]
    # Interpolate onto the builders' 0.01 s grid.
    return [v for a, b in pairwise(raw) for v in (a, (a + b) / 2)] + raw[-1:]


def motion(seed: int, steps: int) -> list[float]:
    """Start in strong shaking, ramp the cut edge, keep prefixes stable across durations."""
    record = _record()
    # Choose among energetic windows rather than repeatedly measuring the quiet lead-in.
    width = 40
    starts = sorted(
        range(0, 800, 10), key=lambda i: -sum(x * x for x in record[i : i + width])
    )
    start = stream(seed, "excerpt").choice(starts[:10])
    if steps + start >= len(record):
        raise ValueError(
            f"record has only {len(record) - 1 - start} steps after this start"
        )
    pga = stream(seed, "intensity").choice((1.0, 2.5, 5.0))
    scale = pga / max(abs(x) for x in record[start : start + width])
    return [
        round(x * scale * min(1, i / 8), 12)
        for i, x in enumerate(record[start : start + steps + 1])
    ]
