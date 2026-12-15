"""Mega-tall building geometry for a render; the timings come from the benchmark docs."""

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]
from example_gallery import engines

CACHE = engines.GALLERY / "megatall/geometry.npz"
FREE_DOFS = 162_624
# Median wall times in seconds with recorders for 10 gravity and 30 earthquake steps,
# from docs/benchmark-opensees-examples.md (`megatall_model1_40steps`).
PUBLISHED_SECONDS = {
    "OpenSees": 1765.7,
    "Strut, 1 thread": 25.65,
    "Strut, 8 threads": 9.25,
}


def geometry() -> dict[str, np.ndarray]:
    """Node coordinates (z up, m), line elements and shell quads, cached."""
    if not CACHE.exists():
        from build_megatall_benchmark_case import load_megatall_case

        model = load_megatall_case()
        index = {n["id"]: i for i, n in enumerate(model["nodes"])}
        xyz = np.array([(n["x"], n["y"], n["z"]) for n in model["nodes"]])
        lines, shells = [], []
        for element in model["elements"]:
            nodes = [index[tag] for tag in element["nodes"]]
            (shells if element["type"] == "shell" else lines).append(nodes)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            CACHE,
            xyz=xyz,
            lines=np.array(lines),
            shells=np.array(shells),
            counts=np.array([len(model["nodes"]), len(model["elements"])]),
        )
    with np.load(CACHE) as data:
        return dict(data)
