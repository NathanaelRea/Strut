"""Mega-tall building geometry for a render; the timings come from the benchmark docs."""

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]
from example_gallery import engines
from plot_markdown_benchmarks import (
    GENERIC_HYBRID_LABEL,
    HYBRID_LABEL,
    OPENSEESSP_LABEL,
    megatall_earthquake_steps,
)

CACHE = engines.GALLERY / "megatall/geometry.npz"
FREE_DOFS = 162_624


def published_seconds() -> tuple[dict[str, float], int]:
    """Read the generated report's MegaTall row, with its earthquake step count."""
    report = engines.ROOT / "docs/benchmark-opensees-examples.md"
    header = []
    for line in report.read_text(encoding="utf-8").splitlines():
        if line.startswith("| Model | Free DOFs |"):
            header = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("| `megatall_model1_"):
            steps = megatall_earthquake_steps(line.split("`", 2)[1])
            if steps is None:
                continue
            row = dict(
                zip(header, map(str.strip, line.strip("|").split("|")), strict=True)
            )
            times = {}
            for key, cell in list(row.items())[2:]:
                if cell == "—":
                    continue
                if key in (HYBRID_LABEL, OPENSEESSP_LABEL):
                    label = key.replace(" (", "\n(", 1)
                elif key.startswith(("Hybrid", "Strut Hybrid")):
                    label = GENERIC_HYBRID_LABEL.replace(" (", "\n(", 1)
                elif key == "opensees":
                    label = "OpenSees"
                elif key == "strut":
                    label = "Strut, 1 core"
                elif key.startswith("strut-"):
                    label = f"Strut, {key.removeprefix('strut-')} cores"
                else:
                    label = key
                value, unit, *_ = cell.split()
                if unit != "s":
                    raise ValueError(f"Expected seconds for {key} in {report}")
                times[label] = float(value)
            return times, steps
    raise ValueError(f"Missing MegaTall benchmark in {report}")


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
