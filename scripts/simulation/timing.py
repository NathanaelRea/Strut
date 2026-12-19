"""Read and validate solver transient timing windows."""

import json
from pathlib import Path

import ab_compare


def read_window(directory: Path, warmup: int, steps: int) -> dict[str, int]:
    path = directory / "transient_window.json"
    try:
        window = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {path.name}: {exc}") from exc
    fields = ("elapsed_ns", "steps", "iterations", "warmup_steps")
    if not isinstance(window, dict) or any(
        type(window.get(key)) is not int for key in fields
    ):
        raise ValueError("transient window must contain integer counters")
    if window["steps"] != steps or window["warmup_steps"] != warmup:
        raise ValueError(
            f"expected {steps} measured and {warmup} warmup steps, "
            f"got {window['steps']} measured and {window['warmup_steps']} warmup"
        )
    if window["elapsed_ns"] <= 0 or window["iterations"] < 0:
        raise ValueError("transient window has invalid elapsed time or iteration count")
    return {key: window[key] for key in fields}


def expected_recorders(data: dict) -> list[str]:
    """Seeded generators currently declare only per-node displacement recorders."""
    return [
        f"{rec['output']}_node{node}.out"
        for rec in data.get("recorders", [])
        for node in rec["nodes"]
    ]


def check_recorders(out: Path, expected: list[str]) -> None:
    files = ab_compare._output_files(out)
    if not files:
        raise ValueError("solver wrote no recorder files")
    missing = set(expected) - files
    if missing:
        raise ValueError(f"missing recorder {min(missing)}")
    for file in sorted(files):
        rows = ab_compare._load_rows(out / file)
        if not rows or any(not row for row in rows):
            raise ValueError(f"{file} is empty or contains invalid recorder data")
