"""Write a direct Tcl case for run_case.py or run_benchmarks.py."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import earthquake_bridge, earthquake_embankment

MODELS = {"bridge": earthquake_bridge, "embankment": earthquake_embankment}


def build(model: str, size: str, steps: int | None, output_root: Path) -> Path:
    generator = MODELS[model]
    total = generator.PRESETS[size].steps
    if steps is not None and not 1 <= steps <= total:
        raise ValueError(f"steps must be between 1 and {total}")
    name = f"earthquake_{model}_{size}"
    if steps is not None and steps != total:
        name += f"_{steps}steps"
    source = generator.generate(size, steps)
    directory = output_root.resolve() / name
    # The direct Tcl runner mirrors the parent of the script directory.
    # Keep its bundle separate from prior parity results and other presets.
    script = directory / "bundle/input/model.tcl"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(source)
    manifest = directory / "direct_tcl_case.json"
    data = {
        "name": name,
        "entry_tcl": str(
            script.relative_to(ROOT) if script.is_relative_to(ROOT) else script
        ),
        "enabled": True,
        "benchmark_size": size,
        "benchmark_timeout_s": 1000,
        "benchmark_opt_in": "Generated nonlinear earthquake benchmark.",
        "tcl_source_version": "3.8.0",
        "notes": f"1954 Ferndale City Hall input, {steps or total} transient steps.",
    }
    manifest.write_text(json.dumps(data, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument(
        "--size", choices=("small", "medium", "large", "xl"), default="large"
    )
    parser.add_argument("--steps", type=int, help="Run a prefix of the preset motion.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "benchmark/.tmp")
    args = parser.parse_args()
    try:
        print(build(args.model, args.size, args.steps, args.output_root))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
