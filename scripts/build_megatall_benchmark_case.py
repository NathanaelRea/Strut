#!/usr/bin/env python3
"""Build a shortened mega-tall benchmark input that OpenSees and Strut both run.

The full model (`dynamiccpu.tcl`) runs 10 gravity steps and 2000 transient steps,
which takes hours in OpenSees. This writes the same model with the stages cut to
`--gravity-steps` and `--transient-steps`, as a solver JSON that
`scripts/run_benchmarks.py --cases <output>` times on every engine. The three
whole-model displacement recorders are dropped; the base reactions, story
displacements and drifts stay.

`--tight` writes the variant used to check that the engines agree: the same
steps solved to `NormDispIncr 1e-7` with `UmfPack`. The model's own settings
(`NormDispIncr 0.05`, `SparseSYM`) leave OpenSees a few percent from its own
converged answer in the story displacements, because its `SparseSYM` is inexact
on rigid-diaphragm systems, so they cannot show whether two engines match.

`--system NAME` overrides the linear system in each stage. The UmfPack timing
variant also uses Plain numbering because UmfPack reorders the equations itself.
The model's nonlinear solver settings and fallbacks are preserved.

Example:
  uv run scripts/build_megatall_benchmark_case.py
  uv run scripts/run_benchmarks.py --cases \
      benchmark/.tmp/megatall_model1_40steps/megatall_model1_40steps.json \
      --strut-single-thread --no-archive

  uv run scripts/build_megatall_benchmark_case.py --system UmfPack

  uv run scripts/build_megatall_benchmark_case.py --tight
  uv run scripts/parity_report.py --strut-system SparseSYM \
      benchmark/.tmp/megatall_model1_40steps_tight/megatall_model1_40steps_tight.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import direct_tcl_support
from json_to_tcl import _canonicalize_system_name
from solver_runner import find_solver

FIXTURE_DIR = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "opensees"
    / "OpenSeesExamples"
    / "MegaTallBuildingBenchmark"
    / "Model1"
)
MANIFEST = (
    REPO_ROOT
    / "tests/validation/opensees_megatall_building_model1_dynamiccpu/direct_tcl_case.json"
)
ENTRY_TCL = FIXTURE_DIR / "dynamiccpu.tcl"
GROUND_MOTION = FIXTURE_DIR / "GMX.txt"
# Whole-model displacement dumps (one column per node); not worth comparing.
WHOLE_MODEL_RECORDER_FILES = {"dispx.txt", "dispy.txt", "dispz.txt"}
# Settings for `--tight`, loose enough for OpenSees to reach in a few iterations.
TIGHT_TOLERANCE = 1.0e-7
TIGHT_MAX_ITERS = 30
TIGHT_SYSTEM = "UmfPack"


def load_megatall_case() -> dict:
    if not ENTRY_TCL.is_file():
        raise SystemExit(
            f"mega-tall model not installed at {ENTRY_TCL}; run:\n"
            "  uv run scripts/setup_reference_data.py install --fixtures-only"
        )
    scratch_root = REPO_ROOT / "benchmark" / ".tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="megatall_", dir=scratch_root) as tmp:
        directory = Path(tmp)
        entry, _ = direct_tcl_support.prepare_direct_tcl_entry(
            ENTRY_TCL, [ENTRY_TCL], directory / "context", manifest_path=MANIFEST
        )
        exported = directory / "case.json"
        subprocess.run(
            [
                find_solver(REPO_ROOT),
                "--input-tcl",
                entry,
                "--emit-case-json",
                exported,
            ],
            check=True,
        )
        data = json.loads(exported.read_text())

    data["source_example"] = str(ENTRY_TCL.relative_to(REPO_ROOT))
    for series in data["time_series"]:
        if series["type"] == "Path":
            series.pop("values")
            series["values_path"] = str(GROUND_MOTION)
    return data


def build_case(
    gravity_steps: int,
    transient_steps: int,
    tight: bool = False,
    *,
    system: str | None = None,
) -> dict:
    data = load_megatall_case()
    stages = data["analysis"]["stages"]
    transient = [s for s in stages if s["analysis"]["type"] == "transient_nonlinear"]
    if len(stages) != 2 or len(transient) != 1:
        raise SystemExit("expected one gravity stage and one transient stage")
    gravity = stages[0]
    # The JSON emitter accepts one Plain pattern per stage. These gravity
    # patterns all use the same unit Linear series and are frozen together.
    linear_tags = {
        series["tag"]
        for series in data["time_series"]
        if series["type"] == "Linear" and series.get("factor", 1.0) == 1.0
    }
    extra_patterns = gravity.pop("additional_plain_patterns", [])
    if extra_patterns:
        if gravity["pattern"]["time_series"] not in linear_tags or any(
            pattern["time_series"] not in linear_tags or pattern.get("sp_constraints")
            for pattern in extra_patterns
        ):
            raise SystemExit("expected equivalent Linear gravity patterns")
        for pattern in extra_patterns:
            gravity["loads"].extend(pattern.get("loads", []))
            if pattern.get("element_loads"):
                gravity.setdefault("element_loads", []).extend(pattern["element_loads"])
        data["loads"] = gravity["loads"]
        if gravity.get("element_loads"):
            data["element_loads"] = gravity["element_loads"]
    full_gravity_steps = int(gravity["analysis"]["steps"])
    if not 0 < gravity_steps <= full_gravity_steps:
        raise SystemExit(f"--gravity-steps must be 1..{full_gravity_steps}")
    # Each gravity step keeps its load increment, so fewer steps stop at a lower load.
    stages[0]["analysis"]["steps"] = gravity_steps
    if transient_steps > 0:
        if gravity_steps != full_gravity_steps:
            raise SystemExit("the transient stage needs the full gravity load")
        transient[0]["analysis"]["steps"] = transient_steps
        name = f"megatall_model1_{gravity_steps + transient_steps}steps"
    else:
        data["analysis"]["stages"] = [stages[0]]
        name = f"megatall_model1_gravity{gravity_steps}"

    solver_notes = ", with the model's own solver settings."
    if tight:
        name += "_tight"
        solver_notes = (
            f", solved to NormDispIncr {TIGHT_TOLERANCE:g} with {TIGHT_SYSTEM}."
        )
        for stage in data["analysis"]["stages"]:
            stage["analysis"]["tol"] = TIGHT_TOLERANCE
            stage["analysis"]["max_iters"] = TIGHT_MAX_ITERS
            stage["analysis"]["system"] = TIGHT_SYSTEM
            for attempt in stage["analysis"].get("solver_chain", []):
                attempt.update(
                    test_type="NormDispIncr",
                    tol=TIGHT_TOLERANCE,
                    max_iters=TIGHT_MAX_ITERS,
                )
    elif system is not None:
        name += f"_{system.lower()}"
        solver_notes = f", with {system}"
        if system == "UmfPack":
            solver_notes += " and Plain numbering"
        solver_notes += "."
        for stage in data["analysis"]["stages"]:
            stage["analysis"]["system"] = system
            if system == "UmfPack":
                stage["analysis"]["numberer"] = "Plain"
    data["recorders"] = [
        recorder
        for recorder in data["recorders"]
        if recorder.get("raw_path") not in WHOLE_MODEL_RECORDER_FILES
    ]
    for key in ("__strut_case_dir", "__strut_case_json_path", "source_example"):
        data.pop(key, None)
    data["enabled"] = True
    data["benchmark_size"] = "large"
    data["group_tcl_recorders"] = True
    data["metadata"] = {
        **(data.get("metadata") or {}),
        "name": name,
        "notes": (
            f"Mega-tall Model1 cut to {gravity_steps} gravity and {transient_steps} "
            f"transient steps{solver_notes}"
        ),
    }
    return data


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gravity-steps", type=int, default=10)
    parser.add_argument(
        "--transient-steps", type=int, default=30, help="0 drops the transient stage."
    )
    solver_options = parser.add_mutually_exclusive_group()
    solver_options.add_argument(
        "--tight",
        action="store_true",
        help="Tight tolerance and UmfPack, for checking that the engines agree.",
    )
    solver_options.add_argument(
        "--system",
        metavar="NAME",
        help="Override the linear system in every analysis stage.",
    )
    parser.add_argument("--output", default="", help="Output JSON path.")
    args = parser.parse_args()
    if args.transient_steps < 0:
        raise SystemExit("--transient-steps must not be negative")
    system = args.system
    if system is not None:
        try:
            system = _canonicalize_system_name(system)
        except ValueError as error:
            parser.error(f"--system: {error}")

    data = build_case(
        args.gravity_steps, args.transient_steps, args.tight, system=system
    )
    name = data["metadata"]["name"]
    output = (
        Path(args.output)
        if args.output
        # The benchmark runner accepts a case JSON only as <name>/<name>.json.
        else REPO_ROOT / "benchmark" / ".tmp" / name / f"{name}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data), encoding="utf-8")
    counts = (len(data["nodes"]), len(data["elements"]), len(data["recorders"]))
    print(
        f"Wrote {output} ({counts[0]} nodes, {counts[1]} elements, {counts[2]} recorders)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
