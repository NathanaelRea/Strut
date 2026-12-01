#!/usr/bin/env python3
"""Regenerate committed traces and recorders with OpenSeesPy 3.8.0.0."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "validation"))

from openseespy_examples import default_examples
from openseespy_oracle import (
    GENERATED_RECORDERS,
    LARGE_RECORDER_CASES,
    OUTPUT_DIGESTS,
    REFERENCE_BACKEND,
    REFERENCES,
    RESPONSE_CASES,
    RESPONSE_METADATA,
    capture,
    cases,
    recorder_digest,
    require_reference_backend,
    tcl_response_metadata,
    write_trace,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases", nargs="*", metavar="CASE", help="Defaults to every case."
    )
    args = parser.parse_args()
    available = [*cases(), *default_examples()]
    selected = args.cases or available
    if unknown := set(selected) - set(available):
        parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
    require_reference_backend()
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}

    REFERENCES.mkdir(exist_ok=True)
    for case in selected:
        with TemporaryDirectory(prefix=f"strut-openseespy-{case}-") as directory:
            result = capture(case, REFERENCE_BACKEND, Path(directory), env=env)
            write_trace(REFERENCES / f"{case}.json", result.calls)
            recorders = REFERENCES / case
            if recorders.is_dir():
                shutil.rmtree(recorders)
            if case in LARGE_RECORDER_CASES:
                digests = {
                    name: recorder_digest(path) for name, path in result.files.items()
                }
                recorders.mkdir()
                (recorders / "sha256.json").write_text(
                    json.dumps(digests, indent=2) + "\n"
                )
                recorders = GENERATED_RECORDERS / case
                if recorders.is_dir():
                    shutil.rmtree(recorders)
            for name, path in result.files.items():
                destination = recorders / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
            outputs = {
                name: recorder_digest(path)
                for name, path in sorted(result.files.items())
                if name.endswith(".out")
            }
            if outputs and case not in LARGE_RECORDER_CASES:
                (recorders / OUTPUT_DIGESTS).write_text(
                    json.dumps(outputs, indent=2) + "\n"
                )
            if case in RESPONSE_CASES:
                manifest = (
                    ROOT
                    / "tests"
                    / "validation"
                    / f"opensees_example_{case}"
                    / "direct_tcl_case.json"
                )
                response = tcl_response_metadata(manifest, result.files)
                (recorders / RESPONSE_METADATA).write_text(
                    json.dumps(response, indent=2) + "\n"
                )
        print(f"{case}: {len(result.calls)} calls, {len(result.files)} files")


if __name__ == "__main__":
    main()
