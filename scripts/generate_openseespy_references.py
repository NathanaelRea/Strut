#!/usr/bin/env python3
"""Regenerate committed traces and recorders with OpenSeesPy 3.8.0.0."""

import argparse
import importlib
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "validation"))

from openseespy_oracle import (
    REFERENCE_BACKEND,
    REFERENCES,
    capture,
    cases,
    write_trace,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases", nargs="*", metavar="CASE", help="Defaults to every case."
    )
    args = parser.parse_args()
    selected = args.cases or cases()
    if unknown := set(selected) - set(cases()):
        parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
    ops = importlib.import_module(REFERENCE_BACKEND)
    if version("openseespy") != "3.8.0.0" or ops.version() != "3.8.0":
        parser.error("reference generation requires OpenSeesPy 3.8.0.0 (engine 3.8.0)")

    REFERENCES.mkdir(exist_ok=True)
    for case in selected:
        with TemporaryDirectory(prefix=f"strut-openseespy-{case}-") as directory:
            result = capture(case, REFERENCE_BACKEND, Path(directory))
            write_trace(REFERENCES / f"{case}.json", result.calls)
            recorders = REFERENCES / case
            if recorders.is_dir():
                shutil.rmtree(recorders)
            for name, path in result.files.items():
                destination = recorders / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        print(f"{case}: {len(result.calls)} calls, {len(result.files)} files")


if __name__ == "__main__":
    main()
