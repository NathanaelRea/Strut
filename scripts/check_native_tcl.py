#!/usr/bin/env python3
"""Check the typed inputs produced by the native Tcl corpus."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from heavy_lock import heavy_job
import direct_tcl_support
from solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "tests/validation"
DIGESTS = VALIDATION / "native_tcl_input_digests.json"


def staged_case(manifest: Path, directory: Path) -> Path:
    source = direct_tcl_support.resolve_entry_tcl_from_manifest(manifest, ROOT)
    entry, _ = direct_tcl_support.prepare_direct_tcl_entry(
        source,
        direct_tcl_support.resolve_direct_tcl_source_files(source, manifest),
        directory,
        manifest_path=manifest,
    )
    return entry


def check_case(solver: Path, manifest: Path, directory: Path) -> str:
    data = json.loads(manifest.read_text())
    entry = staged_case(manifest, directory / "bundle")
    replay = data.get("replay_tcl")
    if data.get("interactive_tcl") or replay:
        command = [
            solver,
            "--interactive-tcl",
            entry,
            "--output",
            directory / "results",
        ]
        if replay:
            command += ["--replay-mode", replay]
        result = "OpenSees parity"
    else:
        dump = directory / "input.txt"
        command = [solver, "--input-tcl", entry, "--dump-case-input", dump]
        result = None
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode:
        raise RuntimeError(
            f"{manifest.parent.name}: exit {process.returncode}\n{process.stderr}"
        )
    return result or hashlib.sha256(dump.read_bytes()).hexdigest()


def enabled_manifests():
    for manifest in sorted(VALIDATION.glob("*/direct_tcl_case.json")):
        data = json.loads(manifest.read_text())
        if data.get("enabled", True) and not data.get("opensees_only"):
            yield manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--regenerate", action="store_true", help="replace checked-in digests"
    )
    args = parser.parse_args()
    solver = find_solver(ROOT)
    actual = {}
    for manifest in enabled_manifests():
        with TemporaryDirectory(prefix="strut-native-tcl-") as temporary:
            actual[manifest.parent.name] = check_case(solver, manifest, Path(temporary))
    if args.regenerate:
        DIGESTS.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
    else:
        expected = json.loads(DIGESTS.read_text())
        mismatches = sorted(
            name
            for name in actual.keys() | expected.keys()
            if actual.get(name) != expected.get(name)
        )
        if mismatches:
            raise SystemExit("Native Tcl regression: " + ", ".join(mismatches))
    print(f"Checked {len(actual)} native Tcl cases")


if __name__ == "__main__":
    with heavy_job("native Tcl corpus"):
        main()
