"""Capture an OpenSeesPy script and compare it with the pinned reference."""

import argparse
import importlib
import json
import runpy
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

FIXTURES = ROOT / "tests" / "fixtures" / "openseespy"
REFERENCES = FIXTURES / "references"
REFERENCE_BACKEND = "openseespy.opensees"
STRUT_BACKEND = "strut.opensees"


def cases():
    return sorted(path.stem for path in FIXTURES.glob("*.py"))


def encode(value):
    """Snapshot values without conflating a list, tuple, or numeric subtype."""
    kind = type(value)
    if kind in (type(None), bool, int, float, str):
        return value
    if kind is list:
        return [encode(item) for item in value]
    if kind is tuple:
        return {"type": "tuple", "items": [encode(item) for item in value]}
    if kind is dict:
        return {
            "type": "dict",
            "items": [[encode(k), encode(v)] for k, v in value.items()],
        }
    if kind.__module__ == "numpy":
        import numpy as np

        if isinstance(value, np.generic):
            return {"type": f"numpy.{kind.__name__}", "value": encode(value.item())}
    raise TypeError(f"Unsupported Python value in ops call: {kind!r}")


class RecordingOps:
    def __init__(self, module):
        self.module = module
        self.calls: list[dict[str, Any]] = []

    def __getattr__(self, name):
        target = getattr(self.module, name)
        # Exception classes are module attributes used in except clauses.
        if not callable(target) or isinstance(target, type):
            return target

        @wraps(target)
        def record(*args, **kwargs):
            event = {"name": name, "args": [encode(arg) for arg in args]}
            if kwargs:
                event["kwargs"] = {key: encode(value) for key, value in kwargs.items()}
            self.calls.append(event)
            try:
                result = target(*args, **kwargs)
            except Exception as exc:
                cls = type(exc)
                event["exception"] = {
                    "type": f"{cls.__module__}.{cls.__qualname__}",
                    "message": str(exc),
                }
                raise
            event["return"] = encode(result)
            return result

        return record


def write_trace(path, calls):
    # Keep one whole call per line for readable reference diffs.
    events = [json.dumps(event, allow_nan=False) for event in calls]
    path.write_text("[\n" + ",\n".join("  " + event for event in events) + "\n]\n")


def worker(script, backend, trace):
    ops = RecordingOps(importlib.import_module(backend))
    runpy.run_path(str(script), init_globals={"ops": ops}, run_name="__main__")
    write_trace(trace, ops.calls)


@dataclass
class Capture:
    calls: list[dict]
    files: dict[str, Path]
    stdout: str
    stderr: str


def recorder_types(calls):
    """Find file recorders and their existing Tcl tolerance categories."""
    node_types = {
        "disp": "node_displacement",
        "vel": "node_velocity",
        "accel": "node_acceleration",
        "reaction": "node_reaction",
    }
    element_types = {
        "force": "element_force",
        "globalForce": "element_force",
        "localForce": "element_local_force",
        "basicForce": "element_basic_force",
        "axialForce": "element_force",
        "deformation": "element_deformation",
    }
    result = {}
    for call in calls:
        args = call["args"]
        if call["name"] != "recorder" or "return" not in call or "-file" not in args:
            continue
        response = args[-1]
        if args[0] == "Node":
            kind = node_types.get(response)
        elif "section" in args and response in ("force", "deformation"):
            kind = f"section_{response}"
        else:
            kind = element_types.get(response)
        result[args[args.index("-file") + 1]] = kind
    return result


def capture(case, backend, workspace):
    workdir = workspace / "work"
    inputs = FIXTURES / "data" / case
    if inputs.is_dir():
        shutil.copytree(inputs, workdir)
    else:
        workdir.mkdir()
    existing = {path for path in workdir.rglob("*") if path.is_file()}
    trace = workspace / "calls.json"
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            str(FIXTURES / f"{case}.py"),
            backend,
            str(trace),
        ],
        cwd=workdir,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode or not trace.is_file():
        raise RuntimeError(
            f"{case} under {backend} exited with status {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    calls = json.loads(trace.read_text())
    files = {
        path.relative_to(workdir).as_posix(): path
        for path in sorted(workdir.rglob("*"))
        if path.is_file() and path not in existing
    }
    missing = recorder_types(calls).keys() - files.keys()
    if missing:
        raise RuntimeError(
            f"{case} did not write requested recorder files: {sorted(missing)}"
        )
    return Capture(calls, files, result.stdout, result.stderr)


def reference(case):
    calls = json.loads((REFERENCES / f"{case}.json").read_text())
    directory = REFERENCES / case
    files = {
        path.relative_to(directory).as_posix(): path
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }
    return Capture(calls, files, "", "")


def compare_value(expected, actual, isclose, path):
    if type(expected) is not type(actual):
        return f"{path}: expected {type_name(expected)}, got {type_name(actual)}"
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{path}: expected {len(expected)} items, got {len(actual)}"
        for index, (left, right) in enumerate(zip(expected, actual)):
            mismatch = compare_value(left, right, isclose, f"{path}[{index}]")
            if mismatch:
                return mismatch
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            return f"{path}: expected keys {list(expected)}, got {list(actual)}"
        for key, value in expected.items():
            mismatch = compare_value(value, actual[key], isclose, f"{path}.{key}")
            if mismatch:
                return mismatch
    elif not isclose(actual, expected):
        return f"{path}: expected {expected!r}, got {actual!r}"
    return None


def type_name(value):
    if isinstance(value, dict) and "type" in value:
        return value["type"]
    return type(value).__name__


def exact(actual, expected):
    return actual == expected


def compare(expected, actual):
    from compare_case import (
        ABS_TOL,
        DEFAULT_RECORDER_TOLERANCES,
        REL_TOL,
        _compare_output_file,
        _isclose,
    )

    query_defaults = {
        "nodeDisp": "node_displacement",
        "nodeReaction": "node_reaction",
        "nodeVel": "node_velocity",
        "nodeAccel": "node_acceleration",
        "eigen": "modal_eigen",
        "nodeEigenvector": "modal_eigen",
    }
    for index, (ref, got) in enumerate(zip(expected.calls, actual.calls), start=1):
        label = f"call {index} ({ref['name']})"
        tolerances = DEFAULT_RECORDER_TOLERANCES.get(
            query_defaults.get(ref["name"]), {}
        )

        def within_tolerance(value, target, tolerances=tolerances):
            if isinstance(target, float):
                return _isclose(value, target, **tolerances)
            return value == target

        # Earlier queries can feed numeric inputs into later calls in a user script.
        # Compare returned floats with the engineering tolerance, and input floats
        # with the same tolerance while preserving their exact types.
        for key in ("name", "args", "kwargs", "exception", "return"):
            if (key in ref) != (key in got):
                return [f"{label}: expected {ref!r}, got {got!r}"]
            if key in ref:
                matcher = (
                    within_tolerance if key in ("args", "kwargs", "return") else exact
                )
                mismatch = compare_value(ref[key], got[key], matcher, f"{label}.{key}")
                if mismatch:
                    return [mismatch]
    if len(expected.calls) != len(actual.calls):
        return [f"call count: expected {len(expected.calls)}, got {len(actual.calls)}"]

    failures = []
    for name in sorted(expected.files.keys() - actual.files.keys()):
        failures.append(f"missing recorder file: {name}")
    for name in sorted(actual.files.keys() - expected.files.keys()):
        failures.append(f"unexpected recorder file: {name}")
    kinds = recorder_types(expected.calls)
    for name in sorted(expected.files.keys() & actual.files.keys()):
        defaults = DEFAULT_RECORDER_TOLERANCES.get(kinds.get(name), {})
        ref_file, got_file = expected.files[name], actual.files[name]
        _compare_output_file(
            ref_file,
            got_file,
            name,
            failures,
            defaults.get("rtol", REL_TOL),
            defaults.get("atol", ABS_TOL),
            "step",
        )
    return failures


def main():
    if sys.argv[1:2] == ["--worker"]:
        _, _, script, backend, trace = sys.argv
        sys.argv[:] = [script]
        worker(Path(script), backend, Path(trace))
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=cases())
    parser.add_argument("--backend", default=STRUT_BACKEND)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Save the trace and recorder files here."
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix=f"strut-openseespy-{args.case}-") as directory:
        result = capture(args.case, args.backend, Path(directory))
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            write_trace(args.output / "calls.json", result.calls)
            for name, path in result.files.items():
                destination = args.output / "recorders" / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        if args.compare:
            failures = compare(reference(args.case), result)
            if failures:
                print("\n".join(failures), file=sys.stderr)
                return 1
        status = "matched the reference" if args.compare else "captured"
        print(
            f"{args.case}: {status} ({len(result.calls)} calls, {len(result.files)} files)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
