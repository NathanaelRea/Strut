"""Capture an OpenSeesPy script and compare it with the pinned reference."""

import argparse
import importlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import wraps
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import MethodDescriptorType, ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

FIXTURES = ROOT / "tests" / "fixtures" / "openseespy"
REFERENCES = FIXTURES / "references"
GENERATED_RECORDERS = ROOT / ".tmp" / "openseespy-reference-recorders"
LARGE_RECORDER_CASES = {"total_stress_single"}
RESPONSE_CASES = {
    "ex7_frame3d_analyze_dynamic_eq_bidirect",
    "ex7_frame3d_analyze_dynamic_eq_uniform",
    "ex8_genericframe3d_analyze_dynamic_eq_uniform",
    "ex8_genericframe3d_analyze_static_push",
}
RESPONSE_METADATA = "tcl-response.json"
# Recorder `.out` files stay out of git; this manifest pins their SHA-256s.
OUTPUT_DIGESTS = "out-sha256.json"
REFERENCE_BACKEND = "openseespy.opensees"
STRUT_BACKEND = "strut.opensees"
CORPUS_XFAIL = {}
CORPUS_BLOCKERS = {}


def require_reference_backend():
    ops = importlib.import_module(REFERENCE_BACKEND)
    if version("openseespy") != "3.8.0.0" or ops.version() != "3.8.0":
        raise RuntimeError("expected OpenSeesPy 3.8.0.0 (engine 3.8.0)")


def cases():
    return sorted(path.stem for path in FIXTURES.glob("*.py"))


def encode(value):
    """Snapshot values without conflating a list, tuple, or numeric subtype."""
    kind = type(value)
    if kind in (type(None), bool, int, float, str):
        return value
    if kind is MethodDescriptorType:
        return {"type": "method_descriptor", "name": value.__qualname__}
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
        if isinstance(value, np.ndarray):
            return {
                "type": "numpy.ndarray",
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "items": encode(value.tolist()),
            }
    raise TypeError(f"Unsupported Python value in ops call: {kind!r}")


class RecordingOps(ModuleType):
    def __init__(self, module, timed=False):
        super().__init__(module.__name__)
        self.module = module
        self.__all__ = getattr(
            module,
            "__all__",
            [name for name in dir(module) if not name.startswith("_")],
        )
        self.calls: list[dict[str, Any]] = []
        if hasattr(module, "OpenSeesParameter"):
            self.OpenSeesParameter = module.OpenSeesParameter
        self.timed = timed
        self.call_times: dict[str, int] = {}

    def __getattr__(self, name):
        target = getattr(self.module, name)
        # Internal backend callbacks and exception classes aren't command calls.
        if name.startswith("_") or not callable(target) or isinstance(target, type):
            return target

        @wraps(target)
        def record(*args, **kwargs):
            event = {"name": name, "args": [encode(arg) for arg in args]}
            if kwargs:
                event["kwargs"] = {key: encode(value) for key, value in kwargs.items()}
            self.calls.append(event)
            start = perf_counter_ns() if self.timed else 0
            try:
                result = target(*args, **kwargs)
            except Exception as exc:
                cls = type(exc)
                event["exception"] = {
                    "type": f"{cls.__module__}.{cls.__qualname__}",
                    "message": str(exc),
                }
                raise
            finally:
                if self.timed:
                    elapsed = perf_counter_ns() - start
                    self.call_times[name] = self.call_times.get(name, 0) + elapsed
            event["return"] = encode(result)
            return result

        setattr(self, name, record)
        return record


def write_trace(path, calls):
    # Keep one whole call per line for readable reference diffs.
    events = [json.dumps(event, allow_nan=False) for event in calls]
    path.write_text("[\n" + ",\n".join("  " + event for event in events) + "\n]\n")


def worker(script, backend, trace, example, timed):
    if example == "mpi-example":
        rank = int(os.environ["PMI_RANK"])
        rank_dir = Path(f"rank-{rank}")
        rank_dir.mkdir()
        os.chdir(rank_dir)
        trace = trace.parent / rank_dir / trace.name
    import_start = perf_counter_ns()
    module = importlib.import_module(backend)
    import_end = perf_counter_ns()
    ops = RecordingOps(module, timed)
    if example:
        import openseespy
        from openseespy_examples import configure_example

        sys.modules["opensees"] = sys.modules["openseespy.opensees"] = ops
        openseespy.opensees = ops
        if backend == STRUT_BACKEND:
            # Reliability evaluators import the backend by its qualified name.
            sys.modules[backend] = ops
            sys.modules["strut"].opensees = ops
        configure_example(script)
    else:
        sys.path.insert(0, str(script.parent))
    try:
        runpy.run_path(str(script), init_globals={"ops": ops}, run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    trace_start = perf_counter_ns()
    write_trace(trace, ops.calls)
    if timed:
        trace.with_name("timing.json").write_text(
            json.dumps(
                [
                    import_start,
                    import_end,
                    perf_counter_ns() - trace_start,
                    ops.call_times,
                ]
            )
        )


@dataclass
class Timing:
    wall_s: float
    startup_s: float
    import_s: float
    call_s: dict[str, float]


@dataclass
class Capture:
    calls: list[dict]
    files: dict[str, Path]
    stdout: str
    stderr: str
    timing: Timing | None = None
    response_metadata: dict | None = None


def recorder_digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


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
        elif "section" in args and "fiber" in args and response == "stressStrain":
            kind = "section_fiber_stress_strain"
        elif "section" in args and response in ("force", "deformation"):
            kind = f"section_{response}"
        else:
            kind = element_types.get(response)
        result[Path(args[args.index("-file") + 1]).as_posix()] = kind
    return result


def capture(
    case,
    backend,
    workspace,
    *,
    script=None,
    script_args=(),
    env=None,
    timeout=60,
    timed=False,
    mpi_launcher=None,
):
    from opensees_source_python import (
        SOURCE_MPI_CASE,
        check_mpi_rank,
        source_examples,
        stage_source_example,
    )
    from openseespy_examples import MPI_EXAMPLES, examples, stage_example

    mpi_case = case == SOURCE_MPI_CASE or case in MPI_EXAMPLES
    if mpi_case and mpi_launcher is None:
        raise ValueError(f"{case} requires a two-rank MPI launcher")
    if mpi_launcher is not None and (
        not mpi_case or backend not in {REFERENCE_BACKEND, STRUT_BACKEND}
    ):
        raise ValueError(
            "MPI capture requires a two-rank truss example and a supported backend"
        )
    workdir = workspace / "work"
    source = source_examples().get(case)
    example = examples().get(case)
    if script is None:
        script = FIXTURES / f"{case}.py"
    inputs = FIXTURES / "data" / case
    if source:
        script = stage_source_example(source, workdir, case)
    elif example:
        script = stage_example(example, workdir)
    elif inputs.is_dir():
        shutil.copytree(inputs, workdir)
    else:
        workdir.mkdir()
    existing = {
        path: path.stat().st_mtime_ns for path in workdir.rglob("*") if path.is_file()
    }
    trace = workspace / "calls.json"
    mode = "example" if example or source else ""
    traces = [trace]
    launcher = []
    if mpi_launcher is not None:
        mode = "mpi-example"
        traces = [workspace / f"rank-{rank}" / trace.name for rank in range(2)]
        for rank_trace in traces:
            rank_trace.parent.mkdir()
        launcher = [str(mpi_launcher), "-n", "2"]
    command = [
        *launcher,
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        str(script),
        backend,
        str(trace),
        mode,
        "timed" if timed else "",
        *script_args,
    ]
    start = perf_counter_ns()
    result = subprocess.run(
        command,
        cwd=workdir,
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    end = perf_counter_ns()
    if result.returncode or any(not output.is_file() for output in traces):
        raise RuntimeError(
            f"{case} under {backend} exited with status {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    calls = []
    for rank, output in enumerate(traces):
        rank_calls = json.loads(output.read_text())
        if mpi_launcher is not None:
            check_mpi_rank(rank, rank_calls, case)
        calls.extend(rank_calls)
    files = {
        path.relative_to(workdir).as_posix(): path
        for path in sorted(workdir.rglob("*"))
        if path.is_file() and path.stat().st_mtime_ns != existing.get(path)
    }
    if source:
        convergence_log = files.get("ConvergenceCheckLog.txt")
        if convergence_log is not None and convergence_log.stat().st_size == 0:
            del files["ConvergenceCheckLog.txt"]
        # The model JSON dumps describe input already verified by the call trace.
        # The comparison below checks analysis responses and recorder histories.
        for call in calls:
            args = call["args"]
            if call["name"] == "printModel" and "-JSON" in args and "-file" in args:
                files.pop(args[args.index("-file") + 1], None)
    missing = recorder_types(calls).keys() - files.keys()
    if missing:
        raise RuntimeError(
            f"{case} did not write requested recorder files: {sorted(missing)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    timing = None
    if timed:
        worker_timings = [
            json.loads(output.with_name("timing.json").read_text()) for output in traces
        ]
        call_ns = {}
        for _, _, _, rank_call_ns in worker_timings:
            for command_name, elapsed in rank_call_ns.items():
                call_ns[command_name] = max(call_ns.get(command_name, 0), elapsed)
        timing = Timing(
            (end - start - max(trace_ns for _, _, trace_ns, _ in worker_timings)) / 1e9,
            (max(import_end for _, import_end, _, _ in worker_timings) - start) / 1e9,
            max(
                import_end - import_start
                for import_start, import_end, _, _ in worker_timings
            )
            / 1e9,
            {name: elapsed / 1e9 for name, elapsed in call_ns.items()},
        )
    return Capture(calls, files, result.stdout, result.stderr, timing)


def ensure_untracked_outputs(case):
    """Regenerate the case's untracked `.out` recorders from OpenSeesPy.

    Git tracks only their SHA-256s in `OUTPUT_DIGESTS`. Missing or stale files
    are rebuilt from the pinned wheel and must match those digests exactly.
    """
    directory = REFERENCES / case
    manifest = directory / OUTPUT_DIGESTS
    if case in LARGE_RECORDER_CASES:
        manifest = directory / "sha256.json"
        directory = GENERATED_RECORDERS / case
    if not manifest.is_file():
        return directory
    digests = json.loads(manifest.read_text())
    directory.mkdir(parents=True, exist_ok=True)

    def current():
        return all(
            (directory / name).is_file() and recorder_digest(directory / name) == digest
            for name, digest in digests.items()
        )

    if current():
        return directory
    import fcntl
    import os

    with (directory / ".regenerate.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if current():
            return directory
        require_reference_backend()
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        with TemporaryDirectory(prefix=f"strut-openseespy-{case}-") as workspace:
            result = capture(
                case, REFERENCE_BACKEND, Path(workspace), env=env, timeout=600
            )
            for name, digest in digests.items():
                source = result.files.get(name)
                if source is None or recorder_digest(source) != digest:
                    raise RuntimeError(
                        f"{case}: OpenSeesPy did not reproduce {name}; "
                        "regenerate with scripts/generate_openseespy_references.py"
                    )
                destination = directory / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                staged = destination.with_name(destination.name + ".tmp")
                shutil.copyfile(source, staged)
                staged.replace(destination)
    return directory


def reference(case):
    calls = json.loads((REFERENCES / f"{case}.json").read_text())
    directory = ensure_untracked_outputs(case)
    files = {
        path.relative_to(directory).as_posix(): path
        for path in sorted(directory.rglob("*"))
        if path.is_file()
        and path.name not in (RESPONSE_METADATA, OUTPUT_DIGESTS, ".regenerate.lock")
    }
    metadata = (
        json.loads((directory / RESPONSE_METADATA).read_text())
        if case in RESPONSE_CASES
        else None
    )
    return Capture(calls, files, "", "", response_metadata=metadata)


def tcl_response_metadata(manifest, files):
    from compare_case import _load_direct_tcl_case_data
    from direct_tcl_support import resolve_entry_tcl_from_manifest

    entry = resolve_entry_tcl_from_manifest(manifest, ROOT)
    with TemporaryDirectory(prefix="strut-python-tcl-metadata-") as directory:
        case_root = manifest.parent
        if not (case_root / "generated" / "recorders.json").is_file():
            case_root = Path(directory)
        data = _load_direct_tcl_case_data(entry, ROOT, case_root, manifest)
    data["recorders"] = [
        item for item in data["recorders"] if item.get("raw_path") in files
    ]
    return data


def compare_response_recorders(expected, actual, data, *, metrics=None):
    """Apply the Tcl manifest's strict prefix, response measures, and scaling."""
    from compare_case import _compare_output_dirs
    from run_benchmarks import _normalize_reference_outputs

    with TemporaryDirectory(prefix="strut-python-response-") as directory:
        root = Path(directory)
        reference_root, actual_root = root / "expected", root / "actual"
        for output, files in ((reference_root, expected), (actual_root, actual)):
            for name, source in files.items():
                destination = output / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
            _normalize_reference_outputs(data, output)
        return _compare_output_dirs(
            data, reference_root, actual_root, response_metrics=metrics
        )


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


def compare_modal_report(reference_path, actual_path):
    """Compare all printed fields, allowing one eigenvector sign per mode."""
    from compare_case import _compare_vectors

    reference = reference_path.read_text().splitlines()
    actual = actual_path.read_text().splitlines()
    if len(reference) != len(actual):
        return f"report length: expected {len(reference)} lines, got {len(actual)}"

    section = ""
    for line, (left, right) in enumerate(zip(reference, actual), start=1):
        if left.startswith("*"):
            section = left
        if left == right:
            continue
        if not left.strip() or left.startswith(("#", "*")):
            return f"line {line}: expected {left!r}, got {right!r}"
        try:
            target = [float(field) for field in left.split()]
            result = [float(field) for field in right.split()]
        except ValueError:
            return f"line {line}: expected {left!r}, got {right!r}"
        if section == "* 6. MODAL PARTICIPATION FACTORS:":
            if not result or target[0] != result[0]:
                return f"line {line}: expected mode {target[0]}, got {right!r}"
            # A change in eigenvector sign reverses every factor in that row.
            if _compare_vectors(target[1:], [-v for v in result[1:]])[0]:
                continue
        ok, errors = _compare_vectors(target, result)
        if not ok:
            return f"line {line}: {', '.join(errors)}"
    return None


def compare_convergence_log(reference, actual):
    from compare_case import _isclose

    number = r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    pattern = re.compile(
        rf"check1=\(\s*{number}\), check2=\(\s*{number}\), dist=\s*{number}"
    )
    ref_lines = reference.read_text().splitlines()
    got_lines = actual.read_text().splitlines()
    if len(ref_lines) != len(got_lines):
        return "convergence check count differs"
    for index, (expected, got) in enumerate(
        zip(ref_lines, got_lines, strict=True),
        start=1,
    ):
        expected_values = pattern.fullmatch(expected)
        actual_values = pattern.fullmatch(got)
        if not expected_values or not actual_values:
            return f"invalid convergence check on row {index}"
        if not all(
            _isclose(float(a), float(b))
            for a, b in zip(
                actual_values.groups(), expected_values.groups(), strict=True
            )
        ):
            return f"row {index} differs: expected {expected!r}, got {got!r}"
    return None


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
    mode_signs = {}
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
                if key == "return" and ref["name"] == "nodeEigenvector":
                    mode = ref["args"][1]
                    signs = mode_signs.get(mode, (1, -1))
                    mismatches = [
                        compare_value(
                            ref[key],
                            got[key],
                            lambda value, target: matcher(sign * value, target),
                            f"{label}.{key}",
                        )
                        for sign in signs
                    ]
                    compatible = tuple(
                        sign
                        for sign, mismatch in zip(signs, mismatches)
                        if not mismatch
                    )
                    if not compatible:
                        return [
                            f"{mismatches[0]} (incompatible eigenvector sign for mode {mode})"
                        ]
                    mode_signs[mode] = compatible
                    continue
                mismatch = compare_value(ref[key], got[key], matcher, f"{label}.{key}")
                if mismatch:
                    return [mismatch]
        if ref["name"] in ("eigen", "wipe") and "return" in ref:
            mode_signs.clear()
    if len(expected.calls) != len(actual.calls):
        return [f"call count: expected {len(expected.calls)}, got {len(actual.calls)}"]

    failures = []
    for name in sorted(expected.files.keys() - actual.files.keys()):
        failures.append(f"missing recorder file: {name}")
    for name in sorted(actual.files.keys() - expected.files.keys()):
        failures.append(f"unexpected recorder file: {name}")
    if expected.response_metadata is not None:
        if failures:
            return failures
        return compare_response_recorders(
            expected.files, actual.files, expected.response_metadata
        )
    kinds = recorder_types(expected.calls)
    modal_reports = {
        Path(call["args"][call["args"].index("-file") + 1]).as_posix()
        for call in expected.calls
        if call["name"] == "modalProperties"
        and "return" in call
        and "-file" in call["args"]
    }
    form_reports = {
        Path(call["args"][0]).as_posix()
        for call in expected.calls
        if call["name"] == "runFORMAnalysis" and "return" in call
    }
    for name in sorted(expected.files.keys() & actual.files.keys()):
        defaults = DEFAULT_RECORDER_TOLERANCES.get(kinds.get(name), {})
        ref_file, got_file = expected.files[name], actual.files[name]
        if ref_file.stat().st_size == got_file.stat().st_size == 0:
            continue
        if name not in kinds and ref_file.read_bytes() == got_file.read_bytes():
            continue
        if name in modal_reports:
            if mismatch := compare_modal_report(ref_file, got_file):
                failures.append(f"{name}: {mismatch}")
            continue
        if name in form_reports:
            from compare_case import undefined_form_endpoint

            ref_report = undefined_form_endpoint(ref_file)
            got_report = undefined_form_endpoint(got_file)
            if ref_report is None or got_report is None or ref_report != got_report:
                failures.append(f"{name}: FORM report differs")
            continue
        if name == "ConvergenceCheckLog.txt":
            if mismatch := compare_convergence_log(ref_file, got_file):
                failures.append(f"{name}: {mismatch}")
            continue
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
        _, _, script, backend, trace, example, timed, *script_args = sys.argv
        sys.argv[:] = [script, *script_args]
        worker(Path(script), backend, Path(trace), example, bool(timed))
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    from opensees_source_python import source_examples
    from openseespy_examples import (
        EXAMPLE_HEAVY,
        EXAMPLE_TIMEOUTS,
        LIVE_EXAMPLES,
        REFERENCE_ERRORS,
        examples,
    )

    parser.add_argument("case", choices=[*cases(), *examples(), *source_examples()])
    parser.add_argument("--backend", default=STRUT_BACKEND)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--mpi-launcher", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Save the trace and recorder files here."
    )
    args = parser.parse_args()
    if args.compare and args.case in REFERENCE_ERRORS:
        parser.error(REFERENCE_ERRORS[args.case])
    with TemporaryDirectory(prefix=f"strut-openseespy-{args.case}-") as directory:
        root = Path(directory)
        actual = root / "actual"
        actual.mkdir()
        heavy = args.case in EXAMPLE_HEAVY
        mpi_launcher = args.mpi_launcher.resolve() if args.mpi_launcher else None
        result = capture(
            args.case,
            args.backend,
            actual,
            timeout=EXAMPLE_TIMEOUTS.get(args.case, 180 if heavy else 60),
            mpi_launcher=mpi_launcher,
        )
        if args.compare and (
            heavy
            or mpi_launcher is not None
            or args.case in LIVE_EXAMPLES
            or args.case in source_examples()
        ):
            require_reference_backend()
            baseline = root / "reference"
            baseline.mkdir()
            expected = capture(
                args.case,
                REFERENCE_BACKEND,
                baseline,
                timeout=EXAMPLE_TIMEOUTS.get(args.case, 180),
                mpi_launcher=mpi_launcher,
            )
        elif args.compare:
            expected = reference(args.case)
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
            failures = compare(expected, result)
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
