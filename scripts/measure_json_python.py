#!/usr/bin/env python3
"""Measure one run per CPU configuration for a solver JSON case."""

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter, time_ns

from heavy_lock import heavy_job

ROOT = Path(__file__).resolve().parents[1]
CONFIGURATIONS = {
    "tcl": (None, 1),
    "strut-json-1": (None, 1),
    "strut-json-8": (None, 8),
    "openseespy": ("openseespy.opensees", 1),
    "strut-python-1": ("strut.opensees", 1),
    "strut-python-8": ("strut.opensees", 8),
}


def python_worker(script):
    """Inject the backend as-is, timing only its analysis entry points."""
    started = perf_counter()
    backend = importlib.import_module(os.environ["STRUT_BENCHMARK_PYTHON_BACKEND"])
    imported = perf_counter()
    code = compile(script.read_bytes(), str(script), "exec")
    compiled = perf_counter()
    phases = {
        "python_started": started,
        "import_s": imported - started,
        "compile_s": compiled - imported,
        "build_s": None,
        "analysis_s": 0.0,
    }
    print(
        f"Imported and compiled {script.name} in {compiled - started:.3f} s", flush=True
    )

    def time_command(name):
        command = getattr(backend, name)

        def measured(*args):
            before = perf_counter()
            if phases["build_s"] is None:
                phases["build_s"] = before - compiled
                print(f"Built model in {phases['build_s']:.3f} s", flush=True)
            print(f"Starting {name}{args}", flush=True)
            try:
                result = command(*args)
                print(
                    f"Finished {name}{args} in {perf_counter() - before:.3f} s",
                    flush=True,
                )
                return result
            finally:
                phases["analysis_s"] += perf_counter() - before

        return measured

    for name in ("analyze", "eigen"):
        setattr(backend, name, time_command(name))
    try:
        exec(code, {"ops": backend, "__name__": "__main__", "__file__": str(script)})  # noqa: S102
    finally:
        Path("python-phases.json").write_text(json.dumps(phases, indent=2) + "\n")


def timed_tcl(model, out):
    from run_benchmarks import _inject_opensees_timing, _opensees_binary

    lines = _inject_opensees_timing(
        model.read_text().splitlines(), "analysis_time_us.txt"
    )
    first = next(
        i for i, line in enumerate(lines) if line.startswith("set __strut_t0 ")
    )
    lines.insert(first, 'puts stderr "Build ready [clock microseconds]"')
    lines.insert(0, 'puts stderr "Tcl started [clock microseconds]"')
    for i in reversed(range(len(lines))):
        if lines[i].startswith("incr __strut_analysis_us "):
            lines.insert(
                i + 1, 'puts stderr "Analysis call finished [clock microseconds]"'
            )
    lines.append('puts stderr "Tcl completed"')
    script = out / "timed.tcl"
    script.write_text("\n".join(lines) + "\n")
    return [_opensees_binary(ROOT), script.name]


def measure(configuration, case, model, out):
    from solver_runner import find_solver, solver_environment

    backend, threads = CONFIGURATIONS[configuration]
    env = {
        **solver_environment(),
        "OPENBLAS_CORETYPE": "Haswell",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "STRUT_THREADS": str(threads),
    }
    out.mkdir(parents=True, exist_ok=False)
    if backend:
        env["STRUT_BENCHMARK_PYTHON_BACKEND"] = backend
        command = [sys.executable, Path(__file__).resolve(), "--worker", model]
    elif configuration == "tcl":
        command = timed_tcl(model, out)
    else:
        command = [
            find_solver(ROOT),
            "--backend",
            "cpu",
            "--input",
            case,
            "--output",
            out,
        ]

    print(
        f"Running {case.stem} with {configuration}. Log in {out / 'engine.log'}",
        flush=True,
    )
    started = perf_counter()
    epoch_us = time_ns() // 1000
    with (out / "engine.log").open("w") as log:
        process = subprocess.run(
            ["/usr/bin/time", "-o", "rss-kib", "-f", "%M", *command],
            cwd=out,
            check=False,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    rss_path = out / "rss-kib"
    result = {"exit": process.returncode, "wall_s": perf_counter() - started}
    if rss_path.is_file():
        result["rss_mib"] = int(rss_path.read_text().splitlines()[-1]) / 1024
    if backend:
        phases_path = out / "python-phases.json"
        if phases_path.is_file():
            phases = json.loads(phases_path.read_text())
            result["startup_s"] = phases.pop("python_started") - started
            result.update(phases)
    elif configuration == "tcl":
        log = (out / "engine.log").read_text(errors="replace").splitlines()
        timestamps = {
            line.rsplit(" ", 1)[0]: int(line.rsplit(" ", 1)[1])
            for line in log
            if line.startswith(("Tcl started ", "Build ready "))
        }
        if "Build ready" in timestamps:
            result["build_s"] = (
                timestamps["Build ready"] - timestamps["Tcl started"]
            ) / 1e6
        if "Tcl started" in timestamps:
            result["startup_s"] = (timestamps["Tcl started"] - epoch_us) / 1e6
        if "Tcl completed" not in log:
            result["exit"] = result["exit"] or 1
        else:
            result["analysis_s"] = (
                float((out / "analysis_time_us.txt").read_text()) / 1e6
            )
    else:
        phase_path = out / "phase_times_us.json"
        if phase_path.is_file():
            phases = json.loads(phase_path.read_text())
            result["build_s"] = (
                phases["case_load_parse_us"] + phases["model_build_dof_map_us"]
            ) / 1e6
            result["analysis_s"] = phases["analysis_us"] / 1e6
            result["startup_and_exit_s"] = (
                result["wall_s"] - phases["total_case_us"] / 1e6
            )
    (out / "measurement.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{case.stem} {configuration} {result}", flush=True)
    return result["exit"]


def main():
    from json_to_tcl import emit_case
    from opensees_script_writer import PythonWriter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", action="append", choices=CONFIGURATIONS)
    args = parser.parse_args()
    failed = False
    for case in args.cases:
        case = case.resolve()
        out = args.output.resolve() / case.stem
        out.mkdir(parents=True, exist_ok=True)
        generated = {}
        for configuration in args.engine or CONFIGURATIONS:
            kind = "py" if CONFIGURATIONS[configuration][0] else "tcl"
            model = out / f"model.{kind}"
            if kind not in generated and (kind == "py" or configuration == "tcl"):
                start = perf_counter()
                if kind == "py":
                    emit_case(case, model, PythonWriter)
                else:
                    emit_case(case, model)
                generated[kind] = perf_counter() - start
                print(f"Generated {model} in {generated[kind]:.3f} s", flush=True)
                (out / f"generation-{kind}.json").write_text(
                    json.dumps(
                        {"seconds": generated[kind], "bytes": model.stat().st_size}
                    )
                    + "\n"
                )
            failed |= bool(measure(configuration, case, model, out / configuration))
    return int(failed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        python_worker(Path(sys.argv[2]))
    else:
        with heavy_job("measure-json-python"):
            sys.exit(main())
