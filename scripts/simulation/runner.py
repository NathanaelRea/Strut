"""Keep the exact input, seed and diagnostics together even on a failed comparison."""

import json
import math
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

import ab_compare
from solver_runner import find_solver, solver_environment

from .seed import VERSION
from .suites import Scenario
from .timing import check_recorders, expected_recorders, read_window

SCRIPTS = Path(__file__).resolve().parents[1]


def run(
    scenario: Scenario,
    output: Path,
    threads: int,
    compare: str | None,
    generate_only: bool,
) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix=f"{scenario.name}_", dir=output.resolve()))
    command = f"{scenario.reproduce} --threads {threads}"
    if compare:
        command += f" --compare {compare}"
    if generate_only:
        command += " --generate-only"
    print(f"{command}\n  {root}", flush=True)
    manifest = {
        "generator_version": VERSION,
        "scenario": asdict(scenario),
        "reproduce": command,
    }

    def save():
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def execute(label, args, env=None, cwd=root):
        log = root / f"{label}.log"
        with log.open("w") as stream:
            result = subprocess.run(
                args,
                check=False,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=cwd,
                timeout=1000,
            )
        if result.returncode:
            raise ValueError(
                f"{label} failed ({result.returncode}) see {log}\n{log.read_text()[-600:]}"
            )

    save()
    try:
        data = scenario.generate()
        case = root / "input.json"
        case.write_text(json.dumps(data, allow_nan=False) + "\n")
        manifest["declared_coverage"] = scenario.coverage(data)
        save()
        if generate_only:
            return root

        solver = find_solver(SCRIPTS.parent).resolve()

        def solve(name, workers):
            out = root / name
            env = {
                **solver_environment(),
                "STRUT_THREADS": str(workers),
                "STRUT_TRANSIENT_WARMUP_STEPS": str(scenario.warmup),
            }
            execute(name, [solver, "--input", case, "--output", out], env)
            window = read_window(out, scenario.warmup, scenario.steps)
            check_recorders(out, expected_recorders(data))
            manifest[name] = window
            save()
            print(
                f"  {workers} thread(s)  {window['elapsed_ns'] / scenario.steps / 1e6:.4f} ms/step  "
                f"{window['iterations'] / scenario.steps:.2f} iterations/step"
            )

        solve("strut", threads)
        if compare == "opensees":
            script = root / "model.tcl"
            execute(
                "export", [sys.executable, SCRIPTS / "json_to_tcl.py", case, script]
            )
            from run_benchmarks import _opensees_binary

            reference = root / "reference"
            reference.mkdir()
            # Tcl can return success after a failed analyze. Require the final domain time.
            with script.open("a") as file:
                file.write(
                    "\nset done [open completed.txt w]\nputs $done [getTime]\nclose $done\n"
                )
            execute(
                "opensees",
                [_opensees_binary(SCRIPTS.parent), script],
                {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                cwd=reference,
            )
            done = reference / "completed.txt"
            if not done.exists() or not math.isclose(
                float(done.read_text()), (scenario.warmup + scenario.steps) * 0.01
            ):
                raise ValueError(
                    f"OpenSees did not finish shaking, see {root / 'opensees.log'}"
                )
            check_recorders(reference, expected_recorders(data))
            execute(
                "parity",
                [
                    sys.executable,
                    SCRIPTS / "compare_case.py",
                    "--case-root",
                    root,
                    "--case-json",
                    case,
                ],
            )
        if compare == "threads":
            solve("other", 4 if threads == 1 else 1)
            ok, _, detail = ab_compare._compare_outputs(
                root / "strut", root / "other", 1e-7, 1e-10
            )
            if not ok:
                raise ValueError(f"thread mismatch {detail}")
        manifest["status"] = "passed"
    except (Exception, SystemExit) as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        save()
    return root
