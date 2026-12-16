"""Verify the optional GPU wheel on a supported workstation.

Run through scripts/gpu_guard.py with the installed wheel's Python interpreter.
The directory containing this file also contains the paired Tcl script.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def check_python():
    from strut import opensees as ops

    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.fix(1, 1, 1, 1)
    ops.geomTransf("Linear", 1)
    for i in range(1, 97):
        ops.node(i + 1, i, 0.0)
        ops.element("elasticBeamColumn", i, i, i + 1, 1.0, 2000.0, 1.0, 1)

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(97, 1.0, 0.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("SparseSYM")
    ops.test("NormDispIncr", 1e-10, 20)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    for step in (1, 2):
        if ops.analyze(1) != 0:
            raise RuntimeError(f"analysis failed at step {step}")
        tip = ops.nodeDisp(97, 1)
        if abs(tip - step * 96.0 / 2000.0) > 1e-9:
            raise RuntimeError(f"unexpected tip displacement at step {step}: {tip}")
    ops.wipe()


def smoke():
    if not os.getenv("_STRUT_GPU_GUARD_PID"):
        raise SystemExit(
            "Run through uv run scripts/gpu_guard.py -- <wheel-python> scripts/release/smoke_gpu.py"
        )
    source = Path(__file__).resolve()
    cli = Path(sys.executable).with_name("strut")
    with TemporaryDirectory() as temp:
        env = dict(
            os.environ, STRUT_BACKEND="gpu", STRUT_VERBOSE="1", STRUT_CACHE_DIR=temp
        )
        env.update(
            STRUT_GPU_FIBERS="auto", STRUT_GPU_STEEL="1", STRUT_GPU_CALIBRATE="1"
        )
        plugin = None
        for command in (
            [cli, source.with_suffix(".tcl")],
            [sys.executable, source, "--python"],
        ):
            result = subprocess.run(
                command,
                cwd=temp,
                check=False,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            print(result.stdout)
            result.check_returncode()
            if "GPU sparse LDLT factorizations: 4" not in result.stdout:
                raise RuntimeError("Expected four GPU factorizations over two steps")
            (library,) = Path(temp).glob("gpu/*/strut_gpu.so")
            (calibration,) = library.parent.glob("calibration-*.json")
            settings = json.loads(calibration.read_text())
            rows = settings["rows"]
            workers = settings["workers"]
            teams = set(settings["machine"]["candidates"])
            shapes = {"tall", "wide", "shell", "solid", "bridge"}
            observed = {
                (row["workers"], row["shape"])
                for row in settings["hybrid"]
                if row["prefix_percent"] == 0
            }
            if observed != {(n, shape) for n in teams for shape in shapes}:
                raise RuntimeError("Missing CPU matrix calibration")
            if {row["workers"] for row in settings["bandwidth"]} != teams:
                raise RuntimeError("Missing CPU bandwidth calibration")
            if workers > 1 and not any(
                row["prefix_percent"] > 0 for row in settings["hybrid"]
            ):
                raise RuntimeError("Expected a measured hybrid schedule")
            if any(int(row["workers"]) != workers for row in rows):
                raise RuntimeError("Material calibration used the wrong worker count")
            for family in ("steel02", "concrete01", "concrete02", "shell"):
                samples = [row for row in rows if row["family"] == family]
                if len(samples) != (4 if family == "shell" else 5) or any(
                    row["valid"] != "1" for row in samples
                ):
                    raise RuntimeError(f"Incomplete calibration for {family}")
            current = (
                library,
                library.stat().st_mtime_ns,
                calibration,
                calibration.stat().st_mtime_ns,
            )
            if plugin and plugin != current:
                raise RuntimeError(
                    "Python did not reuse the Tcl GPU plugin and calibration"
                )
            plugin = current


if __name__ == "__main__":
    if sys.argv[1:] == ["--python"]:
        check_python()
    else:
        smoke()
