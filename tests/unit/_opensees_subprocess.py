"""Run OpenSeesPy solves that need fresh process state."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def run_pinned_solve(module_path, function, *args):
    pytest.importorskip("openseespy")
    child = """
import json
import runpy
import sys
import openseespy.opensees as ops

module_path, function, arguments = sys.argv[1:]
result = runpy.run_path(module_path)[function](ops, *json.loads(arguments))
print("RESULT " + json.dumps(result))
"""
    paths = [*sys.path, os.environ.get("PYTHONPATH", "")]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            child,
            str(Path(module_path).resolve()),
            function,
            json.dumps(args),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, (
        f"Pinned solve {function}{args} exited with {proc.returncode}\n"
        f"{proc.stdout}{proc.stderr}"
    )
    (result,) = [
        row[7:] for row in proc.stdout.splitlines() if row.startswith("RESULT ")
    ]
    return json.loads(result)
