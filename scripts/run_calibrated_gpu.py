"""Apply the wheel's calibration policy to a directly compiled GPU solver."""

import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    if not os.environ.get("_STRUT_GPU_GUARD_PID"):
        raise SystemExit("Run the GPU solver through scripts/gpu_guard.py")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/python"))
    from strut._gpu_calibration import FLOORS, apply, env_name

    if sys.argv[1] == "--prepare":
        solver = Path(sys.argv[2]).resolve()
        subprocess.run([solver, "--check-gpu"], check=True, stdout=sys.stderr)
        status = apply(None, solver)
        if status == "failed":
            raise SystemExit(
                "Cannot benchmark automatic GPU placement without calibration"
            )
        floors = {
            env_name(f): os.environ[env_name(f)]
            for f in FLOORS
            if env_name(f) in os.environ
        }
        tuning = {
            name: os.environ[name]
            for name in (
                "STRUT_GPU_WORKERS",
                "STRUT_GPU_TUNED_PREFIX",
                "STRUT_GPU_TREE_CACHE",
                "STRUT_GPU_TREE_WORKERS",
            )
            if name in os.environ
        }
        print(
            json.dumps({"calibration": status, "thresholds": floors, "tuning": tuning})
        )
        return

    solver = Path(sys.argv[1]).resolve()
    apply(None, solver)
    os.execv(solver, sys.argv[1:])


if __name__ == "__main__":
    main()
