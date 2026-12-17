"""Find, build, and launch the Mojo solver."""

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path


def solver_environment(
    host: Path | None = None, *, gpu: bool = False
) -> dict[str, str]:
    from strut._cpu_calibration import defaults, solver_host

    env = {**defaults(host or solver_host(), gpu=gpu), **os.environ}
    if env.get("MOJO_PYTHON") or env.get("MOJO_PYTHON_LIBRARY"):
        return env

    import sysconfig

    lib_dir = sysconfig.get_config_var("LIBDIR")
    lib_name = sysconfig.get_config_var("INSTSONAME")
    if lib_dir and lib_name:
        library = Path(lib_dir) / lib_name
        if library.is_file():
            # Mojo otherwise launches Python to discover its shared library.
            env["MOJO_PYTHON_LIBRARY"] = str(library)
    return env


def find_solver(repo_root: Path, *, verbose: bool = False, gpu: bool = False) -> Path:
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv executable not found on PATH; required to run solver.")

    solver_bin = os.getenv("STRUT_MOJO_BIN")
    if solver_bin:
        return Path(solver_bin)

    solver_name = "strut_gpu" if gpu else "strut"
    if os.getenv("STRUT_PROFILE") == "1":
        solver_name += "_profile"
    solver_path = repo_root / "build" / "strut" / solver_name
    # GPU builds also key their cache by the visible devices, so always ask the
    # build script, which checks its own fingerprint.
    rebuild = gpu or not solver_path.exists()
    if not rebuild:
        src_dir = repo_root / "src" / "mojo"
        latest_src = max(
            (
                p.stat().st_mtime
                for p in src_dir.rglob("*")
                if p.suffix in {".mojo", ".json"}
            ),
            default=0.0,
        )
        rebuild = solver_path.stat().st_mtime < latest_src

    if rebuild:
        cmd = [uv, "run", "python", str(repo_root / "scripts" / "build_mojo_solver.py")]
        if gpu:
            cmd.append("--gpu")
        if verbose:
            print("+", " ".join(cmd))
        subprocess.run(cmd, check=True)
    return solver_path


def run_solver(
    solver: Path,
    input_path: str,
    output: str,
    *,
    compute_only: bool = False,
    verbose: bool = False,
    backend: str | None = None,
    explain_backend: bool = False,
) -> None:
    cmd = [str(solver), "--input", input_path, "--output", output]
    if backend == "gpu" and solver.name.startswith("strut_gpu"):
        # The GPU may also drive the display; see scripts/gpu_guard.py. Host-only
        # builds cannot touch the GPU and just report that they have no GPU target.
        guard = Path(__file__).resolve().parent / "gpu_guard.py"
        cmd = [
            sys.executable,
            str(guard),
            "--wait",
            "--",
            sys.executable,
            str(guard.with_name("run_calibrated_gpu.py")),
            *cmd,
        ]
    if compute_only:
        cmd.append("--compute-only")
    if backend:
        cmd += ["--backend", backend]
    if explain_backend:
        cmd.append("--explain-backend")
    if verbose:
        print("+", " ".join(cmd))
    subprocess.run(
        cmd, env=solver_environment(solver, gpu=backend == "gpu"), check=True
    )


def lower_one_dimensional_case(case_data: dict) -> bool:
    """Constrain the unused transverse DOF in the planar solver."""
    model = case_data.get("model")
    if model != {"ndm": 1, "ndf": 1}:
        return False
    for element in case_data["elements"]:
        if element["type"] not in {"truss", "corotTruss", "zeroLength"}:
            raise ValueError(f"unsupported 1D element {element['type']}")
        if any(direction != 1 for direction in element.get("dirs", [])):
            raise ValueError("1D zeroLength requires direction 1")
        if element["type"] == "zeroLength" and "orient" in element:
            x = element["orient"]["x"]
            norm = math.sqrt(sum(component * component for component in x))
            cosine = x[0] / norm
            element["orient"] = {
                "x": [cosine, math.sqrt(max(0.0, 1.0 - cosine * cosine)), 0.0],
                "y": [-math.sqrt(max(0.0, 1.0 - cosine * cosine)), cosine, 0.0],
            }
    case_data["model"] = {"ndm": 2, "ndf": 2}
    for node in case_data["nodes"]:
        node["y"] = 0.0
        node.pop("ndf", None)
        node["constraints"] = [*node.get("constraints", []), 2]
    return True
