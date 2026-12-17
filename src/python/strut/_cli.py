"""Launch the CLI shipped in the wheel."""

import os
import sys
from importlib.metadata import version
from pathlib import Path

from ._cpu import check_cpu


def main() -> None:
    if sys.argv[1:2] == ["gui"]:
        from strut_gui.serve import main as gui

        if os.getenv("STRUT_BACKEND") == "gpu":
            # The GUI normally bypasses the launcher for its bundled Tcl engine.
            # GPU jobs need the launcher to select the plugin and guard each run.
            os.environ.setdefault("STRUT_BIN", str(Path(sys.argv[0]).absolute()))
        elif not any(arg in ("--help", "-h") for arg in sys.argv) and not os.getenv(
            "STRUT_BIN"
        ):
            from . import _optimize
            from ._cpu_calibration import solver_host

            try:
                check_cpu()
            except ImportError as error:
                raise SystemExit(str(error)) from None
            directory = _optimize.directory()
            binary = directory / "strut"
            os.environ["STRUT_BIN"] = str(binary if binary.is_file() else solver_host())
        gui(sys.argv[2:], prog="strut gui")
        return
    if sys.argv[1:2] == ["diagnostics"]:
        from ._diagnostics import main as diagnostics

        diagnostics(sys.argv[2:])
        return
    if sys.argv[1:] == ["--version"]:
        print(f"strut {version('strut-fea')}")
        return
    try:
        check_cpu()
    except ImportError as error:
        raise SystemExit(str(error)) from None
    from . import _cpu_calibration, _optimize
    from ._gpu import prepare, requested

    if sys.argv[1:2] == ["calibrate"]:
        _cpu_calibration.main(sys.argv[2:])
        return
    if sys.argv[1:2] == ["optimize"]:
        _optimize.main(sys.argv[2:])
        return
    if sys.argv[1:] in ([], ["--help"], ["-h"]):
        print(
            "       strut optimize [--show | --reset]\n       strut calibrate [--quick | --show | --reset]",
            flush=True,
        )
        os.execv(_cpu_calibration.solver_host(), sys.argv)
    gpu = requested(sys.argv[1:])
    directory = _optimize.directory(gpu=gpu)
    if gpu:
        try:
            prepare(cli=True)
        except (OSError, RuntimeError) as error:
            raise SystemExit(str(error)) from None
    binary = directory / "strut"
    os.execv(binary if binary.is_file() else _cpu_calibration.solver_host(), sys.argv)


if __name__ == "__main__":
    main()
