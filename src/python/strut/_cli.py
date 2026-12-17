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
        else:
            from ._optimize import prepare as prepare_cpu

            if (
                "--help" not in sys.argv
                and "-h" not in sys.argv
                and not os.getenv("STRUT_BIN")
            ):
                native = prepare_cpu()
                if native:
                    os.environ["STRUT_BIN"] = str(native / "strut")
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
    native = _optimize.prepare(gpu=gpu)
    if gpu:
        try:
            prepare(cli=True)
        except (OSError, RuntimeError) as error:
            raise SystemExit(str(error)) from None
    os.execv(native / "strut" if native else _cpu_calibration.solver_host(), sys.argv)


if __name__ == "__main__":
    main()
