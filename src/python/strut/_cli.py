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
    from ._gpu import prepare, requested

    if requested(sys.argv[1:]):
        try:
            prepare(cli=True)
        except (OSError, RuntimeError) as error:
            raise SystemExit(str(error)) from None
    os.execv(Path(__file__).with_name("strut"), sys.argv)


if __name__ == "__main__":
    main()
