"""Launch the CLI shipped in the wheel."""

import os
import sys
from importlib.metadata import version
from pathlib import Path

from ._cpu import check_cpu


def main() -> None:
    if sys.argv[1:2] == ["gui"]:
        from strut_gui.serve import main as gui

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
    os.execv(Path(__file__).with_name("strut"), sys.argv)
