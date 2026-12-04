"""Launch the CLI shipped in the wheel."""

import os
import sys
from pathlib import Path

from ._cpu import check_cpu


def main() -> None:
    try:
        check_cpu()
    except ImportError as error:
        raise SystemExit(str(error)) from None
    os.execv(Path(__file__).with_name("strut"), sys.argv)
