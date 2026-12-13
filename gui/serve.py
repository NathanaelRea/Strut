"""Launch the Strut GUI from a source checkout."""

import sys
from pathlib import Path

# The fake service uses the checkout's SQLite module without installing Strut.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/python"))

from strut_gui.serve import find_strut, main

__all__ = ["find_strut", "main"]

if __name__ == "__main__":
    main()
