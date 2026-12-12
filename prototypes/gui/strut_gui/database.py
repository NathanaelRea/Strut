"""Load the shared SQLite implementation without requiring a solver build."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src/python"))
from strut._database import Database, default_database_path

__all__ = ["Database", "default_database_path"]
