"""Load the shared SQLite implementation without requiring a solver build."""

from strut._database import Database, default_database_path

__all__ = ["Database", "default_database_path"]
