"""Local Strut analysis workspace."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
_checkout = PACKAGE_DIR.parents[1]
CHECKOUT = (
    _checkout
    if PACKAGE_DIR.parent.name == "gui"
    and (_checkout / "src/python/strut/_cli.py").is_file()
    else None
)
