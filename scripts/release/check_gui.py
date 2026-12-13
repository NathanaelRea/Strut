"""Exercise the wheel's GUI layout with the solver already built by PR CI."""

import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.release.bundle_cli import PYTHON_SOURCE, stage_gui
from scripts.smoke_test_wheel import smoke_gui


def main():
    with TemporaryDirectory() as tmp:
        packages = stage_gui(Path(tmp)).parent
        engine = packages / "strut"
        shutil.copytree(
            PYTHON_SOURCE, engine, ignore=shutil.ignore_patterns("__pycache__")
        )
        (engine / "strut").symlink_to(
            Path(os.environ["STRUT_BIN"]).resolve(strict=True)
        )
        # Match the wheel entry point without importing the editable checkout.
        smoke_gui(
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(packages)!r}); from strut._cli import main; main()",
        )


if __name__ == "__main__":
    main()
