"""Check staged GUI assets independently or exercise both native engines."""

import argparse
import os
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.release.bundle_cli import PYTHON_SOURCE, stage_gui
from scripts.smoke_test_wheel import smoke_gui


def check_assets(dist):
    html = (dist / "index.html").read_text(encoding="utf-8")
    references = {
        path.removeprefix("./")
        for path in re.findall(r'(?:src|href)="([^"]+)"', html)
        if not path.startswith("data:")
    }
    if "src/main.js" not in references:
        raise RuntimeError("Staged GUI is missing its module entry")
    for path in references:
        asset = (dist / path).resolve()
        if not asset.is_relative_to(dist.resolve()) or not asset.is_file():
            raise RuntimeError(f"Missing or invalid staged GUI asset: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-only", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        gui = stage_gui(Path(tmp))
        check_assets(gui / "web/dist")
        if args.assets_only:
            return
        packages = gui.parent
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
