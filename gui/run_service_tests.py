"""Run the GUI service suite independently of installed solver binaries."""

import argparse
import os
import sys
import unittest
from pathlib import Path

GUI = Path(__file__).resolve().parent
PYTHON_SOURCE = GUI.parent / "src/python"
sys.path.insert(0, str(PYTHON_SOURCE))


class ServiceLoader(unittest.TestLoader):
    def __init__(self, integration):
        super().__init__()
        self.integration = integration

    def getTestCaseNames(self, case):
        return [
            name
            for name in super().getTestCaseNames(case)
            if (
                getattr(case, "requires_solver", False)
                or getattr(getattr(case, name), "requires_solver", False)
            )
            == self.integration
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--integration", action="store_true", help="Run only solver and reference tests"
    )
    args = parser.parse_args()
    if args.integration:
        # Probe subprocesses must import the extension from this checkout.
        if not (PYTHON_SOURCE / "strut/_native.so").is_file():
            sys.exit(
                "Build the Python extension with uv run python scripts/build_mojo_solver.py --python"
            )
        paths = [str(PYTHON_SOURCE)]
        if existing := os.getenv("PYTHONPATH"):
            paths.append(existing)
        os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    suite = ServiceLoader(args.integration).discover(str(GUI / "tests"))
    result = unittest.TextTestRunner().run(suite)
    if args.integration and result.skipped:
        for test, reason in result.skipped:
            print(f"{test}: {reason}", file=sys.stderr)
        sys.exit("Integration tests require the native builds and reference data.")
    sys.exit(not result.wasSuccessful() or not result.testsRun)
