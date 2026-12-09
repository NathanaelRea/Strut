import os

import pytest
from _mojo_solver_suite import run_solver_suite


def test_tcl_reply_format():
    # The suite compares replies with Tcl's own format, so it needs the
    # Tcl-linked test binary that run_tests.py builds.
    if not os.getenv("STRUT_MOJO_TEST_BIN"):
        pytest.skip("needs the Tcl-linked test binary from run_tests.py")
    run_solver_suite("tcl_reply_format")
