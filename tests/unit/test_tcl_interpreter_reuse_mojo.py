import os

import pytest
from _mojo_solver_suite import run_solver_suite


@pytest.mark.parametrize("suite", ["hinge_expression", "retry_probe"])
def test_tcl_interpreter_reuse(suite):
    # Both suites compare a reused Tcl interpreter or probe cache with fresh ones,
    # so they need the Tcl-linked test binary that run_tests.py builds.
    if not os.getenv("STRUT_MOJO_TEST_BIN"):
        pytest.skip("needs the Tcl-linked test binary from run_tests.py")
    run_solver_suite(suite)
