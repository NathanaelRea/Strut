from _mojo_solver_suite import run_solver_suite


def test_shell_layered_batch():
    run_solver_suite("shell_layered_batch", expected_tests=5)
