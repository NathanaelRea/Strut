from _mojo_solver_suite import run_solver_suite


def test_triple_pendulum_thermal_mojo_suite():
    run_solver_suite("triple_pendulum_thermal", expected_tests=1)
