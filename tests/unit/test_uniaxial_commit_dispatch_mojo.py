from _mojo_solver_suite import run_solver_suite


def test_uniaxial_commit_dispatch():
    run_solver_suite("uniaxial_commit_dispatch", expected_tests=8)
