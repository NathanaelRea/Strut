from _mojo_solver_suite import run_solver_suite


def test_typed_case_session(tmp_path):
    run_solver_suite("case_session", tmp_path)
