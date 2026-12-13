"""Mark service tests that need the real solver or OpenSees reference."""


def requires_solver(test):
    test.requires_solver = True
    return test
