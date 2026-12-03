"""Run whole-solver suites using the same compilation as the CI CLI."""

from std.sys import argv

from strut import main as run_solver
from test_case_input_native import main as run_case_input
from test_case_session import run_case_session
from test_opensees_builder import main as run_builder
from test_uniaxial_catalogue import main as run_catalogue


def main() raises:
    var args = argv()
    if len(args) < 2 or args[1] != "--mojo-test":
        run_solver()
        return

    if len(args) == 4 and args[2] == "case_session":
        run_case_session(String(args[3]))
    elif len(args) == 3 and args[2] == "case_input_native":
        run_case_input()
    elif len(args) == 3 and args[2] == "opensees_builder":
        run_builder()
    elif len(args) == 3 and args[2] == "uniaxial_catalogue":
        run_catalogue()
    else:
        raise Error("unknown Mojo suite or incorrect number of arguments")
