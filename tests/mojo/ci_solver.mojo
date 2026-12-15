"""Run whole-solver suites using the same compilation as the CI CLI."""

from std.os import getenv
from std.sys import argv

from strut import main as run_solver
from test_case_input_native import main as run_case_input
from test_case_session import main as run_case_session
from test_hinge_expression import main as run_hinge_expression
from test_opensees_builder import main as run_builder
from test_retry_probe import main as run_retry_probe
from test_shell_layered_batch import main as run_shell_layered_batch
from test_shell_rebar_bank import main as run_rebar_bank
from test_tcl_reply_format import main as run_tcl_reply_format
from test_triple_pendulum_thermal import main as run_triple_pendulum_thermal
from test_uniaxial_catalogue import main as run_catalogue
from test_uniaxial_commit_dispatch import main as run_commit_dispatch


def main() raises:
    # TestSuite reads argv for its own --only and --skip flags.
    var suite = getenv("STRUT_MOJO_TEST_SUITE")
    if suite == "":
        run_solver()
        return

    if suite == "case_session" and len(argv()) == 2:
        run_case_session()
    elif suite == "case_input_native":
        run_case_input()
    elif suite == "opensees_builder":
        run_builder()
    elif suite == "uniaxial_catalogue":
        run_catalogue()
    elif suite == "tcl_reply_format":
        run_tcl_reply_format()
    elif suite == "uniaxial_commit_dispatch":
        run_commit_dispatch()
    elif suite == "shell_rebar_bank":
        run_rebar_bank()
    elif suite == "shell_layered_batch":
        run_shell_layered_batch()
    elif suite == "hinge_expression":
        run_hinge_expression()
    elif suite == "retry_probe":
        run_retry_probe()
    elif suite == "triple_pendulum_thermal":
        run_triple_pendulum_thermal()
    else:
        raise Error("unknown Mojo suite or incorrect number of arguments")
