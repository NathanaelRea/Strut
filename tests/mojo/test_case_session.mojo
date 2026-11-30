from std.sys import argv
from std.testing import assert_true
from std.pathlib import Path
from engine_api.session import CaseSession
from json_native import parse_json_native
from solver.run_case.input_types import StageInput, parse_case_input_native
from strut_io import CaseSourceInfo


def main() raises:
    var path = "tests/validation/elastic_truss_3d_basic/elastic_truss_3d_basic.json"
    var input = parse_case_input_native(parse_json_native(Path(path).read_text()))
    var stage = StageInput()
    stage.analysis = input.analysis
    stage.loads = input.loads.copy()
    var session = CaseSession()
    session.open(input^, CaseSourceInfo("", ""), String(argv()[1]))
    var result = session.analyze(stage^)
    assert_true(result.status == 0, "typed stage did not converge")
    var response = session.node_state(2)
    assert_true(response.node_dofs == 3, "unexpected nodal response size")
    assert_true(abs(response.values[0] - 1.5e-6) < 1e-14, "unexpected nodal displacement")
    session.set_time(4.0)
    assert_true(session.get_time() == 4.0, "setTime did not update the session clock")
    session.load_const(0.0)
    assert_true(session.get_time() == 0.0, "loadConst did not update the session clock")
    session.wipe()
    var next = parse_case_input_native(parse_json_native(Path(path).read_text()))
    session.open(next^, CaseSourceInfo("", ""), String(argv()[1]))
    assert_true(session.get_time() == 0.0, "new domain did not start at zero")
    session.wipe()
