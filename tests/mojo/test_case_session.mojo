from std.math import sqrt
from std.sys import argv
from std.testing import assert_true
from std.pathlib import Path
from engine_api.session import CaseSession
from json_native import parse_json_native
from solver.run_case.input_types import (
    AnalysisInput,
    MassInput,
    StageInput,
    parse_case_input_native,
)
from strut_io import CaseSourceInfo
from tag_types import AnalysisTypeTag


def main() raises:
    run_case_session(String(argv()[1]))


def run_case_session(output: String) raises:
    var path = "tests/validation/elastic_truss_3d_basic/elastic_truss_3d_basic.json"
    var input = parse_case_input_native(parse_json_native(Path(path).read_text()))
    input.masses.append(MassInput(2, 1, 2.0))
    var stage = StageInput()
    stage.analysis = input.analysis
    stage.loads = input.loads.copy()
    var session = CaseSession()
    session.open(input^, CaseSourceInfo("", ""), output.copy())
    var result = session.analyze(stage^)
    assert_true(result.status == 0, "typed stage did not converge")
    var response = session.node_state(2)
    assert_true(response.node_dofs == 3, "unexpected nodal response size")
    assert_true(abs(response.values[0] - 1.5e-6) < 1e-14, "unexpected nodal displacement")
    var reaction = session.node_reaction(1)
    assert_true(abs(reaction[0] + 1000.0) < 1e-9, "unexpected truss support reaction")
    var modal = StageInput()
    modal.analysis = AnalysisInput()
    modal.analysis.type = "modal_eigen"
    modal.analysis.type_tag = AnalysisTypeTag.ModalEigen
    modal.analysis.steps = 1
    modal.analysis.num_modes = 1
    var eigenvalues = session.eigen(modal^)
    assert_true(abs(eigenvalues[0] - 1e9 / 3.0) < 1e-5, "unexpected truss eigenvalue")
    var mode = session.node_eigenvector(2, 1)
    assert_true(abs(abs(mode[0]) - sqrt(0.5)) < 1e-12, "unexpected truss mode shape")
    session.set_time(4.0)
    assert_true(session.get_time() == 4.0, "setTime did not update the session clock")
    session.load_const(0.0)
    assert_true(session.get_time() == 0.0, "loadConst did not update the session clock")
    session.wipe()
    var next = parse_case_input_native(parse_json_native(Path(path).read_text()))
    session.open(next^, CaseSourceInfo("", ""), output.copy())
    assert_true(session.get_time() == 0.0, "new domain did not start at zero")
    session.wipe()
