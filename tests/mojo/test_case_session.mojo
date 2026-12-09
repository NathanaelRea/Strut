from std.math import sqrt
from std.memory import bitcast
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true
from std.pathlib import Path
from engine_api.session import CaseSession
from frontends.opensees.reply import Reply
from frontends.opensees.session import OpenSeesSession
from json_native import parse_json_native
from solver.run_case.input_types import (
    AnalysisInput,
    MassInput,
    StageInput,
    parse_case_input_native,
)
from solver.run_case.session import SessionCommand, SessionQuery, SessionResponse
from strut_io import CaseSourceInfo
from tag_types import AnalysisTypeTag

from opensees_builder_helpers import run_session


def _bits(value: Float64) -> UInt64:
    return bitcast[DType.uint64](value)


def _assert_same(actual: Float64, expected: Float64, what: String) raises:
    assert_equal(_bits(actual), _bits(expected), what)


def _assert_same_values(actual: List[Float64], expected: List[Float64], what: String) raises:
    assert_equal(len(actual), len(expected), what)
    for i in range(len(actual)):
        _assert_same(actual[i], expected[i], what)


def _worker_query(
    mut solver: CaseSession, var operation: String, tag: Int
) raises -> SessionResponse:
    # Send the query to the worker, as the caller does when no driver is parked.
    var command = SessionCommand("")
    command.query = SessionQuery(operation^, tag, "", False, 1)
    return solver.request(command^)


def _reply_number(reply: Reply) raises -> Float64:
    assert_true(reply.value.isa[Float64](), "expected a number")
    return reply.value[Float64]


def _reply_values(reply: Reply) raises -> List[Float64]:
    assert_true(reply.value.isa[List[Float64]](), "expected a list")
    return reply.value[List[Float64]].copy()


def _check_parked_queries(mut session: OpenSeesSession) raises:
    # Every read the parked driver answers matches the worker's own answer.
    var value = 0.0
    assert_true(session.solver.try_parked_node_value(2, 0, 1, value), "driver is not parked")
    var node = _worker_query(session.solver, "node", 2)
    assert_equal(node.node_dofs, 2)
    var parked = session.solver.node_state(2)
    assert_equal(parked.node_dofs, node.node_dofs)
    _assert_same_values(parked.values, node.values, "parked node state")
    var commands: List[String] = ["nodeDisp", "nodeVel", "nodeAccel"]
    for field in range(3):
        var values: List[Float64] = []
        assert_true(session.solver.try_parked_node_values(2, field, 2, values))
        for dof in range(1, 3):
            var expected = node.values[field * node.node_dofs + dof - 1]
            assert_true(session.solver.try_parked_node_value(2, field, dof, value))
            _assert_same(value, expected, "parked node component")
            _assert_same(values[dof - 1], expected, "parked node field")
            var reply = run_session(session, commands[field] + " 2 " + String(dof))
            _assert_same(_reply_number(reply), expected, commands[field])
        var reply = run_session(session, commands[field] + " 2")
        _assert_same_values(_reply_values(reply), values, commands[field])
    # The node query's width bounds the shortcut; the full path reports the rest.
    assert_false(session.solver.try_parked_node_value(2, 0, 3, value))
    assert_false(session.solver.try_parked_node_value(7, 0, 1, value))
    var time = session.solver.query(SessionQuery("time", 0, "", False, 1))
    _assert_same(time.time.value(), _worker_query(session.solver, "time", 0).time.value(), "time")
    var operations: List[String] = ["testIter", "testNorm", "numIter", "numFact"]
    for operation in operations:
        var from_parked = session.solver.query(SessionQuery(String(operation), 0, "", False, 1))
        var from_worker = _worker_query(session.solver, String(operation), 0)
        _assert_same_values(from_parked.values, from_worker.values, operation)
    # A query the waiting driver answers itself leaves it parked.
    assert_true(session.solver.try_parked_node_value(2, 1, 1, value), "driver left after a query")


def test_parked_queries_match_the_worker(output: String) raises:
    # Steel01 yields under the load, so the steps take several Newton iterations.
    var session = OpenSeesSession(CaseSourceInfo("", ""), output, live=True)
    for line in [
        "model basic -ndm 2 -ndf 2",
        "node 1 0 0",
        "node 2 1 0",
        "fix 1 1 1",
        "fix 2 0 1",
        "mass 2 1 0",
        "uniaxialMaterial Steel01 1 10 100 0.01",
        "element truss 1 1 2 1 1",
        "timeSeries Trig 1 0 10 0.5 -factor 30",
        "pattern Plain 1 1",
        "load 2 1 0",
        "constraints Plain",
        "numberer Plain",
        "system BandGeneral",
        "test NormDispIncr 1e-12 30",
        "algorithm Newton",
        "integrator Newmark 0.5 0.25",
        "analysis Transient",
    ]:
        _ = run_session(session, line)
    var iterated = False
    for step in range(300):
        var status = run_session(session, "analyze 1 0.01")
        assert_equal(status.value[Int], 0, "analyze failed")
        # The driver parks before its reply, so the next query always finds it.
        _check_parked_queries(session)
        # testNorm is sized to the iteration limit, so count with testIter. An
        # elastic step converges on its second NormDispIncr check.
        var iterations = run_session(session, "testIter")
        assert_true(iterations.value.isa[Int](), "expected an iteration count")
        iterated = iterated or iterations.value[Int] > 2
        if step % 50 == 49:
            # A command the driver cannot answer withdraws its parked state.
            _ = run_session(session, "setTime " + String(session.time))
            var value = 0.0
            assert_false(session.solver.try_parked_node_value(2, 0, 1, value), "still parked")
    assert_true(iterated, "the steps never yielded")


def main() raises:
    var path = "tests/validation/elastic_truss_3d_basic/elastic_truss_3d_basic.json"
    var input = parse_case_input_native(parse_json_native(Path(path).read_text()))
    input.masses.append(MassInput(2, 1, 2.0))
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
    session.open(next^, CaseSourceInfo("", ""), String(argv()[1]))
    assert_true(session.get_time() == 0.0, "new domain did not start at zero")
    session.wipe()
    test_parked_queries_match_the_worker(String(argv()[1]))
