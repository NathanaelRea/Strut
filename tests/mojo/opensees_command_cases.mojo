"""The command table against the name lists dispatch used before it."""

from std.testing import TestSuite, assert_equal, assert_false, assert_true

from frontends.opensees.command_table import (
    CommandId,
    QUERY_LOG_SLOTS,
    ReplyFormat,
    command_spec,
    query_log_name,
)


def test_session_commands_match_the_former_dispatch_list() raises:
    var session: List[String] = [
        "analyze",
        "eigen",
        "numIter",
        "numFact",
        "solveCPU",
        "accelCPU",
        "totalCPU",
        "printA",
        "printB",
        "printX",
        "systemSize",
        "nodeDOFs",
        "findNodeWithID",
        "testIter",
        "testNorm",
        "testNorms",
        "modalProperties",
        "responseSpectrumAnalysis",
        "nodeEigenvector",
        "exit",
        "setParameter",
        "reset",
        "initialize",
        "record",
        "nodeDisp",
        "nodeVel",
        "nodePressure",
        "setNodePressure",
        "nodeResponse",
        "nodeUnbalance",
        "nodeAccel",
        "setNodeDisp",
        "setNodeVel",
        "setNodeAccel",
        "nodeReaction",
        "reliability",
        "sensitivityAlgorithm",
        "computeGradients",
        "sensNodeDisp",
        "sensSectionForce",
        "reactions",
        "getTime",
        "domainChange",
        "updateElementDomain",
        "getPID",
        "getNP",
        "prp",
        "vup",
        "vpn",
        "vrp",
        "projection",
        "plane",
        "port",
        "fill",
        "viewWindow",
        "display",
        "viewPort",
        "setTime",
        "loadConst",
        "eleForce",
        "eleResponse",
        "eleDynamicalForce",
        "remove",
    ]
    var outputs: List[String] = [
        "basicForce",
        "basicDeformation",
        "localForce",
        "sectionForce",
        "sectionDeformation",
    ]
    var matrices: List[String] = [
        "basicStiffness",
        "sectionStiffness",
        "sectionFlexibility",
        "sectionResponseType",
    ]
    for name in session:
        var spec = command_spec(name)
        assert_true(spec.session(), name)
        assert_false(spec.element_output(), name)
        assert_equal(command_spec(String(spec.name)).id, spec.id, name)
    for name in outputs:
        var spec = command_spec(name)
        assert_true(spec.session() and spec.element_output() and not spec.beam_matrix(), name)
    for name in matrices:
        var spec = command_spec(name)
        assert_true(spec.session() and spec.element_output() and spec.beam_matrix(), name)
    # Commands a session dispatches through the builder or a frontend.
    var other: List[String] = [
        "quit",
        "wipeReliability",
        "sensNodeVel",
        "sensNodeAccel",
        "sensNodePressure",
        "sensLambda",
        "sectionDisplacement",
        "cbdiDisplacement",
        "sdfResponse",
        "InitialStateAnalysis",
        "setCreep",
        "IGA",
        "model",
        "node",
        "element",
        "recorder",
        "pattern",
        "print",
        "wipe",
        "",
    ]
    for name in other:
        assert_false(command_spec(name).session(), name)
    assert_equal(command_spec("model").id, CommandId.Other)
    assert_equal(command_spec("::analyze").id, CommandId.Other)


def test_reply_formats_match_the_former_lists() raises:
    var fixed: List[String] = [
        "nodeDisp",
        "nodeVel",
        "nodeAccel",
        "nodeReaction",
        "nodeUnbalance",
        "nodeResponse",
        "eleForce",
        "eleDynamicalForce",
        "eleResponse",
        "localForce",
        "nodeEigenvector",
        "nodeCoord",
        "nodeMass",
        "nodePressure",
        "getParamValue",
        "getLoadFactor",
        "sensNodeDisp",
        "sensNodeVel",
        "sensNodeAccel",
        "sensNodePressure",
        "sensLambda",
    ]
    for name in fixed:
        assert_equal(command_spec(name).reply, ReplyFormat.Fixed35_20, name)
    assert_equal(command_spec("eigen").reply, ReplyFormat.Eigen35_20)
    for name in [
        "basicForce",
        "basicDeformation",
        "basicStiffness",
        "sectionStiffness",
        "sectionFlexibility",
    ]:
        assert_equal(command_spec(name).reply, ReplyFormat.Matrix12_8f, name)
    for name in ["sectionForce", "sectionDeformation", "sensSectionForce"]:
        assert_equal(command_spec(name).reply, ReplyFormat.General12_8g, name)
    for name in ["testNorm", "testNorms"]:
        assert_equal(command_spec(name).reply, ReplyFormat.Sci35_20e, name)
    for name in ["solveCPU", "accelCPU", "totalCPU"]:
        assert_equal(command_spec(name).reply, ReplyFormat.Cpu, name)
    for name in ["sectionLocation", "sectionWeight", "sectionDisplacement"]:
        assert_equal(command_spec(name).reply, ReplyFormat.LoadData, name)
    for name in ["analyze", "getTime", "testIter", "sectionResponseType", "model"]:
        assert_equal(command_spec(name).reply, ReplyFormat.Default, name)


def test_live_query_logs_match_the_former_list() raises:
    var logged: List[String] = [
        "analyze",
        "nodeDisp",
        "nodeVel",
        "nodePressure",
        "nodeAccel",
        "nodeReaction",
        "eleResponse",
        "eleForce",
        "getTime",
        "eigen",
    ]
    assert_equal(len(logged), QUERY_LOG_SLOTS)
    for name in logged:
        var slot = command_spec(name).log_slot
        assert_true(slot >= 0 and slot < QUERY_LOG_SLOTS, name)
        assert_equal(String(query_log_name(slot)), name)
    assert_equal(command_spec("nodeResponse").log_slot, -1)
    assert_equal(command_spec("model").log_slot, -1)


def test_commands_that_keep_deferred_load_queries() raises:
    # None of these reads or changes the builder's applied load queries.
    var keeps: List[String] = [
        "analyze",
        "getTime",
        "nodeDisp",
        "nodeVel",
        "nodeAccel",
        "nodeReaction",
        "eleForce",
        "eleResponse",
        "nodePressure",
        "numIter",
        "numFact",
        "solveCPU",
        "accelCPU",
        "totalCPU",
        "testIter",
        "testNorm",
        "testNorms",
        "setNodeDisp",
        "setNodeVel",
        "setNodeAccel",
        "test",
        "algorithm",
    ]
    for name in keeps:
        assert_true(command_spec(name).keeps_load_queries(), name)
    for name in [
        "getLoadFactor",
        "getNodeLoadData",
        "getEleLoadData",
        "nodeResponse",
        "nodeUnbalance",
        "reactions",
        "print",
        "printModel",
        "save",
        "database",
        "setTime",
        "loadConst",
        "reset",
        "remove",
        "wipe",
        "load",
        "pattern",
    ]:
        assert_false(command_spec(name).keeps_load_queries(), name)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
