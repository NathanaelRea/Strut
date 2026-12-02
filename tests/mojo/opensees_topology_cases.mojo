from std.testing import TestSuite, assert_equal, assert_true

from engine_api.builder.model import finish
from engine_api.builder.patterns import finish_series
from frontends.opensees.session import OpenSeesSession
from strut_io import CaseSourceInfo
from tag_types import TimeSeriesTypeTag

from opensees_builder_helpers import CommandValue, ModelCommands, run_session


def test_model_nodes_mass_and_fixities() raises:
    # The Tcl basic builder defaults to three DOFs in 2D. The node factory
    # accepts a per-node override and an inline diagonal mass.
    var model = ModelCommands()
    for command in [
        "model basic -ndm 2",
        "node 1 0 0 -mass 2 0 4",
        "node 2 1 2 -ndf 2",
        "node 3 0.01 2",
        "mass 2 5 6",
        "fix 1 0 1 0",
        "fixX 0 1 0 0 -tol 0.02",
        "equalDOF 1 3 1 3",
    ]:
        _ = model.run_words(command)

    var input = finish(model.builder, False)
    assert_equal(input.model.ndm, 2)
    assert_equal(input.model.ndf, 3)
    assert_equal(len(input.nodes), 3)
    assert_equal(input.nodes[0].ndf, 3)
    assert_equal(input.nodes[0].constraint_count, 2)
    assert_equal(input.nodes[0].constraint_1, 1)
    assert_equal(input.nodes[0].constraint_2, 2)
    assert_equal(input.nodes[1].ndf, 2)
    assert_equal(input.nodes[1].x, 1.0)
    assert_equal(input.nodes[1].y, 2.0)
    assert_equal(input.nodes[1].constraint_count, 0)
    assert_equal(input.nodes[2].constraint_1, 1)

    assert_equal(len(input.masses), 4)
    assert_equal(input.masses[0].node, 1)
    assert_equal(input.masses[0].dof, 1)
    assert_equal(input.masses[0].value, 2.0)
    assert_equal(input.masses[1].dof, 3)
    assert_equal(input.masses[1].value, 4.0)
    assert_equal(input.masses[3].node, 2)
    assert_equal(input.masses[3].dof, 2)
    assert_equal(input.masses[3].value, 6.0)

    assert_equal(len(input.mp_constraints), 1)
    ref constraint = input.mp_constraints[0]
    assert_equal(constraint.retained_node, 1)
    assert_equal(constraint.constrained_node, 3)
    assert_equal(constraint.dof_count, 2)
    assert_equal(constraint.dof_1, 1)
    assert_equal(constraint.dof_2, 3)


def test_spatial_rigid_constraints() raises:
    # RigidDiaphragm.cpp sets the in-plane translations and the rotation
    # about the perpendicular axis. RigidRod.cpp ties translations only.
    var model = ModelCommands()
    for command in [
        "model basic -ndm 3",
        "node 11 0 0 0",
        "node 12 3 2 0",
        "node 13 0 0 1",
        "rigidDiaphragm 3 11 12",
        "rigidLink bar 11 13",
    ]:
        _ = model.run_words(command)

    ref constraints = model.builder.input.mp_constraints
    assert_equal(len(constraints), 2)
    ref diaphragm = constraints[0]
    assert_equal(diaphragm.rigid_matrix_row_count, 3)
    assert_equal(diaphragm.rigid_constrained_dof_1, 1)
    assert_equal(diaphragm.rigid_constrained_dof_2, 2)
    assert_equal(diaphragm.rigid_constrained_dof_3, 6)
    assert_equal(diaphragm.rigid_matrix_13, -2.0)
    assert_equal(diaphragm.rigid_matrix_23, 3.0)
    ref bar = constraints[1]
    assert_equal(bar.constrained_node, 13)
    assert_equal(bar.dof_count, 3)
    assert_equal(bar.dof_1, 1)
    assert_equal(bar.dof_2, 2)
    assert_equal(bar.dof_3, 3)


def test_time_series_options_and_uniform_excitation() raises:
    # OpenSees domain/pattern factories set the default factor to one and
    # give the constant-step Path series its own start time and end handling.
    var model = ModelCommands()
    for command in [
        "model basic -ndm 3",
        "timeSeries Linear 4 -factor 2",
        "timeSeries Constant 5",
        "timeSeries Trig 8 1 5 2 -factor 3 -shift 0.25 -zeroShift 4",
    ]:
        _ = model.run_words(command)
    _ = model.run(
        [
            CommandValue("timeSeries"),
            CommandValue("Path"),
            CommandValue(6),
            CommandValue("-dt"),
            CommandValue(0.25),
            CommandValue("-values"),
            CommandValue([CommandValue(3), CommandValue(-2)]),
            CommandValue("-prependZero"),
            CommandValue("-useLast"),
            CommandValue("-startTime"),
            CommandValue(0.5),
            CommandValue("-factor"),
            CommandValue(2),
        ]
    )
    _ = model.run(
        [
            CommandValue("timeSeries"),
            CommandValue("Path"),
            CommandValue(7),
            CommandValue("-time"),
            CommandValue([CommandValue(0), CommandValue(1.5)]),
            CommandValue("-values"),
            CommandValue([CommandValue(1), CommandValue(8)]),
        ]
    )
    _ = model.run_words("pattern UniformExcitation 20 1 -accel 6")
    _ = model.run_words("pattern UniformExcitation 21 2 -accel 7 -vel0 0.5")
    finish_series(model.builder)

    ref input = model.builder.input
    assert_equal(len(input.time_series), 5)
    assert_equal(input.time_series[0].type_tag, TimeSeriesTypeTag.Linear)
    assert_equal(input.time_series[0].factor, 2.0)
    assert_equal(input.time_series[1].type_tag, TimeSeriesTypeTag.Constant)
    assert_equal(input.time_series[1].factor, 1.0)
    ref sampled = input.time_series[2]
    assert_equal(sampled.tag, 6)
    assert_true(sampled.has_dt)
    assert_true(sampled.use_last)
    assert_equal(sampled.dt, 0.25)
    assert_equal(sampled.start_time, 0.5)
    assert_equal(sampled.factor, 2.0)
    assert_equal(sampled.values_count, 3)
    assert_equal(input.time_series_values[sampled.values_offset], 0.0)
    assert_equal(input.time_series_values[sampled.values_offset + 2], -2.0)
    ref paired = input.time_series[3]
    assert_equal(paired.tag, 7)
    assert_equal(paired.time_count, 2)
    assert_equal(paired.values_count, 2)
    assert_equal(input.time_series_times[paired.time_offset + 1], 1.5)
    assert_equal(input.time_series_values[paired.values_offset + 1], 8.0)
    ref trig = input.time_series[4]
    assert_equal(trig.type_tag, TimeSeriesTypeTag.Trig)
    assert_equal(trig.t_start, 1.0)
    assert_equal(trig.t_finish, 5.0)
    assert_equal(trig.period, 2.0)
    assert_equal(trig.factor, 3.0)
    assert_equal(trig.phase_shift, 0.25)
    assert_equal(trig.zero_shift, 4.0)
    assert_equal(len(input.pattern.excitations), 2)
    assert_equal(input.pattern.excitations[0].initial_velocity, 0.0)
    assert_equal(input.pattern.excitations[1].direction, 2)
    assert_equal(input.pattern.excitations[1].accel, 7)
    assert_equal(input.pattern.excitations[1].initial_velocity, 0.5)


def test_plain_pattern_and_load_options() raises:
    # The Tcl pattern binds the loads to the referenced series. In the
    # planar beam load factories the optional axial component defaults to zero.
    var model = ModelCommands()
    for command in [
        "model basic -ndm 2",
        "node 1 0 0",
        "node 2 4 0",
        "geomTransf Linear 1",
        "element elasticBeamColumn 7 1 2 3 200 5 1",
        "timeSeries Linear 4 -factor 2",
        "pattern Plain 10 4",
        "load 2 2 -3 0",
        "sp 1 2 0.125",
        "eleLoad -ele 7 -type -beamUniform -4",
        "eleLoad -ele 7 -type -beamPoint -6 0.25 3",
    ]:
        _ = model.run_words(command)

    ref input = model.builder.input
    assert_equal(input.pattern.time_series, 4)
    assert_equal(len(input.loads), 2)
    assert_equal(input.loads[0].node, 2)
    assert_equal(input.loads[0].dof, 1)
    assert_equal(input.loads[0].value, 2.0)
    assert_equal(input.loads[1].dof, 2)
    assert_equal(input.loads[1].value, -3.0)
    assert_equal(len(input.pattern.sp_constraints), 1)
    assert_equal(input.pattern.sp_constraints[0].node, 1)
    assert_equal(input.pattern.sp_constraints[0].dof, 2)
    assert_equal(input.pattern.sp_constraints[0].value, 0.125)
    assert_equal(len(input.element_loads), 2)
    assert_equal(input.element_loads[0].element, 7)
    assert_equal(input.element_loads[0].type, "beamUniform")
    assert_equal(input.element_loads[0].wy, -4.0)
    assert_equal(input.element_loads[0].wx, 0.0)
    assert_equal(input.element_loads[1].type, "beamPoint")
    assert_equal(input.element_loads[1].py, -6.0)
    assert_equal(input.element_loads[1].x, 0.25)
    assert_equal(input.element_loads[1].px, 3.0)

    _ = model.run_words("remove loadPattern 10")
    assert_equal(model.builder.input.pattern.has_pattern, False)
    assert_equal(len(model.builder.input.loads), 0)
    assert_equal(len(model.builder.input.element_loads), 0)


def test_session_node_and_time_queries() raises:
    # Tcl domain/nodes.cpp exposes vector and one-based component queries.
    var session = OpenSeesSession(CaseSourceInfo(), "")
    _ = run_session(session, "model basic -ndm 2")
    _ = run_session(session, "node 2 4 -3")
    var tags = run_session(session, "getNodeTags")
    assert_true(tags.value.isa[List[Int]]())
    assert_equal(len(tags.value[List[Int]]), 1)
    assert_equal(tags.value[List[Int]][0], 2)

    var displacement = run_session(session, "nodeDisp 2")
    assert_true(displacement.value.isa[List[Float64]]())
    assert_equal(len(displacement.value[List[Float64]]), 3)
    for value in displacement.value[List[Float64]]:
        assert_equal(value, 0.0)
    var velocity = run_session(session, "nodeVel 2 2")
    assert_true(velocity.value.isa[Float64]())
    assert_equal(velocity.value[Float64], 0.0)
    var time = run_session(session, "getTime")
    assert_true(time.value.isa[Float64]())
    assert_equal(time.value[Float64], 0.0)


def test_typed_argument_integer_conversion() raises:
    # PythonModule::getInt narrows a C long to C int and rejects floats
    # through PyLong_AsLong, even when the float is integral.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2")
    _ = model.run(
        [
            CommandValue("node"),
            CommandValue(4294967297),
            CommandValue(0.0),
            CommandValue(0.0),
        ]
    )
    assert_true(1 in model.builder.nodes)

    var rejected = False
    try:
        _ = model.run(
            [
                CommandValue("node"),
                CommandValue(2.0),
                CommandValue(0.0),
                CommandValue(0.0),
            ]
        )
    except error:
        rejected = String(error).endswith("expected an integer argument")
    assert_true(rejected)
    assert_equal(len(model.builder.nodes), 1)


def test_typed_argument_words_trim_owned_strings() raises:
    # Match the intended PythonModule::getString trimming with owned tokens.
    var model = ModelCommands()
    _ = model.run(
        [
            CommandValue("timeSeries"),
            CommandValue("  Path  "),
            CommandValue(7),
            CommandValue(" -dt "),
            CommandValue(0.5),
            CommandValue("-values"),
            CommandValue([CommandValue(0), CommandValue(4)]),
        ]
    )
    finish_series(model.builder)
    ref input = model.builder.input
    assert_equal(len(input.time_series), 1)
    assert_equal(input.time_series[0].tag, 7)
    assert_equal(input.time_series[0].type_tag, TimeSeriesTypeTag.Path)
    assert_equal(input.time_series[0].dt, 0.5)
    assert_equal(input.time_series_values[1], 4.0)


def test_multiple_support_motion_references() raises:
    # The implicit multi-support integrator fixture binds a displacement
    # series to a node/DOF through a Plain ground motion.
    var model = ModelCommands()
    for command in [
        "model basic -ndm 2 -ndf 2",
        "node 1 0 0",
        "timeSeries Trig 4 0 2 1",
        "pattern MultipleSupport 5",
        "groundMotion 6 Plain -disp 4",
        "imposedMotion 1 2 6",
    ]:
        _ = model.run_words(command)
    ref motions = model.builder.patterns_state.imposed_motions
    assert_equal(len(motions), 1)
    assert_equal(motions[0].node, 1)
    assert_equal(motions[0].dof, 2)
    assert_equal(motions[0].time_series, 4)
    assert_equal(motions[0].factor, 1.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
