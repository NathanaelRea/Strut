from std.tempfile import mkdtemp
from std.tempfile.tempfile import _rmtree
from std.testing import TestSuite, assert_equal, assert_true
from frontends.opensees.dispatch import dispatch_builder
from frontends.opensees.session import OpenSeesSession
from frontends.python.session import PythonHost, PythonSession
from frontends.python.recorders import FileRecorder
from solver.run_case.nonlinear_acceleration import NewtonTangent
from solver.run_case.nonlinear_line_search import LineSearchKind
from strut_io import CaseSourceInfo
from tag_types import RecorderTypeTag
from opensees_builder_helpers import ModelCommands, run_session, value_args


def test_load_control_ignores_incomplete_adaptive_group() raises:
    # OPS_LoadControlIntegrator reads numIter and both bounds together.
    var model = ModelCommands()
    for form in [
        "integrator LoadControl 0.25",
        "integrator LoadControl 0.25 7",
        "integrator LoadControl 0.25 7 0.125",
    ]:
        _ = model.run_words(form)
        var input = model.builder.analysis_state.integrator.value()
        assert_equal(input.integrator_type, "LoadControl")
        assert_equal(input.integrator_step, 0.25)
        assert_equal(input.integrator_min_step, 0.25)
        assert_equal(input.integrator_max_step, 0.25)
        assert_equal(input.has_integrator_num_iter, False)
    _ = model.run_words("integrator LoadControl 0.25 7 0.125 0.5")
    var adaptive = model.builder.analysis_state.integrator.value()
    assert_equal(adaptive.integrator_num_iter, 7)
    assert_equal(adaptive.integrator_min_step, 0.125)
    assert_equal(adaptive.integrator_max_step, 0.5)


def test_secant_newton_ignores_bare_initial_flag() raises:
    # tcl/commands.cpp only recognizes -initial as the value "initial"
    # following -iterate or -increment, without the leading dash.
    var model = ModelCommands()
    _ = model.run_words("test NormDispIncr 0.000001 15")
    _ = model.run_words("algorithm SecantNewton -initial")
    var defaults = model.builder.analysis_state.algorithm.acceleration
    assert_equal(defaults.iterate, NewtonTangent.Current)
    assert_equal(defaults.increment, NewtonTangent.Current)
    assert_equal(defaults.max_dim, 3)
    assert_equal(defaults.terms, 2)
    _ = model.run_words(
        "algorithm SecantNewton -iterate initial -increment noTangent -maxDim 5 -numTerms 3"
    )
    var explicit = model.builder.analysis_state.algorithm.acceleration
    assert_equal(explicit.iterate, NewtonTangent.Initial)
    assert_equal(explicit.increment, NewtonTangent.NoTangent)
    assert_equal(explicit.max_dim, 5)
    assert_equal(explicit.terms, 3)


def test_analysis_solver_chain_settings() raises:
    # NewtonLineSearch, Penalty and NormDispIncr factories expose these options.
    # OPS_Newmark selects displacement when -form is omitted.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 2")
    _ = model.run_words("constraints Penalty 1000000 2000000")
    _ = model.run_words("numberer RCM")
    _ = model.run_words("system BandGeneral")
    _ = model.run_words("test NormDispIncr 0.000001 15")
    assert_equal(model.builder.analysis_state.test_options.norm_type, 2)
    assert_equal(model.builder.analysis_state.test_options.print_flag, 0)
    _ = model.run_words("test NormDispIncr 0.000002 20 2 1")
    _ = model.run_words(
        "algorithm NewtonLineSearch -type Bisection -tol 0.75 -maxIter 6 -minEta 0.25 -maxEta 4"
    )
    _ = model.run_words("integrator Newmark 0.5 0.25")
    assert_equal(model.builder.analysis_state.integrator.value().integrator_form, "D")
    _ = model.run_words("integrator Newmark 0.625 0.375 -form V")
    _ = model.run_words("analysis Transient")
    ref state = model.builder.analysis_state
    assert_equal(model.builder.input.analysis.constraints, "Penalty")
    assert_equal(state.penalty_sp, 1000000.0)
    assert_equal(state.penalty_mp, 2000000.0)
    assert_equal(state.numberer, "RCM")
    assert_equal(state.system, "BandGeneral")
    assert_equal(state.test_type, "NormDispIncr")
    assert_equal(state.tolerance, 0.000002)
    assert_equal(state.max_iterations, 20)
    assert_equal(state.test_options.norm_type, 1)
    assert_equal(state.test_options.print_flag, 2)
    assert_equal(state.algorithm.line_search.kind, LineSearchKind.Bisection)
    assert_equal(state.algorithm.line_search.tol, 0.75)
    assert_equal(state.algorithm.line_search.max_iters, 6)
    assert_equal(state.algorithm.line_search.min_eta, 0.25)
    assert_equal(state.algorithm.line_search.max_eta, 4.0)
    assert_true(state.transient_analysis)
    var integrator = state.integrator.value()
    assert_equal(integrator.integrator_gamma, 0.625)
    assert_equal(integrator.integrator_beta, 0.375)
    assert_equal(integrator.integrator_form, "V")


def test_secstif_damping_and_rayleigh_region() raises:
    # TclDampingCommand.cpp sets the activation window and optional factor series.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 2")
    _ = model.run_words("node 1 0 0")
    _ = model.run_words("node 2 2 0")
    _ = model.run_words("timeSeries Linear 8")
    _ = model.run_words("damping SecStif 2 0.125")
    _ = model.run_words("damping SecStiff 3 0.25 -ActivateTime 0.5 -DeactivateTime 2 -factor 8")
    _ = model.run_words("rayleigh 0.125 0.25 0.375 0.5")
    _ = model.run_words("region 6 -nodeOnlyRange 1 2 -rayleigh 0.75 0.25 0.375 0.5")
    ref dampings = model.builder.input.dampings
    assert_equal(len(dampings), 2)
    assert_equal(dampings[0].type, "SecStif")
    assert_equal(dampings[0].activate_time, 0.0)
    assert_equal(dampings[0].deactivate_time, 1.0e20)
    assert_equal(dampings[0].factor_ts_tag, -1)
    assert_equal(dampings[1].tag, 3)
    assert_equal(dampings[1].beta, 0.25)
    assert_equal(dampings[1].activate_time, 0.5)
    assert_equal(dampings[1].deactivate_time, 2.0)
    assert_equal(dampings[1].factor_ts_tag, 8)
    ref rayleigh = model.builder.analysis_state.rayleigh
    assert_true(rayleigh.has_rayleigh)
    assert_equal(rayleigh.alpha_m, 0.125)
    assert_equal(rayleigh.beta_k, 0.25)
    assert_equal(rayleigh.beta_k_init, 0.375)
    assert_equal(rayleigh.beta_k_comm, 0.5)
    assert_equal(len(rayleigh.node_alpha_m), 2)
    for i in range(2):
        assert_equal(rayleigh.node_alpha_m[i].tag, i + 1)
        assert_equal(rayleigh.node_alpha_m[i].coefficient, 0.75)


def test_tcl_node_and_drift_recorder_selections() raises:
    # TclRecorderCommands.cpp parses node ranges, paired drift nodes and DOFs.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 2")
    _ = model.run_words("node 3 0 0")
    _ = model.run_words("node 5 0 4")
    _ = model.run_words("timeSeries Linear 9")
    _ = model.run_words(
        "recorder Node -file output/acc.out -time -nodeRange 3 5 -dof 1 -dT 0.125 -timeSeries 9"
        " accel"
    )
    _ = model.run_words("recorder Drift -file drift.out -time -iNode 3 -jNode 5 -dof 1 -perpDirn 2")
    ref input = model.builder.input
    assert_equal(len(input.recorders), 3)
    for i in range(2):
        var rec = input.recorders[i]
        assert_equal(rec.type_tag, RecorderTypeTag.NodeAcceleration)
        assert_equal(rec.output, "acc")
        assert_equal(rec.delta_t, 0.125)
        assert_equal(rec.time_series_tag, 9)
        assert_equal(rec.node_count, 1)
        assert_equal(input.recorder_nodes_pool[rec.node_offset], 3 + 2 * i)
        assert_equal(rec.dof_count, 1)
        assert_equal(input.recorder_dofs_pool[rec.dof_offset], 1)
    var drift = input.recorders[2]
    assert_equal(drift.type_tag, RecorderTypeTag.Drift)
    assert_equal(drift.i_node, 3)
    assert_equal(drift.j_node, 5)
    assert_equal(drift.drift_dof, 1)
    assert_equal(drift.perp_dirn, 2)


def test_brickup_permeability_parameter_axes() raises:
    # BrickUP::setParameter gives yPerm and zPerm the same parameter ID.
    # The model and explicit zPerm update follow brickup_drucker_prager_cyclic.tcl.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 3 -ndf 4")
    for command in [
        "node 1 0 0 0",
        "node 2 1 0 0",
        "node 3 1 1 0",
        "node 4 0 1 0",
        "node 5 0 0 1",
        "node 6 1 0 1",
        "node 7 1 1 1",
        "node 8 0 1 1",
    ]:
        _ = model.run_words(command)
    _ = model.run_words(
        "nDMaterial DruckerPrager 1 30000 12000 5 0.35 0.2 10 2 5 0 500 0.5 1.8 101"
    )
    _ = model.run_words("element brickUP 1 1 2 3 4 5 6 7 8 1 200000 1 0.001 0.002 0.003 0 0 -9.81")
    _ = model.run_words("parameter 11 element 1 yPerm")
    _ = model.run_words("parameter 12 element 1 zPerm")
    _ = model.run_words("parameter 13 element 1 hPerm")
    _ = model.run_words("parameter 14 element 1 vPerm")
    _ = model.run_words("updateParameter 11 0.004")
    _ = model.run_words("updateParameter 12 0.005")
    _ = model.run_words("updateParameter 13 0.006")
    _ = model.run_words("updateParameter 14 0.007")
    ref updates = model.builder.analysis_state.permeability_updates
    assert_equal(len(updates), 3)
    assert_equal(updates[0].element, 1)
    assert_equal(updates[0].axis, "y")
    assert_equal(updates[0].value, 0.005)
    assert_equal(updates[1].axis, "x")
    assert_equal(updates[1].value, 0.006)
    assert_equal(updates[2].axis, "yz")
    assert_equal(updates[2].value, 0.007)


def test_environment_returns_domain_geometry_and_time() raises:
    # Domain::getPhysicalBounds returns minima followed by maxima.
    var session = OpenSeesSession(CaseSourceInfo(), "")
    _ = run_session(session, "model basic -ndm 2 -ndf 2")
    _ = run_session(session, "node 9 2 -3")
    _ = run_session(session, "node 4 -1 4")
    _ = run_session(session, "setTime 1.25")
    var ids = run_session(session, "getNodeTags")
    assert_true(ids.value.isa[String]())
    assert_equal(ids.value[String], "4 9 ")
    var bounds = run_session(session, "nodeBounds")
    assert_true(bounds.value.isa[List[Float64]]())
    var expected: List[Float64] = [-1.0, -3.0, 0.0, 2.0, 4.0, 0.0]
    assert_equal(len(bounds.value[List[Float64]]), len(expected))
    for i in range(len(expected)):
        assert_equal(bounds.value[List[Float64]][i], expected[i])
    var time = run_session(session, "getTime")
    assert_true(time.value.isa[Float64]())
    assert_equal(time.value[Float64], 1.25)


def test_python_wipe_keeps_model_dimensions() raises:
    # OpenSeesCommands::wipe clears the domain while retaining ndm and ndf.
    var python = PythonSession()
    _ = python.dispatch("model", value_args("model basic -ndm 2 -ndf 3"))
    _ = python.dispatch("node", value_args("node 1 0 0"))
    _ = python.dispatch("setTime", value_args("setTime 2"))
    _ = python.dispatch("wipe", value_args("wipe"))
    assert_equal(python.session.builder.dimension, 2)
    assert_equal(python.session.builder.dofs, 3)
    assert_equal(len(python.session.builder.nodes), 0)
    var time = python.dispatch("getTime", value_args("getTime"))
    assert_equal(time.value[Float64], 0.0)
    _ = python.dispatch("node", value_args("node 2 1 2"))
    assert_true(2 in python.session.builder.nodes)
    assert_equal(python.session.builder.nodes[2].ndf, 3)
    var coordinates = python.dispatch("nodeCoord", value_args("nodeCoord 2"))
    assert_true(coordinates.value.isa[List[Float64]]())
    assert_equal(len(coordinates.value[List[Float64]]), 2)
    assert_equal(coordinates.value[List[Float64]][0], 1.0)
    assert_equal(coordinates.value[List[Float64]][1], 2.0)


def test_python_krylov_newton_without_test_keeps_algorithm() raises:
    var python = PythonSession()
    _ = python.dispatch("algorithm", value_args("algorithm Linear"))
    _ = python.dispatch("algorithm", value_args("algorithm KrylovNewton -maxDim 5"))
    assert_true(python.session.builder.analysis_state.linear_algorithm)


def test_python_krylov_newton_ignores_bare_initial_flag() raises:
    # OPS_KrylovNewton skips -initial and still accepts its recognized options.
    var python = PythonSession()
    _ = python.dispatch("test", value_args("test NormDispIncr 0.000001 15"))
    _ = python.dispatch("algorithm", value_args("algorithm KrylovNewton -initial -maxDim 5"))
    ref algorithm = python.session.builder.analysis_state.algorithm
    assert_equal(algorithm.algorithm, "KrylovNewton")
    assert_equal(algorithm.krylov_max_dim, 5)
    assert_equal(algorithm.acceleration.iterate, NewtonTangent.Current)
    assert_equal(algorithm.acceleration.increment, NewtonTangent.Current)


def test_python_elastic_beam_deformations_recorder_keeps_time_only() raises:
    # ElasticBeam2d::setResponse recognizes basicDeformations, but not deformations.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("node 1 0 0")
    _ = model.run_words("node 2 0 4")
    _ = model.run_words("geomTransf Linear 1")
    _ = model.run_words("element elasticBeamColumn 1 1 2 2 10000 0.5 1")
    var directory = mkdtemp(prefix="strut-recorder-config-")
    try:
        var args = value_args(
            "recorder Element -file " + directory + "/mistaken.out -time -ele 1 deformations"
        )
        _ = dispatch_builder(model.builder, model.state, "recorder", args, PythonHost())
        var time_only = FileRecorder(args, 2)
        time_only.track(model.builder.input, args, 0, 0, model.builder.nodes)
        assert_equal(len(model.builder.input.recorders), 1)
        assert_equal(model.builder.input.recorders[0].type_tag, RecorderTypeTag.SessionTime)
        assert_true(time_only.sink.value()[].include_time)

        var valid_args = value_args(
            "recorder Element -file " + directory + "/valid.out -time -ele 1 basicDeformations"
        )
        _ = dispatch_builder(model.builder, model.state, "recorder", valid_args, PythonHost())
        var valid = FileRecorder(valid_args, 2)
        valid.track(model.builder.input, valid_args, 1, 1, model.builder.nodes)
        assert_equal(len(model.builder.input.recorders), 2)
        assert_equal(model.builder.input.recorders[1].type_tag, RecorderTypeTag.ElementDeformation)
        assert_true(valid.sink.value()[].include_time)
    finally:
        _rmtree(directory)


def test_beam_contact_friction_update_is_domain_wide() raises:
    # ContactMaterial2D::updateParameter switches a static friction flag.
    # Use the beam, secondary, and Lagrange nodes from beam_contact2d_slide.tcl.
    var model = ModelCommands()
    _ = model.run_words("model basic -ndm 2 -ndf 2")
    _ = model.run_words("node 5 1 1")
    _ = model.run_words("node 201 1 1")
    _ = model.run_words("model basic -ndm 2 -ndf 3")
    _ = model.run_words("node 101 0 1.1")
    _ = model.run_words("node 102 2 1.1")
    _ = model.run_words("nDMaterial ContactMaterial2D 2 0.25 10000 0 0")
    _ = model.run_words("element BeamContact2D 101 101 102 5 201 2 0.2 0.0000000001 0.0000000001")
    _ = model.run_words("setParameter -value 0 -ele 101 friction")
    assert_equal(model.builder.analysis_state.pending_contact_friction.value(), False)
    _ = model.run_words("setParameter -value 1 -eleRange 101 101 friction")
    assert_equal(model.builder.analysis_state.pending_contact_friction.value(), True)


def test_cyclic_liquefaction_double_and_integer_stage_updates() raises:
    # cyc_liq_cpsp_brick.tcl exercises both routes. ElementStateParameter
    # populates the double slot, while the material reads the integer slot.
    var model = ModelCommands()
    for command in [
        "model basic -ndm 3 -ndf 3",
        "node 1 0 0 0",
        "node 2 1 0 0",
        "node 3 1 1 0",
        "node 4 0 1 0",
        "node 5 0 0 1",
        "node 6 1 0 1",
        "node 7 1 1 1",
        "node 8 0 1 1",
        "nDMaterial CycLiqCPSP 1 125 0.02 0.5 1.2 0.1 1 0.01 5 0.1 0.02 0.7 0.9 1.0 1.0 0.7 1.8",
        "element stdBrick 1 1 2 3 4 5 6 7 8 1 0 0 0",
        "updateMaterialStage -material 1 -stage 2",
    ]:
        _ = model.run_words(command)
    assert_equal(model.builder.analysis_state.nd_material_stages.cyc_liq_cpsp.value(), 2)
    _ = model.run_words("setParameter -value 1 -ele 1 updateMaterialStage 1")
    assert_equal(model.builder.analysis_state.nd_material_stages.cyc_liq_cpsp.value(), 0)
    _ = model.run_words("updateMaterialStage -stage 1 -material 1")
    assert_equal(model.builder.analysis_state.nd_material_stages.cyc_liq_cpsp.value(), 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
