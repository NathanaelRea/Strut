from std.testing import assert_equal

from elements import ForceBeamColumn2dScratch
from solver.assembly.context import ActiveElementLoadState
from solver.run_case.analysis.transient_state import TransientState
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel
from solver.run_case.input_types import NodeInput, RecorderInput
from solver.run_case.recorder import (
    RecorderMode,
    RecorderSampler,
    RecorderTarget,
    TransientRecorderPlan,
    recorder_filename,
    should_sample_transient,
)
from solver.time_series import TimeSeriesInput
from tag_types import RecorderTypeTag, TimeSeriesTypeTag


def make_model() -> AnalysisModel:
    var model = AnalysisModel()
    model.assembly.ndm = 2
    model.assembly.ndf = 2
    model.assembly.id_to_index = [-1, -1, 0, -1, -1, 1]
    var left = NodeInput()
    left.id = 2
    var right = NodeInput()
    right.id = 5
    right.x = 2.0
    model.assembly.typed_nodes = [left, right]
    model.recorder_nodes_pool = [5]
    model.recorder_dofs_pool = [1]
    var series = TimeSeriesInput()
    series.tag = 7
    series.type_tag = TimeSeriesTypeTag.Linear
    series.factor = 2.0
    model.time_series = [series]
    return model^


def node_recorder(tag: Int, name: String, delta_t: Float64 = 0.5) -> RecorderInput:
    var rec = RecorderInput()
    rec.type_tag = tag
    rec.output = name
    rec.node_count = 1
    rec.dof_count = 1
    rec.delta_t = delta_t
    rec.time_series_tag = 7
    return rec^


def sample[
    mode: Int
](
    mut recorder: RecorderSampler[mode],
    model: AnalysisModel,
    mut domain: AnalysisDomain,
    time: Float64,
    mut files: List[String],
    mut rows: List[String],
) raises:
    var internal = List[Float64]()
    var reaction_sample = List[Float64]()
    recorder.sample(
        model,
        domain.assembly,
        domain.u,
        domain.transient_state,
        domain.frame3d_scratch,
        ActiveElementLoadState(),
        model.recorders,
        time,
        files,
        rows,
        internal,
        [],
        reaction_sample,
        False,
    )


def check_static_modes() raises:
    var model = make_model()
    var missing = node_recorder(RecorderTypeTag.NodeDisplacement, "raw")
    missing.time_series_tag = 99
    model.recorders = [
        node_recorder(RecorderTypeTag.NodeDisplacement, "disp"),
        node_recorder(RecorderTypeTag.EnvelopeNodeAcceleration, "peak"),
        missing,
    ]
    var domain = AnalysisDomain()
    domain.u = [1.0, 0.0, 5.0, 0.0]
    domain.transient_state = TransientState(len(domain.u), len(model.recorders))
    var files = List[String]()
    var rows = List[String]()
    var load = RecorderSampler[RecorderMode.LoadControl](
        model, model.recorders, domain.transient_state
    )
    sample(load, model, domain, 0.25, files, rows)
    domain.u[2] = -3.0
    sample(load, model, domain, 0.5, files, rows)
    # Deadlines use the committed time and tolerate a small roundoff error.
    sample(load, model, domain, 0.749999, files, rows)
    load.output.finish(files, rows)
    assert_equal(len(files), 3)
    assert_equal(files[0], "disp_node5.out")
    assert_equal(rows[0], "5.5\n-1.500002\n")
    assert_equal(files[1], "raw_node5.out")
    assert_equal(rows[1], "5.0\n-3.0\n")
    assert_equal(files[2], "peak_node5.out")
    assert_equal(rows[2], "0.5\n1.499998\n1.499998\n")

    files.clear()
    rows.clear()
    domain.transient_state = TransientState(len(domain.u), len(model.recorders))
    var displacement = RecorderSampler[RecorderMode.DisplacementControl](
        model, model.recorders, domain.transient_state
    )
    sample(displacement, model, domain, 0.25, files, rows)
    domain.u[2] = 1.0
    sample(displacement, model, domain, 0.5, files, rows)
    sample(displacement, model, domain, 0.75, files, rows)
    displacement.output.finish(files, rows)
    assert_equal(len(files), 3)
    # OpenSees samples each recorder's time series at the committed load factor.
    assert_equal(rows[0], "-2.5\n2.5\n")
    assert_equal(rows[1], "-3.0\n1.0\n")
    assert_equal(rows[2], "0.5\n1.5\n1.5\n")


def check_transient_stage() raises:
    var model = make_model()
    var acceleration = node_recorder(RecorderTypeTag.NodeAcceleration, "accel")
    acceleration.start_stage = 1
    var inactive = node_recorder(RecorderTypeTag.NodeDisplacement, "inactive")
    inactive.end_stage = 1
    var drift = RecorderInput()
    drift.type_tag = RecorderTypeTag.Drift
    drift.output = "drift"
    drift.i_node = 2
    drift.j_node = 5
    drift.drift_dof = 1
    drift.perp_dirn = 1
    drift.delta_t = 0.5
    var missing = node_recorder(RecorderTypeTag.NodeAcceleration, "raw")
    missing.time_series_tag = 99
    model.recorders = [acceleration, inactive, drift, missing]

    var domain = AnalysisDomain()
    domain.u = [1.0, 0.0, 5.0, 0.0]
    domain.transient_state = TransientState(4, len(model.recorders))
    domain.transient_state.stage = 1
    domain.transient_state.acceleration[2] = 10.0
    var files = List[String]()
    var rows = List[String]()
    var beam_scratch = ForceBeamColumn2dScratch()
    var recorder = RecorderSampler[RecorderMode.TransientNonlinear](
        model, model.recorders, domain.transient_state
    )
    recorder.output.prepare_indexed_outputs(
        model, domain.transient_state, True, beam_scratch, files, rows
    )
    sample(recorder, model, domain, 0.25, files, rows)
    sample(recorder, model, domain, 0.5, files, rows)
    domain.u[2] = -1.0
    sample(recorder, model, domain, 0.75, files, rows)
    recorder.output.finish(files, rows)
    assert_equal(len(files), 4)
    assert_equal(files[0], "accel_node5.out")
    assert_equal(rows[0], "10.5\n11.5\n")
    assert_equal(files[1], "inactive_node5.out")
    assert_equal(rows[1], "")
    assert_equal(files[2], "drift_i2_j5.out")
    assert_equal(rows[2], "2.0\n-1.0\n")
    assert_equal(files[3], "raw_node5.out")
    assert_equal(rows[3], "10.0\n10.0\n")
    assert_equal(domain.transient_state.next_sample_times[0], 1.25)
    assert_equal(domain.transient_state.next_sample_times[1], 0.0)
    assert_equal(domain.transient_state.next_sample_times[2], 1.25)


def check_cadence() raises:
    var recorders: List[RecorderInput] = []
    for i in range(4):
        var rec = RecorderInput()
        rec.delta_t = 0.1 if i % 2 == 0 else 0.25
        rec.start_stage = i
        rec.end_stage = i + 2
        recorders.append(rec)
    var planned = TransientState(0, len(recorders))
    var ordinary = TransientState(0, len(recorders))
    for stage in range(5):
        planned.stage = stage
        ordinary.stage = stage
        var plan = TransientRecorderPlan(recorders, planned)
        for step in range(120):
            var time = Float64(step) * 0.005 - 0.000001
            var expected: List[Int] = []
            for i in range(len(recorders)):
                if should_sample_transient(ordinary, recorders[i], i, time):
                    expected.append(i)
            var actual: List[Int] = []
            if plan.begin_step(time):
                for i in plan.indices:
                    if plan.should_sample(planned, recorders[i].delta_t, i, time):
                        actual.append(i)
            assert_equal(len(actual), len(expected))
            for j in range(len(actual)):
                assert_equal(actual[j], expected[j])


def main() raises:
    check_cadence()
    check_static_modes()
    check_transient_stage()
    assert_equal(recorder_filename[RecorderTarget.Element]("force", 7), "force_ele7.out")
    assert_equal(recorder_filename[RecorderTarget.Section]("defo", 7, 2), "defo_ele7_sec2.out")
    assert_equal(recorder_filename[RecorderTarget.Eigenvalues]("eigen"), "eigen_eigenvalues.out")
    assert_equal(
        recorder_filename[RecorderTarget.ModeShape]("eigen", 3, 5), "eigen_mode3_node5.out"
    )
