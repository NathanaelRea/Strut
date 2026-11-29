from std.collections import List
from std.math import inf, isnan

from solver.run_case.input_types import RecorderInput


struct TransientState(Movable):
    var velocity: List[Float64]
    var acceleration: List[Float64]
    var next_sample_times: List[Float64]
    var stage: Int

    def __init__(out self, dofs: Int, recorders: Int):
        self.velocity = []
        self.velocity.resize(dofs, 0.0)
        self.acceleration = []
        self.acceleration.resize(dofs, 0.0)
        self.next_sample_times = []
        self.next_sample_times.resize(recorders, 0.0)
        self.stage = 0

    def should_sample(mut self, recorder: RecorderInput, index: Int, time: Float64) -> Bool:
        if self.stage < recorder.start_stage or self.stage >= recorder.end_stage:
            return False
        return self.should_sample_cadence(recorder.delta_t, index, time)

    def should_sample_cadence(mut self, delta_t: Float64, index: Int, time: Float64) -> Bool:
        if delta_t <= 0.0:
            return True
        if time - self.next_sample_times[index] < -delta_t * 1.0e-5:
            return False
        self.next_sample_times[index] = time + delta_t
        return True


struct TransientRecorderPlan(Movable):
    var indices: List[Int]
    var max_delta_t: Float64
    var next_sample_time: Float64

    def __init__(out self, recorders: List[RecorderInput], state: TransientState):
        self.indices = []
        self.max_delta_t = 0.0
        self.next_sample_time = inf[DType.float64]()
        var all_have_cadence = True
        for i in range(len(recorders)):
            ref recorder = recorders[i]
            if state.stage < recorder.start_stage or state.stage >= recorder.end_stage:
                continue
            self.indices.append(i)
            all_have_cadence = all_have_cadence and recorder.delta_t > 0.0
            self.max_delta_t = max(self.max_delta_t, recorder.delta_t)
            self.include_next_sample(state.next_sample_times[i])
        if not all_have_cadence:
            self.max_delta_t = 0.0

    def include_next_sample(mut self, sample_time: Float64):
        # A NaN never fails the per-recorder cadence comparison.
        self.next_sample_time = min(
            self.next_sample_time, -inf[DType.float64]() if isnan(sample_time) else sample_time
        )

    def begin_step(mut self, time: Float64) -> Bool:
        if self.max_delta_t > 0.0:
            # The earliest deadline and largest tolerance give a conservative
            # bound in exactly the same arithmetic as the per-recorder check.
            if time - self.next_sample_time < -self.max_delta_t * 1.0e-5:
                return False
            self.next_sample_time = inf[DType.float64]()
        return True

    def should_sample(
        mut self, mut state: TransientState, delta_t: Float64, index: Int, time: Float64
    ) -> Bool:
        var sample = state.should_sample_cadence(delta_t, index, time)
        if self.max_delta_t > 0.0:
            self.include_next_sample(state.next_sample_times[index])
        return sample
