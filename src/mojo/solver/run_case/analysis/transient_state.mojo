from std.collections import List


@fieldwise_init
struct TRBDF3History(Copyable, Movable):
    var dt: Float64
    var steps: Int
    var u_previous: List[Float64]
    var u_older: List[Float64]
    var v_previous: List[Float64]


@fieldwise_init
struct HHTEndpointHistory(Copyable, Movable):
    var residual: List[Float64]
    var integrator_tag: Int
    var alpha_f: Float64
    var alpha_m: Float64
    var time: Float64


struct TransientState(Movable):
    var explicit_half_velocity: List[Float64]
    var trbdf3: Optional[TRBDF3History]
    var hht: Optional[HHTEndpointHistory]
    var velocity: List[Float64]
    var acceleration: List[Float64]
    var next_sample_times: List[Float64]
    var stage: Int

    def __init__(out self, dofs: Int, recorders: Int):
        self.explicit_half_velocity = []
        self.trbdf3 = None
        self.hht = None
        self.velocity = []
        self.velocity.resize(dofs, 0.0)
        self.acceleration = []
        self.acceleration.resize(dofs, 0.0)
        self.next_sample_times = []
        self.next_sample_times.resize(recorders, 0.0)
        self.stage = 0
