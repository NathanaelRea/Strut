from std.collections import List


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
