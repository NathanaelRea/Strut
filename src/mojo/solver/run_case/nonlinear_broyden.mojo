from std.collections import List
from solver.run_case.helpers import _copy_nonlinear_vector
from solver.simd_contiguous import dot_float64_contiguous


@always_inline
def default_broyden_count(count: Int) -> Int:
    if count < 1:
        return 10
    return count


@always_inline
def _broyden_update_direction(
    mut du: List[Float64],
    history_s: List[List[Float64]],
    history_z: List[List[Float64]],
    mut current_z: List[Float64],
    count: Int,
):
    var eps = 1.0e-16
    for i in range(count):
        var p = -dot_float64_contiguous(history_s[i], history_z[i], len(du))
        if abs(p) < eps:
            break
        var scale = (1.0 / p) * dot_float64_contiguous(history_s[i], current_z, len(du))
        for j in range(len(du)):
            current_z[j] += (history_s[i][j] + history_z[i][j]) * scale
    var current_pair = count
    for i in range(current_pair):
        var p = -dot_float64_contiguous(history_s[i], history_z[i], len(du))
        if abs(p) < eps:
            return
        var scale = (1.0 / p) * dot_float64_contiguous(history_s[i], du, len(du))
        for j in range(len(du)):
            du[j] += (history_s[i][j] + history_z[i][j]) * scale
    var current_p = -dot_float64_contiguous(history_s[current_pair], current_z, len(du))
    if abs(current_p) >= eps:
        var scale = (1.0 / current_p) * dot_float64_contiguous(history_s[current_pair], du, len(du))
        for j in range(len(du)):
            du[j] += (history_s[current_pair][j] + current_z[j]) * scale


struct BroydenHistory(Movable):
    var steps: List[List[Float64]]
    var secants: List[List[Float64]]
    var previous_residual: List[Float64]
    var residual_difference: List[Float64]
    var secant: List[Float64]
    var updates: Int
    var has_step: Bool

    def __init__(out self):
        self.steps = []
        self.secants = []
        self.previous_residual = []
        self.residual_difference = []
        self.secant = []
        self.updates = 0
        self.has_step = False

    def begin_cycle(mut self):
        self.updates = 0
        self.has_step = False

    def form_residual_difference(mut self, residual: List[Float64], count: Int):
        if len(self.residual_difference) != count:
            self.residual_difference.resize(count, 0.0)
        for i in range(count):
            self.residual_difference[i] = residual[i] - self.previous_residual[i]

    def update(mut self, mut direction: List[Float64]):
        _broyden_update_direction(direction, self.steps, self.secants, self.secant, self.updates)
        if len(self.secants) <= self.updates:
            self.secants.append(List[Float64]())
        swap(self.secants[self.updates], self.secant)
        self.updates += 1
        self.has_step = False

    def record_step(mut self, direction: List[Float64], count: Int):
        if len(self.steps) <= self.updates:
            self.steps.append(List[Float64]())
        _copy_nonlinear_vector(self.steps[self.updates], direction, count)
        self.has_step = True

    def record_residual(mut self, residual: List[Float64], count: Int):
        _copy_nonlinear_vector(self.previous_residual, residual, count)

    def record_negative_residual(mut self, residual: List[Float64], count: Int):
        self.previous_residual.resize(count, 0.0)
        for i in range(count):
            self.previous_residual[i] = -residual[i]
