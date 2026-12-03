"""PY_Macro2D force and pore-pressure history from OpenSees."""

from std.math import exp, pow, sqrt, tanh


@fieldwise_init
struct PyMacroParameters(Copyable, Movable):
    var stiffness: Float64
    var capacity: Float64
    var shape: Float64
    var unloading: Float64
    var reversal: Float64
    var m1: Float64
    var m2: Float64
    var work_scale: Float64
    var drainage_power: Float64
    var initial_pressure: Float64
    var drainage_rate: Float64
    var s1: Float64
    var tolerance: Float64
    var max_iterations: Int


struct PyMacroPoint(Copyable, Movable):
    var displacement: Float64
    var time: Float64
    var hysteresis: Float64
    var work: Float64
    var degradation: Float64
    var base_degradation: Float64
    var force: Float64
    var tangent: Float64

    def __init__(out self):
        self.displacement = 0.0
        self.time = 0.0
        self.hysteresis = 0.0
        self.work = 0.0
        self.degradation = 1.0
        self.base_degradation = 1.0
        self.force = 0.0
        self.tangent = 0.0


def py_macro_axis(dx: Float64, dy: Float64) -> SIMD[DType.float64, 4]:
    var length = sqrt(dx * dx + dy * dy)
    return SIMD[DType.float64, 4](-dx, -dy, dx, dy) / length


def py_macro_update(
    parameters: PyMacroParameters,
    committed: PyMacroPoint,
    displacement: Float64,
    pressure: Float64,
    time: Float64,
) -> PyMacroPoint:
    var p = parameters.copy()
    var trial = committed.copy()
    trial.displacement = displacement
    trial.time = time
    var increment = displacement - committed.displacement
    var stiffness_ratio = p.stiffness / p.capacity
    var origin_sign = 1.0 if increment * committed.hysteresis > 0.0 else -1.0
    var shape = tanh(p.shape)
    trial.hysteresis += (
        stiffness_ratio
        * (
            1.0
            - tanh(p.shape * abs(committed.hysteresis))
            / shape
            * (p.unloading + p.reversal * origin_sign)
        )
        * increment
    )
    var magnitude = abs(trial.hysteresis)
    var trial_sign = 1.0 if increment * trial.hysteresis > 0.0 else -1.0
    trial.force = p.capacity * trial.hysteresis * committed.degradation
    trial.tangent = (
        p.stiffness
        * (1.0 - tanh(p.shape * magnitude) / shape * (p.unloading + p.reversal * trial_sign))
        * committed.degradation
    )

    var threshold = 0.67 * p.m2 / p.m1
    var generation = 0.0
    if magnitude <= threshold:
        var work = abs(trial.force * increment) / p.capacity * stiffness_ratio
        trial.work += work
        var normalized = trial.work / p.work_scale
        generation = exp(-pow(normalized, 1.4)) * 1.4 * pow(normalized, 0.4) * work / p.work_scale
    var free_field = 1.0 - pressure
    var drainage = (
        p.drainage_rate
        / (0.01 + 0.99 * abs(free_field - committed.base_degradation))
        * pow(committed.degradation, p.drainage_power)
        * (time - committed.time)
    )
    trial.base_degradation = (
        committed.base_degradation
        - generation
        + drainage / (1.0 + drainage) * (free_field - committed.degradation)
    )
    trial.degradation = trial.base_degradation
    if magnitude > threshold:
        var ratio = 1.0 + threshold * threshold
        var term = magnitude * threshold
        trial.degradation *= ratio / (
            term + sqrt(term * term + (1.0 - trial.hysteresis * trial.hysteresis) * ratio)
        )
    return trial^


struct PyMacroHistory(Copyable, Movable):
    var trial: PyMacroPoint
    var committed: PyMacroPoint

    def __init__(out self):
        self.trial = PyMacroPoint()
        self.committed = PyMacroPoint()

    def commit(mut self):
        self.committed = self.trial.copy()

    def revert(mut self):
        self.trial = self.committed.copy()
