from ground_motion import continuous_acceleration, MOTION_SIZE
from std.collections import List
from std.math import asin, cos, floor, sin
from solver.stochastic_process import ProcessFilter, ProcessModulator, MODULATOR_SIZE
from std.os import abort
from tag_types import TimeSeriesTypeTag


def waveform_tag(kind: String) -> Int:
    if kind == "Rectangular":
        return TimeSeriesTypeTag.Rectangular
    if kind == "Ramp":
        return TimeSeriesTypeTag.Ramp
    if kind == "Triangle":
        return TimeSeriesTypeTag.Triangle
    if kind == "Pulse":
        return TimeSeriesTypeTag.Pulse
    if kind == "MPAcc":
        return TimeSeriesTypeTag.MPAcc
    if kind in ["Trig", "Sine"]:
        return TimeSeriesTypeTag.Trig
    return TimeSeriesTypeTag.Unknown


struct TimeSeriesInput(ImplicitlyCopyable, Movable):
    var tag: Int
    var type_tag: Int
    var factor: Float64
    var pattern_scale: Float64
    var replaces_tag: Bool
    var has_dt: Bool
    var dt: Float64
    var start_time: Float64
    var use_last: Bool
    var values_offset: Int
    var values_count: Int
    var time_offset: Int
    var time_count: Int
    var sorted_path_times: Bool
    var t_start: Float64
    var t_finish: Float64
    var period: Float64
    var ramp_duration: Float64
    var smoothness: Float64
    var pulse_width: Float64
    var gamma_mp: Float64
    var nu_mp: Float64
    var modulator_count: Int
    var phase_shift: Float64
    var zero_shift: Float64

    def __init__(out self):
        self.tag = -1
        self.type_tag = TimeSeriesTypeTag.Unknown
        self.factor = 1.0
        self.pattern_scale = 1.0
        self.replaces_tag = False
        self.has_dt = False
        self.dt = 0.0
        self.start_time = 0.0
        self.use_last = False
        self.values_offset = 0
        self.values_count = 0
        self.time_offset = 0
        self.time_count = 0
        self.sorted_path_times = False
        self.t_start = 0.0
        self.t_finish = 0.0
        self.period = 0.0
        self.ramp_duration = 0.0
        self.smoothness = 0.0
        self.pulse_width = 0.5
        self.gamma_mp = 1.0
        self.nu_mp = 90.0
        self.modulator_count = 0
        self.phase_shift = 0.0
        self.zero_shift = 0.0

    def waveform_interval(self) -> Tuple[Float64, Float64]:
        if self.type_tag == TimeSeriesTypeTag.Ramp:
            return (self.t_start, self.t_start + self.ramp_duration)
        if self.type_tag == TimeSeriesTypeTag.MPAcc:
            return (0.0, self.t_finish - self.t_start)
        if self.type_tag in [
            TimeSeriesTypeTag.Trig,
            TimeSeriesTypeTag.Rectangular,
            TimeSeriesTypeTag.Pulse,
            TimeSeriesTypeTag.Triangle,
        ]:
            return (self.t_start, self.t_finish - self.t_start)
        return (0.0, 0.0)


def find_time_series_input(ts_list: List[TimeSeriesInput], tag: Int) -> Int:
    for i in range(len(ts_list)):
        if ts_list[i].tag == tag:
            return i
    return -1


def path_times_increasing(times: List[Float64], offset: Int, count: Int) -> Bool:
    for i in range(offset + 1, offset + count):
        if not times[i - 1] < times[i]:
            return False
    return True


def _path_time_input(ts: TimeSeriesInput, idx: Int, path_time: List[Float64]) raises -> Float64:
    if ts.has_dt:
        return Float64(idx) * ts.dt
    if idx < 0 or idx >= ts.time_count:
        abort("Path time_series time index out of range")
    return path_time[ts.time_offset + idx]


def eval_time_series_input(
    ts: TimeSeriesInput,
    t: Float64,
    path_values: List[Float64],
    path_time: List[Float64],
) raises -> Float64:
    var factor = _eval_unscaled_time_series(ts, t, path_values, path_time)
    return factor * ts.pattern_scale


def _eval_unscaled_time_series(
    ts: TimeSeriesInput,
    t: Float64,
    path_values: List[Float64],
    path_time: List[Float64],
) raises -> Float64:
    if ts.type_tag == TimeSeriesTypeTag.Constant:
        return ts.factor
    if ts.type_tag == TimeSeriesTypeTag.Linear:
        return ts.factor * t
    if ts.type_tag == TimeSeriesTypeTag.ContinuousMotion:
        var offset = ts.values_offset
        if ts.values_count != MOTION_SIZE or offset < 0 or offset > len(path_values) - MOTION_SIZE:
            abort("Invalid continuous ground motion coefficients")
        return ts.factor * continuous_acceleration(
            t - ts.start_time, path_values.unsafe_ptr().unsafe_offset(offset)
        )
    if ts.type_tag == TimeSeriesTypeTag.Path:
        var n = ts.values_count
        if n == 0:
            return 0.0
        if ts.has_dt and ts.time_count == 0:
            if ts.dt <= 0.0:
                abort("Path time_series dt must be > 0")
            if t < ts.start_time:
                return 0.0
            var incr = (t - ts.start_time) / ts.dt
            var incr1 = Int(floor(incr))
            var incr2 = incr1 + 1
            if incr2 >= n:
                if ts.use_last:
                    return ts.factor * path_values[ts.values_offset + n - 1]
                return 0.0
            var v1 = path_values[ts.values_offset + incr1]
            var v2 = path_values[ts.values_offset + incr2]
            return ts.factor * (v1 + (v2 - v1) * (incr - Float64(incr1)))

        if ts.time_count != n:
            abort("Path time_series time/values length mismatch")

        var time0 = _path_time_input(ts, 0, path_time)
        if t < time0:
            return 0.0
        if t == time0:
            return ts.factor * path_values[ts.values_offset]
        var last_idx = n - 1
        var time_last = _path_time_input(ts, last_idx, path_time)
        if t > time_last:
            if ts.use_last:
                return ts.factor * path_values[ts.values_offset + last_idx]
            return 0.0
        if t == time_last:
            return ts.factor * path_values[ts.values_offset + last_idx]
        var first = 0
        var end = last_idx
        if ts.sorted_path_times:
            # Restrict the original evaluation to the enclosing interval.
            # Unvalidated paths keep their original lazy validation behavior.
            while end - first > 1:
                var middle = first + (end - first) // 2
                if t > _path_time_input(ts, middle, path_time):
                    first = middle
                else:
                    end = middle
        for i in range(first, end):
            var t1 = _path_time_input(ts, i, path_time)
            var t2 = _path_time_input(ts, i + 1, path_time)
            if t2 <= t1:
                abort("Path time_series time values must be increasing")
            if t == t2:
                return ts.factor * path_values[ts.values_offset + i + 1]
            if t > t1 and t < t2:
                var v1 = path_values[ts.values_offset + i]
                var v2 = path_values[ts.values_offset + i + 1]
                return ts.factor * (v1 + (v2 - v1) * (t - t1) / (t2 - t1))
        return 0.0
    if ts.type_tag == TimeSeriesTypeTag.SimulatedRandomProcess:
        if t == 0.0:
            return 0.0
        var sum = 0.0
        for i in range(ts.values_offset, ts.values_offset + ts.values_count, 3):
            sum += path_values[i + 2] * cos(path_values[i] * t + path_values[i + 1])
        return ts.zero_shift + sum
    if ts.type_tag == TimeSeriesTypeTag.DiscretizedRandomProcess:
        var data_size = MODULATOR_SIZE * ts.modulator_count
        var variable_count = ts.values_count - data_size
        if t == 0.0 or variable_count == 0 or ts.time_count != variable_count:
            return 0.0
        var sum = 0.0
        for i in range(ts.values_offset, ts.values_offset + data_size, MODULATOR_SIZE):
            var filter = ProcessFilter(Int(path_values[i + 1]), 1.0, path_values[i + 3])
            filter.frequency = path_values[i + 2]
            var data = SIMD[DType.float64, 8](0)
            for j in range(5):
                data[j] = path_values[i + 4 + j]
            var modulator = ProcessModulator(Int(path_values[i]), filter, data)
            var filtered = 0.0
            for j in range(variable_count):
                var lag = t - path_time[ts.time_offset + j]
                filtered += path_values[ts.values_offset + data_size + j] * filter.amplitude(lag)
                if lag < 0.0:
                    break
            sum += filtered * modulator.amplitude(t)
        return ts.zero_shift + ts.factor * sum
    if ts.type_tag == TimeSeriesTypeTag.Ramp:
        var x = (t - ts.t_start) / ts.ramp_duration
        var shape = ts.smoothness
        var amplitude = 0.0
        if x >= 1.0:
            amplitude = 1.0
        elif x > 0.0:
            if x <= 0.5 * shape:
                amplitude = 2.0 * x * x / (shape * (2.0 - shape))
            elif x <= 1.0 - 0.5 * shape:
                amplitude = 0.5 + (2.0 * x - 1.0) / (2.0 - shape)
            else:
                amplitude = 1.0 - 2.0 * (x - 1.0) ** 2 / (shape * (2.0 - shape))
        return ts.zero_shift + ts.factor * amplitude
    if ts.type_tag in [
        TimeSeriesTypeTag.Rectangular,
        TimeSeriesTypeTag.Triangle,
        TimeSeriesTypeTag.Pulse,
        TimeSeriesTypeTag.MPAcc,
    ]:
        if t < ts.t_start or t > ts.t_finish:
            return 0.0
        if ts.type_tag == TimeSeriesTypeTag.Rectangular:
            return ts.factor
        var period = ts.period if ts.period != 0.0 else 1.0
        if ts.type_tag == TimeSeriesTypeTag.MPAcc:
            var pi = 2.0 * asin(1.0)
            if ts.period == 0.0:
                period = pi
            var angle = 2.0 * pi * t / period
            var carrier = angle - pi * ts.gamma_mp + ts.nu_mp * pi / 180.0
            var envelope = angle / ts.gamma_mp
            var response = sin(envelope) * cos(carrier) - ts.gamma_mp * sin(carrier) * (
                1.0 - cos(envelope)
            )
            return ts.factor * pi / (period * ts.gamma_mp) * response
        var shift = ts.phase_shift
        if ts.type_tag == TimeSeriesTypeTag.Triangle:
            if ts.factor == 0.0:
                return 0.0
            shift -= ts.zero_shift / (ts.factor / (period / 4.0))
        var cycle = (t + shift - ts.t_start) / period
        cycle -= floor(cycle)
        if ts.type_tag == TimeSeriesTypeTag.Pulse:
            return ts.zero_shift + (ts.factor if cycle < ts.pulse_width else 0.0)
        if cycle < 0.25:
            return 4.0 * ts.factor * cycle + ts.zero_shift
        if cycle < 0.75:
            return ts.factor * (2.0 - 4.0 * cycle) + ts.zero_shift
        return ts.factor * (4.0 * cycle - 4.0) + ts.zero_shift
    if ts.type_tag == TimeSeriesTypeTag.Trig:
        if t < ts.t_start or t > ts.t_finish:
            return 0.0
        var period = ts.period
        if period == 0.0:
            period = 2.0 * asin(1.0)
        if ts.factor == 0.0 and ts.zero_shift != 0.0:
            abort("Trig time_series zero_shift requires nonzero factor")
        var twopi = 4.0 * asin(1.0)
        var phi = ts.phase_shift
        if ts.factor != 0.0:
            phi = ts.phase_shift - period / twopi * asin(ts.zero_shift / ts.factor)
        return ts.factor * sin(twopi * (t - ts.t_start) / period + phi) + ts.zero_shift
    abort("unsupported time_series type tag")
