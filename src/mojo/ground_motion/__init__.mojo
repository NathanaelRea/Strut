"""Seeded continuous motion shared by the standalone generator and JSON solver."""
from std.math import sin, cos, exp, pow

comptime Wave = SIMD[DType.float64, 64]
comptime PI = 3.141592653589793


def envelope(t: Float64, p: Pointer[Float64, _]) -> Float64:
    var duration = p[unsafe_offset=0]
    var v: Float64 = 1
    if p[unsafe_offset=1] > 0:
        var ratio = t / p[unsafe_offset=1]
        v = p[unsafe_offset=2] * pow(ratio, p[unsafe_offset=3]) * exp(-p[unsafe_offset=4] * ratio)
    elif t < p[unsafe_offset=2]:
        v = t / p[unsafe_offset=2]
    elif t > p[unsafe_offset=3]:
        v = (duration - t) / (duration - p[unsafe_offset=3])
    var taper = p[unsafe_offset=5]
    var start = duration - taper
    if t > start and taper > 0:
        v *= 0.5 * (1 + cos(PI * (t - start) / taper))
    return v


# Three rows of 64 angular frequencies, phases and gains, followed by the
# envelope and baseline calibration (duration through scale).
comptime MOTION_SIZE = 201


def continuous_acceleration(t: Float64, terms: Pointer[Float64, _]) -> Float64:
    var p = terms.unsafe_offset(192)
    if t <= 0 or t > p[unsafe_offset=0]:
        return 0.0
    var w = terms.unsafe_load[width=64, alignment=8](0)
    var phase = terms.unsafe_load[width=64, alignment=8](64)
    var gain = terms.unsafe_load[width=64, alignment=8](128)
    var value = (sin(w * t + phase) * gain).reduce_add() * envelope(t, p)
    var u = t / p[unsafe_offset=0]
    var h = sin(PI * u)
    return p[unsafe_offset=8] * (value - h * h * (p[unsafe_offset=6] + p[unsafe_offset=7] * u))
