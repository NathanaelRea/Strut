"""CPU kernels for synthetic ground motions, independent of the solver."""
from std.math import sin, cos, exp, pow, sqrt, ceil, log

comptime Data = Pointer[Float64, MutUntrackedOrigin]
comptime Wave = SIMD[DType.float64, 64]
comptime PI = 3.141592653589793


def envelope(t: Float64, p: Data) -> Float64:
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


# Trapezoid integration with initial acceleration, velocity and displacement zero.
@fieldwise_init
struct Integral:
    var last: Float64
    var v: Float64
    var d: Float64

    def step(mut self, a: Float64, dt: Float64):
        var v = self.v + 0.5 * dt * (self.last + a)
        self.d += 0.5 * dt * (self.v + v)
        self.v = v
        self.last = a


# terms holds 64 frequencies, phases and gains in separate contiguous rows.
# p holds envelope parameters, then p0, p1 and scale. Only calibration writes p.
@export
def continuous_v1(
    terms: Data, p: Data, output: Data, n: Int, start: Float64, dt: Float64, target: Float64
) abi("C"):
    var w = terms.unsafe_load[width=64, alignment=8](0)
    var phase = terms.unsafe_load[width=64, alignment=8](64)
    var gain = terms.unsafe_load[width=64, alignment=8](128)
    var ds = sin(w * dt)
    var dc = cos(w * dt)
    # Re-anchor every 256 samples. Keep the rotation loop separate from
    # envelope evaluation so sin/cos and pow calls stay out of the hot loop.
    for block in range(0, n, 256):
        var angle = w * (start + Float64(block) * dt) + phase
        var s = sin(angle) * gain
        var c = cos(angle) * gain
        for k in range(block, min(n, block + 256)):
            output[unsafe_offset=k] = s.reduce_add()
            var next_s = s * dc + c * ds
            c = c * dc - s * ds
            s = next_s

    shape_and_fit(output, p, n, start, dt, target)


def shape_and_fit(output: Data, p: Data, n: Int, start: Float64, dt: Float64, target: Float64):
    var a = Integral(0, 0, 0)
    var b = Integral(0, 0, 0)
    var l = Integral(0, 0, 0)
    var duration = p[unsafe_offset=0]
    for i in range(n):
        var t = start + Float64(i) * dt
        var value = output[unsafe_offset=i] * envelope(t, p)
        var u = t / duration
        var h = sin(PI * u)
        h *= h
        if target > 0:
            a.step(value, dt)
            b.step(h, dt)
            l.step(h * u, dt)
            output[unsafe_offset=i] = value
        else:
            output[unsafe_offset=i] = p[unsafe_offset=8] * (
                value - h * (p[unsafe_offset=6] + p[unsafe_offset=7] * u)
            )
    if target > 0:
        var det = b.v * l.d - l.v * b.d
        var p0 = (a.v * l.d - l.v * a.d) / det
        var p1 = (b.v * a.d - a.v * b.d) / det
        var peak: Float64 = 0
        for i in range(n):
            var u = Float64(i) * dt / duration
            var h = sin(PI * u)
            peak = max(peak, abs(output[unsafe_offset=i] - h * h * (p0 + p1 * u)))
        p[unsafe_offset=6] = p0
        p[unsafe_offset=7] = p1
        p[unsafe_offset=8] = target / peak


# CPython Random.gauss consumes pairs of uniform draws, cosine first.
# The caller pads the buffer to an even number of entries.
def gaussian(noise: Data, count: Int):
    for i in range(0, count, 2):
        var angle = noise[unsafe_offset=i] * (2 * PI)
        var radius = sqrt(-2.0 * log(1.0 - noise[unsafe_offset=i + 1]))
        noise[unsafe_offset=i] = cos(angle) * radius
        noise[unsafe_offset=i + 1] = sin(angle) * radius


comptime State = SIMD[DType.float64, 4]


# Compensated summation as in Python 3.12 sum, one state per lane.
def dot4(a: State, b: State, c: State, d: State) -> State:
    var total = a
    var error = State(0)
    comptime for i in range(3):
        var term = (b, c, d)[i]
        var updated = total + term
        error += abs(total).ge(abs(term)).select((total - updated) + term, (term - updated) + total)
        total = updated
    return total + error


# coeff holds the four columns of Ad, followed by Bd and C.
@export
def clough_penzien_v1(
    coeff: Data,
    p: Data,
    noise: Data,
    output: Data,
    n: Int,
    warmup: Int,
    dt: Float64,
    target: Float64,
) abi("C"):
    gaussian(noise, n + warmup)
    var a = coeff.unsafe_load[width=4, alignment=8](0)
    var b = coeff.unsafe_load[width=4, alignment=8](4)
    var c = coeff.unsafe_load[width=4, alignment=8](8)
    var d = coeff.unsafe_load[width=4, alignment=8](12)
    var drive = coeff.unsafe_load[width=4, alignment=8](16)
    var row = coeff.unsafe_load[width=4, alignment=8](20)
    var state = State(0)
    var factor = 1.0 / sqrt(dt)
    for i in range(n + warmup):
        var w = noise[unsafe_offset=i] * factor
        state = dot4(a * state[0], b * state[1], c * state[2], d * state[3]) + drive * w
        if i >= warmup:
            var y = row * state
            output[unsafe_offset=i - warmup] = dot4(
                State(y[0]), State(y[1]), State(y[2]), State(y[3])
            )[0]
    shape_and_fit(output, p, n, 0, dt, target)
    for i in range(n):
        var u = Float64(i) * dt / p[unsafe_offset=0]
        var h = sin(PI * u)
        h *= h
        output[unsafe_offset=i] = (
            output[unsafe_offset=i] - p[unsafe_offset=6] * h - p[unsafe_offset=7] * (h * u)
        ) * p[unsafe_offset=8]


@export
def envelope_v1(p: Data, output: Data, n: Int, dt: Float64) abi("C"):
    for k in range(n):
        output[unsafe_offset=k] = envelope(Float64(k) * dt, p)


# Each pulse retains its own frequency for its whole decaying response.
# Output and energy are zero-initialized by the caller.
@export
def rdk_unit_v1(p: Data, noise: Data, output: Data, energy: Data, n: Int, dt: Float64) abi("C"):
    gaussian(noise, n - 1)
    var zeta = p[unsafe_offset=0]
    var root = sqrt(1.0 - zeta * zeta)
    for i in range(1, n - 1):
        var t = min(max(Float64(i) * dt, p[unsafe_offset=1]), p[unsafe_offset=2])
        var freq = p[unsafe_offset=3] + p[unsafe_offset=4] * (t - p[unsafe_offset=5])
        var omega = 2 * PI * max(freq, p[unsafe_offset=6])
        var decay = zeta * omega
        var length = min(n - 1 - i, Int(ceil(p[unsafe_offset=7] / (decay * dt))) + 1)
        var radius = exp(-decay * dt)
        var angle = omega * root * dt
        var re = radius * cos(angle)
        var im = radius * sin(angle)
        var scale = omega / root
        var pulse = noise[unsafe_offset=i - 1]
        # Start lanes at step^1 ... step^8. Advancing by step^8 keeps the
        # pulse accumulation order unchanged at every receiving sample.
        var x = SIMD[DType.float64, 8](re)
        var y = SIMD[DType.float64, 8](im)
        comptime for lane in range(1, 8):
            x[lane] = x[lane - 1] * re - y[lane - 1] * im
            y[lane] = x[lane - 1] * im + y[lane - 1] * re
        var dr = x[7]
        var di = y[7]
        var k = i + 1
        var stop = k + length
        while k + 8 <= stop:
            var h = y * scale
            var num = output.unsafe_load[width=8, alignment=8](k)
            var den = energy.unsafe_load[width=8, alignment=8](k)
            output.unsafe_store[width=8, alignment=8](k, num + h * pulse)
            energy.unsafe_store[width=8, alignment=8](k, den + h * h)
            var next_x = x * dr - y * di
            y = x * di + y * dr
            x = next_x
            k += 8
        for j in range(stop - k):
            var h = y[j] * scale
            output[unsafe_offset=k + j] += h * pulse
            energy[unsafe_offset=k + j] += h * h

    for k in range(n):
        var e = energy[unsafe_offset=k]
        output[unsafe_offset=k] = output[unsafe_offset=k] / sqrt(e) if e > 0 else Float64(0)


@export
def rdk2008_v1(
    p: Data, noise: Data, output: Data, energy: Data, n: Int, dt: Float64, target: Float64
) abi("C"):
    rdk_unit_v1(p, noise, output, energy, n, dt)
    for k in range(1, n):
        var t = Float64(k) * dt
        output[unsafe_offset=k] *= (
            p[unsafe_offset=8] * pow(t, p[unsafe_offset=9]) * exp(-p[unsafe_offset=10] * t)
        )
    rdk_high_pass_v1(output, n, dt, p[unsafe_offset=11], target)


# Critically damped Newmark high pass, followed by optional PGA scaling.
@export
def rdk_high_pass_v1(output: Data, n: Int, dt: Float64, wc: Float64, target: Float64) abi("C"):
    if n == 0:
        return
    var wc2 = wc * wc
    var lead = 1.0 + wc * dt + 0.25 * wc2 * dt * dt
    var quarter = 0.25 * dt * dt
    var z: Float64 = 0
    var v: Float64 = 0
    var acc = output[unsafe_offset=0]
    var peak = abs(acc)
    for k in range(1, n):
        var value = output[unsafe_offset=k]
        var vp = v + 0.5 * dt * acc
        var dp = z + dt * v + quarter * acc
        acc = (value - 2 * wc * vp - wc2 * dp) / lead
        v = vp + 0.5 * dt * acc
        z = dp + quarter * acc
        output[unsafe_offset=k] = acc
        peak = max(peak, abs(acc))
    if target > 0 and peak > 0:
        var factor = target / peak
        for k in range(n):
            output[unsafe_offset=k] *= factor
