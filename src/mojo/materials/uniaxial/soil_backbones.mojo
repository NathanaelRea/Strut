from std.math import log, sqrt
from simd_math import pow_nonneg


def reese_sand_response(p: List[Float64], x: Float64) -> Tuple[Float64, Float64]:
    var slope = (p[4] - p[2]) / (p[3] - p[1])
    var n = p[2] / (slope * p[1])
    var c = p[2] / pow_nonneg(p[1], 1.0 / n)
    var intersection = pow_nonneg(c / p[0], n / (n - 1.0))
    if x <= intersection:
        return (p[0] * x, p[0])
    if x <= p[1]:
        return (c * pow_nonneg(x, 1.0 / n), c / n * pow_nonneg(x, 1.0 / n - 1.0))
    if x <= p[3]:
        return (p[2] + slope * (x - p[1]), slope)
    return (p[4], 0.001 * p[0])


def reese_stiff_clay_above(p: List[Float64], x: Float64) -> Tuple[Float64, Float64]:
    var pu = p[0]
    var y50 = p[1]
    var hl = p[2] if len(p) > 2 else 0.1
    var yhl = hl * y50
    var k0 = 0.5 * pu * pow_nonneg(hl, 0.25) / yhl
    if x < yhl * 0.999 or x == 0.0:
        return (k0 * x if x != 0.0 else 0.0, k0)
    if x > 16 * y50:
        return (pu, 0.0)
    return (0.5 * pu * pow_nonneg(x / y50, 0.25), pu * pow_nonneg(x / y50, -0.75) * 0.125 / y50)


def reese_stiff_clay_below(p: List[Float64], x: Float64) -> Tuple[Float64, Float64]:
    var initial = p[0]
    var y50 = p[1]
    var a = p[2]
    var pc = p[3]
    var y1 = 0.25 * pc * pc / (y50 * initial * initial)
    var y2 = a * y50
    if x <= y1:
        return (initial * x, initial)
    if x <= 6.0 * y2:
        var stress = 0.5 * pc * sqrt(x / y50)
        var tangent = 0.25 * pc / y50 * pow_nonneg(x / y50, -0.5)
        if x > y2:
            stress -= 0.055 * pc * pow_nonneg((x - y2) / y2, 1.25)
            tangent -= 0.06875 * pc / y2 * pow_nonneg((x - y2) / y2, 0.25)
        return (stress, tangent)
    if x <= 18.0 * y2:
        return (
            0.5 * pc * sqrt(6.0 * a) - 0.411 * pc - 0.0625 / y50 * pc * (x - 6.0 * y2),
            -0.0625 * pc / y50,
        )
    return (pc * (1.225 * sqrt(a) - 0.75 * a - 0.411), 0.001 * initial)


def cemented_soil_response(p: List[Float64], x: Float64) -> Tuple[Float64, Float64]:
    var pm = p[0]
    var pu = p[1]
    var initial = p[2] * p[3]
    var ym = p[4] / 60.0
    var yu = p[4] * 3.0 / 80.0
    var m = (pu - pm) / (yu - ym)
    if initial > pm / ym:
        var n = pm / (abs(m) * ym)
        var c = pm / pow_nonneg(ym, 1.0 / n)
        var yk = pow_nonneg(c / initial, n / (n - 1.0))
        if x < yk:
            return (initial * x, initial)
        if x < ym:
            return (c * pow_nonneg(x, 1.0 / n), c / n * pow_nonneg(x, (1.0 - n) / n))
    elif initial > pu / yu:
        if x < (pm - m * ym) / (initial - m):
            return (initial * x, initial)
    else:
        return (initial * x, initial) if x < pu / initial else (pu, 0.0)
    return (pm + m * (x - ym), m) if x < yu else (pu, 0.0)


def liquefied_sand_response(p: List[Float64], x: Float64) -> Tuple[Float64, Float64]:
    var depth = p[0] + 1.0
    var diameter = p[1]
    var meter = p[3]
    var a = 3.0e-7 * pow_nonneg(depth, 6.05)
    var b = 2.8 * pow_nonneg(depth, 0.11)
    var c = 2.85 * pow_nonneg(depth, -0.41)
    var yu = min(0.15 * meter, pow_nonneg(15.0 / a, 1.0 / c) / b)
    var pd = 9.24
    if diameter < 0.3 * meter:
        pd = diameter / (0.3 * meter) * (3.81 * log(0.3 * meter) + 5.6)
    elif diameter < 2.6 * meter:
        pd = 3.81 * log(diameter) + 5.6
    var k0 = pd * a * b * c * pow_nonneg(b * 0.001 * yu, c - 1.0)
    if x < 0.001 * yu:
        return (k0 * x, k0)
    if x < yu:
        return (pd * a * pow_nonneg(b * x, c), pd * a * b * c * pow_nonneg(b * x, c - 1.0))
    return (pd * a * pow_nonneg(b * yu, c), 0.001 * k0)
