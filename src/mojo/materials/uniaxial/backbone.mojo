from materials.uniaxial.soil_backbones import (
    reese_sand_response,
    reese_stiff_clay_above,
    reese_stiff_clay_below,
    cemented_soil_response,
    liquefied_sand_response,
)
from std.math import atan, tan
from simd_math import pow_nonneg


struct BackboneKind:
    comptime Multilinear = 1
    comptime Arctangent = 2
    comptime Mander = 3
    comptime Raynor = 4
    comptime WeakRock = 5
    comptime VuggyLimestone = 6
    comptime ReeseSoftClay = 7
    comptime ReeseSand = 8
    comptime ReeseStiffClayAboveWS = 9
    comptime ReeseStiffClayBelowWS = 10
    comptime CementedSoil = 11
    comptime LiquefiedSand = 12


def backbone_response(kind: Int, p: List[Float64], strain: Float64) -> Tuple[Float64, Float64]:
    """Stress and tangent of a path-independent OpenSees hysteretic backbone."""
    if kind == BackboneKind.Multilinear:
        var x = 0.0
        var y = 0.0
        for i in range(0, len(p), 2):
            if strain < p[i]:
                var slope = (p[i + 1] - y) / (p[i] - x)
                return (y + slope * (strain - x), slope)
            x = p[i]
            y = p[i + 1]
        return (y, p[1] / p[0] * 1.0e-9)
    if kind == BackboneKind.Arctangent:
        var k1 = p[0]
        var k2: Float64
        if len(p) == 2:
            k2 = tan(0.8) / abs(p[1] / p[0])
            k1 /= k2
        else:
            k2 = tan(abs(p[2])) / abs(p[1])
        var u = k2 * strain
        return (k1 * atan(u), k1 / (1.0 + u * u) * k2)
    if kind == BackboneKind.Mander:
        if strain < 0.0:
            return (0.0, 0.0)
        var fc = abs(p[0])
        var ec = abs(p[1])
        var initial = abs(p[2])
        var secant = fc / ec
        var r = initial / (initial - secant)
        var x = strain / ec
        var xr = pow_nonneg(x, r)
        var denominator = r - 1.0 + xr
        return (
            fc * x * r / denominator,
            secant * r * (r - 1.0) * (1.0 - xr) / (denominator * denominator),
        )

    var x = abs(strain)
    var sign = 1.0 if strain > 0.0 else -1.0
    if kind == BackboneKind.ReeseSand:
        var response = reese_sand_response(p, x)
        return (sign * response[0], response[1])
    if kind == BackboneKind.ReeseStiffClayAboveWS:
        var response = reese_stiff_clay_above(p, x)
        return (sign * response[0], response[1])
    if kind == BackboneKind.ReeseStiffClayBelowWS:
        var response = reese_stiff_clay_below(p, x)
        return (sign * response[0], response[1])
    if kind == BackboneKind.CementedSoil:
        var response = cemented_soil_response(p, x)
        return (sign * response[0], response[1])
    if kind == BackboneKind.LiquefiedSand:
        var response = liquefied_sand_response(p, x)
        return (sign * response[0], response[1])
    if kind == BackboneKind.Raynor:
        var modulus = p[0]
        var yield_strain = p[1] / modulus
        var hardening_slope = p[6]
        var hardening_strain = p[3]
        var max_strain = p[4]
        var power = p[5]
        if x <= yield_strain:
            return (modulus * strain, modulus)
        if x <= hardening_strain:
            return (sign * (p[1] + (x - yield_strain) * hardening_slope), hardening_slope)
        if x <= max_strain:
            var difference = p[2] - (p[1] + (hardening_strain - yield_strain) * hardening_slope)
            var length = max_strain - hardening_strain
            var ratio = (max_strain - x) / length
            return (
                sign * (p[2] - difference * pow_nonneg(ratio, power)),
                difference / length * power * pow_nonneg(ratio, power - 1.0) if power
                != 0.0 else 0.0,
            )
        return (sign * p[2], 0.0001 * modulus)
    if kind == BackboneKind.WeakRock:
        var initial = p[0]
        var ultimate = p[1]
        var yrm = p[2]
        var threshold = pow_nonneg(ultimate / (2.0 * pow_nonneg(yrm, 0.25) * initial), 1.333)
        if x < threshold:
            return (initial * strain, initial)
        if x < 16.0 * yrm:
            var ratio = x / yrm
            return (
                sign * ultimate * 0.5 * pow_nonneg(ratio, 0.25),
                ultimate / (8.0 * yrm) * pow_nonneg(ratio, -0.75),
            )
        return (sign * ultimate, 0.0)
    if kind == BackboneKind.VuggyLimestone:
        var diameter = p[0]
        var strength = p[1]
        if x <= 0.0004 * diameter:
            return (2000.0 * strength * strain, 2000.0 * strength)
        if x <= 0.0024 * diameter:
            return (
                sign * (0.8 * diameter * strength + 100.0 * strength * (x - 0.0004 * diameter)),
                100.0 * strength,
            )
        return (0.0, 0.0)
    # ReeseSoftClay regularizes the power law at 0.001 * y50.
    var pu = p[0]
    var y50 = p[1]
    var n = p[2]
    var exp = 1.0 / n
    if x > pow_nonneg(2.0, n) * y50:
        return (sign * pu, 0.001 * pu / y50)
    if x > 0.001 * y50:
        return (
            sign * pu * 0.5 * pow_nonneg(x / y50, exp),
            pu / (2.0 * n * y50) * pow_nonneg(y50 / x, 1.0 - exp),
        )
    var slope = pu * 0.5 * pow_nonneg(0.001, exp) / (0.001 * y50)
    return (slope * strain, slope)
