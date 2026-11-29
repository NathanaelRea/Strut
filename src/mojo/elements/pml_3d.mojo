from std.collections import Array, List
from std.math import log10, pow, sqrt
from std.utils import StaticTuple

from elements.continuum import ContinuumVector, _point

comptime PMLHistoryProperties = StaticTuple[Float64, 4]


@fieldwise_init
struct PML3DProperties(ImplicitlyCopyable, Movable):
    var thickness: Float64
    var reference: ContinuumVector
    var normal: ContinuumVector
    var exponent: Float64
    var reflection: Float64
    var wave_speed: Optional[Float64]
    var explicit_stretch: Bool
    var alpha: Float64
    var beta: Float64
    var history: PMLHistoryProperties


def _stress_slot(first: Int, second: Int) -> Int:
    if first == second:
        return first
    return 2 + first + second


def form_pml_3d(
    points: List[ContinuumVector],
    properties: PML3DProperties,
    young: Float64,
    nu: Float64,
    rho: Float64,
    rayleigh_mass: Float64,
    rayleigh_stiffness: Float64,
    mut stiffness: List[Float64],
    mut mass: List[Float64],
    mut damping: List[Float64],
    mut integral: List[Float64],
    mut double_integral: List[Float64],
):
    var p = properties
    var alpha = p.alpha
    var beta = p.beta
    var mu = young / (2.0 * (1.0 + nu))
    var lam = 2.0 * mu * nu / (1.0 - 2.0 * nu)
    if not p.explicit_stretch:
        var cp = p.wave_speed.value() if p.wave_speed else sqrt((lam + 2.0 * mu) / rho)
        alpha = 0.5 * (p.exponent + 1.0) * log10(1.0 / p.reflection)
        beta = alpha * cp / p.thickness
    var compliance = ContinuumVector((1.0 + nu) / young, -nu * (1.0 + nu) / young, 1.0 / mu, 0.0)
    # The Fortran initializes the 27-point rule before choosing its loop bound.
    # Its abscissae are single-precision literals assigned to double arrays.
    var abscissa = Float64(Float32(0.7745966692))
    var gauss: Array[Float64, 3] = [-abscissa, 0.0, abscissa]
    var weights: Array[Float64, 3] = [0.5555555555, 0.888888888, 0.55555555555]
    var axes: Array[Int, 3] = [0, 1, 2]
    for gz in range(3):
        for gy in range(3):
            for gx in range(3):
                var point = _point(points, axes, 3, gauss[gx], gauss[gy], gauss[gz], 1.0)
                var weight = weights[gx] * weights[gy] * weights[gz] * point.determinant
                var position = ContinuumVector(0.0)
                for i in range(8):
                    position += point.shape[i][0] * points[i]
                var depth = (position - p.reference) * p.normal / p.thickness
                var a = ContinuumVector(0.0)
                var b = ContinuumVector(0.0)
                for i in range(3):
                    var power = pow(depth[i], p.exponent)
                    a[i] = 1.0 + alpha * power
                    b[i] = beta * power
                var ma = a[0] * a[1] * a[2]
                var mb = a[0] * a[1] * b[2] + a[0] * b[1] * a[2] + b[0] * a[1] * a[2]
                var mc = a[0] * b[1] * b[2] + b[0] * a[1] * b[2] + b[0] * b[1] * a[2]
                var md = b[0] * b[1] * b[2]
                for ni in range(8):
                    var u = 9 * ni
                    var phi = point.shape[ni]
                    for nj in range(8):
                        var v = 9 * nj
                        var psi = point.shape[nj]
                        var nn = weight * phi[0] * psi[0]
                        var density = nn * rho
                        for d in range(3):
                            var slot = 72 * (u + d) + v + d
                            mass[slot] += density * ma
                            damping[slot] += density * (mb + rayleigh_mass * ma)
                            stiffness[slot] += density * (mc + rayleigh_mass * mb)
                            integral[slot] += density * (md + rayleigh_mass * mc)
                            double_integral[slot] += density * rayleigh_mass * md
                        for i in range(6):
                            for j in range(6):
                                var s = 0.0
                                if i == j:
                                    s = compliance[0] if i < 3 else compliance[2]
                                elif i < 3 and j < 3:
                                    s = compliance[1]
                                var slot = 72 * (u + 3 + i) + v + 3 + j
                                mass[slot] -= nn * ma * s
                                damping[slot] -= nn * mb * s
                                stiffness[slot] -= nn * mc * s
                                integral[slot] -= nn * md * s
                        for d in range(3):
                            for j in range(3):
                                var p1 = (j + 1) % 3
                                var p2 = (j + 2) % 3
                                var s = _stress_slot(d, j)
                                var c = weight * phi[j + 1] * psi[0]
                                var e = c * a[p1] * a[p2]
                                var p_term = c * (a[p1] * b[p2] + a[p2] * b[p1])
                                var w = c * b[p1] * b[p2]
                                var first = 72 * (u + d) + v + 3 + s
                                var second = 72 * (v + 3 + s) + u + d
                                mass[first] += rayleigh_stiffness * e
                                damping[first] += e + rayleigh_stiffness * p_term
                                damping[second] += e
                                stiffness[first] += p_term + rayleigh_stiffness * w
                                stiffness[second] += p_term
                                integral[first] += w
                                integral[second] += w
