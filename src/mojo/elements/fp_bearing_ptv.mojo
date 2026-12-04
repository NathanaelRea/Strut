from std.math import exp, pow, sqrt
from elements.bearing_state import BearingHistory, BearingLaw, BearingVector
from elements.fp_ptv_state import FPPTVHistory, FPPTVParameters


def fp_ptv_adjust_friction(
    model: FPPTVParameters,
    time: Float64,
    uy: Float64,
    uz: Float64,
    velocity: Float64,
    normal: Float64,
    mut history: FPPTVHistory,
):
    history.has_update = True
    var last = history.time[history.sample_count - 1] if history.sample_count > 0 else 0.0
    if history.sample_count > 0 and time < last:
        history.time[0] = time
        history.sample_count = 1
        history.factors = SIMD[DType.float64, 4](1.0)
        history.friction = model.mu
        return
    if time <= last:
        return
    var position = SIMD[DType.float64, 2](uy, uz)
    var distance = position - history.last_shear
    var dt = time - last
    var speed = velocity if velocity > 0.0 else sqrt((distance * distance).reduce_add()) / dt
    var radius = model.contact_radius
    var pressure = normal / (22.0 * radius * radius / 7.0)
    var flux = 0.0
    if uy * uy + uz * uz < radius * radius * 22.0 / 28.0:
        flux = history.friction * pressure * speed
    var count = history.sample_count
    if count == len(history.time):
        history.time.append(time)
        history.flux.append(flux)
    else:
        history.time[count] = time
        history.flux[count] = flux
    history.last_shear = position
    history.sample_count += 1
    history.heat_flux = flux
    var change = 0.0
    if count > 1 and (uy != 0.0 or uz != 0.0):
        for j in range(count + 1):
            change += (
                sqrt(model.diffusivity * 7.0 / 22.0)
                * history.flux[count - j]
                * dt
                / (model.conductivity * sqrt(history.time[j]))
            )
    history.temperature = 20.0 + change
    if model.thermal:
        history.factors[1] = 0.789 * (pow(0.7, history.temperature / 50.0) + 0.4)
    if model.pressure:
        var conversion: Array[Float64, 8] = [
            1.0e-6,
            0.001,
            1.0,
            1000.0,
            0.006894,
            6.894,
            0.00004788,
            0.04788,
        ]
        history.factors[0] = pow(
            0.7, (pressure - model.reference_pressure) * conversion[model.unit - 1] / 50.0
        )
    if model.velocity:
        history.factors[2] = 1.0 - 0.5 * exp(-model.rate * speed)
    history.friction = model.mu * history.factors[0] * history.factors[1] * history.factors[2]


def fp_ptv_shear(
    law: BearingLaw,
    model: FPPTVParameters,
    local: BearingVector,
    velocity: BearingVector,
    time: Float64,
    uplift: Bool,
    mut history: BearingHistory,
):
    var uy = history.displacement[1]
    var uz = history.displacement[2]
    var ry = sqrt(law.radius * law.radius - uy * uy)
    var rz = sqrt(law.radius * law.radius - uz * uz)
    var ydot = velocity[1]
    var zdot = velocity[2]
    var vertical = ydot * uy / ry + zdot * uz / rz
    var speed = sqrt(vertical * vertical + ydot * ydot + zdot * zdot)
    var normal = -history.force[0]
    fp_ptv_adjust_friction(model, time, uy, uz, speed, normal, history.ptv[0])
    var capacity = history.ptv[0].friction * normal
    var ky = normal / ry
    var kz = normal / rz
    var scale = 1.0e-6 if uplift else 1.0
    var k0y = scale * (law.stiffness - ky)
    var k0z = scale * (law.stiffness - kz)
    var fy = k0y * (uy - history.committed_internal[0])
    var fz = k0z * (uz - history.committed_internal[1])
    var norm = sqrt(fy * fy + fz * fz)
    var excess = norm - capacity
    var k0 = law.stiffness * scale
    history.shear_tangent = [[k0, 0.0], [0.0, k0]]
    if excess > 0.0:
        history.internal = [
            history.committed_internal[0] + excess / k0y * fy / norm,
            history.committed_internal[1] + excess / k0z * fz / norm,
        ]
        var factor = capacity * k0 / (norm * norm * norm)
        var off = -factor * fy * fz
        history.shear_tangent = [
            [k0 - factor * fz * fz + ky, off],
            [off, k0 - factor * fy * fy + kz],
        ]
        fy *= capacity / norm
        fz *= capacity / norm
    history.force[1] = fy - normal * local[5] + ky * uy
    history.force[2] = fz + normal * local[4] + kz * uz
