"""Fiber locations and areas for integrated hollow and reinforced circular sections."""

from std.math import acos, sin, cos
from .section_integration_2d import IntegratedFiber


def append_ring(
    mut fibers: List[IntegratedFiber],
    radius: Float64,
    area: Float64,
    count: Int,
    material: Int,
):
    if count == 0:
        return
    var half_angle = acos(-1.0) / Float64(count)
    var angle = half_angle
    for _ in range(count):
        fibers.append(IntegratedFiber(radius * cos(angle), radius * sin(angle), area, material))
        angle += 2.0 * half_angle


def append_annulus(
    mut fibers: List[IntegratedFiber],
    inner: Float64,
    thickness: Float64,
    rings: Int,
    wedges: Int,
    material: Int,
) raises:
    if rings < 0 or wedges < 1:
        raise Error("invalid annulus fiber count")
    if rings == 0:
        return
    var theta = acos(-1.0) / Float64(wedges)
    var dr = thickness / Float64(rings)
    var inner_area = inner * inner * theta
    var inner_center = 2.0 / 3.0 * inner * sin(theta) / theta
    for i in range(rings):
        var outer = inner + Float64(i + 1) * dr
        var outer_area = outer * outer * theta
        var outer_center = 2.0 / 3.0 * outer * sin(theta) / theta
        var area = outer_area - inner_area
        if area == 0.0:
            raise Error("annulus fiber has zero area")
        var center = (outer_center * outer_area - inner_center * inner_area) / area
        append_ring(fibers, center, area, wedges, material)
        inner_area = outer_area
        inner_center = outer_center


def hss_fibers(
    material: Int, height: Float64, width: Float64, t: Float64, nh: Int, nb: Int
) raises -> List[IntegratedFiber]:
    if nh <= 0 or nb <= 0:
        raise Error("HSS requires positive wall fiber counts")
    var h = height - 2.0 * t
    var b = width - 2.0 * t
    var dy = h / Float64(nh)
    var dz = b / Float64(nb)
    var y = 0.5 * (h + t)
    var z = 0.5 * (b + t)
    var fibers = List[IntegratedFiber]()
    for sign in [1.0, -1.0]:
        for i in range(nh):
            fibers.append(
                IntegratedFiber(
                    0.5 * (h - dy) - dy * Float64(i), sign * z, h * t / Float64(nh), material
                )
            )
    for sign in [1.0, -1.0]:
        for i in range(nb):
            fibers.append(
                IntegratedFiber(
                    sign * y, 0.5 * (b - dz) - dz * Float64(i), b * t / Float64(nb), material
                )
            )
    fibers.append(IntegratedFiber(y, z, t * t, material))
    fibers.append(IntegratedFiber(-y, z, t * t, material))
    fibers.append(IntegratedFiber(-y, -z, t * t, material))
    fibers.append(IntegratedFiber(y, -z, t * t, material))
    return fibers^
