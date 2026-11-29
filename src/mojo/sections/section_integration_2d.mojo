from std.collections import List
from std.os import abort


@fieldwise_init
struct IntegratedFiber(ImplicitlyCopyable):
    var y: Float64
    var z: Float64
    var area: Float64
    var material: Int


def wide_flange_fibers(
    material: Int,
    depth: Float64,
    web_thickness: Float64,
    flange_width: Float64,
    flange_thickness: Float64,
    web_depth_count: Int,
    flange_thickness_count: Int,
    flange_width_count: Int,
    web_thickness_count: Int,
) -> List[IntegratedFiber]:
    if (
        web_depth_count <= 0
        or flange_thickness_count <= 0
        or flange_width_count <= 0
        or web_thickness_count <= 0
    ):
        abort("WFSection2d requires positive fiber counts")
    var web_depth = depth - 2.0 * flange_thickness
    if web_depth < 0.0 or web_thickness <= 0.0 or flange_width <= 0.0 or flange_thickness <= 0.0:
        abort("WFSection2d requires valid flange and web dimensions")
    var flange_steps = flange_thickness_count * flange_width_count
    var flange_area = flange_width * flange_thickness / Float64(flange_steps)
    var web_area = web_depth * web_thickness / Float64(web_depth_count)
    var dy = flange_thickness / Float64(flange_thickness_count)
    var dz = flange_width / Float64(flange_width_count)
    var flange_y = 0.5 * (depth - dy)
    var flange_z = 0.5 * (flange_width - dz)
    var fibers: List[IntegratedFiber] = []
    for iz in range(flange_width_count):
        var z = flange_z - dz * Float64(iz)
        for iy in range(flange_thickness_count):
            fibers.append(IntegratedFiber(flange_y - dy * Float64(iy), z, flange_area, material))
    if web_area != 0.0:
        dy = web_depth / Float64(web_depth_count)
        var web_y = 0.5 * (web_depth - dy)
        # OpenSees increases the count for web thickness subdivisions but
        # uses the original depth spacing and area for every web fiber.
        for i in range(web_depth_count * web_thickness_count):
            fibers.append(IntegratedFiber(web_y - dy * Float64(i), 0.0, web_area, material))
    for i in range(flange_steps - 1, -1, -1):
        var fiber = fibers[i]
        fibers.append(IntegratedFiber(-fiber.y, fiber.z, fiber.area, fiber.material))
    return fibers^
