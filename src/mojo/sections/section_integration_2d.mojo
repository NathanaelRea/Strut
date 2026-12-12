from std.collections import List
from std.os import abort


@fieldwise_init
struct IntegratedFiber(ImplicitlyCopyable):
    var y: Float64
    var z: Float64
    var area: Float64
    var material: Int


@fieldwise_init
struct WideFlangeDefinition(ImplicitlyCopyable, Movable):
    var material: Int
    var dimensions: SIMD[DType.float64, 4]
    var counts: SIMD[DType.int, 4]

    def fibers(self) -> List[IntegratedFiber]:
        return wide_flange_fibers(
            self.material,
            self.dimensions[0],
            self.dimensions[1],
            self.dimensions[2],
            self.dimensions[3],
            self.counts[0],
            self.counts[1],
            self.counts[2],
            self.counts[3],
        )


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
        or flange_thickness_count < 0
        or flange_width_count <= 0
        or web_thickness_count <= 0
    ):
        abort("WFSection2d invalid fiber counts")
    var web_depth = depth - 2.0 * flange_thickness
    var flange_steps = flange_thickness_count * flange_width_count
    if (
        web_depth < 0.0
        or web_thickness <= 0.0
        or flange_width <= 0.0
        or flange_thickness < 0.0
        or (flange_steps == 0 and web_depth == 0.0)
        or (flange_steps > 0 and flange_thickness == 0.0)
    ):
        abort("WFSection2d requires valid flange and web dimensions")
    var web_area = web_depth * web_thickness / Float64(web_depth_count)
    var fibers: List[IntegratedFiber] = []
    if flange_steps > 0:
        var flange_area = flange_width * flange_thickness / Float64(flange_steps)
        var dy = flange_thickness / Float64(flange_thickness_count)
        var dz = flange_width / Float64(flange_width_count)
        var flange_y = 0.5 * (depth - dy)
        var flange_z = 0.5 * (flange_width - dz)
        for iz in range(flange_width_count):
            var z = flange_z - dz * Float64(iz)
            for iy in range(flange_thickness_count):
                fibers.append(
                    IntegratedFiber(flange_y - dy * Float64(iy), z, flange_area, material)
                )
    if web_area != 0.0:
        var dy = web_depth / Float64(web_depth_count)
        var web_y = 0.5 * (web_depth - dy)
        # OpenSees increases the count for web thickness subdivisions but
        # uses the original depth spacing and area for every web fiber.
        for i in range(web_depth_count * web_thickness_count):
            fibers.append(IntegratedFiber(web_y - dy * Float64(i), 0.0, web_area, material))
    for i in range(flange_steps - 1, -1, -1):
        var fiber = fibers[i]
        fibers.append(IntegratedFiber(-fiber.y, fiber.z, fiber.area, fiber.material))
    return fibers^


def reinforced_concrete_fibers(
    core: Int,
    cover_material: Int,
    steel: Int,
    depth: Float64,
    width: Float64,
    cover: Float64,
    top_bar_area: Float64,
    bottom_bar_area: Float64,
    side_bar_area: Float64,
    core_count: Int,
    cover_count: Int,
    steel_count: Int,
) -> List[IntegratedFiber]:
    var inner_depth = depth - 2.0 * cover
    var inner_width = width - 2.0 * cover
    if cover < 0.0 or inner_depth <= 0.0 or inner_width < 0.0:
        abort("RCSection2d requires a nonnegative cover and positive core depth")
    if min(top_bar_area, min(bottom_bar_area, side_bar_area)) < 0.0:
        abort("RCSection2d reinforcement area cannot be negative")

    var ncore = max(1, core_count)
    var ncover = max(1, cover_count)
    var nsteel = max(2, steel_count)
    var fibers: List[IntegratedFiber] = []
    var dy = inner_depth / Float64(ncore)
    var y_start = 0.5 * (inner_depth - dy)
    var core_area = inner_width * inner_depth / Float64(ncore)
    var side_cover_area = (2.0 * cover) * inner_depth / Float64(ncore)
    if core_area != 0.0:
        for i in range(ncore):
            fibers.append(IntegratedFiber(y_start - dy * Float64(i), 0.0, core_area, core))
    if side_cover_area != 0.0:
        for i in range(ncore):
            fibers.append(
                IntegratedFiber(y_start - dy * Float64(i), 0.0, side_cover_area, cover_material)
            )

    var end_cover_area = cover * width / Float64(ncover)
    if end_cover_area != 0.0:
        dy = cover / Float64(ncover)
        y_start = 0.5 * (depth - dy)
        for i in range(ncover):
            fibers.append(
                IntegratedFiber(y_start - dy * Float64(i), 0.0, end_cover_area, cover_material)
            )
        for i in range(ncover):
            fibers.append(
                IntegratedFiber(-(y_start - dy * Float64(i)), 0.0, end_cover_area, cover_material)
            )

    var top_y = 0.5 * depth - cover
    var bottom_y = -0.5 * depth + cover
    if top_bar_area != 0.0:
        fibers.append(IntegratedFiber(top_y, 0.0, Float64(nsteel) * top_bar_area, steel))
    if bottom_bar_area != 0.0:
        fibers.append(IntegratedFiber(bottom_y, 0.0, Float64(nsteel) * bottom_bar_area, steel))
    if side_bar_area != 0.0:
        var spacing = inner_depth / Float64(nsteel - 1)
        for i in range(1, nsteel - 1):
            fibers.append(
                IntegratedFiber(bottom_y + spacing * Float64(i), 0.0, 2.0 * side_bar_area, steel)
            )
    return fibers^
