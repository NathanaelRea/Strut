from sections.section_integration_2d import IntegratedFiber


def _append_strip(
    mut fibers: List[IntegratedFiber],
    material: Int,
    bottom: Float64,
    depth: Float64,
    width: Float64,
    count: Int,
):
    if count == 0 or depth == 0.0:
        return
    var increment = depth / Float64(count)
    var area = width * depth / Float64(count)
    var midpoint = bottom + 0.5 * increment
    for i in range(count):
        fibers.append(IntegratedFiber(midpoint + Float64(i) * increment, 0.0, area, material))


def append_t_beam_fibers(
    mut fibers: List[IntegratedFiber],
    core: Int,
    cover: Int,
    steel: Int,
    geometry: List[Float64],
    counts: List[Int],
) -> Int:
    var depth = geometry[0]
    var web = geometry[1]
    var flange = geometry[2]
    var flange_depth = geometry[3]
    var top_cover = geometry[6]
    var bottom_cover = geometry[7]
    var web_depth = depth - flange_depth
    var flange_core = flange_depth - top_cover
    _append_strip(fibers, core, bottom_cover, web_depth - bottom_cover, web, counts[3])
    _append_strip(fibers, core, web_depth, flange_core, flange, counts[2])
    _append_strip(fibers, cover, 0.0, bottom_cover, web, counts[1])
    _append_strip(fibers, cover, depth - top_cover, top_cover, flange, counts[0])

    var concrete_count = len(fibers)
    for i in range(2):
        var area = geometry[4 + i]
        if area > 0.0:
            var y = depth - top_cover if i == 0 else bottom_cover
            # Each fiber receives the full specified reinforcement area.
            for _ in range(counts[4 + i]):
                fibers.append(IntegratedFiber(y, 0.0, area, steel))
    return len(fibers) - concrete_count
