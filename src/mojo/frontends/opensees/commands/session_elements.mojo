from engine_api.case_builder import CaseBuilder
from engine_api.builder.materials import add_composite_material
from ..args import require


def prepare_truss_section(mut builder: CaseBuilder, tag: Int) raises:
    if tag in builder.elements_state.axial_section_materials:
        return
    for section in builder.input.sections:
        if section.id != tag:
            continue
        if (
            section.type in ["AggregatorSection2d", "AggregatorSection3d"]
            and section.base_section < 0
        ):
            require(section.axial_material >= 0, "truss section without axial response")
            builder.elements_state.axial_section_materials[tag] = (1.0, section.axial_material)
            return
        if section.type not in ["FiberSection2d", "FiberSection3d"]:
            return
        var areas: Dict[Int, Float64] = {}
        var order: List[Int] = []
        for i in range(section.fiber_patch_count):
            ref patch = builder.input.fiber_patches[section.fiber_patch_offset + i]
            var area: Float64
            if patch.type == "rect":
                area = abs((patch.y_j - patch.y_i) * (patch.z_j - patch.z_i))
            elif patch.type == "circ":
                var angle = (patch.end_ang - patch.start_ang) * 0.017453292519943295
                area = angle / 2.0 * (patch.ext_rad * patch.ext_rad - patch.int_rad * patch.int_rad)
            else:
                var cross_ij = patch.y_i * patch.z_j - patch.y_j * patch.z_i
                var cross_jk = patch.y_j * patch.z_k - patch.y_k * patch.z_j
                var cross_kl = patch.y_k * patch.z_l - patch.y_l * patch.z_k
                var cross_li = patch.y_l * patch.z_i - patch.y_i * patch.z_l
                area = 0.5 * (cross_ij + cross_jk + cross_kl + cross_li)
            add_area(areas, order, patch.material, area)
        for i in range(section.fiber_layer_count):
            ref layer = builder.input.fiber_layers[section.fiber_layer_offset + i]
            add_area(areas, order, layer.material, Float64(layer.num_bars) * layer.bar_area)
        for i in range(section.fiber_count):
            ref fiber = builder.input.fibers[section.fiber_offset + i]
            add_area(areas, order, fiber.material, fiber.area)
        require(len(order) > 0, "truss fiber section without fibers")
        if len(order) == 1:
            builder.elements_state.axial_section_materials[tag] = (areas[order[0]], order[0])
        else:
            var material = 1
            for id in builder.materials_state.material_tags:
                material = max(material, id + 1)
            var factors: List[Float64] = []
            for id in order:
                factors.append(areas[id])
            add_composite_material(builder, material, "Parallel", order, factors)
            builder.elements_state.axial_section_materials[tag] = (1.0, material)
        return


def add_area(
    mut areas: Dict[Int, Float64], mut order: List[Int], material: Int, area: Float64
) raises:
    if material in areas:
        areas[material] += area
    else:
        order.append(material)
        areas[material] = area
