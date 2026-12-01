from std.collections import Array
from engine_api.case_builder import CaseBuilder
from engine_api.builder.elements import append_element, apply_beam_transform, set_element_nodes
from engine_api.builder.materials import add_composite_material
from solver.run_case.input_types import ElementInput
from frontends.tcl.arguments import Raw, Words, expect, integer, number, require, word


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


def add_uniform_elastic_hinge_beam(
    mut builder: CaseBuilder, interp: Raw, count: Int, words: Words
) raises -> Int:
    expect(
        count >= 16,
        "3D beamWithHinges requires end sections, hinge lengths and interior properties",
    )
    var first = integer(interp, words, 5)
    var last = integer(interp, words, 7)
    require(
        number(interp, words, 6) >= 0.0 and number(interp, words, 8) >= 0.0, "negative hinge length"
    )
    var properties = Array[Float64, 6](fill=0.0)
    for i in range(9, 15):
        properties[i - 9] = number(interp, words, i)
    for tag in [first, last]:
        var matched = False
        for section in builder.input.sections:
            if section.id == tag:
                matched = (
                    section.type == "ElasticSection3d"
                    and [section.E, section.A, section.Iz, section.Iy, section.G, section.J]
                    == properties
                )
        require(matched, "3D beamWithHinges requires identical elastic end and interior sections")
    var transform = integer(interp, words, 15)
    require(
        transform in builder.transforms and builder.transforms[transform].kind == "Linear",
        "3D beamWithHinges requires Linear geomTransf",
    )
    var element = ElementInput()
    var tag = integer(interp, words, 2)
    element.id = tag
    element.type = "forceBeamColumn3d"
    element.section = first
    element.integration = "Lobatto"
    element.num_int_pts = 3
    set_element_nodes(builder, element, [integer(interp, words, 3), integer(interp, words, 4)])
    apply_beam_transform(builder, element, transform)
    var i = 16
    while i < count:
        var option = word(words, i)
        if option == "-mass":
            expect(i + 1 < count, "beamWithHinges -mass requires density")
            element.rho = number(interp, words, i + 1)
            i += 2
        elif option == "-iter":
            expect(i + 2 < count, "beamWithHinges -iter expects iteration count and tolerance")
            _ = integer(interp, words, i + 1)
            _ = number(interp, words, i + 2)
            i += 3
        else:
            require(False, "3D beamWithHinges option " + option)
    append_element(builder, element^)
    return tag
