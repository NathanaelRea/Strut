from std.collections import List

from materials import UniMaterialDef, uni_mat_initial_tangent, uni_mat_is_elastic
from materials.uniaxial.catalogue import lower_elastic
from sections.fiber2d import FiberSection2dDef, FiberCell
from sections.nd_fiber import NDFiberBar, NDFiberSection, SectionResultantMaterial
from solver.run_case.input_types import SectionInput


def _uniaxial_component(
    material: Int, definitions_by_id: List[Int], response: String
) raises -> Int:
    if material < 0 or material >= len(definitions_by_id) or definitions_by_id[material] < 0:
        raise Error("section aggregator requires a uniaxial material for " + response)
    return definitions_by_id[material]


def axial_bending_components(
    section: SectionInput,
    sections: List[SectionInput],
    definitions_by_id: List[Int],
) raises -> Tuple[Int, Int]:
    var sec = section
    if sec.base_section >= 0:
        ref base = sections[sec.base_section]
        if (
            base.type != "AggregatorSection2d"
            or base.base_section >= 0
            or base.shear_y_material >= 0
            or (base.axial_material >= 0 and sec.axial_material >= 0)
            or (base.flexural_material >= 0 and sec.flexural_material >= 0)
        ):
            raise Error("this beam formulation requires a standalone P/Mz Aggregator base")
        if sec.axial_material < 0:
            sec.axial_material = base.axial_material
        if sec.flexural_material < 0:
            sec.flexural_material = base.flexural_material
    return (
        _uniaxial_component(sec.axial_material, definitions_by_id, "P"),
        _uniaxial_component(sec.flexural_material, definitions_by_id, "Mz"),
    )


def _planar_response(direction: Int) -> Int:
    return 0 if direction == 1 else 1 if direction == 6 else 2 if direction == 2 else -1


def _append_planar_section_modes(
    section: SectionInput,
    sections: List[SectionInput],
    definitions: List[UniMaterialDef],
    definitions_by_id: List[Int],
    fiber_definitions: List[FiberSection2dDef],
    fiber_index: List[Int],
    fibers: List[FiberCell],
    mut modes: List[SectionResultantMaterial],
    mut bars: List[NDFiberBar],
    mut group_orders: List[Int],
    depth: Int,
) raises:
    if depth >= len(sections):
        raise Error("cyclic base section in 2D beam section Aggregator")
    if section.type == "AggregatorSection2d":
        if section.base_section >= 0:
            _append_planar_section_modes(
                sections[section.base_section],
                sections,
                definitions,
                definitions_by_id,
                fiber_definitions,
                fiber_index,
                fibers,
                modes,
                bars,
                group_orders,
                depth + 1,
            )
        if section.aggregator_order[0] != 0:
            # Keep each pair in input order, including repeated response codes.
            for i in range(6):
                var direction = section.aggregator_order[i]
                if direction == 0:
                    break
                var material = _uniaxial_component(
                    section.aggregator_materials[i], definitions_by_id, "2D beam response"
                )
                modes.append(
                    SectionResultantMaterial(_planar_response(direction), definitions[material])
                )
        else:
            # JSON sections without ordered pairs use the JSON-to-Tcl order.
            var tags = [
                section.axial_material,
                section.flexural_material,
                section.moment_y_material,
                section.torsion_material,
                section.shear_y_material,
                section.shear_z_material,
            ]
            var responses = [0, 1, -1, -1, 2, -1]
            for i in range(6):
                if tags[i] >= 0:
                    var material = _uniaxial_component(
                        tags[i], definitions_by_id, "2D beam response"
                    )
                    modes.append(SectionResultantMaterial(responses[i], definitions[material]))
        group_orders.append(len(modes) + (2 if len(bars) else 0))
    elif section.type == "ElasticSection2d" and section.elastic_frame_form != "Warping":
        modes.append(
            SectionResultantMaterial(0, lower_elastic(section.E * section.A, 0.0, 0.0, False))
        )
        modes.append(
            SectionResultantMaterial(1, lower_elastic(section.E * section.I, 0.0, 0.0, False))
        )
        if section.shear_rigidity_y != 0.0:
            modes.append(
                SectionResultantMaterial(
                    2, lower_elastic(section.shear_rigidity_y, 0.0, 0.0, False)
                )
            )
    elif section.type == "FiberSection2d" and not section.nd_fiber and not section.mixed_fiber:
        ref definition = fiber_definitions[fiber_index[section.id]]
        for i in range(definition.fiber_count):
            ref fiber = fibers[definition.fiber_offset + i]
            bars.append(
                NDFiberBar(fiber.y - definition.y_bar, fiber.area, definitions[fiber.def_index])
            )
    else:
        raise Error("unsupported 2D beam section Aggregator base: " + section.type)


def planar_beam_aggregator(
    section: SectionInput,
    sections: List[SectionInput],
    definitions: List[UniMaterialDef],
    definitions_by_id: List[Int],
    fiber_definitions: List[FiberSection2dDef],
    fiber_index: List[Int],
    fibers: List[FiberCell],
) raises -> FiberSection2dDef:
    var modes: List[SectionResultantMaterial] = []
    var bars: List[NDFiberBar] = []
    var group_orders: List[Int] = []
    _append_planar_section_modes(
        section,
        sections,
        definitions,
        definitions_by_id,
        fiber_definitions,
        fiber_index,
        fibers,
        modes,
        bars,
        group_orders,
        0,
    )
    var order = len(modes) + (2 if len(bars) else 0)
    if len(modes) == 0 or order > 6:
        raise Error("2D beam section Aggregator requires one to six section responses")
    var reduced = NDFiberSection(
        2, 1.0, [], bars^, False, resultant_materials=modes^, resultant_group_orders=group_orders^
    )
    var definition = FiberSection2dDef()
    definition.fiber_count = reduced.stride()
    definition.nd_section = reduced^
    return definition^


def elastic_aggregator_3d(
    mut sec: SectionInput,
    definitions: List[UniMaterialDef],
    definitions_by_id: List[Int],
) raises -> SectionInput:
    if sec.base_section >= 0 or sec.shear_y_material >= 0 or sec.shear_z_material >= 0:
        raise Error("standalone 3D beam Aggregator requires elastic P, Mz, My and T responses")
    var rigidities: List[Float64] = []
    for material in [
        sec.axial_material,
        sec.flexural_material,
        sec.moment_y_material,
        sec.torsion_material,
    ]:
        var index = _uniaxial_component(material, definitions_by_id, "P, Mz, My or T")
        ref definition = definitions[index]
        var rigidity = uni_mat_initial_tangent(definition)
        if not uni_mat_is_elastic(definition) or rigidity <= 0.0:
            raise Error("3D beam section aggregator requires positive elastic P, Mz, My and T")
        rigidities.append(rigidity)

    sec.type = "ElasticSection3d"
    sec.E = 1.0
    sec.A = rigidities[0]
    sec.Iz = rigidities[1]
    sec.Iy = rigidities[2]
    sec.G = rigidities[3]
    sec.J = 1.0
    return sec


def fiber_aggregated_shear_flexibility(
    material: Int, definitions: List[UniMaterialDef], definitions_by_id: List[Int]
) raises -> Float64:
    if material < 0:
        return 0.0
    var index = _uniaxial_component(material, definitions_by_id, "Vy or Vz")
    ref definition = definitions[index]
    var rigidity = uni_mat_initial_tangent(definition)
    if not uni_mat_is_elastic(definition) or rigidity <= 0.0:
        raise Error("fiber beam section requires positive elastic aggregated shear stiffness")
    return 1.0 / rigidity
