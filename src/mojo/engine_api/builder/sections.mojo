from engine_api.case_builder import CaseBuilder
from engine_api.builder.materials import add_elastic_material
from solver.run_case.input_types import SectionInput


def add_generated_elastic_section(
    mut builder: CaseBuilder, var section: SectionInput
) raises -> Int:
    var section_id = 0
    for existing in builder.input.sections:
        if (
            existing.type == section.type
            and existing.E == section.E
            and existing.A == section.A
            and existing.I == section.I
            and existing.G == section.G
            and existing.J == section.J
            and existing.Iy == section.Iy
            and existing.Iz == section.Iz
        ):
            return existing.id
        section_id = max(existing.id, section_id)
    var modulus = section.E
    section_id += 1
    section.id = section_id
    if modulus not in builder.materials_state.generated_elastic_moduli:
        var material_id = 0
        for tag in builder.materials_state.material_tags:
            material_id = max(material_id, tag)
        add_elastic_material(builder, material_id + 1, modulus)
        builder.materials_state.generated_elastic_moduli.append(modulus)
    builder.input.sections.append(section^)
    return section_id
