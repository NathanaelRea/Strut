from std.collections import Array
from solver.run_case.input_types import (
    CaseInput,
    SectionInput,
    MaterialInput,
    ParallelComponentInput,
)


def frame_rigidities(section: SectionInput) -> Array[Float64, 6]:
    return [
        section.E * section.A,
        section.E * (section.I if section.type == "ElasticSection2d" else section.Iz),
        section.shear_rigidity_y,
        section.E * section.Iy,
        section.shear_rigidity_z,
        section.G * section.J if section.type == "ElasticSection3d" else 0.0,
    ]


def _collect(
    tag: Int,
    sections: List[SectionInput],
    indices: Dict[Int, Int],
    depth: Int,
    mut rigidity: Array[Float64, 6],
    mut materials: List[List[Int]],
) raises:
    if depth >= len(sections) or tag not in indices:
        raise Error("invalid Parallel section reference " + String(tag))
    ref section = sections[indices[tag]]
    if section.parallel_sections:
        var child_rigidity = Array[Float64, 6](fill=0.0)
        var child_materials = List[List[Int]]()
        for _ in range(6):
            child_materials.append(List[Int]())
        for child in section.parallel_sections.value()[]:
            _collect(child, sections, indices, depth + 1, child_rigidity, child_materials)
        for mode in range(6):
            if depth == 0:
                rigidity[mode] = child_rigidity[mode]
                materials[mode] = child_materials[mode].copy()
            elif child_rigidity[mode] != 0.0 or len(child_materials[mode]):
                # The nested OpenSees section clears its shared result workspace,
                # then the parent adds the child's result back into that workspace.
                rigidity[mode] = 2.0 * child_rigidity[mode]
                materials[mode] = child_materials[mode].copy()
                materials[mode].extend(child_materials[mode].copy())
    elif section.type in ["ElasticSection2d", "ElasticSection3d"]:
        var values = frame_rigidities(section)
        for i in range(6):
            if section.elastic_frame_form == "Parallel" and values[i] != 0.0:
                rigidity[i] = 2.0 * values[i]
                materials[i].clear()
            else:
                rigidity[i] += values[i]
    elif section.type in ["AggregatorSection2d", "AggregatorSection3d"]:
        if section.base_section >= 0:
            _collect(section.base_section, sections, indices, depth + 1, rigidity, materials)
        var tags = [
            section.axial_material,
            section.flexural_material,
            section.shear_y_material,
            section.moment_y_material,
            section.shear_z_material,
            section.torsion_material,
        ]
        for i in range(6):
            if tags[i] >= 0:
                materials[i].append(tags[i])
    else:
        raise Error("unsupported Parallel child " + section.type)


def expand_parallel_frames(mut input: CaseInput) raises:
    var has_parallel = False
    for section in input.sections:
        if section.parallel_sections:
            has_parallel = True
            break
    if not has_parallel:
        return
    var indices = Dict[Int, Int]()
    for i in range(len(input.sections)):
        indices[input.sections[i].id] = i
    var next_tag = 0
    for material in input.materials:
        next_tag = max(next_tag, material.id + 1)
    # Allocate hidden uniaxial material tags after all script-defined tags are known.
    for i in range(len(input.sections)):
        if not input.sections[i].parallel_sections:
            continue
        var components = List[List[Int]]()
        for _ in range(6):
            components.append(List[Int]())
        var rigidity = Array[Float64, 6](fill=0.0)
        _collect(input.sections[i].id, input.sections, indices, 0, rigidity, components)
        var tags = Array[Int, 6](fill=-1)
        for mode in range(6):
            ref children = components[mode]
            if rigidity[mode] != 0.0:
                var elastic = MaterialInput()
                elastic.type = "Elastic"
                elastic.id = next_tag
                elastic.E = rigidity[mode]
                input.materials.append(elastic^)
                children.append(next_tag)
                next_tag += 1
            if len(children) == 1:
                tags[mode] = children[0]
            elif len(children) > 1:
                var parallel = MaterialInput()
                parallel.type = "Parallel"
                parallel.id = next_tag
                var members = List[ParallelComponentInput]()
                for child in children:
                    members.append(ParallelComponentInput(child, 1.0))
                parallel.parallel_components = members^
                input.materials.append(parallel^)
                tags[mode] = next_tag
                next_tag += 1
        ref section = input.sections[i]
        section.axial_material = tags[0]
        section.flexural_material = tags[1]
        section.shear_y_material = tags[2]
        section.moment_y_material = tags[3]
        section.shear_z_material = tags[4]
        section.torsion_material = tags[5]

    for i in range(len(input.elements)):
        ref element = input.elements[i]
        if (
            element.type in ["truss", "corotTruss"]
            and element.material < 0
            and element.section in indices
        ):
            ref section = input.sections[indices[element.section]]
            if section.parallel_sections:
                if section.axial_material < 0:
                    raise Error("section truss requires an axial response")
                element.material = section.axial_material
