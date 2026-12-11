from engine_api.case_builder import CaseBuilder, require_builder
from elements.beam_integration import BeamPointQuadrature
from engine_api.builder.materials import add_elastic_material
from solver.run_case.input_types import SectionInput, ShellLayerInput, FiberInput
from sections.section_integration_2d import IntegratedFiber
from .sections_state import FiberSectionState, insert_section_pool


def add_generated_elastic_section(
    mut builder: CaseBuilder, var section: SectionInput
) raises -> Int:
    var section_id = 0
    for existing in builder.input.sections:
        if (
            existing.type == section.type
            and not existing.bending_z
            and not section.bending_z
            and existing.E == section.E
            and existing.A == section.A
            and existing.I == section.I
            and existing.G == section.G
            and existing.J == section.J
            and existing.Iy == section.Iy
            and existing.Iz == section.Iz
            and existing.shear_rigidity_y == section.shear_rigidity_y
            and existing.shear_rigidity_z == section.shear_rigidity_z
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


def add_integrated_beam_section(
    mut builder: CaseBuilder,
    points: List[Int],
    mixed: Bool,
    nonlinear: Bool,
    quadrature: BeamPointQuadrature,
    spatial_hinge: Bool = False,
    uniform_force: Bool = False,
) raises -> Int:
    require_builder(1 <= len(points) <= 20)
    var first = SectionInput()
    var next_id = 1
    var uniform = True
    for point in points:
        uniform = uniform and point == points[0]
        var found = False
        for section in builder.input.sections:
            if section.id != point:
                continue
            require_builder(
                section.type == "ElasticSection" + String(builder.dimension) + "d"
                or section.type == "FiberSection" + String(builder.dimension) + "d"
                or (spatial_hinge and section.type == "AggregatorSection3d")
            )
            require_builder(
                not mixed or (section.shear_rigidity_y == 0.0 and section.shear_rigidity_z == 0.0)
            )
            if point == points[0]:
                first = section
            found = True
            break
        require_builder(found)
    for section in builder.input.sections:
        next_id = max(next_id, section.id + 1)
    var fiber_type = "FiberSection" + String(builder.dimension) + "d"
    var result = SectionInput()
    var fibers = FiberSectionState()
    if uniform_force:
        require_builder(uniform and first.type == fiber_type and len(points) == quadrature.count)
    if not uniform_force and (
        quadrature.count or not uniform or (not mixed and first.type == fiber_type)
    ):
        result.type = fiber_type
        result.mixed_fiber = mixed
        if builder.dimension == 3:
            if spatial_hinge:
                for section in builder.input.sections:
                    if section.id == points[1]:
                        result.G = section.G
                        result.J = section.J
                        break
            else:
                result.G = first.G
                result.J = first.J
        result.mixed_point_count = len(points)
        result.mixed_quadrature = quadrature
        for i in range(len(points)):
            result.mixed_sections[i] = points[i]
    else:
        result = first
        result.mixed_fiber = mixed and first.type == fiber_type
        result.mixed_elastic = mixed and not result.mixed_fiber
        if uniform_force:
            result.mixed_quadrature = quadrature
        if result.mixed_fiber or uniform_force:
            for i in range(
                first.fiber_patch_offset, first.fiber_patch_offset + first.fiber_patch_count
            ):
                fibers.patches.append(builder.input.fiber_patches[i])
            for i in range(
                first.fiber_layer_offset, first.fiber_layer_offset + first.fiber_layer_count
            ):
                fibers.layers.append(builder.input.fiber_layers[i])
            for i in range(first.fiber_offset, first.fiber_offset + first.fiber_count):
                fibers.fibers.append(builder.input.fibers[i])
    result.id = next_id
    result.mixed_geom_nonlinear = nonlinear
    result.elastic_force = not mixed and not uniform_force
    result.spatial_hinge = spatial_hinge
    add_section(builder, result^, fibers)
    return next_id


def elastic_torsion(builder: CaseBuilder, material: Int) raises -> Float64:
    for existing in builder.input.materials:
        if existing.id == material and existing.type == "Elastic":
            return existing.E
    raise Error("section torsion requires an Elastic material")


def add_section(
    mut builder: CaseBuilder,
    var section: SectionInput,
    fibers: FiberSectionState = FiberSectionState(),
    shell_layers: List[ShellLayerInput] = [],
    integrated: Bool = False,
) raises:
    if builder.analysis_state.steps != 0:
        raise Error("unsupported section declaration after analyze")
    for existing in builder.input.sections:
        if existing.id == section.id:
            raise Error("unsupported section tag redeclaration or generated tag collision")

    if section.type in ["FiberSection2d", "FiberSection3d", "FiberSection2dInt"]:
        section.fiber_patch_offset = len(builder.input.fiber_patches)
        section.fiber_patch_count = len(fibers.patches)
        section.fiber_layer_offset = len(builder.input.fiber_layers)
        section.fiber_layer_count = len(fibers.layers)
        section.fiber_count = len(fibers.fibers)
        section.fiber_offset = len(builder.input.fibers) if section.fiber_count else 0
        for i in range(len(builder.input.sections)):
            ref existing = builder.input.sections[i]
            if existing.id <= section.id or existing.type not in [
                "FiberSection2d",
                "FiberSection3d",
                "FiberSection2dInt",
            ]:
                continue
            if existing.id not in builder.integrated_section_tags:
                section.fiber_patch_offset = min(
                    section.fiber_patch_offset, existing.fiber_patch_offset
                )
                section.fiber_layer_offset = min(
                    section.fiber_layer_offset, existing.fiber_layer_offset
                )
                existing.fiber_patch_offset += section.fiber_patch_count
                existing.fiber_layer_offset += section.fiber_layer_count
            if existing.fiber_count:
                section.fiber_offset = min(section.fiber_offset, existing.fiber_offset)
                existing.fiber_offset += section.fiber_count
        insert_section_pool(builder.input.fiber_patches, fibers.patches, section.fiber_patch_offset)
        insert_section_pool(builder.input.fiber_layers, fibers.layers, section.fiber_layer_offset)
        insert_section_pool(builder.input.fibers, fibers.fibers, section.fiber_offset)
        if integrated:
            section.fiber_patch_offset = 0
            section.fiber_layer_offset = 0
            builder.integrated_section_tags.add(section.id)
    elif section.type in [
        "LayeredShellSection",
        "LayeredMembraneSection",
        "ReinforcedConcreteLayeredMembraneSection",
    ]:
        section.shell_layer_offset = len(builder.input.shell_layers)
        section.shell_layer_count = len(shell_layers)
        for i in range(len(builder.input.sections)):
            ref existing = builder.input.sections[i]
            if existing.id > section.id and existing.type in [
                "LayeredShellSection",
                "LayeredMembraneSection",
                "ReinforcedConcreteLayeredMembraneSection",
            ]:
                section.shell_layer_offset = min(
                    section.shell_layer_offset, existing.shell_layer_offset
                )
                existing.shell_layer_offset += section.shell_layer_count
        insert_section_pool(builder.input.shell_layers, shell_layers, section.shell_layer_offset)
    var tag = section.id
    builder.input.sections.append(section^)
    var index = len(builder.input.sections) - 1
    while index > 0 and builder.input.sections[index - 1].id > tag:
        var previous = builder.input.sections[index - 1]
        builder.input.sections[index - 1] = builder.input.sections[index]
        builder.input.sections[index] = previous
        index -= 1


def add_aggregator_section(mut builder: CaseBuilder, var section: SectionInput) raises:
    for base in builder.input.sections:
        if base.id != section.base_section or base.type not in [
            "FiberSection3d",
            "ElasticSection3d",
        ]:
            continue
        if max(section.axial_material, section.flexural_material, section.moment_y_material) >= 0:
            break
        var has_shear = max(section.shear_y_material, section.shear_z_material) >= 0
        if (has_shear and base.type != "FiberSection3d") or (
            not has_shear and section.torsion_material < 0
        ):
            break
        # This clone keeps only elastic rigidities for its additions. Inspect
        # the ordered list before the named slots can hide a repeated response.
        for i in range(6):
            var tag = section.aggregator_materials[i]
            if tag < 0:
                break
            var elastic = False
            for material in builder.input.materials:
                if material.id == tag:
                    elastic = material.type == "Elastic" and (
                        not material.elastic_negative_modulus
                        or material.elastic_negative_modulus.value() == material.E
                    )
                    break
            if not elastic:
                raise Error("3D Aggregator with a fiber or elastic base requires elastic additions")
        var clone = base
        clone.id = section.id
        if section.torsion_material >= 0:
            var added = elastic_torsion(builder, section.torsion_material)
            var original = base.G * base.J
            if original > 0.0 and added > 0.0:
                clone.base_torsional_rigidity = original
                clone.added_torsional_rigidity = added
            clone.G = original + added
            clone.J = 1.0
        if section.shear_y_material >= 0:
            clone.shear_y_material = section.shear_y_material
        if section.shear_z_material >= 0:
            clone.shear_z_material = section.shear_z_material
        var fibers = FiberSectionState()
        for i in range(base.fiber_patch_offset, base.fiber_patch_offset + base.fiber_patch_count):
            fibers.patches.append(builder.input.fiber_patches[i])
        for i in range(base.fiber_layer_offset, base.fiber_layer_offset + base.fiber_layer_count):
            fibers.layers.append(builder.input.fiber_layers[i])
        for i in range(base.fiber_offset, base.fiber_offset + base.fiber_count):
            fibers.fibers.append(builder.input.fibers[i])
        add_section(builder, clone, fibers)
        return
    add_section(builder, section)


def add_integrated_fibers(
    mut builder: CaseBuilder, var section: SectionInput, integrated: List[IntegratedFiber]
) raises:
    section.type = "FiberSection3d" if builder.dimension == 3 else "FiberSection2d"
    var fibers = FiberSectionState()
    for item in integrated:
        var fiber = FiberInput()
        fiber.y = item.y
        fiber.z = item.z
        fiber.area = item.area
        fiber.material = item.material
        fibers.fibers.append(fiber)
    add_section(builder, section^, fibers, integrated=True)


def append_section_fibers(mut builder: CaseBuilder, tag: Int, fibers: FiberSectionState) raises:
    """Insert additions into the pools of an active, body-free fiber section."""
    var index = 0
    while index < len(builder.input.sections) and builder.input.sections[index].id != tag:
        index += 1
    require_builder(index < len(builder.input.sections))
    ref section = builder.input.sections[index]
    require_builder(section.type in ["FiberSection2d", "FiberSection3d", "FiberSection2dInt"])
    var added_fibers = len(fibers.fibers)
    if added_fibers != 0 and section.fiber_count == 0:
        section.fiber_offset = len(builder.input.fibers)
        for i in range(index + 1, len(builder.input.sections)):
            if builder.input.sections[i].fiber_count != 0:
                section.fiber_offset = builder.input.sections[i].fiber_offset
                break
    if added_fibers != 0:
        insert_section_pool(
            builder.input.fibers, fibers.fibers, section.fiber_offset + section.fiber_count
        )
    insert_section_pool(
        builder.input.fiber_patches,
        fibers.patches,
        section.fiber_patch_offset + section.fiber_patch_count,
    )
    insert_section_pool(
        builder.input.fiber_layers,
        fibers.layers,
        section.fiber_layer_offset + section.fiber_layer_count,
    )
    var added_patches = len(fibers.patches)
    var added_layers = len(fibers.layers)
    section.fiber_count += added_fibers
    section.fiber_patch_count += added_patches
    section.fiber_layer_count += added_layers
    for i in range(index + 1, len(builder.input.sections)):
        ref existing = builder.input.sections[i]
        if existing.fiber_count:
            existing.fiber_offset += added_fibers
        if (
            existing.type in ["FiberSection2d", "FiberSection3d", "FiberSection2dInt"]
            and existing.id not in builder.integrated_section_tags
        ):
            existing.fiber_patch_offset += added_patches
            existing.fiber_layer_offset += added_layers
    if tag in builder.elements_state.axial_section_materials:
        _ = builder.elements_state.axial_section_materials.pop(tag)
