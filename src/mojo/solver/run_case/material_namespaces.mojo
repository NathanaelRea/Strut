from std.collections import Set
from tag_types import ElementTypeTag
from elements.continuum import continuum_nodes
from .input_types import CaseInput, ElementInput, MaterialInput


def _uses_nd_material(element: ElementInput) -> Bool:
    return (
        (
            continuum_nodes(element.type) > 0
            and element.type not in ["Quad4FiberOverlay", "Brick8FiberOverlay", "KikuchiBearing"]
        )
        or element.type_tag
        in [
            ElementTypeTag.FourNodeQuad,
            ElementTypeTag.Tri31,
            ElementTypeTag.QuadUP,
            ElementTypeTag.SSPBrickUP,
            ElementTypeTag.BeamContact2D,
            ElementTypeTag.BeamContact3D,
            ElementTypeTag.SimpleContact2D,
            ElementTypeTag.SimpleContact3D,
        ]
        or element.type
        in [
            "zeroLengthND",
            "AV3D4",
            "AC3D8",
            "brickWithSensitivity",
        ]
    )


def lower_material_definitions(mut materials: List[MaterialInput]) -> Dict[Int, Int]:
    # Keep the user-facing CaseBuilder tags intact. The solver consumes one
    # unique material ID space, so only colliding nD tags need an internal ID.
    var uniaxial = Set[Int]()
    var occupied = Set[Int]()
    for material in materials:
        occupied.add(material.id)
        if not material.nd_material:
            uniaxial.add(material.id)
    var nd_alias = Dict[Int, Int]()
    var available = 0
    for i in range(len(materials)):
        ref material = materials[i]
        if material.nd_material and material.id in uniaxial:
            while available in occupied:
                available += 1
            nd_alias[material.id] = available
            material.id = available
            occupied.add(available)
    if not len(nd_alias):
        return nd_alias^
    for i in range(len(materials)):
        ref material = materials[i]
        if (
            material.nd_material
            and material.type
            not in [
                "PlateRebar",
                "PlateRebarThermal",
                "PlaneStressRebarMaterial",
            ]
        ) or material.type == "Continuum":
            material.base_material = nd_alias.get(material.base_material, material.base_material)
        if not material.nd_material:
            continue
        if material.composite_3d:
            ref composite = material.composite_3d.value()
            for j in range(len(composite.materials)):
                composite.materials[j] = nd_alias.get(
                    composite.materials[j], composite.materials[j]
                )
        for j in range(len(material.plane_stress_layers)):
            ref layer = material.plane_stress_layers[j]
            layer.material = nd_alias.get(layer.material, layer.material)
    return nd_alias^


def lower_material_namespaces(mut input: CaseInput) -> Dict[Int, Int]:
    var nd_alias = lower_material_definitions(input.materials)
    if not len(nd_alias):
        return nd_alias^
    for i in range(len(input.elements)):
        ref element = input.elements[i]
        if _uses_nd_material(element):
            element.material = nd_alias.get(element.material, element.material)
        if element.type_tag in [ElementTypeTag.SFIMVLEM, ElementTypeTag.SFIMVLEM3D]:
            for j in range(len(element.wall.fibers)):
                ref panel = element.wall.fibers[j]
                panel.concrete = nd_alias.get(panel.concrete, panel.concrete)
    for i in range(len(input.shell_layers)):
        ref layer = input.shell_layers[i]
        layer.material = nd_alias.get(layer.material, layer.material)
    for i in range(len(input.sections)):
        ref section = input.sections[i]
        section.plate_fiber_material = nd_alias.get(
            section.plate_fiber_material, section.plate_fiber_material
        )
        if section.nd_fiber:
            var offset = section.fiber_patch_offset
            for j in range(offset, offset + section.fiber_patch_count):
                ref patch = input.fiber_patches[j]
                patch.material = nd_alias.get(patch.material, patch.material)
            offset = section.fiber_layer_offset
            for j in range(offset, offset + section.fiber_layer_count):
                ref layer = input.fiber_layers[j]
                layer.material = nd_alias.get(layer.material, layer.material)
            offset = section.fiber_offset
            for j in range(
                offset + max(section.nd_fiber_bar_count, 0), offset + section.fiber_count
            ):
                ref fiber = input.fibers[j]
                fiber.material = nd_alias.get(fiber.material, fiber.material)
    for i in range(len(input.stages)):
        ref stage = input.stages[i]
        for j in range(len(stage.nd_material_parameters)):
            ref update = stage.nd_material_parameters[j]
            update.material = nd_alias.get(update.material, update.material)
        for j in range(len(stage.material_stages)):
            ref update = stage.material_stages[j]
            update.material = nd_alias.get(update.material, update.material)
    return nd_alias^
