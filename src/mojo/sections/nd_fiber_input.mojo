from std.os import abort

from sections.fiber3d import collect_nd_fiber_geometry
from sections.nd_fiber import NDFiberCell, NDFiberSection
from solver.run_case.input_types import (
    FiberInput,
    FiberLayerInput,
    FiberPatchInput,
    MaterialInput,
    SectionInput,
)


def nd_fiber_from_input(
    sec: SectionInput,
    patches: List[FiberPatchInput],
    layers: List[FiberLayerInput],
    fibers: List[FiberInput],
    materials: List[MaterialInput],
) -> NDFiberSection:
    var dimensions = 2 if sec.type == "FiberSection2d" else 3
    var geometry = collect_nd_fiber_geometry(sec, patches, layers, fibers, len(materials))
    var cells: List[NDFiberCell] = []
    for fiber in geometry[0]:
        ref material = materials[fiber.def_index]
        var base = material
        var wrapped = (
            material.type == "BeamFiber2d" if dimensions == 2 else material.type == "BeamFiber"
        )
        if wrapped:
            if material.base_material < 0 or material.base_material >= len(materials):
                abort("BeamFiber base material not found")
            base = materials[material.base_material]
        var y = fiber.y - geometry[1]
        var z = fiber.z - geometry[2]
        if base.type == "ElasticIsotropic":
            var shear = base.E / (2.0 * (1.0 + base.nu))
            cells.append(NDFiberCell(y, z, fiber.area, base.E, shear, shear, None))
        elif wrapped and base.type == "ElasticOrthotropic":
            cells.append(
                NDFiberCell(
                    y,
                    z,
                    fiber.area,
                    base.orthotropic[0],
                    base.orthotropic[6],
                    base.orthotropic[8],
                    None,
                )
            )
        elif wrapped and base.j2:
            cells.append(NDFiberCell(y, z, fiber.area, 0.0, 0.0, 0.0, base.j2))
        else:
            abort(
                "NDFiber requires ElasticIsotropic or a dimension-matched BeamFiber over"
                " J2Plasticity or ElasticOrthotropic"
            )
    return NDFiberSection(dimensions, sec.nd_fiber_alpha, cells^)
