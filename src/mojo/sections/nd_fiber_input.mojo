from std.os import abort

from sections.fiber3d import collect_nd_fiber_geometry
from sections.fiber2d import FiberCell
from sections.nd_fiber import NDFiberBar, NDFiberCell, NDFiberSection
from materials.uniaxial.core import UniMaterialDef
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
    uniaxial_def_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
) -> NDFiberSection:
    var dimensions = 2 if sec.type == "FiberSection2d" else 3
    var bar_count = max(0, sec.nd_fiber_bar_count)
    var concrete = sec
    concrete.fiber_count -= bar_count
    var geometry = collect_nd_fiber_geometry(concrete, patches, layers, fibers, len(materials))
    if sec.shear_center:
        return asymmetric_fiber_section(
            sec, geometry[0], geometry[1], geometry[2], uniaxial_def_by_id, uniaxial_defs
        )
    var cells: List[NDFiberCell] = []
    for fiber in geometry[0]:
        ref material = materials[fiber.def_index]
        var base = material
        var plane_stress = dimensions == 2 and material.type == "BeamFiber2dPS"
        var wrapped = plane_stress or (
            material.type == "BeamFiber2d" if dimensions == 2 else material.type == "BeamFiber"
        )
        if wrapped:
            if material.base_material < 0 or material.base_material >= len(materials):
                abort("BeamFiber base material not found")
            base = materials[material.base_material]
        var wrapped_plane_stress = plane_stress and base.type == "PlaneStress"
        if wrapped_plane_stress:
            if base.base_material < 0 or base.base_material >= len(materials):
                abort("PlaneStress base material not found")
            base = materials[base.base_material]
        var y = fiber.y - geometry[1]
        var z = fiber.z - geometry[2]
        if material.concrete_mcft:
            if dimensions != 2:
                abort("ConcreteMcft requires a two-dimensional NDFiber section")
            cells.append(
                NDFiberCell(
                    y,
                    z,
                    fiber.area,
                    0.0,
                    0.0,
                    0.0,
                    None,
                    False,
                    False,
                    None,
                    material.concrete_mcft,
                )
            )
        elif material.type == "J2BeamFiber":
            if not material.j2_fiber or material.j2_fiber.value().order != dimensions:
                abort("J2BeamFiber requires a dimension-matched NDFiber section")
            cells.append(
                NDFiberCell(
                    y, z, fiber.area, 0.0, 0.0, 0.0, None, False, False, material.j2_fiber, None
                )
            )
        elif base.type == "ElasticIsotropic":
            var shear = base.E / (2.0 * (1.0 + base.nu))
            cells.append(
                NDFiberCell(y, z, fiber.area, base.E, shear, shear, None, False, False, None, None)
            )
        elif (
            wrapped
            and base.type == "ElasticOrthotropic"
            and (not plane_stress or wrapped_plane_stress)
        ):
            cells.append(
                NDFiberCell(
                    y,
                    z,
                    fiber.area,
                    base.orthotropic[0],
                    base.orthotropic[6],
                    base.orthotropic[8],
                    None,
                    False,
                    False,
                    None,
                    None,
                )
            )
        elif wrapped and base.j2:
            cells.append(
                NDFiberCell(
                    y,
                    z,
                    fiber.area,
                    0.0,
                    0.0,
                    0.0,
                    base.j2,
                    plane_stress,
                    wrapped_plane_stress,
                    None,
                    None,
                )
            )
        else:
            abort(
                "NDFiber requires ElasticIsotropic or a dimension-matched BeamFiber over"
                " J2Plasticity or ElasticOrthotropic"
            )
    var bars = List[NDFiberBar](capacity=bar_count)
    var first = sec.fiber_offset + concrete.fiber_count
    var end = first + bar_count
    var bar_area = 0.0
    var bar_moment = 0.0
    for i in range(first, end):
        ref fiber = fibers[i]
        bar_area += fiber.area
        bar_moment += fiber.area * fiber.y
    for i in range(first, end):
        ref fiber = fibers[i]
        if (
            fiber.material < 0
            or fiber.material >= len(uniaxial_def_by_id)
            or uniaxial_def_by_id[fiber.material] < 0
        ):
            abort("RCTBeamSection2d requires uniaxial reinforcement material")
        var section_y = fiber.y - bar_moment / bar_area
        bars.append(
            NDFiberBar(section_y, fiber.area, uniaxial_defs[uniaxial_def_by_id[fiber.material]])
        )
    return NDFiberSection(
        dimensions,
        sec.nd_fiber_alpha,
        cells^,
        bars^,
        sec.nd_fiber_bar_count >= 0,
        sec.nd_fiber_warping,
    )


def asymmetric_fiber_section(
    sec: SectionInput,
    geometry: List[FiberCell],
    y_bar: Float64,
    z_bar: Float64,
    uniaxial_def_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
) -> NDFiberSection:
    var points = List[NDFiberBar]()
    var center = sec.shear_center.value()
    for fiber in geometry:
        var y = fiber.y - y_bar
        var z = fiber.z - z_bar
        var dy = y - center[0]
        var dz = z - center[1]
        var index = uniaxial_def_by_id[fiber.def_index]
        if index < 0:
            abort("FiberAsym requires a uniaxial material")
        points.append(NDFiberBar(y, fiber.area, uniaxial_defs[index], z, dy * dy + dz * dz))
    return NDFiberSection(3, 1.0, [], points^, False, False, sec.G * sec.J)
