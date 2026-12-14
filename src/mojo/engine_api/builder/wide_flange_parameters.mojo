"""Parameters owned by a wide-flange beam's fiber and integration copies."""

from std.math import isfinite
from engine_api.case_builder import CaseBuilder, require_builder
from engine_api.builder.sections import add_integrated_fibers
from engine_api.builder.materials import add_material
from engine_api.builder.beam_integration import hinge_quadrature


def _dimension_index(name: String) -> Int:
    if name in ["d", "db"]:
        return 0
    if name == "tw":
        return 1
    if name in ["bf", "b"]:
        return 2
    if name == "tf":
        return 3
    return -1


def _hardening_property(name: String) -> Int:
    if name == "E":
        return 0
    if name in ["fy", "Fy", "sigmaY"]:
        return 1
    if name in ["Hiso", "H_iso"]:
        return 2
    if name in ["Hkin", "H_kin"]:
        return 3
    return -1


def _section_index(builder: CaseBuilder, tag: Int) raises -> Int:
    for i in range(len(builder.input.sections)):
        if builder.input.sections[i].id == tag:
            return i
    raise Error("wide-flange section not found")


def _material_index(builder: CaseBuilder, tag: Int) raises -> Int:
    for i in range(len(builder.input.materials)):
        if builder.input.materials[i].id == tag:
            return i
    raise Error("wide-flange material not found")


def bind_wide_flange_parameter(
    mut builder: CaseBuilder, element: Int, name: String
) raises -> Optional[Float64]:
    var dimension = _dimension_index(name)
    var property = _hardening_property(name)
    var hinge_parameter = name in ["lpI", "lpJ", "lp"]
    if hinge_parameter and element not in builder.elements_state.inline_hinge_integrations:
        return None
    if dimension < 0 and not hinge_parameter and property < 0:
        return None
    for index in range(len(builder.input.elements)):
        ref beam = builder.input.elements[index]
        if beam.id != element or beam.type not in [
            "forceBeamColumn2d",
            "dispBeamColumn2d",
            "dispBeamColumnNL2d",
        ]:
            continue
        var section = builder.input.sections[_section_index(builder, beam.section)].copy()
        if not section.wide_flange or section.nd_fiber or section.mixed_point_count != 0:
            return None
        var profile = section.wide_flange.value()
        var material = builder.input.materials[_material_index(builder, profile.material)].copy()
        var current: Float64
        var steel01 = (
            beam.type == "forceBeamColumn2d"
            and material.type == "Steel01"
            and not material.direct_uniaxial_def.steel01_isotropic()
            and not hinge_parameter
            and property < 2
        )
        if material.type != "Hardening" and not steel01:
            return None
        if dimension >= 0:
            current = profile.dimensions[dimension]
        elif hinge_parameter:
            ref hinge = builder.elements_state.inline_hinge_integrations[element]
            current = hinge.right if name == "lpJ" else hinge.left
        elif name == "E":
            current = (
                material.direct_uniaxial_def.p1 if steel01 else material.direct_uniaxial_def.p0
            )
        elif property == 1:
            current = (
                material.direct_uniaxial_def.p0 if steel01 else material.direct_uniaxial_def.p1
            )
        elif property == 2:
            current = material.direct_uniaxial_def.p2
        else:
            current = material.direct_uniaxial_def.p3
        if element in builder.elements_state.local_wide_flange_elements:
            return current
        for tag in builder.materials_state.material_tags:
            material.id = max(material.id, tag)
        material.id += 1
        profile.material = material.id
        for existing in builder.input.sections:
            section.id = max(section.id, existing.id)
        section.id += 1
        var section_tag = section.id
        section.wide_flange = profile
        add_material(builder, material)
        add_integrated_fibers(builder, section^, profile.fibers())
        builder.input.elements[index].section = section_tag
        builder.elements_state.local_wide_flange_elements.add(element)
        return current
    return None


def update_wide_flange_parameter(
    mut builder: CaseBuilder, element: Int, name: String, value: Float64
) raises:
    require_builder(
        isfinite(value) and element in builder.elements_state.local_wide_flange_elements
    )
    for index in range(len(builder.input.elements)):
        if builder.input.elements[index].id != element:
            continue
        var section_index = _section_index(builder, builder.input.elements[index].section)
        var profile = builder.input.sections[section_index].wide_flange.value()
        ref material = builder.input.materials[_material_index(builder, profile.material)]
        if material.type == "Steel01":
            if name == "E":
                require_builder(value > 0.0)
                material.E = value
                material.direct_uniaxial_def.p1 = value
            elif _hardening_property(name) == 1:
                material.direct_uniaxial_def.p0 = value
            elif name == "b":
                material.direct_uniaxial_def.p2 = value
        var dimension = _dimension_index(name)
        if dimension >= 0:
            profile.dimensions[dimension] = value
            var d = profile.dimensions
            require_builder(d[0] >= 2.0 * d[3] and d[1] > 0.0 and d[2] > 0.0 and d[3] > 0.0)
            var fibers = profile.fibers()
            ref section = builder.input.sections[section_index]
            require_builder(section.fiber_count == len(fibers))
            section.wide_flange = profile
            for i in range(len(fibers)):
                ref fiber = builder.input.fibers[section.fiber_offset + i]
                fiber.y = fibers[i].y
                fiber.z = fibers[i].z
                fiber.area = fibers[i].area
        elif name in ["lpI", "lpJ", "lp"]:
            require_builder(value >= 0.0)
            ref hinge = builder.elements_state.inline_hinge_integrations[element]
            if name != "lpJ":
                hinge.left = value
            if name != "lpI":
                hinge.right = value
        elif material.type == "Hardening":
            if name == "E":
                require_builder(value > 0.0)
                material.E = value
                material.direct_uniaxial_def.p0 = value
            elif _hardening_property(name) == 1:
                material.direct_uniaxial_def.p1 = value
            elif _hardening_property(name) == 2:
                material.direct_uniaxial_def.p2 = value
            else:
                material.direct_uniaxial_def.p3 = value
        builder.elements_state.wide_flange_pending = True
        return
    raise Error("wide-flange beam not found")


def refresh_inline_hinge_integrations(mut builder: CaseBuilder) raises:
    builder.elements_state.wide_flange_pending = False
    if len(builder.elements_state.inline_hinge_integrations) == 0:
        return
    for i in range(len(builder.input.elements)):
        ref beam = builder.input.elements[i]
        if beam.id in builder.elements_state.inline_hinge_integrations:
            ref hinge = builder.elements_state.inline_hinge_integrations[beam.id]
            var quadrature = hinge_quadrature(builder, beam, hinge)
            builder.input.sections[
                _section_index(builder, beam.section)
            ].mixed_quadrature = quadrature
