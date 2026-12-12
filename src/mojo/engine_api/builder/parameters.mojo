from engine_api.builder.wide_flange_parameters import (
    bind_wide_flange_parameter,
    update_wide_flange_parameter,
)
from std.os import abort
from solver.run_case.analysis.beam_sensitivity import beam_sensitivity_section_value
from .materials import add_material
from .nd_materials import material_has_persistent_stage, update_nd_material_stage
from std.math import isfinite
from engine_api.case_builder import CaseBuilder
from solver.run_case.input_types import (
    MaterialStageInput,
    PermeabilityUpdate,
    ElementParameterUpdate,
)


def update_material_stage(mut self: CaseBuilder, tag: Int, stage: Int) raises:
    if update_nd_material_stage(self, tag, stage):
        return
    for material in self.input.materials:
        if material.id != tag:
            continue
        if not material_has_persistent_stage(material.type):
            raise Error("unsupported material for updateMaterialStage")
        for i in range(len(self.analysis_state.material_stages)):
            if self.analysis_state.material_stages[i].material == tag:
                self.analysis_state.material_stages[i].stage = stage
                return
        self.analysis_state.material_stages.append(MaterialStageInput(tag, stage))
        return


def uniaxial_j2_parameter(name: String) -> Bool:
    return name in ["E", "fy", "sigmaY", "Hkin", "H_kin", "Hiso", "H_iso"]


def _uniaxial_j2_element(builder: CaseBuilder, element: Int) raises -> Tuple[Int, Int]:
    for i in range(len(builder.input.elements)):
        ref entry = builder.input.elements[i]
        if entry.id == element and entry.type in ["truss", "corotTruss"]:
            for j in range(len(builder.input.materials)):
                ref material = builder.input.materials[j]
                if material.id == entry.material and material.type == "UniaxialJ2Plasticity":
                    return (i, j)
            break
    raise Error("uniaxial J2 parameter requires a truss with direct UniaxialJ2Plasticity material")


def define_uniaxial_j2_parameter(
    mut builder: CaseBuilder, tag: Int, element: Int, name: String
) raises:
    if tag in builder.analysis_state.permeability_parameters:
        raise Error("unsupported duplicate element parameter " + String(tag))
    _ = _uniaxial_j2_element(builder, element)
    builder.analysis_state.permeability_parameters[tag] = (element, "j2." + name)


def set_uniaxial_j2_parameter(
    mut builder: CaseBuilder, element: Int, name: String, value: Float64
) raises:
    if builder.analysis_state.steps != 0:
        raise Error("uniaxial J2 parameter updates are supported before the first analysis step")
    if not isfinite(value):
        raise Error("unsupported nonfinite uniaxial J2 parameter")
    var (element_index, material_index) = _uniaxial_j2_element(builder, element)
    var material = builder.input.materials[material_index].copy()
    if name == "E":
        material.direct_uniaxial_def.p0 = value
    elif name in ["fy", "sigmaY"]:
        material.direct_uniaxial_def.p1 = value
    elif name in ["Hkin", "H_kin"]:
        material.direct_uniaxial_def.p2 = value
    else:
        material.direct_uniaxial_def.p3 = value
    if material.id in builder.materials_state.generated_uniaxial_j2:
        builder.input.materials[material_index] = material
        return
    # Only this element's material copy receives the parameter update.
    var tag = 0
    for existing in builder.materials_state.material_tags:
        tag = max(tag, existing)
    tag += 1
    material.id = tag
    add_material(builder, material)
    builder.input.elements[element_index].material = tag
    builder.materials_state.generated_uniaxial_j2.add(tag)


def add_solid_parameter_target(mut self: CaseBuilder, tag: Int, element: Int, name: String):
    if tag not in self.analysis_state.solid_parameters:
        self.analysis_state.solid_parameters[tag] = []
    try:
        ref targets = self.analysis_state.solid_parameters[tag]
        for target, property in targets:
            if target == element and property == name:
                return
        targets.append((element, name))
    except:
        abort("solid parameter target was not created")


def define_sensitivity_beam_parameter(
    mut self: CaseBuilder,
    tag: Int,
    element: Int,
    name: String,
    section_tag: Optional[Int] = None,
) raises -> Bool:
    if not section_tag:
        var flange = bind_wide_flange_parameter(self, element, name)
        if flange:
            add_solid_parameter_target(self, tag, element, "wideFlange." + name)
            self.analysis_state.parameter_values[tag] = flange.value()
            return True
    for i in range(len(self.input.elements)):
        ref entry = self.input.elements[i]
        if entry.id != element:
            continue
        var elastic_force_beam = entry.type == "forceBeamColumn2d" and not section_tag
        if entry.sensitivity_beam_section < 0 and (
            not elastic_force_beam
            and (entry.type != "dispBeamColumn2d" or entry.axial_equilibrium or section_tag)
        ):
            continue
        if name == "rho" and not section_tag:
            var rho = entry.rho
            add_solid_parameter_target(self, tag, element, "beam.rho")
            self.analysis_state.parameter_values[tag] = rho
            return True
        # A nonmatching section tag registers a parameter without any components.
        if section_tag and section_tag.value() != entry.sensitivity_beam_section:
            if tag not in self.analysis_state.parameter_values:
                self.analysis_state.parameter_values[tag] = 0.0
            return True
        if entry.type == "dispBeamColumn2d" or elastic_force_beam:
            if name not in ["E", "A", "I"]:
                return False
        elif name not in ["E", "A", "Iz", "Iy", "G", "J"]:
            return False
        for section in self.input.sections:
            if section.id == entry.section and section.type in [
                "ElasticSection2d",
                "ElasticSection3d",
            ]:
                if elastic_force_beam:
                    for stored_tag in entry.beam_section_tags:
                        if stored_tag != section.id:
                            return False
                    entry.sensitivity_beam_section = section.id
                add_solid_parameter_target(self, tag, element, "beam." + name)
                self.analysis_state.parameter_values[tag] = beam_sensitivity_section_value(
                    section, name
                )
                return True
        return False
    return False


def define_sensitivity_solid_parameter(
    mut self: CaseBuilder, tag: Int, element: Int, name: String, tagged_material: Bool
) -> Bool:
    for entry in self.input.elements:
        if entry.id != element or entry.type not in [
            "quadWithSensitivity",
            "bbarBrickWithSensitivity",
        ]:
            continue
        if not tagged_material:
            if name == "pressure" and entry.type == "quadWithSensitivity":
                add_solid_parameter_target(self, tag, element, "pressure")
                self.analysis_state.parameter_values[tag] = 0.0
                return True
            return False
        if name in ["E", "nu", "v", "rho"]:
            for material in self.input.materials:
                if material.id == entry.material and material.type == "ElasticIsotropic":
                    var property = "nu" if name == "v" else name.copy()
                    var value = (
                        material.E if property
                        == "E" else material.nu if property
                        == "nu" else material.rho
                    )
                    add_solid_parameter_target(self, tag, element, property)
                    self.analysis_state.parameter_values[tag] = value
                    return True
        return False
    return False


def define_permeability_parameter(
    mut self: CaseBuilder, tag: Int, element: Int, name: String
) raises:
    if tag in self.analysis_state.permeability_parameters:
        raise Error("unsupported duplicate element parameter " + String(tag))
    for entry in self.input.elements:
        if entry.id != element:
            continue
        var axis = name
        if (entry.type == "bbarQuadUP" and name in ["pressure", "rho"]) or (
            entry.type == "LysmerTriangle" and name in ["stage", "rho", "Vp", "Vs"]
        ):
            pass
        elif entry.rocking and name in ["kr", "kappa", "xi"]:
            pass
        elif entry.type == "SSPquadUP" and name in [
            "pressureLowerSide",
            "pressureRightSide",
            "pressureUpperSide",
            "pressureLeftSide",
            "b1",
            "b2",
        ]:
            pass
        elif entry.type == "brickUP" and name in ["xPerm", "yPerm", "zPerm"]:
            # OpenSees registers zPerm with the same parameter ID as yPerm.
            axis = "x" if name == "xPerm" else "y"
        elif name in ["hPerm", "vPerm"] and entry.type in [
            "quadUP",
            "SSPquadUP",
            "9_4_QuadUP",
            "bbarQuadUP",
            "brickUP",
            "bbarBrickUP",
            "20_8_BrickUP",
        ]:
            if name == "hPerm":
                axis = "x"
            else:
                axis = "yz" if entry.type in ["brickUP", "bbarBrickUP", "20_8_BrickUP"] else "y"
        else:
            break
        if entry.lysmer_triangle:
            ref props = entry.lysmer_triangle.value()
            if name == "stage":
                self.analysis_state.parameter_values[tag] = Float64(props.stage)
            elif name == "rho":
                self.analysis_state.parameter_values[tag] = props.density
            elif name == "Vp":
                self.analysis_state.parameter_values[tag] = props.vp
            elif name == "Vs":
                self.analysis_state.parameter_values[tag] = props.vs
        self.analysis_state.permeability_parameters[tag] = (element, axis)
        return
    raise Error("unsupported permeability parameter on element " + String(element))


def set_permeability(mut self: CaseBuilder, element: Int, axis: String, value: Float64) raises:
    if not isfinite(value) or value < 0.0:
        raise Error("unsupported permeability value")
    for i in range(len(self.analysis_state.permeability_updates)):
        ref update = self.analysis_state.permeability_updates[i]
        if update.element == element and update.axis == axis:
            update.value = value
            return
    self.analysis_state.permeability_updates.append(PermeabilityUpdate(element, axis, value))


def update_element_parameter(mut self: CaseBuilder, tag: Int, value: Float64) raises:
    if tag not in self.analysis_state.permeability_parameters:
        raise Error("unsupported permeability parameter tag " + String(tag))
    var (element, axis) = self.analysis_state.permeability_parameters[tag]
    update_element_parameter_target(self, element, axis, value)


def update_element_parameter_target(
    mut self: CaseBuilder, element: Int, axis: String, value: Float64
) raises:
    if axis.startswith("wideFlange."):
        update_wide_flange_parameter(self, element, String(axis[byte=11:]), value)
        return
    if axis in ["kr", "kappa", "xi"]:
        self.analysis_state.rocking_updates.append(ElementParameterUpdate(element, axis, value))
        return
    if axis == "sensitivityBeam.rho":
        if self.analysis_state.steps != 0:
            raise Error("beam sensitivity density can be updated before analysis")
        for i in range(len(self.input.elements)):
            if self.input.elements[i].id == element:
                self.input.elements[i].rho = value
                return
    if axis.startswith("j2."):
        set_uniaxial_j2_parameter(self, element, String(axis[byte=3:]), value)
        return
    if axis in ["stage", "rho", "Vp", "Vs"]:
        for entry in self.input.elements:
            if entry.id == element and entry.type == "LysmerTriangle":
                if not isfinite(value):
                    raise Error("unsupported nonfinite LysmerTriangle parameter")
                for i in range(len(self.analysis_state.lysmer_updates)):
                    ref update = self.analysis_state.lysmer_updates[i]
                    if update.element == element and update.parameter == axis:
                        update.value = value
                        return
                self.analysis_state.lysmer_updates.append(
                    ElementParameterUpdate(element, axis, value)
                )
                return
    if axis not in ["x", "y", "z", "yz"]:
        if not isfinite(value):
            raise Error("unsupported nonfinite quadrilateral parameter")
        for i in range(len(self.analysis_state.quad_up_parameter_updates)):
            ref update = self.analysis_state.quad_up_parameter_updates[i]
            if update.element == element and update.parameter == axis:
                update.value = value
                return
        self.analysis_state.quad_up_parameter_updates.append(
            ElementParameterUpdate(element, axis, value)
        )
    else:
        set_permeability(self, element, axis, value)


def set_element_parameter(
    mut self: CaseBuilder, ids: List[Int], name: String, value: Float64
) raises:
    if name in ["kr", "kappa", "xi"]:
        for element in self.input.elements:
            if element.id in ids and element.rocking:
                self.analysis_state.rocking_updates.append(
                    ElementParameterUpdate(element.id, name, value)
                )
        return
    if name in ["stage", "G", "v", "rho"]:
        if not isfinite(value):
            raise Error("unsupported nonfinite absorbing boundary parameter")
        var updated = 0
        for element in self.input.elements:
            if element.id in ids and element.type in [
                "ASDAbsorbingBoundary2D",
                "ASDAbsorbingBoundary3D",
            ]:
                self.analysis_state.asd_boundary_updates.append(
                    ElementParameterUpdate(element.id, name, value)
                )
                updated += 1
        if updated != len(ids) or updated == 0:
            raise Error("unsupported absorbing boundary parameter element selection")
        return
    if name == "friction":
        for element in self.input.elements:
            if element.id in ids and element.type in [
                "SimpleContact2D",
                "SimpleContact3D",
                "BeamContact2D",
                "BeamContact2Dp",
            ]:
                if not isfinite(value):
                    raise Error("unsupported nonfinite friction parameter")
                self.analysis_state.pending_contact_friction = Int(value) == 1
                break
        return
    if len(ids) == 0:
        raise Error("unsupported empty permeability element selection")
    var bricks: List[Int] = []
    for element in self.input.elements:
        if element.type == "SSPbrickUP":
            bricks.append(element.id)
    var axis = String(name[byte=0:1])
    for id in ids:
        if id not in bricks:
            raise Error("unsupported permeability update outside SSPbrickUP")
    for id in ids:
        set_permeability(self, id, axis, value)
