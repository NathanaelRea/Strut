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
            if element.id in ids and element.type == "BeamContact2D":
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
