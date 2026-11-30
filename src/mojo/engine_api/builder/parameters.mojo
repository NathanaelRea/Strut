from std.math import isfinite
from engine_api.case_builder import CaseBuilder
from solver.run_case.input_types import (
    ElementParameterUpdate,
    MaterialStageInput,
    PermeabilityUpdate,
    SoilParameterUpdate,
)


def update_material_stage(mut self: CaseBuilder, tag: Int, stage: Int) raises:
    for material in self.input.materials:
        if material.id != tag:
            continue
        if material.type not in [
            "PressureIndependMultiYield",
            "PressureDependMultiYield",
            "PressureDependMultiYield02",
            "InitialStateAnalysisWrapper",
        ]:
            raise Error("unsupported material for updateMaterialStage")
        for i in range(len(self.analysis_state.material_stages)):
            if self.analysis_state.material_stages[i].material == tag:
                self.analysis_state.material_stages[i].stage = stage
                return
        self.analysis_state.material_stages.append(MaterialStageInput(tag, stage))
        return


def define_element_parameter(mut self: CaseBuilder, tag: Int, element: Int, name: String) raises:
    if tag in self.analysis_state.permeability_parameters:
        raise Error("unsupported duplicate element parameter " + String(tag))
    for entry in self.input.elements:
        if entry.id != element:
            continue
        if name in ["hPerm", "vPerm"] and entry.type in [
            "quadUP",
            "9_4_QuadUP",
            "SSPquadUP",
            "brickUP",
            "bbarBrickUP",
            "20_8_BrickUP",
            "bbarQuadUP",
        ]:
            var axis = String("x") if name == "hPerm" else String("y")
            if name == "vPerm" and entry.type in ["brickUP", "bbarBrickUP", "20_8_BrickUP"]:
                axis = "yz"
            self.analysis_state.permeability_parameters[tag] = (element, axis)
            return
        if (
            entry.type == "SSPquadUP"
            and name
            in [
                "pressureLowerSide",
                "pressureRightSide",
                "pressureUpperSide",
                "pressureLeftSide",
                "b1",
                "b2",
            ]
            or entry.type == "bbarQuadUP"
            and name in ["rho", "pressure"]
        ):
            self.analysis_state.permeability_parameters[tag] = (element, name)
            return
        if entry.type == "brickUP" and name in ["xPerm", "yPerm", "zPerm"]:
            var axis = String("x") if name == "xPerm" else String("y")
            self.analysis_state.permeability_parameters[tag] = (element, axis)
            return
        break
    raise Error("unsupported parameter " + name + " on element " + String(element))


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
        raise Error("unsupported element parameter tag " + String(tag))
    var (element, name) = self.analysis_state.permeability_parameters[tag]
    if name in ["x", "y", "z", "yz"]:
        set_permeability(self, element, name, value)
        return
    if not isfinite(value):
        raise Error("unsupported nonfinite u-p element parameter")
    for i in range(len(self.analysis_state.quad_up_parameter_updates)):
        ref update = self.analysis_state.quad_up_parameter_updates[i]
        if update.element == element and update.parameter == name:
            update.value = value
            return
    self.analysis_state.quad_up_parameter_updates.append(
        ElementParameterUpdate(element, name, value)
    )


def set_soil_elastic_parameter(
    mut self: CaseBuilder, ids: List[Int], point: Int, name: String, value: Float64
):
    for element in self.input.elements:
        if element.id not in ids:
            continue
        var points = 0
        if element.type in ["quad", "fourNodeQuad", "quadUP"]:
            points = 4
        elif element.type == "9_4_QuadUP":
            points = 9
        elif element.type == "stdBrick":
            points = 8
        elif element.type in ["SSPbrickUP", "SSPquad"] and point == 0:
            points = 1
        if points == 0 or point < 0 or point > points:
            continue
        for material in self.input.materials:
            if material.id == element.material and (
                (material.type == "MultiYieldSurfaceClay" and name in ["G", "K", "cohesion"])
                or (
                    material.type == "PressureDependentElastic3D"
                    and name in ["E", "nu", "v", "rho"]
                )
            ):
                self.analysis_state.soil_parameter_updates.append(
                    SoilParameterUpdate(element.id, point, name, value)
                )
                break


def set_element_parameter(
    mut self: CaseBuilder, ids: List[Int], name: String, value: Float64
) raises:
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
