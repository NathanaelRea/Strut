from std.math import isfinite
from engine_api.case_builder import CaseBuilder
from solver.run_case.input_types import MaterialStageInput, PermeabilityUpdate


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


def define_permeability_parameter(
    mut self: CaseBuilder, tag: Int, element: Int, axis: String
) raises:
    if tag in self.analysis_state.permeability_parameters:
        raise Error("unsupported duplicate permeability parameter " + String(tag))
    for entry in self.input.elements:
        if entry.id == element and entry.type in ["quadUP", "9_4_QuadUP"]:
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


def update_permeability_parameter(mut self: CaseBuilder, tag: Int, value: Float64) raises:
    if tag not in self.analysis_state.permeability_parameters:
        raise Error("unsupported permeability parameter tag " + String(tag))
    var (element, axis) = self.analysis_state.permeability_parameters[tag]
    set_permeability(self, element, axis, value)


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
