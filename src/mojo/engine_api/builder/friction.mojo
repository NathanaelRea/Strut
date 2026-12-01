from elements.friction_model import FrictionModel, FrictionModelTag
from engine_api.case_builder import CaseBuilder, require_builder


def add_friction_model(mut self: CaseBuilder, tag: Int, var model: FrictionModel) raises:
    require_builder(tag not in self.elements_state.friction_models)
    ref p = model.parameters
    if model.kind == FrictionModelTag.VelDepMultiLinear:
        var count = len(model.velocities)
        require_builder(2 <= count <= 64 and count == len(model.coefficients))
        for i in range(count):
            require_builder(model.velocities[i] >= 0.0 and model.coefficients[i] >= 0.0)
            require_builder(i == 0 or model.velocities[i] > model.velocities[i - 1])
    else:
        require_builder(p[0] > 0.0)
        if model.kind == FrictionModelTag.VelDependent:
            require_builder(p[1] > 0.0 and p[2] >= 0.0)
        elif model.kind == FrictionModelTag.VelPressureDep:
            require_builder(p[1] > 0.0 and p[2] > 0.0 and p[5] >= 0.0)
        elif model.kind == FrictionModelTag.VelNormalFrcDep:
            require_builder(p[2] > 0.0 and p[1] <= 1.0 and p[3] <= 1.0)
    self.elements_state.friction_models[tag] = model^


def use_friction_model(self: CaseBuilder, tag: Int) raises -> FrictionModel:
    if tag not in self.elements_state.friction_models:
        raise Error("frictionModel " + String(tag) + " not found")
    return self.elements_state.friction_models[tag].copy()
