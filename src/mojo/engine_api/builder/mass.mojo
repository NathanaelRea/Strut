from engine_api.case_builder import CaseBuilder
from solver.run_case.input_types import MassInput


def add_mass(mut builder: CaseBuilder, tag: Int, values: List[Float64]) raises:
    for i in range(len(values)):
        var key = (tag, i + 1)
        if key in builder.mass_indices:
            builder.input.masses[builder.mass_indices[key]].value = values[i]
        elif values[i] != 0.0:
            builder.mass_indices[key] = len(builder.input.masses)
            builder.input.masses.append(MassInput(tag, i + 1, values[i]))
