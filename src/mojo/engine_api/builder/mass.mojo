from engine_api.case_builder import CaseBuilder, require_builder
from solver.run_case.input_types import MassInput


def add_mass(mut builder: CaseBuilder, tag: Int, values: List[Float64]) raises:
    require_builder(builder.analysis_state.steps == 0)
    for i in range(len(values)):
        if values[i] != 0.0:
            builder.input.masses.append(MassInput(tag, i + 1, values[i]))
