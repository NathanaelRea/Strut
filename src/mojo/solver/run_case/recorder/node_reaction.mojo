from solver.assembly.context import AssemblyState, lagrange_constraint_force
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.input_types import RayleighInput
from .element_dynamic_force import (
    _rayleigh_coefficients,
    dynamic_element_force,
    dynamic_force_supported,
)


@always_inline
def resisting_reaction(
    model: AnalysisModel,
    state: AssemblyState,
    displacement: List[Float64],
    internal: List[Float64],
    external: List[Float64],
    dof: Int,
    auto_force: Float64 = 0.0,
) raises -> Float64:
    return (
        internal[dof]
        - external[dof]
        - auto_force
        - lagrange_constraint_force(
            model.assembly, dof, displacement, state.lagrange_sp, state.lagrange_mp
        )
    )


def nodal_reaction_sample(
    model: AnalysisModel,
    state: AssemblyState,
    displacement: List[Float64],
    velocity: List[Float64],
    acceleration: List[Float64],
    internal: List[Float64],
    external: List[Float64],
    rayleigh: RayleighInput,
    flag: Int,
) raises -> List[Float64]:
    var values = List[Float64](length=model.total_dofs, fill=0.0)
    if flag == 0 or flag == 1:
        ref assembly = model.assembly
        for i in range(len(state.auto_constraint_weights)):
            ref group = assembly.auto_groups[i]
            var element = assembly.elem_id_to_index[group.element]
            var offset = assembly.elem_dof_offsets[element]
            var width = assembly.elem_dof_offsets[element + 1] - offset
            var weight = state.auto_constraint_weights[i]
            for row in range(width):
                ref force = values[assembly.elem_dof_pool[offset + row]]
                for column in range(width):
                    force += (
                        weight
                        * group.tangent[row * width + column]
                        * displacement[assembly.elem_dof_pool[offset + column]]
                    )
        for dof in range(len(values)):
            values[dof] = resisting_reaction(
                model, state, displacement, internal, external, dof, values[dof]
            )

    # Node::resetReactionForce adds nodal mass-proportional damping for all
    # three flags. The separate nodalRayleighForces output has the opposite sign.
    for mass in model.nodal_masses:
        var dof = model.assembly.node_response_dof(model.assembly.id_to_index[mass.node], mass.dof)
        var alpha = rayleigh.alpha_m
        for override in rayleigh.node_alpha_m:
            if override.tag == mass.node:
                alpha = override.coefficient
        var damping = alpha * velocity[dof]
        values[dof] += mass.value * (
            -damping if flag == -1 else damping + (acceleration[dof] if flag == 1 else 0.0)
        )

    if flag <= 0:
        return values^
    ref assembly = model.assembly
    for index in range(len(assembly.typed_elements)):
        ref element = assembly.typed_elements[index]
        var offset = assembly.elem_dof_offsets[index]
        var width = element.dof_count
        var factors = _rayleigh_coefficients(element, rayleigh, flag == 1)
        var has_dynamic_force = False
        for i in range(width):
            var dof = assembly.elem_dof_pool[offset + i]
            has_dynamic_force = (
                has_dynamic_force
                or (factors.ne(0.0).reduce_or() and velocity[dof] != 0.0)
                or (
                    flag == 1
                    and acceleration[dof] != 0.0
                    and (element.rho != 0.0 or element.element_mass != 0.0)
                )
            )
        if not has_dynamic_force:
            continue
        if not dynamic_force_supported(element, model):
            raise Error("unsupported dynamic reaction recorder for " + element.type)
        var local = List[Float64](length=width, fill=0.0)
        dynamic_element_force(
            model,
            state,
            index,
            local,
            displacement,
            velocity,
            velocity,
            acceleration,
            rayleigh,
            [],
            0.0,
            reaction_flag=flag,
        )
        for i in range(len(local)):
            values[assembly.elem_dof_pool[offset + i]] += local[i]
    return values^
