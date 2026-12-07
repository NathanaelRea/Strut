from solver.assembly.context import AssemblyState, lagrange_constraint_force
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.input_types import ElementInput, RayleighInput, RecorderInput
from tag_types import ElementTypeTag, RecorderTypeTag, GeomTransfTag
from .element_dynamic_force import (
    _rayleigh_coefficients,
    dynamic_element_force,
    dynamic_force_supported,
)


def _is_beam_column(element: ElementInput) -> Bool:
    return element.type_tag in [
        ElementTypeTag.ForceBeamColumn2d,
        ElementTypeTag.DispBeamColumn2d,
        ElementTypeTag.ForceBeamColumn3d,
        ElementTypeTag.DispBeamColumn3d,
    ]


def _reaction_damping(
    element: ElementInput, rayleigh: RayleighInput, flag: Int
) -> SIMD[DType.float64, 4]:
    var factors = _rayleigh_coefficients(element, rayleigh, flag == 1)
    if element.rho == 0.0 and _is_beam_column(element):
        factors[0] = 0.0
    return factors


def _reaction_force_supported(
    element: ElementInput, model: AnalysisModel, stiffness_damping: Bool
) -> Bool:
    if _is_beam_column(element):
        if element.damping_tag >= 0:
            return False
        if not stiffness_damping:
            return True
        ref section = model.assembly.typed_sections_by_id[element.section]
        return (
            element.type_tag in [ElementTypeTag.ForceBeamColumn2d, ElementTypeTag.DispBeamColumn2d]
            and element.geom_tag == GeomTransfTag.Linear
            and section.type == "ElasticSection2d"
            and not section.bending_z
            and not section.cbdi.enabled()
            and not section.elastic_force
            and not section.hinge_radau.is_defined()
            and not section.mixed_elastic
            and not section.integrated_shear
            and not section.integrated_nonlinear
            and section.shear_rigidity_y == 0.0
        )
    return dynamic_force_supported(element, model)


def dynamic_reaction_error(
    model: AnalysisModel, recorders: List[RecorderInput], rayleigh: RayleighInput
) -> String:
    var inertia = False
    var damping = False
    for recorder in recorders:
        if recorder.type_tag == RecorderTypeTag.NodeReaction:
            inertia = inertia or recorder.node_reaction_flag == 1
            damping = damping or recorder.node_reaction_flag == 2
    if not (inertia or damping):
        return ""
    for element in model.assembly.typed_elements:
        if not _is_beam_column(element):
            continue
        var factors = _reaction_damping(element, rayleigh, 2 if damping else 1)
        var stiffness = factors[1] != 0.0 or factors[2] != 0.0 or factors[3] != 0.0
        if (
            stiffness
            or factors[0] != 0.0
            or (inertia and (element.rho != 0.0 or element.element_mass != 0.0))
        ) and not _reaction_force_supported(element, model, stiffness):
            return "unsupported element inertia or damping in dynamic reaction recorder for " + (
                element.type
            )
    return ""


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
        var factors = _reaction_damping(element, rayleigh, flag)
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
        if not _reaction_force_supported(
            element, model, factors[1] != 0.0 or factors[2] != 0.0 or factors[3] != 0.0
        ):
            raise Error(
                "unsupported element inertia or damping in dynamic reaction recorder for "
                + element.type
            )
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
