from solver.assembly.context import AssemblyState, lagrange_constraint_force
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.input_types import ElementInput, RayleighInput, RecorderInput
from tag_types import ElementTypeTag, RecorderTypeTag, GeomTransfTag
from .element_dynamic_force import (
    _global_rayleigh_coefficients,
    _skip_rayleigh,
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
    element: ElementInput, var factors: SIMD[DType.float64, 4]
) -> SIMD[DType.float64, 4]:
    if element.rho == 0.0 and _is_beam_column(element):
        factors[0] = 0.0
    return factors


def _override_index(tag: Int, tag_to_index: List[Int]) -> Int:
    return tag_to_index[tag] if 0 <= tag and tag < len(tag_to_index) else -1


def _element_overrides(
    model: AnalysisModel, rayleigh: RayleighInput
) -> List[SIMD[DType.float64, 4]]:
    # Resolve all overrides in one pass for both preflight and reaction sampling.
    # Build from the current assignment, which can change between analyze calls.
    ref assembly = model.assembly
    var element_factors: List[SIMD[DType.float64, 4]] = []
    if len(rayleigh.element_beta_k_init) or len(rayleigh.element_factors):
        element_factors.resize(
            len(assembly.typed_elements), _global_rayleigh_coefficients(rayleigh)
        )
        for override in rayleigh.element_beta_k_init:
            var index = _override_index(override.tag, assembly.elem_id_to_index)
            if index >= 0:
                element_factors[index][2] = override.coefficient
        # Full overrides take precedence over betaKInit overrides, and the
        # first full override for an element wins.
        for i in range(len(rayleigh.element_factors) - 1, -1, -1):
            ref override = rayleigh.element_factors[i]
            var index = _override_index(override.tag, assembly.elem_id_to_index)
            if index >= 0:
                element_factors[index] = override.factors
    return element_factors^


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
    var element_factors = _element_overrides(model, rayleigh)
    var global_factors = _global_rayleigh_coefficients(rayleigh)
    for index in range(len(model.assembly.typed_elements)):
        ref element = model.assembly.typed_elements[index]
        if not _is_beam_column(element):
            continue
        var factors = _reaction_damping(
            element, element_factors[index] if len(element_factors) else global_factors
        )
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
    ref correction = state.shell_cache.excitation_reaction_correction
    return (
        internal[dof]
        + (correction[dof] if len(correction) else 0.0)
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
    ref assembly = model.assembly
    if flag == 0 or flag == 1:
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
    var node_alpha: List[Float64] = []
    if len(model.nodal_masses) and len(rayleigh.node_alpha_m):
        node_alpha.resize(len(assembly.typed_nodes), rayleigh.alpha_m)
        for override in rayleigh.node_alpha_m:
            var index = _override_index(override.tag, assembly.id_to_index)
            if index >= 0:
                node_alpha[index] = override.coefficient
    for mass in model.nodal_masses:
        var node_index = assembly.id_to_index[mass.node]
        var dof = assembly.node_response_dof(node_index, mass.dof)
        var alpha = node_alpha[node_index] if len(node_alpha) else rayleigh.alpha_m
        var damping = alpha * velocity[dof]
        values[dof] += mass.value * (
            -damping if flag == -1 else damping + (acceleration[dof] if flag == 1 else 0.0)
        )

    if flag <= 0:
        return values^
    var global_factors = _global_rayleigh_coefficients(rayleigh)
    var element_factors = _element_overrides(model, rayleigh)
    var local: List[Float64] = []
    for index in range(len(assembly.typed_elements)):
        ref element = assembly.typed_elements[index]
        var offset = assembly.elem_dof_offsets[index]
        var width = element.dof_count
        var resolved = element_factors[index] if len(element_factors) else global_factors
        if _skip_rayleigh(element, flag == 1):
            resolved = SIMD[DType.float64, 4](0.0)
        var factors = _reaction_damping(element, resolved)
        var has_damping = factors.ne(0.0).reduce_or()
        var has_dynamic_force = False
        for i in range(width):
            var dof = assembly.elem_dof_pool[offset + i]
            has_dynamic_force = (
                has_dynamic_force
                or (has_damping and velocity[dof] != 0.0)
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
        local.clear()
        local.resize(width, 0.0)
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
            reaction_factors=Optional(resolved),
        )
        for i in range(len(local)):
            values[assembly.elem_dof_pool[offset + i]] += local[i]
    return values^
