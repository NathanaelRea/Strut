from materials.uniaxial.core import UniMaterialDefinition, UniMaterialPointState


def elastic_pp_set_trial(
    material: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    elastic_pp_response(
        material, strain, state.eps_p_c, state.sig_t, state.tangent_t, state.eps_p_t
    )
    state.eps_t = strain


@always_inline
def elastic_pp_response(
    material: UniMaterialDefinition,
    strain: Float64,
    plastic_committed: Float64,
    mut stress: Float64,
    mut tangent: Float64,
    mut plastic_trial: Float64,
):
    var E = material.p0
    var positive_yield = E * material.p1
    var negative_yield = E * material.p2
    var predictor = E * (strain - material.p3 - plastic_committed)
    var excess = predictor - positive_yield if predictor >= 0.0 else negative_yield - predictor

    plastic_trial = plastic_committed
    if excess <= -E * 2.220446049250313e-16:
        stress = predictor
        tangent = E
    else:
        stress = positive_yield if predictor > 0.0 else negative_yield
        tangent = 0.0
        plastic_trial += excess / E if predictor > 0.0 else -excess / E
