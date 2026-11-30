from materials import UniMaterialDef, UniMaterialState, uni_mat_initial_tangent
from std.os import abort
from tag_types import UniMaterialTypeTag


def joint_uniaxial_response(
    definition: UniMaterialDef, state: UniMaterialState, response: String, energy: Float64 = 0.0
) -> List[Float64]:
    if response == "stress":
        return [state.sig_t]
    if response == "strain":
        return [state.eps_t]
    if response == "tangent":
        return [state.tangent_t]
    if response == "plasticStrain":
        return [state.eps_t - state.sig_t / uni_mat_initial_tangent(definition)]
    if response == "stressStrain" or response == "stressANDstrain" or response == "stressAndStrain":
        return [state.sig_t, state.eps_t]
    if response == "stressStrainTangent" or response == "stressANDstrainANDtangent":
        return [state.sig_t, state.eps_t, state.tangent_t]
    if response == "TempElong" or response == "tempANDelong":
        return [0.0, 0.0]
    if response == "energy" or response == "Energy":
        return [energy]
    abort("unsupported joint material response " + response)


def joint_uniaxial_commit_energy(definition: UniMaterialDef, state: UniMaterialState) -> Float64:
    if (
        definition.mat_type == UniMaterialTypeTag.Steel01
        or definition.mat_type == UniMaterialTypeTag.Steel02
        or definition.mat_type == UniMaterialTypeTag.ElasticPP
        or definition.mat_type == UniMaterialTypeTag.Concrete01
        or definition.mat_type == UniMaterialTypeTag.Concrete02
        or definition.mat_type == UniMaterialTypeTag.ReinforcingSteel
    ):
        return 0.5 * (state.sig_t + state.sig_c) * (state.eps_t - state.eps_c)
    return 0.0
