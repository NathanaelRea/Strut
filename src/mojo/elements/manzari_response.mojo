from materials.manzari_dafalias import ManzariState, ManzariVector
from materials.multi_yield import SoilVector


def manzari_trial(mut state: ManzariState, strain: SoilVector, stage: Int) -> SoilVector:
    state.set_trial(
        ManzariVector(strain[0], strain[1], strain[2], strain[3], strain[4], strain[5], 0.0, 0.0),
        stage == 0,
    )
    var stress = -state.trial.sigma
    return SoilVector(stress[0], stress[1], stress[2], stress[3], stress[4], stress[5])


def manzari_record(
    state: ManzariState, stress: Bool, plane_strain: Bool, internal_state: Bool = False
) -> List[Float64]:
    if internal_state:
        var response: List[Float64] = []
        var tensors: List[ManzariVector] = [
            state.trial.elastic_strain,
            state.trial.alpha,
            state.trial.fabric,
            state.committed_reversal,
        ]
        for tensor in tensors:
            for i in range(6):
                response.append(tensor[i])
        response.append(state.void_ratio)
        response.append(state.gamma)
        return response^
    var value = -state.trial.sigma if stress else -state.strain
    if plane_strain:
        return [value[0], value[1], value[3]]
    return [value[0], value[1], value[2], value[3], value[4], value[5]]


def manzari_parameter(mut state: ManzariState, name: String, value: Float64):
    if name == "IntegrationScheme":
        state.params.scheme = Int(UInt8(Int(value)))
    elif name == "Jacobian":
        state.params.jacobian = Int(UInt8(Int(value)))
    elif name == "refShearModulus" or name == "ShearModulus":
        state.params.shear_coefficient = value
    elif name == "poissonRatio":
        state.params.poisson = value
    elif name == "voidRatio":
        var eps_v = state.strain[0] + state.strain[1] + state.strain[2]
        state.params.initial_void_ratio = (value + eps_v) / (1.0 - eps_v)
    elif name == "stressCorrection":
        # Tcl setParameter supplies a double, but OpenSees reads the unset
        # integer slot. The pinned build delivers zero there.
        state.correct_stress = False
