from dense_linalg import invert_section_matrix
from std.math import exp, sqrt
from std.os import abort

from sections.nd_fiber import NDSectionResponse, SectionMatrix, SectionVector


@fieldwise_init
struct Iso2springDefinition(ImplicitlyCopyable, Movable):
    var tolerance: Float64
    var stiffness: Float64
    var yield_force: Float64
    var post_yield_stiffness: Float64
    var vertical_stiffness: Float64
    var height: Float64
    var euler_load: Float64
    var reference_load: Float64

    def initial_tangent(self) -> SectionMatrix:
        var tangent = SectionMatrix(fill=0.0)
        tangent[0] = self.stiffness
        tangent[7] = self.vertical_stiffness
        return tangent^


struct Iso2springState(Movable):
    var equilibrium: SectionVector
    var plastic: Float64
    var backstress: Float64
    var trial_plastic: Float64
    var trial_backstress: Float64

    def __init__(out self):
        self.equilibrium = SectionVector(fill=0.0)
        self.plastic = 0.0
        self.backstress = 0.0
        self.trial_plastic = 0.0
        self.trial_backstress = 0.0

    def commit(mut self):
        self.plastic = self.trial_plastic
        self.backstress = self.trial_backstress


def _spring_response(
    definition: Iso2springDefinition,
    strength: Float64,
    hardening: Float64,
    mut state: Iso2springState,
) -> Tuple[Float64, Float64]:
    var force = definition.stiffness * (state.equilibrium[2] - state.plastic)
    var shifted = force - state.backstress
    var criterion = abs(shifted) - strength
    state.trial_plastic = state.plastic
    state.trial_backstress = state.backstress
    if criterion <= 0.0:
        return (force, definition.stiffness)

    var multiplier = criterion / (definition.stiffness + hardening)
    var direction = -1.0 if shifted < 0.0 else 1.0
    state.trial_plastic += multiplier * direction
    state.trial_backstress += multiplier * hardening * direction
    return (
        force - multiplier * definition.stiffness * direction,
        definition.post_yield_stiffness,
    )


def _residual(
    definition: Iso2springDefinition,
    x: SectionVector,
    deformation: SectionVector,
    spring_force: Float64,
) -> SectionVector:
    var h = definition.height
    return [
        x[0] - spring_force + x[1] * x[3],
        x[0] * h - definition.euler_load * h * x[3] + x[1] * (x[2] + h * x[3]),
        x[1] - definition.vertical_stiffness * x[4],
        deformation[0] - x[2] - h * x[3],
        -deformation[1] - x[2] * x[3] - h / 2.0 * x[3] * x[3] - x[4],
        0.0,
    ]


def _yield_force(mat: Iso2springDefinition, axial_force: Float64) -> Float64:
    var ratio = max(axial_force / mat.reference_load, 0.0)
    return mat.yield_force * (1.0 - exp(-ratio))


def iso2spring_trial(
    mat: Iso2springDefinition, deformation: SectionVector, mut state: Iso2springState
) -> NDSectionResponse:
    var hardening = (
        mat.stiffness * mat.post_yield_stiffness / (mat.stiffness - mat.post_yield_stiffness)
    )
    var strength = mat.yield_force if mat.reference_load < 1.0e-10 else _yield_force(
        mat, state.equilibrium[1]
    )
    var spring = _spring_response(mat, strength, hardening, state)
    var residual = _residual(mat, state.equilibrium, deformation, spring[0])
    var h = mat.height
    for _ in range(20):
        var norm = 0.0
        for i in range(5):
            norm += residual[i] * residual[i]
        if sqrt(norm) <= mat.tolerance:
            break
        ref x = state.equilibrium
        var jacobian = SectionMatrix(fill=0.0)
        jacobian[0] = 1.0
        jacobian[1] = x[3]
        jacobian[2] = -spring[1]
        jacobian[3] = x[1]
        jacobian[6] = h
        jacobian[7] = x[2] + h * x[3]
        jacobian[8] = x[1]
        jacobian[9] = (x[1] - mat.euler_load) * h
        jacobian[13] = 1.0
        jacobian[16] = -mat.vertical_stiffness
        jacobian[20] = -1.0
        jacobian[21] = -h
        jacobian[26] = -x[3]
        jacobian[27] = -(x[2] + h * x[3])
        jacobian[28] = -1.0
        var inverse = SectionMatrix(fill=0.0)
        if not invert_section_matrix(jacobian, 5, inverse):
            abort("singular Iso2spring equilibrium tangent")
        for i in range(5):
            var correction = 0.0
            for j in range(5):
                correction += inverse[6 * i + j] * residual[j]
            x[i] -= correction
        if mat.reference_load > 1.0e-10:
            strength = _yield_force(mat, x[1])
        spring = _spring_response(mat, strength, hardening, state)
        residual = _residual(mat, state.equilibrium, deformation, spring[0])

    ref x = state.equilibrium
    var denominator = h * spring[1] * (mat.euler_load - x[1]) - x[1] * x[1]
    var kinematic: SectionMatrix = SectionMatrix(fill=0.0)
    kinematic[0] = 1.0
    kinematic[1] = -x[3]
    kinematic[6] = h
    kinematic[7] = -(x[2] + h * x[3])
    kinematic[13] = -1.0
    var flexibility = SectionMatrix(fill=0.0)
    flexibility[0] = (mat.euler_load - x[1]) * h / denominator
    flexibility[1] = x[1] / denominator
    flexibility[6] = flexibility[1]
    flexibility[7] = spring[1] / denominator
    flexibility[14] = 1.0 / mat.vertical_stiffness
    var condensed = SectionMatrix(fill=0.0)
    for i in range(2):
        for j in range(2):
            for a in range(3):
                var weighted = 0.0
                for b in range(3):
                    weighted += flexibility[6 * a + b] * kinematic[6 * b + j]
                condensed[6 * i + j] += kinematic[6 * a + i] * weighted
    var response = NDSectionResponse()
    if not invert_section_matrix(condensed, 2, response.tangent):
        abort("singular Iso2spring section flexibility")
    response.force[0] = x[0]
    response.force[1] = -x[1]
    response.force[2] = (x[1] * deformation[0] + x[0] * h) / 2.0
    return response^
