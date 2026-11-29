from elements.utils import _ensure_zero_vector
from materials import UniMaterialDef, UniMaterialState, uniaxial_commit, uniaxial_set_trial_strain


struct Joint2DSpring(Copyable, Movable):
    var positive: Int
    var negative: Int
    var definition: UniMaterialDef
    var state: UniMaterialState

    def __init__(out self, positive: Int, negative: Int, definition: UniMaterialDef):
        self.positive = positive
        self.negative = negative
        self.definition = definition.copy()
        self.state = UniMaterialState(definition)


@fieldwise_init
struct Joint2D(Copyable, Movable):
    var springs: List[Joint2DSpring]

    def commit(mut self):
        for i in range(len(self.springs)):
            uniaxial_commit(self.springs[i].state)

    def evaluate(
        mut self,
        u: List[Float64],
        form_tangent: Bool,
        mut stiffness: List[Float64],
    ) -> List[Float64]:
        var dofs = len(u)
        var forces: List[Float64] = []
        forces.resize(dofs, 0.0)
        if form_tangent:
            _ensure_zero_vector(stiffness, dofs * dofs)
        for i in range(len(self.springs)):
            ref spring = self.springs[i]
            var a = spring.positive
            var b = spring.negative
            uniaxial_set_trial_strain(spring.definition, spring.state, u[a] - u[b])
            var f = spring.state.sig_t
            forces[a] += f
            forces[b] -= f
            if form_tangent:
                var k = spring.state.tangent_t
                stiffness[a * dofs + a] += k
                stiffness[a * dofs + b] -= k
                stiffness[b * dofs + a] -= k
                stiffness[b * dofs + b] += k
        return forces^
