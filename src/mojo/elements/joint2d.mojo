from elements.joint2d_damage import Joint2DDamage, Joint2DDamageDef
from elements.joint_material_response import joint_uniaxial_response
from materials import uni_mat_initial_tangent
from std.math import hypot
from tag_types import UniMaterialTypeTag
from elements.utils import _ensure_zero_vector
from materials import UniMaterialDef, UniMaterialState, uniaxial_commit, uniaxial_set_trial_strain


struct Joint2DSpring(Copyable, Movable):
    var positive: Int
    var negative: Int
    var definition: UniMaterialDef
    var state: UniMaterialState
    var damage: Joint2DDamage
    var energy: Float64

    def __init__(
        out self,
        positive: Int,
        negative: Int,
        definition: UniMaterialDef,
        damage: Optional[Joint2DDamageDef],
    ):
        self.positive = positive
        self.negative = negative
        self.definition = definition.copy()
        self.state = UniMaterialState(definition)
        self.damage = Joint2DDamage(damage)
        self.energy = 0.0


@fieldwise_init
struct Joint2D(Copyable, Movable):
    var springs: List[Joint2DSpring]
    var dx13: Float64
    var dy13: Float64
    var dx24: Float64
    var dy24: Float64

    def commit(mut self):
        for i in range(len(self.springs)):
            ref spring = self.springs[i]
            ref state = spring.state
            if (
                spring.definition.mat_type == UniMaterialTypeTag.Steel01
                or spring.definition.mat_type == UniMaterialTypeTag.Steel02
            ):
                spring.energy += 0.5 * (state.sig_t + state.sig_c) * (state.eps_t - state.eps_c)
            uniaxial_commit(state)
            spring.damage.commit(
                state.eps_t, state.sig_t, uni_mat_initial_tangent(spring.definition)
            )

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

    def record(
        mut self,
        response: String,
        component: Int,
        material_response: String,
        u: List[Float64],
    ) -> List[Float64]:
        if response == "internalNode":
            return [u[12], u[13], u[14], u[17]]
        if response == "jointSize":
            return [
                hypot(self.dx13 + u[6] - u[0], self.dy13 + u[7] - u[1]),
                hypot(self.dx24 + u[9] - u[3], self.dy24 + u[10] - u[4]),
            ]
        if response == "stiffness":
            # The native 18-slot representation includes two fixed DOFs on
            # the synthetic node. OpenSees packs the joint in 16 slots.
            var values: List[Float64] = []
            values.resize(16 * 16, 0.0)
            for spring in self.springs:
                var a = min(spring.positive, 15)
                var b = min(spring.negative, 15)
                var k = spring.state.tangent_t
                values[16 * a + a] += k
                values[16 * a + b] -= k
                values[16 * b + a] -= k
                values[16 * b + b] += k
            return values^
        var values: List[Float64] = []
        values.resize(10 if response == "deformationANDforce" else 5, 0.0)
        for j in range(len(self.springs)):
            ref spring = self.springs[j]
            var i = spring.positive // 3 if spring.positive < 12 else 4
            if response == "spring":
                if i == component:
                    return joint_uniaxial_response(
                        spring.definition, spring.state, material_response
                    )
            elif response == "moment":
                values[i] = spring.state.sig_t
            elif response == "deformation":
                values[i] = spring.state.eps_t
            elif response == "deformationANDforce":
                values[i] = spring.state.eps_t
                values[i + 5] = spring.state.sig_t
            elif response == "plasticRotation":
                var tangent = uni_mat_initial_tangent(spring.definition)
                if tangent != 0.0:
                    values[i] = spring.state.eps_t - spring.state.sig_t / tangent
            elif response == "damage":
                values[i] = spring.damage.trial_damage()
            elif response == "energy":
                values[i] = spring.energy
        return values^
