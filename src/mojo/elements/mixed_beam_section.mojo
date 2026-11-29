from std.utils import StaticTuple
from elements.utils import _zero_matrix
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_set_trial_strain,
)


@fieldwise_init
struct MixedPointFiber(ImplicitlyCopyable, Movable):
    var y: Float64
    var z: Float64
    var area: Float64
    var material: Int


struct MixedPointSection(Copyable, Movable):
    var initial_tangent: List[List[Float64]]
    var fibers: List[MixedPointFiber]
    var torsional_rigidity: Float64
    var shear_y: Float64
    var shear_z: Float64
    var state_offset: Int

    def __init__(out self, order: Int, torsional_rigidity: Float64, state_offset: Int):
        self.initial_tangent = _zero_matrix(order, order)
        self.fibers = []
        self.torsional_rigidity = torsional_rigidity
        self.shear_y = 0.0
        self.shear_z = 0.0
        self.state_offset = state_offset

    def add_fiber(mut self, fiber: MixedPointFiber, definition: UniMaterialDef):
        self.fibers.append(fiber)
        var order = len(self.initial_tangent)
        var direction = StaticTuple[Float64, 3](1.0, -fiber.y, fiber.z)
        var rigidity = fiber.area * uni_mat_initial_tangent(definition)
        for i in range(order):
            for j in range(order):
                self.initial_tangent[i][j] += rigidity * direction[i] * direction[j]

    def set_trial(
        self,
        deformation: List[Float64],
        definitions: List[UniMaterialDef],
        mut states: List[UniMaterialState],
        state_ids: List[Int],
        element_state_offset: Int,
    ) -> Tuple[List[Float64], List[List[Float64]]]:
        var order = len(deformation)
        var stress: List[Float64] = []
        stress.resize(order, 0.0)
        if len(self.fibers) == 0:
            for i in range(order):
                for j in range(order):
                    stress[i] += self.initial_tangent[i][j] * deformation[j]
            return (stress^, self.initial_tangent.copy())

        var tangent = _zero_matrix(order, order)
        for index in range(len(self.fibers)):
            var fiber = self.fibers[index]
            var direction = StaticTuple[Float64, 3](1.0, -fiber.y, fiber.z)
            var strain = 0.0
            for i in range(order):
                strain += direction[i] * deformation[i]
            ref state = states[state_ids[element_state_offset + self.state_offset + index]]
            uniaxial_set_trial_strain(definitions[fiber.material], state, strain)
            var force = state.sig_t * fiber.area
            var rigidity = state.tangent_t * fiber.area
            for i in range(order):
                stress[i] += direction[i] * force
                for j in range(order):
                    tangent[i][j] += rigidity * direction[i] * direction[j]
        return (stress^, tangent^)
