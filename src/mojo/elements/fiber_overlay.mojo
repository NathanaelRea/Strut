from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_commit,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
)


@fieldwise_init
struct FiberOverlayPoint(Copyable, Movable):
    var strain_operator: List[Float64]
    var weight: Float64
    var state: UniMaterialState

    def add_tangent(self, mut stiffness: List[Float64]):
        var dofs = len(self.strain_operator)
        var scale = self.weight * self.state.tangent_t
        for a in range(dofs):
            for b in range(dofs):
                stiffness[a * dofs + b] += scale * self.strain_operator[a] * self.strain_operator[b]


@fieldwise_init
struct FiberOverlayState(Copyable, Movable):
    var definition: UniMaterialDef
    var area: Float64
    var points: List[FiberOverlayPoint]

    def force(self, dofs: Int) -> List[Float64]:
        var values: List[Float64] = []
        values.resize(dofs, 0.0)
        for p in range(len(self.points)):
            ref point = self.points[p]
            var scale = point.weight * point.state.sig_t
            for a in range(dofs):
                values[a] += scale * point.strain_operator[a]
        return values^

    def axial_force(self) -> Float64:
        var sum = 0.0
        for i in range(len(self.points)):
            sum += self.points[i].state.sig_t
        return self.area * sum / Float64(len(self.points))

    def evaluate(
        mut self, u: List[Float64], tangent: Bool, mut stiffness: List[Float64]
    ) -> List[Float64]:
        if tangent:
            for i in range(len(stiffness)):
                stiffness[i] = 0.0
        for p in range(len(self.points)):
            ref point = self.points[p]
            var strain = 0.0
            for a in range(len(u)):
                strain += point.strain_operator[a] * u[a]
            uniaxial_set_trial_strain(self.definition, point.state, strain)
            if tangent:
                point.add_tangent(stiffness)
        return self.force(len(u))

    def commit(mut self):
        for p in range(len(self.points)):
            uniaxial_commit(self.points[p].state)

    def revert(mut self):
        for p in range(len(self.points)):
            uniaxial_revert_trial(self.points[p].state)
