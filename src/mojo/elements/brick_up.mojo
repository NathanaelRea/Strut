from std.collections import Array, List

from materials.fluid_solid_porous import FluidSolidPorousPoints
from materials.soil_material_points import SoilMaterialPoints
from elements.continuum import (
    ContinuumElement,
    ContinuumPoint,
    ContinuumSoil,
    ContinuumVector,
    _add_energy,
    _points,
    brick20_integration_points,
    continuum_soil_tangent,
    isotropic_continuum_tangent,
    prepare_continuum,
)
from elements.ssp_brick_up import BrickUPVector
from materials.pressure_depend_multi_yield import (
    PressureDependMultiYieldDef,
    PressureDependMultiYieldState,
)
from materials.pressure_independ_multi_yield import (
    PressureIndependMultiYieldDef,
    PressureIndependMultiYieldState,
)
from solver.run_case.input_types import ElementInput, MaterialInput


def brick_up_displacement_dof(node: Int) -> Int:
    return 4 * node if node < 8 else 32 + 3 * (node - 8)


def brick_up_displacements(u: BrickUPVector, nodes: Int) -> List[Float64]:
    var result: List[Float64] = []
    for i in range(nodes):
        for d in range(3):
            result.append(u[brick_up_displacement_dof(i) + d])
    return result^


struct BrickUPSolid(Copyable, Movable):
    var points: List[ContinuumPoint]
    var pressure_points: List[ContinuumPoint]
    var coupling_points: List[ContinuumPoint]
    var solid: ContinuumElement
    var initial: List[Float64]
    var average_gradients: List[ContinuumVector]

    def __init__(
        out self,
        elem: ElementInput,
        material: MaterialInput,
        coords: List[ContinuumVector],
        pimy: List[PressureIndependMultiYieldDef],
        pdmy: List[PressureDependMultiYieldDef],
    ):
        var axes: Array[Int, 3] = [0, 1, 2]
        self.points = _points(elem.type, coords, axes, 3, 1.0)
        if elem.type == "20_8_BrickUP":
            var corners: List[ContinuumVector] = []
            for i in range(8):
                corners.append(coords[i])
            self.pressure_points = brick20_integration_points(corners, 8)
            self.coupling_points = brick20_integration_points(coords, 8)
        else:
            self.pressure_points = self.points.copy()
            self.coupling_points = self.points.copy()
        self.average_gradients = []
        if elem.type == "bbarBrickUP":
            self.average_gradients.resize(8, ContinuumVector(0.0))
            var volume = 0.0
            for point in self.points:
                volume += point.weight
                for i in range(8):
                    self.average_gradients[i] += point.weight * point.shape[i]
            for i in range(8):
                self.average_gradients[i] /= volume
        var tangent = isotropic_continuum_tangent(material.E, material.nu, 6, False)
        var soil: Optional[ContinuumSoil] = None
        if material.pimy_index >= 0:
            ref definition = pimy[material.pimy_index]
            tangent = continuum_soil_tangent(
                PressureIndependMultiYieldState(definition).initial_tangent(), 6
            )
            soil = ContinuumSoil(
                elem.material,
                0,
                SoilMaterialPoints(),
                FluidSolidPorousPoints(),
                definition.copy(),
                None,
                [],
                [],
                None,
                [],
                None,
                [],
            )
        elif material.pdmy_index >= 0:
            ref definition = pdmy[material.pdmy_index]
            var state = PressureDependMultiYieldState(definition)
            tangent = continuum_soil_tangent(state.tangent(definition, 0, 3, True), 6)
            soil = ContinuumSoil(
                elem.material,
                0,
                SoilMaterialPoints(),
                FluidSolidPorousPoints(),
                None,
                definition.copy(),
                [],
                [],
                None,
                [],
                None,
                [],
            )
        elif material.drucker_prager:
            tangent = material.drucker_prager.value().elastic_tangent()
        self.solid = prepare_continuum(
            elem.type, coords, 1.0, 0.0, ContinuumVector(0.0), 0.0, tangent, soil^
        )
        if material.drucker_prager:
            self.solid.set_drucker_prager(material.drucker_prager.value())
        self.initial = []

    def coupling_gradient(self, point: ContinuumPoint, node: Int, direction: Int) -> Float64:
        if len(self.average_gradients) > 0:
            return self.average_gradients[node][direction + 1]
        return point.shape[node][direction + 1]

    def fluid_gradient(self, point: ContinuumPoint, node: Int, direction: Int) -> Float64:
        var gradient = point.shape[node][direction + 1]
        if len(self.average_gradients) > 0:
            return (2.0 * gradient + self.average_gradients[node][direction + 1]) / 3.0
        return gradient

    def add_response(
        mut self,
        stage: Int,
        u: BrickUPVector,
        form_tangent: Bool,
        mut force: BrickUPVector,
        mut matrix: List[Float64],
    ):
        if self.solid.soil:
            self.solid.soil.value().stage = stage
        var solid_force = self.solid.evaluate(
            brick_up_displacements(u, self.solid.dofs // 3), form_tangent
        )
        for i in range(self.solid.dofs // 3):
            for d in range(3):
                force[brick_up_displacement_dof(i) + d] += solid_force[3 * i + d]
        if form_tangent:
            self.embed_stiffness(self.solid.stiffness, matrix)

    def embed_stiffness(self, stiffness: List[Float64], mut matrix: List[Float64]):
        var width = self.solid.dofs + 8
        matrix.resize(width * width, 0.0)
        for i in range(len(matrix)):
            matrix[i] = 0.0
        for i in range(self.solid.dofs // 3):
            for j in range(self.solid.dofs // 3):
                for d in range(3):
                    for k in range(3):
                        var row = brick_up_displacement_dof(i) + d
                        var col = brick_up_displacement_dof(j) + k
                        matrix[row * width + col] = stiffness[
                            (3 * i + d) * self.solid.dofs + 3 * j + k
                        ]

    def initial_stiffness_difference(mut self, mut difference: List[Float64]):
        if len(self.initial) == 0:
            self.initial.resize(self.solid.dofs * self.solid.dofs, 0.0)
            for p in range(len(self.solid.strains)):
                var tangent = self.solid.tangent.copy()
                if self.solid.soil and self.solid.soil.value().pdmy:
                    ref soil = self.solid.soil.value()
                    ref material = soil.pdmy.value()
                    tangent = continuum_soil_tangent(
                        soil.dependent[p].tangent(material, soil.stage, 3, True), 6
                    )
                _add_energy(
                    self.initial,
                    self.solid.strains[p],
                    tangent,
                    self.solid.dofs,
                    6,
                    self.solid.weights[p],
                )
        var delta = self.initial.copy()
        for i in range(len(delta)):
            delta[i] -= self.solid.stiffness[i]
        self.embed_stiffness(delta, difference)
