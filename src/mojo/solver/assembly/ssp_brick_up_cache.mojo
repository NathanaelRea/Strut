from std.collections import List
from std.os import abort

from elements.brick_up import BrickUPSolid, brick_up_displacement_dof, brick_up_displacements
from elements.continuum import ContinuumVector
from elements.ssp_brick_up import (
    BrickCoordinates,
    BrickUPVector,
    SpatialVector,
    SSPBrickUPGeometry,
)
from materials.multi_yield import SoilTangent, SoilVector
from materials.pressure_depend_multi_yield import (
    PressureDependMultiYieldDef,
    PressureDependMultiYieldState,
)
from materials.pressure_independ_multi_yield import PressureIndependMultiYieldDef
from solver.run_case.input_types import ElementInput, MaterialInput, NodeInput


def _elastic_solid_tangent(E: Float64, nu: Float64) -> SoilTangent:
    var result = SoilTangent(fill=0.0)
    var shear = E / (2.0 * (1.0 + nu))
    var lame = 2.0 * shear * nu / (1.0 - 2.0 * nu)
    for i in range(3):
        for j in range(3):
            result[6 * i + j] = lame + (2.0 * shear if i == j else 0.0)
        result[6 * (i + 3) + i + 3] = shear
    return result


def _solid_stress(tangent: SoilTangent, strain: SoilVector) -> SoilVector:
    var result = SoilVector(fill=0.0)
    for i in range(6):
        for j in range(6):
            result[i] += tangent[6 * i + j] * strain[j]
    return result


struct SSPBrickUPAssemblyEntry(Copyable, Movable):
    var element: Int
    var nodes: Int
    var dofs: Int
    var material: Int
    var stage: Int
    var pdmy_definition: Int
    var pdmy: List[PressureDependMultiYieldState]
    var geometry: Optional[SSPBrickUPGeometry]
    var standard: Optional[BrickUPSolid]
    var elastic_tangent: SoilTangent
    var density: Float64
    var permeability: SpatialVector
    var body: SpatialVector
    var body_factors: SpatialVector
    var row_mass: BrickUPVector
    var external_force: BrickUPVector
    var mass: List[Float64]
    var solid_mass: List[Float64]
    var damping: List[Float64]

    def __init__(
        out self,
        element: Int,
        elem: ElementInput,
        nodes: List[NodeInput],
        node_pool: List[Int],
        node_offset: Int,
        material: MaterialInput,
        definitions: List[PressureDependMultiYieldDef],
        pimy: List[PressureIndependMultiYieldDef],
    ):
        self.element = element
        self.nodes = elem.node_count
        self.dofs = elem.dof_count
        self.material = elem.material
        self.stage = 0
        self.pdmy_definition = material.pdmy_index
        self.pdmy = []
        self.elastic_tangent = SoilTangent(fill=0.0)
        if self.pdmy_definition >= 0 and elem.type == "SSPbrickUP":
            self.pdmy.append(PressureDependMultiYieldState(definitions[self.pdmy_definition]))
            self.elastic_tangent = self.pdmy[0].tangent(
                definitions[self.pdmy_definition], 0, 3, True
            )
        else:
            self.elastic_tangent = _elastic_solid_tangent(material.E, material.nu)

        self.geometry = None
        self.standard = None
        self.density = elem.quad_density
        self.permeability = SpatialVector(elem.up_perm_x, elem.up_perm_y, elem.up_perm_z)
        self.body_factors = SpatialVector(fill=1.0)
        self.row_mass = BrickUPVector(fill=0.0)
        self.body = SpatialVector(elem.quad_body_x, elem.quad_body_y, elem.up_body_z)
        self.external_force = BrickUPVector(fill=0.0)
        self.solid_mass = []
        self.solid_mass.resize(self.dofs * self.dofs, 0.0)
        self.damping = []
        self.damping.resize(self.dofs * self.dofs, 0.0)
        self.mass = []
        if elem.type != "SSPbrickUP":
            var coords: List[ContinuumVector] = []
            for i in range(elem.node_count):
                ref node = nodes[node_pool[node_offset + i]]
                coords.append(ContinuumVector(node.x, node.y, node.z, 0.0))
            self.standard = BrickUPSolid(elem, material, coords, pimy, definitions)
            self._form_standard_matrices(elem.up_bulk, elem.up_lumped_mass, material.rho)
            self._form_fluid_terms()
            return

        var coordinates = BrickCoordinates(fill=SpatialVector(fill=0.0))
        for i in range(8):
            ref node = nodes[node_pool[node_offset + i]]
            coordinates[i] = SpatialVector(node.x, node.y, node.z)
        self.geometry = SSPBrickUPGeometry(coordinates, self.elastic_tangent)
        ref geometry = self.geometry.value()
        var volume = geometry.volume
        for i in range(8):
            for axis in range(3):
                var row = 4 * i + axis
                var mass = material.rho * geometry.mass_weights[i]
                self.solid_mass[32 * row + row] = mass
                self.row_mass[row] = mass
                self.external_force[row] = material.rho * geometry.body_weights[i] * self.body[axis]
                var coupling = -0.125 * volume * geometry.gradient[i][axis]
                for j in range(8):
                    var pressure = 4 * j + 3
                    self.damping[32 * row + pressure] = coupling
                    self.damping[32 * pressure + row] = coupling
        self.mass = self.solid_mass.copy()
        var porosity = elem.up_void_ratio / (1.0 + elem.up_void_ratio)
        var compressibility = -0.015625 * volume * porosity / elem.up_bulk
        for i in range(8):
            for j in range(8):
                var stabilization = 0.0
                for point in geometry.permeability_gradients:
                    for axis in range(3):
                        stabilization += (
                            point.det * point.gradient[i][axis] * point.gradient[j][axis]
                        )
                self.mass[32 * (4 * i + 3) + 4 * j + 3] = (
                    compressibility - elem.up_stabilization * stabilization
                )
        self._form_fluid_terms()

    def _form_standard_matrices(mut self, bulk: Float64, lumped: Bool, solid_density: Float64):
        ref standard = self.standard.value()
        var width = self.dofs
        for point in standard.points:
            for i in range(self.nodes):
                var i_offset = brick_up_displacement_dof(i)
                var nodal_weight = point.weight * point.shape[i][0]
                for d in range(3):
                    var row = i_offset + d
                    self.row_mass[row] += nodal_weight * solid_density
                    self.external_force[row] += nodal_weight * solid_density * self.body[d]
                for j in range(self.nodes):
                    var weight = nodal_weight * point.shape[j][0]
                    if lumped:
                        weight = nodal_weight if i == j else 0.0
                    var j_offset = brick_up_displacement_dof(j)
                    for d in range(3):
                        self.solid_mass[(i_offset + d) * width + j_offset + d] += (
                            weight * solid_density
                        )
        self.mass = self.solid_mass.copy()
        for q in range(len(standard.pressure_points)):
            ref pressure = standard.pressure_points[q]
            ref coupling = standard.coupling_points[q]
            for j in range(8):
                var pressure_dof = 4 * j + 3
                var j_shape = pressure.shape[j][0]
                for i in range(8):
                    var weight = pressure.weight * pressure.shape[i][0] * j_shape
                    if lumped:
                        weight = pressure.weight * j_shape if i == j else 0.0
                    self.mass[(4 * i + 3) * width + pressure_dof] -= weight / bulk
                for i in range(self.nodes):
                    var i_offset = brick_up_displacement_dof(i)
                    for d in range(3):
                        var value = (
                            -coupling.weight * standard.coupling_gradient(coupling, i, d) * j_shape
                        )
                        self.damping[(i_offset + d) * width + pressure_dof] += value
                        self.damping[pressure_dof * width + i_offset + d] += value

    def apply_body_factors(mut self, factors: SpatialVector):
        if not self.standard:
            return
        if (
            self.body_factors[0] == factors[0]
            and self.body_factors[1] == factors[1]
            and self.body_factors[2] == factors[2]
        ):
            return
        self.body_factors = factors
        for i in range(self.nodes):
            for d in range(3):
                var row = brick_up_displacement_dof(i) + d
                self.external_force[row] = self.row_mass[row] * self.body[d] * factors[d]
        self._form_fluid_terms()

    def _form_standard_fluid_terms(mut self):
        ref standard = self.standard.value()
        for i in range(8):
            var row = 4 * i + 3
            self.external_force[row] = 0.0
            for point in standard.pressure_points:
                for axis in range(3):
                    self.external_force[row] -= (
                        point.weight
                        * self.density
                        * standard.fluid_gradient(point, i, axis)
                        * self.permeability[axis]
                        * self.body[axis]
                        * self.body_factors[axis]
                    )
            for j in range(8):
                var coefficient = 0.0
                for point in standard.pressure_points:
                    for axis in range(3):
                        coefficient -= (
                            point.weight
                            * standard.fluid_gradient(point, i, axis)
                            * self.permeability[axis]
                            * standard.fluid_gradient(point, j, axis)
                        )
                self.damping[self.dofs * row + 4 * j + 3] = coefficient

    def _form_fluid_terms(mut self):
        if self.standard:
            self._form_standard_fluid_terms()
            return
        ref geometry = self.geometry.value()
        for i in range(8):
            var row = 4 * i + 3
            self.external_force[row] = 0.0
            for axis in range(3):
                self.external_force[row] -= (
                    geometry.volume
                    * self.density
                    * geometry.gradient[i][axis]
                    * self.permeability[axis]
                    * self.body[axis]
                )
            for j in range(8):
                var coefficient = 0.0
                for point in geometry.permeability_gradients:
                    for axis in range(3):
                        coefficient -= (
                            point.det
                            * point.gradient[i][axis]
                            * self.permeability[axis]
                            * point.gradient[j][axis]
                        )
                self.damping[32 * row + 4 * j + 3] = coefficient

    def update_permeability(mut self, axis: String, value: Float64):
        if value < 0.0:
            abort("permeability must be nonnegative")
        if axis == "x":
            self.permeability[0] = value
        elif axis == "y":
            self.permeability[1] = value
        elif axis == "z":
            self.permeability[2] = value
        elif axis == "yz" and self.standard:
            self.permeability[1] = value
            self.permeability[2] = value
        else:
            abort("permeability axis must be x, y, or z")
        self._form_fluid_terms()

    def evaluate(
        mut self,
        definitions: List[PressureDependMultiYieldDef],
        u: BrickUPVector,
        form_tangent: Bool,
        mut force: BrickUPVector,
        mut matrix: List[Float64],
    ):
        for i in range(self.dofs):
            force[i] = -self.external_force[i]
        if self.standard:
            self.standard.value().add_response(self.stage, u, form_tangent, force, matrix)
            return
        ref geometry = self.geometry.value()
        var strain = geometry.strain(u)
        var tangent = self.elastic_tangent
        var stress: SoilVector
        if self.pdmy_definition >= 0:
            ref definition = definitions[self.pdmy_definition]
            self.pdmy[0].set_trial_strain(definition, self.stage, strain)
            stress = self.pdmy[0].stress_t.vector()
            if form_tangent:
                tangent = self.pdmy[0].tangent(definition, self.stage, 3)
        else:
            stress = _solid_stress(tangent, strain)
        geometry.add_solid_response(stress, tangent, u, form_tangent, force, matrix)

    def record(
        self,
        point: Int,
        want_stress: Bool,
        want_state: Bool,
        components: Int,
        u: BrickUPVector,
        definitions: List[PressureDependMultiYieldDef],
    ) -> List[Float64]:
        if self.standard:
            return self.standard.value().solid.response(
                brick_up_displacements(u, self.nodes), point, want_stress, want_state, components
            )
        var result: List[Float64] = []
        var response: SoilVector
        if self.pdmy_definition >= 0:
            ref state = self.pdmy[0]
            response = state.stress_c.vector() if want_stress else state.strain_c.vector()
            if not want_stress:
                for i in range(3, 6):
                    response[i] *= 2.0
        else:
            var strain = self.geometry.value().strain(u)
            response = _solid_stress(self.elastic_tangent, strain) if want_stress else strain
        for i in range(6):
            result.append(response[i])
        if self.pdmy_definition >= 0 and want_stress and components != 6:
            result.append(
                self.pdmy[0].committed_stress_ratio(definitions[self.pdmy_definition], self.stage)
            )
        return result^

    def commit(mut self):
        if self.standard:
            self.standard.value().solid.commit()
        elif self.pdmy_definition >= 0:
            self.pdmy[0].commit(self.stage)
