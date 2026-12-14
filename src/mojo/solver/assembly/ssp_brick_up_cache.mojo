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
from materials.fluid_solid_porous import FluidSolidPorousPoints
from materials.soil_material_points import SoilMaterialPoints
from materials.manzari_dafalias import ManzariState
from elements.manzari_response import manzari_record, manzari_trial
from materials.multi_yield import SoilTangent, SoilVector
from materials.pressure_depend_multi_yield import (
    PressureDependMultiYieldDef,
    PressureDependMultiYieldState,
)
from materials.pressure_independ_multi_yield import (
    PressureIndependMultiYieldDef,
    PressureIndependMultiYieldState,
)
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
    var soil_points: SoilMaterialPoints
    var porous: FluidSolidPorousPoints
    var pimy_definition: Int
    var pimy: List[PressureIndependMultiYieldState]
    var pdmy_definition: Int
    var pdmy: List[PressureDependMultiYieldState]
    var manzari: Optional[ManzariState]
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
    var local_force: BrickUPVector
    var local_tangent: List[Float64]

    def __init__(
        out self,
        element: Int,
        elem: ElementInput,
        nodes: List[NodeInput],
        node_pool: List[Int],
        node_offset: Int,
        material: MaterialInput,
        pimy_definitions: List[PressureIndependMultiYieldDef],
        definitions: List[PressureDependMultiYieldDef],
    ):
        self.element = element
        self.nodes = elem.node_count
        self.dofs = elem.dof_count
        var wraps_porous = material.type == "FluidSolidPorous"
        self.material = material.base_material if wraps_porous else elem.material
        self.porous = FluidSolidPorousPoints(
            elem.material if wraps_porous else -1,
            3,
            material.porous_bulk,
            material.porous_atmospheric,
            1,
        )
        self.stage = 1 if material.manzari else 0
        self.soil_points = SoilMaterialPoints(
            material.bounding_cam_clay,
            material.j2_cyclic_bounding_surface,
            1,
            material.pressure_dependent_elastic,
            material.cyc_liq_cp,
            material.cyc_liq_cpsp,
        )
        self.pimy_definition = material.pimy_index
        self.pimy = []
        self.pdmy_definition = material.pdmy_index
        self.pdmy = []
        self.manzari = None
        self.elastic_tangent = SoilTangent(fill=0.0)
        if material.manzari:
            self.manzari = ManzariState(material.manzari.value())
            self.elastic_tangent = self.manzari.value().tangent(initial=True)
        elif self.pimy_definition >= 0:
            self.pimy.append(
                PressureIndependMultiYieldState(pimy_definitions[self.pimy_definition])
            )
            self.elastic_tangent = self.pimy[0].initial_tangent()
        elif self.pdmy_definition >= 0 and elem.type == "SSPbrickUP":
            self.pdmy.append(PressureDependMultiYieldState(definitions[self.pdmy_definition]))
            self.elastic_tangent = self.pdmy[0].tangent(
                definitions[self.pdmy_definition], 0, 3, True
            )
        elif (
            material.j2_cyclic_bounding_surface
            or material.pressure_dependent_elastic
            or material.cyc_liq_cp
            or material.cyc_liq_cpsp
        ):
            self.elastic_tangent = self.soil_points.initial_tangent(0)
        elif not self.soil_points.active():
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
        self.local_force = BrickUPVector(fill=0.0)
        self.local_tangent = []
        if elem.type != "SSPbrickUP":
            var coords: List[ContinuumVector] = []
            for i in range(elem.node_count):
                ref node = nodes[node_pool[node_offset + i]]
                coords.append(ContinuumVector(node.x, node.y, node.z, 0.0))
            self.standard = BrickUPSolid(elem, material, coords, pimy_definitions, definitions)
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
                self.external_force[row] = material.rho * self.body[axis] * geometry.body_weights[i]
                var coupling = -(geometry.gradient[i][axis] * 0.125) * volume
                for j in range(8):
                    var pressure = 4 * j + 3
                    self.damping[32 * row + pressure] = coupling
                    self.damping[32 * pressure + row] = coupling
        self.mass = self.solid_mass.copy()
        var porosity = elem.up_void_ratio / (1.0 + elem.up_void_ratio)
        var compressibility = -0.015625 * volume * porosity / elem.up_bulk
        for i in range(8):
            var row_sum = 0.0
            var row = 32 * (4 * i + 3)
            for j in range(8):
                var stabilization = 0.0
                for point in geometry.permeability_gradients:
                    var product = 0.0
                    for axis in range(3):
                        product += point.gradient[i][axis] * point.gradient[j][axis]
                    stabilization += product * (point.det * elem.up_stabilization)
                if elem.up_lumped_mass:
                    row_sum += stabilization
                else:
                    self.mass[row + 4 * j + 3] = compressibility - stabilization
            if elem.up_lumped_mass:
                self.mass[row + 4 * i + 3] = 8.0 * compressibility - row_sum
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
            var volume_density = geometry.volume * self.density
            for axis in range(3):
                self.external_force[row] -= (
                    volume_density * geometry.gradient[i][axis] * self.permeability[axis]
                ) * self.body[axis]
            for j in range(8):
                var coefficient = 0.0
                for point in geometry.permeability_gradients:
                    var product = 0.0
                    for axis in range(3):
                        product += point.gradient[i][axis] * (
                            self.permeability[axis] * (point.gradient[j][axis] * point.det)
                        )
                    coefficient += product
                self.damping[32 * row + 4 * j + 3] = -coefficient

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

    @always_inline
    def newmark_damping(self, index: Int, alpha_m: Float64, beta_k: Float64) -> Float64:
        return (
            alpha_m * self.solid_mass[index]
            + beta_k * self.local_tangent[index]
            + self.damping[index]
        )

    def evaluate(
        mut self,
        pimy_definitions: List[PressureIndependMultiYieldDef],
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
        if self.manzari:
            ref state = self.manzari.value()
            stress = manzari_trial(state, strain, self.stage)
            if form_tangent:
                tangent = state.tangent()
        elif self.pimy_definition >= 0:
            ref definition = pimy_definitions[self.pimy_definition]
            self.pimy[0].set_trial_strain(definition, self.stage, strain)
            stress = self.pimy[0].stress_t.vector()
            if form_tangent:
                tangent = self.pimy[0].tangent(definition, self.stage)
        elif self.pdmy_definition >= 0:
            ref definition = definitions[self.pdmy_definition]
            self.pdmy[0].set_trial_strain(definition, self.stage, strain)
            stress = self.pdmy[0].stress_t.vector()
            if form_tangent:
                tangent = self.pdmy[0].tangent(definition, self.stage, 3)
        elif self.soil_points.active():
            self.soil_points.step(0, strain)
            stress = self.soil_points.stress(0)
            if form_tangent:
                tangent = self.soil_points.tangent(0)
        else:
            stress = _solid_stress(tangent, strain)
        var pressure = self.porous.trial_pressure(0, strain, stress)
        for i in range(3):
            stress[i] += pressure
        self.porous.add_tangent(tangent)
        geometry.add_solid_response(stress, tangent, u, form_tangent, force, matrix)
        if self.local_tangent:
            self.local_force = force
            if form_tangent:
                for i in range(len(matrix)):
                    self.local_tangent[i] = matrix[i]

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
        if want_state:
            if self.manzari:
                return manzari_record(self.manzari.value(), want_stress, False, True)
            if self.porous.tag >= 0:
                return self.porous.record(0)
            return self.soil_points.record(0, False, 3, True)
        if self.soil_points.active():
            return self.soil_points.record(0, want_stress, 3)
        if self.manzari:
            return manzari_record(self.manzari.value(), want_stress, False)
        var result: List[Float64] = []
        var response: SoilVector
        if self.pimy_definition >= 0:
            ref state = self.pimy[0]
            response = state.stress_c.vector() if want_stress else state.strain_c
        elif self.pdmy_definition >= 0:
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
        if self.pimy_definition >= 0 and want_stress and components != 6 and self.porous.tag < 0:
            result.append(self.pimy[0].committed_stress_ratio(self.stage))
        if self.pdmy_definition >= 0 and want_stress and components != 6 and self.porous.tag < 0:
            result.append(
                self.pdmy[0].committed_stress_ratio(definitions[self.pdmy_definition], self.stage)
            )
        return result^

    def update_pressure_elastic_parameter(mut self, name: String, value: Float64):
        self.soil_points.pressure_elastic_points[0].update_parameter(name, value)
        if name == "rho":
            # SSPbrickUP caches the solid mass on setDomain but reads density for body forces.
            for i in range(8):
                for axis in range(3):
                    self.external_force[4 * i + axis] = (
                        value * self.geometry.value().body_weights[i] * self.body[axis]
                    )

    def commit(mut self):
        if self.standard:
            self.standard.value().solid.commit()
            return
        self.porous.commit()
        self.soil_points.commit()
        if self.pimy_definition >= 0:
            self.pimy[0].commit(self.stage)
        if self.manzari:
            self.manzari.value().commit(self.stage == 0)
        elif self.pdmy_definition >= 0:
            self.pdmy[0].commit(self.stage)
