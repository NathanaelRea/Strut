from std.collections import List
from std.os import abort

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
    var material: Int
    var stage: Int
    var soil_points: SoilMaterialPoints
    var porous: FluidSolidPorousPoints
    var pimy_definition: Int
    var pimy: List[PressureIndependMultiYieldState]
    var pdmy_definition: Int
    var pdmy: List[PressureDependMultiYieldState]
    var manzari: Optional[ManzariState]
    var geometry: SSPBrickUPGeometry
    var elastic_tangent: SoilTangent
    var density: Float64
    var permeability: SpatialVector
    var body: SpatialVector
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
        pimy_definitions: List[PressureIndependMultiYieldDef],
        definitions: List[PressureDependMultiYieldDef],
    ):
        self.element = element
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
        elif self.pdmy_definition >= 0:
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

        var coordinates = BrickCoordinates(fill=SpatialVector(fill=0.0))
        for i in range(8):
            ref node = nodes[node_pool[node_offset + i]]
            coordinates[i] = SpatialVector(node.x, node.y, node.z)
        self.geometry = SSPBrickUPGeometry(coordinates, self.elastic_tangent)
        self.density = elem.quad_density
        self.permeability = SpatialVector(elem.up_perm_x, elem.up_perm_y, elem.up_perm_z)
        self.body = SpatialVector(elem.quad_body_x, elem.quad_body_y, elem.up_body_z)
        self.external_force = BrickUPVector(fill=0.0)
        self.solid_mass = []
        self.solid_mass.resize(1024, 0.0)
        self.damping = []
        self.damping.resize(1024, 0.0)
        var volume = self.geometry.volume
        for i in range(8):
            for axis in range(3):
                var row = 4 * i + axis
                var mass = material.rho * self.geometry.mass_weights[i]
                self.solid_mass[32 * row + row] = mass
                self.external_force[row] = (
                    material.rho * self.geometry.body_weights[i] * self.body[axis]
                )
                var coupling = -0.125 * volume * self.geometry.gradient[i][axis]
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
                for point in self.geometry.permeability_gradients:
                    for axis in range(3):
                        stabilization += (
                            point.det * point.gradient[i][axis] * point.gradient[j][axis]
                        )
                self.mass[32 * (4 * i + 3) + 4 * j + 3] = (
                    compressibility - elem.up_stabilization * stabilization
                )
        self._form_fluid_terms()

    def _form_fluid_terms(mut self):
        for i in range(8):
            var row = 4 * i + 3
            self.external_force[row] = 0.0
            for axis in range(3):
                self.external_force[row] -= (
                    self.geometry.volume
                    * self.density
                    * self.geometry.gradient[i][axis]
                    * self.permeability[axis]
                    * self.body[axis]
                )
            for j in range(8):
                var coefficient = 0.0
                for point in self.geometry.permeability_gradients:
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
        else:
            abort("permeability axis must be x, y, or z")
        self._form_fluid_terms()

    def evaluate(
        mut self,
        pimy_definitions: List[PressureIndependMultiYieldDef],
        definitions: List[PressureDependMultiYieldDef],
        u: BrickUPVector,
        form_tangent: Bool,
        mut force: BrickUPVector,
        mut matrix: List[Float64],
    ):
        var strain = self.geometry.strain(u)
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
        for i in range(32):
            force[i] = -self.external_force[i]
        self.geometry.add_solid_response(stress, tangent, u, form_tangent, force, matrix)

    def record(
        self,
        want_stress: Bool,
        components: Int,
        u: BrickUPVector,
        definitions: List[PressureDependMultiYieldDef],
    ) -> List[Float64]:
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
            var strain = self.geometry.strain(u)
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
                        value * self.geometry.body_weights[i] * self.body[axis]
                    )

    def commit(mut self):
        self.porous.commit()
        self.soil_points.commit()
        if self.pimy_definition >= 0:
            self.pimy[0].commit(self.stage)
        if self.manzari:
            self.manzari.value().commit(self.stage == 0)
        elif self.pdmy_definition >= 0:
            self.pdmy[0].commit(self.stage)
