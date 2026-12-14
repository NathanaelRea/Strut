from std.collections import List
from std.os import abort
from std.utils import StaticTuple

from materials.manzari_dafalias import ManzariState
from elements.manzari_response import manzari_record, manzari_trial
from materials.pm4sand import PM4SandState, PM4SandTensor, pm4sand_parameter
from elements.pm4sand_plane import pm4sand_plane_tangent
from elements.bbar_quad_up import (
    BbarQuadUPAverage,
    BbarQuadUPPoint,
    bbar_quad_up_average,
    bbar_quad_up_elastic_tangent,
    bbar_quad_up_soil_tangent,
)
from elements.quad4 import PlaneMatrix, quad4_elastic_tangent, quad4_plane_tangent
from materials.initial_state_analysis import InitialStateAnalysisPoint
from elements.quad_up import (
    QuadUPPoint,
    QuadUPShape,
    QuadUPVector,
    quad_up_displacement_dof,
    quad_up_points,
    four_node_quad_up_points,
)
from materials.fluid_solid_porous import FluidSolidPorousPoints
from materials.soil_material_points import SoilMaterialPoints
from elements.ssp_quad_up import ssp_quad_up_lumped_weights, ssp_quad_up_stabilization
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


struct QuadUPAssemblyEntry(Copyable, Movable):
    var element: Int
    var material: Int
    var stabilized: Bool
    var mixed: Bool
    var mixed_points: List[BbarQuadUPPoint]
    var stabilization: List[Float64]
    var stage: Int
    var soil_points: SoilMaterialPoints
    var porous: FluidSolidPorousPoints
    var nodes: Int
    var dofs: Int
    var solid_points: List[QuadUPPoint]
    var pressure_points: List[QuadUPPoint]
    var standard_four_node: Bool
    var fluid_density: Float64
    var solid_density: Float64
    var body_x: Float64
    var body_y: Float64
    var body_x_factor: Float64
    var body_y_factor: Float64
    var perm_x: Float64
    var perm_y: Float64
    var pimy_definition: Int
    var pdmy_definition: Int
    var pimy: List[PressureIndependMultiYieldState]
    var pdmy: List[PressureDependMultiYieldState]
    var pm4sand: List[PM4SandState]
    var manzari: List[ManzariState]
    var elastic_tangent: PlaneMatrix
    var edge_x: StaticTuple[Float64, 4]
    var edge_y: StaticTuple[Float64, 4]
    var edge_pressure: StaticTuple[Float64, 4]
    var side_force: QuadUPVector
    var external_force: QuadUPVector
    var mass: List[Float64]
    var solid_mass: List[Float64]
    var damping: List[Float64]
    var solid_row_mass: QuadUPVector
    var initial_stiffness: List[Float64]
    var initial_state: Optional[InitialStateAnalysisPoint]
    var local_force: QuadUPVector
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
        pdmy_definitions: List[PressureDependMultiYieldDef],
    ):
        self.element = element
        var wrapped = material.type == "InitialStateAnalysisWrapper"
        var wraps_porous = material.type == "FluidSolidPorous"
        self.material = material.base_material if wraps_porous or wrapped else elem.material
        self.porous = FluidSolidPorousPoints(
            elem.material if wraps_porous else -1,
            2,
            material.porous_bulk,
            material.porous_atmospheric,
            1 if elem.type == "SSPquadUP" else elem.node_count,
        )
        self.stage = 1 if material.manzari else 0
        self.pm4sand = []
        self.manzari = []
        self.stabilized = elem.type == "SSPquadUP"
        self.mixed = elem.type == "bbarQuadUP"
        self.standard_four_node = elem.type == "quadUP"
        self.mixed_points = []
        self.stabilization = []
        self.nodes = elem.node_count
        self.dofs = elem.dof_count
        self.soil_points = SoilMaterialPoints(
            material.bounding_cam_clay,
            material.j2_cyclic_bounding_surface,
            1 if self.stabilized else self.nodes,
            cyc_liq_cp_definition=material.cyc_liq_cp,
            cyc_liq_cpsp_definition=material.cyc_liq_cpsp,
            plane_strain=True,
        )
        var x = QuadUPShape(fill=0.0)
        var y = QuadUPShape(fill=0.0)
        for i in range(self.nodes):
            ref node = nodes[node_pool[node_offset + i]]
            x[i] = node.x
            y[i] = node.y
        if self.stabilized:
            var center = QuadUPPoint(4, 0.0, 0.0, 4.0 * elem.thickness, x, y)
            self.solid_points = [center]
            self.pressure_points = [center]
        elif self.standard_four_node:
            # FourNodeQuadUP uses the same bilinear map as FourNodeQuad.
            self.solid_points = four_node_quad_up_points(elem.thickness, x, y)
            self.pressure_points = self.solid_points.copy()
        else:
            self.solid_points = quad_up_points(self.nodes, self.nodes, elem.thickness, x, y)
            self.pressure_points = quad_up_points(4, 4, elem.thickness, x, y)
        var average = BbarQuadUPAverage(QuadUPShape(fill=0.0), QuadUPShape(fill=0.0))
        if self.mixed:
            average = bbar_quad_up_average(self.solid_points)
            for i in range(len(self.solid_points)):
                self.mixed_points.append(BbarQuadUPPoint(self.solid_points[i], average))
                self.pressure_points[i] = average.fluid_gradient(self.pressure_points[i])
        self.fluid_density = elem.quad_density
        self.solid_density = material.rho
        self.body_x = elem.quad_body_x
        self.body_y = elem.quad_body_y
        self.body_x_factor = 1.0
        self.body_y_factor = 1.0
        self.perm_x = elem.up_perm_x
        self.perm_y = elem.up_perm_y
        self.pimy_definition = material.pimy_index
        self.pdmy_definition = material.pdmy_index
        self.pimy = []
        self.pdmy = []
        self.elastic_tangent = PlaneMatrix(fill=0.0)
        self.initial_stiffness = []
        self.initial_state = None
        self.local_force = QuadUPVector(fill=0.0)
        self.local_tangent = []
        if wrapped:
            self.initial_state = InitialStateAnalysisPoint()
        if material.manzari:
            for _ in range(len(self.solid_points)):
                self.manzari.append(ManzariState(material.manzari.value()))
        elif material.pm4sand:
            for _ in range(len(self.solid_points)):
                self.pm4sand.append(PM4SandState(material.pm4sand.value()))
        elif self.pimy_definition >= 0:
            for _ in range(len(self.solid_points)):
                self.pimy.append(
                    PressureIndependMultiYieldState(pimy_definitions[self.pimy_definition])
                )
        elif self.pdmy_definition >= 0:
            for _ in range(len(self.solid_points)):
                self.pdmy.append(
                    PressureDependMultiYieldState(pdmy_definitions[self.pdmy_definition])
                )
        elif not self.soil_points.active():
            self.elastic_tangent = quad4_elastic_tangent(material.E, material.nu, True)

        self.edge_x = StaticTuple[Float64, 4](fill=0.0)
        self.edge_y = StaticTuple[Float64, 4](fill=0.0)
        self.edge_pressure = elem.up_side_pressure
        if self.mixed:
            self.edge_pressure = StaticTuple[Float64, 4](fill=elem.quad_pressure)
        self.side_force = QuadUPVector(fill=0.0)
        self.external_force = QuadUPVector(fill=0.0)
        self.solid_mass = []
        self.solid_mass.resize(self.dofs * self.dofs, 0.0)
        self.solid_row_mass = QuadUPVector(fill=0.0)
        self.damping = []
        self.damping.resize(self.dofs * self.dofs, 0.0)
        if self.stabilized:
            var center = self.solid_points[0]
            var initial = self.elastic_tangent
            if len(self.pm4sand) > 0:
                initial = pm4sand_plane_tangent(self.pm4sand[0], initial=True)
            elif self.pimy_definition >= 0:
                initial = quad4_plane_tangent(self.pimy[0].initial_tangent())
            elif self.pdmy_definition >= 0:
                initial = quad4_plane_tangent(
                    self.pdmy[0].tangent(pdmy_definitions[self.pdmy_definition], 0, 2, True)
                )
            self.stabilization = ssp_quad_up_stabilization(x, y, center, initial)
            var weights = ssp_quad_up_lumped_weights(x, y, elem.thickness, center)
            var porosity = elem.up_void_ratio / (1.0 + elem.up_void_ratio)
            for i in range(4):
                var row = 3 * i
                var mass = weights[i] * material.rho
                self.solid_mass[row * 12 + row] = mass
                self.solid_mass[(row + 1) * 12 + row + 1] = mass
                self.solid_row_mass[row] = mass
                self.solid_row_mass[row + 1] = mass
            self.mass = self.solid_mass.copy()
            for i in range(4):
                var row = 3 * i + 2
                for j in range(4):
                    var col = 3 * j
                    var dx = -0.25 * center.weight * center.dx[j]
                    var dy = -0.25 * center.weight * center.dy[j]
                    self.damping[row * 12 + col] = dx
                    self.damping[col * 12 + row] = dx
                    self.damping[row * 12 + col + 1] = dy
                    self.damping[(col + 1) * 12 + row] = dy
                    if material.rho != 0.0:
                        self.mass[row * 12 + col + 2] = -center.weight * (
                            porosity / (16.0 * elem.up_bulk)
                            + elem.up_stabilization
                            * (center.dx[i] * center.dx[j] + center.dy[i] * center.dy[j])
                        )
        else:
            for point in self.solid_points:
                for i in range(self.nodes):
                    var row = quad_up_displacement_dof(i)
                    var weighted_shape = point.weight * material.rho * point.shape[i]
                    if self.nodes != 9 and not self.standard_four_node:
                        self.external_force[row] += weighted_shape * elem.quad_body_x
                        self.external_force[row + 1] += weighted_shape * elem.quad_body_y
                    for j in range(self.nodes):
                        var col = quad_up_displacement_dof(j)
                        var mass = weighted_shape * point.shape[j]
                        self.solid_mass[row * self.dofs + col] += mass
                        self.solid_mass[(row + 1) * self.dofs + col + 1] += mass
                        self.solid_row_mass[row] += mass
                        self.solid_row_mass[row + 1] += mass
            self.mass = self.solid_mass.copy()
            var coupling_points = (
                self.solid_points.copy() if self.standard_four_node else quad_up_points(
                    self.nodes, 4, elem.thickness, x, y
                )
            )
            var inverse_bulk = 1.0 / elem.up_bulk
            for q in range(4):
                var p = self.pressure_points[q]
                var coupling = coupling_points[q]
                for i in range(4):
                    var row = 3 * i + 2
                    for j in range(4):
                        var col = 3 * j + 2
                        if self.nodes == 9 or self.standard_four_node:
                            self.mass[row * self.dofs + col] += (
                                -p.weight * inverse_bulk * p.shape[i] * p.shape[j]
                            )
                        else:
                            self.mass[row * self.dofs + col] -= (
                                p.weight * p.shape[i] * p.shape[j] / elem.up_bulk
                            )
                    for j in range(self.nodes):
                        var col = quad_up_displacement_dof(j)
                        var gradient_x = average.dx[j] if self.mixed else coupling.dx[j]
                        var gradient_y = average.dy[j] if self.mixed else coupling.dy[j]
                        var dx = -coupling.weight * gradient_x * p.shape[i]
                        var dy = -coupling.weight * gradient_y * p.shape[i]
                        self.damping[row * self.dofs + col] += dx
                        self.damping[col * self.dofs + row] += dx
                        self.damping[row * self.dofs + col + 1] += dy
                        self.damping[(col + 1) * self.dofs + row] += dy

        self._form_fluid_terms()
        if self.stabilized or self.mixed:
            for i in range(4):
                var j = (i + 1) % 4
                self.edge_x[i] = 0.5 * elem.thickness * (y[j] - y[i])
                self.edge_y[i] = -0.5 * elem.thickness * (x[j] - x[i])
            self._form_edge_force()
            self._form_body_force()
        elif self.standard_four_node:
            self.edge_pressure = StaticTuple[Float64, 4](fill=elem.quad_pressure)
            for i in range(4):
                var j = (i + 1) % 4
                self.edge_x[i] = 0.5 * elem.thickness * (y[j] - y[i])
                self.edge_y[i] = -0.5 * elem.thickness * (x[j] - x[i])
            self._form_edge_force()
        elif elem.quad_pressure != 0.0:
            for i in range(4):
                var j = (i + 1) % 4
                var fx = 0.5 * elem.thickness * elem.quad_pressure * (y[j] - y[i])
                var fy = -0.5 * elem.thickness * elem.quad_pressure * (x[j] - x[i])
                self.external_force[3 * i] += fx
                self.external_force[3 * j] += fx
                self.external_force[3 * i + 1] += fy
                self.external_force[3 * j + 1] += fy

    def _form_edge_force(mut self):
        self.side_force = QuadUPVector(fill=0.0)
        for i in range(4):
            var j = (i + 1) % 4
            var fx = self.edge_pressure[i] * self.edge_x[i]
            var fy = self.edge_pressure[i] * self.edge_y[i]
            self.side_force[3 * i] += fx
            self.side_force[3 * j] += fx
            self.side_force[3 * i + 1] += fy
            # SSPquadUP assigns this lower-side term to the pressure DOF.
            self.side_force[2 if self.stabilized and i == 0 else 3 * j + 1] += fy

    def apply_body_factors(mut self, x_factor: Float64, y_factor: Float64):
        if self.body_x_factor != x_factor or self.body_y_factor != y_factor:
            self.body_x_factor = x_factor
            self.body_y_factor = y_factor
            self._form_body_force()
            self._form_fluid_terms()

    def _form_body_force(mut self):
        if self.nodes == 9 or self.standard_four_node:
            return
        for i in range(4):
            self.external_force[3 * i] = (
                self.solid_row_mass[3 * i] * self.body_x * self.body_x_factor
            )
            self.external_force[3 * i + 1] = (
                self.solid_row_mass[3 * i + 1] * self.body_y * self.body_y_factor
            )

    def update_quad_up_parameter(mut self, parameter: String, value: Float64):
        if parameter == "rho":
            self.fluid_density = value
            self._form_fluid_terms()
            return
        if parameter == "pressure":
            self.edge_pressure = StaticTuple[Float64, 4](fill=value)
        elif parameter == "b1":
            self.body_x = value
        elif parameter == "b2":
            self.body_y = value
        elif parameter == "pressureLowerSide":
            self.edge_pressure[0] = value
        elif parameter == "pressureRightSide":
            self.edge_pressure[1] = value
        elif parameter == "pressureUpperSide":
            self.edge_pressure[2] = value
        elif parameter == "pressureLeftSide":
            self.edge_pressure[3] = value
        else:
            abort("unsupported u-p quadrilateral parameter: " + parameter)
        if parameter == "b1" or parameter == "b2":
            self._form_body_force()
            self._form_fluid_terms()
        else:
            self._form_edge_force()

    def _form_fluid_terms(mut self):
        for i in range(4):
            var row = 3 * i + 2
            self.external_force[row] = 0.0
            for point in self.pressure_points:
                self.external_force[row] -= (
                    point.weight
                    * self.fluid_density
                    * (
                        self.perm_x * self.body_x * self.body_x_factor * point.dx[i]
                        + self.perm_y * self.body_y * self.body_y_factor * point.dy[i]
                    )
                )
            for j in range(4):
                var col = 3 * j + 2
                var damping = 0.0
                for point in self.pressure_points:
                    damping -= point.weight * (
                        self.perm_x * point.dx[i] * point.dx[j]
                        + self.perm_y * point.dy[i] * point.dy[j]
                    )
                self.damping[row * self.dofs + col] = damping

    def update_permeability(mut self, axis: String, value: Float64):
        if value < 0.0:
            abort("permeability must be nonnegative")
        if axis == "x":
            self.perm_x = value
        elif axis == "y":
            self.perm_y = value
        else:
            abort("permeability axis must be x or y")
        self._form_fluid_terms()

    @always_inline
    def newmark_damping(
        self, index: Int, alpha_m: Float64, beta_k: Float64, beta_k_init: Float64 = 0.0
    ) -> Float64:
        # NineFourNodeQuadUP::getDamp adds current stiffness and solid mass
        # damping before the displacement-pressure and permeability terms.
        var value = beta_k * self.local_tangent[index]
        if beta_k_init != 0.0:
            value += beta_k_init * self.initial_stiffness[index]
        value += alpha_m * self.solid_mass[index]
        value += self.damping[index]
        return value

    @always_inline
    def _set_pm4sand_trial(mut self, point: Int, strain: SoilVector):
        self.pm4sand[point].set_trial(
            PM4SandTensor(strain[0], strain[1], strain[3], 0.0), self.stage == 0
        )

    def update_pm4sand_trial(mut self, u: QuadUPVector):
        for point in range(len(self.pm4sand)):
            self._set_pm4sand_trial(point, self.material_strain(point, u))

    def evaluate(
        mut self,
        pimy_definitions: List[PressureIndependMultiYieldDef],
        pdmy_definitions: List[PressureDependMultiYieldDef],
        u: QuadUPVector,
        form_tangent: Bool,
        mut force: QuadUPVector,
        mut matrix: List[Float64],
    ):
        for i in range(self.dofs):
            force[i] = -self.external_force[i]
            if not self.standard_four_node:
                force[i] -= self.side_force[i]
        if form_tangent:
            matrix.resize(self.dofs * self.dofs, 0.0)
            for i in range(len(matrix)):
                matrix[i] = 0.0
        if self.stabilized:
            for i in range(self.dofs):
                for j in range(self.dofs):
                    var index = i * self.dofs + j
                    force[i] += self.stabilization[index] * u[j]
                    if form_tangent:
                        matrix[index] = self.stabilization[index]
        var tangent = self.elastic_tangent
        var body_x = self.body_x * self.body_x_factor
        var body_y = self.body_y * self.body_y_factor
        for i in range(len(self.solid_points)):
            var point = self.solid_points[i]
            var strain = self.material_strain(i, u)
            var stress = SoilVector(fill=0.0)
            var soil_tangent = SoilTangent(fill=0.0)
            if len(self.pm4sand) != 0:
                self._set_pm4sand_trial(i, strain)
                ref state = self.pm4sand[i]
                var t = state.stress()
                stress[0] = t[0]
                stress[1] = t[1]
                stress[3] = t[2]
                if form_tangent:
                    tangent = pm4sand_plane_tangent(state)
            elif len(self.manzari) != 0:
                ref state = self.manzari[i]
                stress = manzari_trial(state, strain, self.stage)
                if form_tangent:
                    soil_tangent = state.tangent()
                    tangent = quad4_plane_tangent(soil_tangent)
            elif self.pimy_definition >= 0:
                ref definition = pimy_definitions[self.pimy_definition]
                ref state = self.pimy[i]
                state.set_trial_strain(definition, self.stage, strain)
                stress = state.stress_t.vector()
                if form_tangent:
                    soil_tangent = state.tangent(definition, self.stage)
                    tangent = quad4_plane_tangent(soil_tangent)
            elif self.pdmy_definition >= 0:
                ref definition = pdmy_definitions[self.pdmy_definition]
                ref state = self.pdmy[i]
                state.set_trial_strain(definition, self.stage, strain)
                stress = state.stress_t.vector()
                if form_tangent:
                    soil_tangent = state.tangent(definition, self.stage, 3 if self.mixed else 2)
                    tangent = quad4_plane_tangent(soil_tangent)
            elif self.soil_points.active():
                self.soil_points.step(i, strain)
                stress = self.soil_points.stress(i)
                if form_tangent:
                    soil_tangent = self.soil_points.tangent(i)
                    tangent = quad4_plane_tangent(soil_tangent)
            else:
                stress[0] = tangent[0] * strain[0] + tangent[1] * strain[1]
                stress[1] = tangent[3] * strain[0] + tangent[4] * strain[1]
                stress[3] = tangent[8] * strain[3]
            var pressure = self.porous.trial_pressure(i, strain, stress)
            stress[0] += pressure
            stress[1] += pressure
            self.porous.add_tangent(soil_tangent)
            if self.porous.stage != 0:
                tangent[0] += self.porous.bulk
                tangent[1] += self.porous.bulk
                tangent[3] += self.porous.bulk
                tangent[4] += self.porous.bulk
            if self.mixed:
                var elastic = (
                    self.pimy_definition < 0
                    and self.pdmy_definition < 0
                    and not self.manzari
                    and not self.pm4sand
                    and not self.soil_points.active()
                )
                if elastic:
                    # The elastic material retains its three-component response.
                    stress[2] = stress[3]
                    stress[3] = 0.0
                self.mixed_points[i].add_force(stress, force)
                if form_tangent:
                    var mixed_tangent = bbar_quad_up_elastic_tangent(
                        tangent
                    ) if elastic else bbar_quad_up_soil_tangent(soil_tangent)
                    self.mixed_points[i].add_stiffness(mixed_tangent, matrix)
                continue
            for j in range(self.nodes):
                var row = quad_up_displacement_dof(j)
                force[row] += point.weight * (point.dx[j] * stress[0] + point.dy[j] * stress[3])
                force[row + 1] += point.weight * (point.dy[j] * stress[1] + point.dx[j] * stress[3])
                if self.nodes == 9 or self.standard_four_node:
                    # The standard u-p elements combine stress and gravity at each point.
                    var density_shape = point.shape[j] * self.solid_density
                    force[row] -= point.weight * (density_shape * body_x)
                    force[row + 1] -= point.weight * (density_shape * body_y)
            if form_tangent:
                point.add_stiffness(self.nodes, self.dofs, tangent, matrix)

        if self.standard_four_node:
            for i in range(self.dofs):
                force[i] -= self.side_force[i]
        if len(self.local_tangent) != 0:
            self.local_force = force
            if form_tangent:
                for i in range(len(matrix)):
                    self.local_tangent[i] = matrix[i]

    def apply_pm4sand_parameter(mut self, name: String, value: Float64, point: Int):
        for i in range(len(self.pm4sand)):
            if point < 0 or point == i:
                pm4sand_parameter(self.pm4sand[i], name, value, self.stage == 0)

    def point_strain(self, point: Int, u: QuadUPVector) -> SoilVector:
        if self.mixed:
            return self.mixed_points[point].strain(u)
        if self.stabilized:
            return self.solid_points[point].strain[True](self.nodes, u)
        return self.solid_points[point].strain(self.nodes, u)

    def material_strain(self, point: Int, u: QuadUPVector) -> SoilVector:
        var strain = self.point_strain(point, u)
        if self.initial_state:
            return self.initial_state.value().material_strain(strain)
        return strain

    def capture_initial_state(mut self):
        if self.initial_state:
            var strain = (
                self.pimy[0].strain_c if self.pimy_definition
                >= 0 else self.pdmy[0].strain_c.vector()
            )
            if self.pdmy_definition >= 0:
                for i in range(3, 6):
                    strain[i] *= 2.0
            self.initial_state.value().capture(strain)

    def stabilized_stiffness(
        mut self,
        pimy_definitions: List[PressureIndependMultiYieldDef],
        pdmy_definitions: List[PressureDependMultiYieldDef],
        mut matrix: List[Float64],
    ):
        var tangent = self.elastic_tangent
        if self.manzari:
            tangent = quad4_plane_tangent(self.manzari[0].tangent())
        elif self.pm4sand:
            tangent = pm4sand_plane_tangent(self.pm4sand[0])
        elif self.pimy_definition >= 0:
            tangent = quad4_plane_tangent(
                self.pimy[0].tangent(pimy_definitions[self.pimy_definition], self.stage)
            )
        elif self.pdmy_definition >= 0:
            tangent = quad4_plane_tangent(
                self.pdmy[0].tangent(pdmy_definitions[self.pdmy_definition], self.stage, 2)
            )
        elif self.soil_points.active():
            tangent = quad4_plane_tangent(self.soil_points.tangent(0))
        if self.porous.stage != 0:
            tangent[0] += self.porous.bulk
            tangent[1] += self.porous.bulk
            tangent[3] += self.porous.bulk
            tangent[4] += self.porous.bulk
        matrix = self.stabilization.copy()
        self.solid_points[0].add_stiffness(self.nodes, self.dofs, tangent, matrix)

    def commit(mut self):
        self.porous.commit()
        self.soil_points.commit()
        for i in range(len(self.manzari)):
            self.manzari[i].commit(self.stage == 0)
        for i in range(len(self.pm4sand)):
            self.pm4sand[i].commit(self.stage == 0)
        for i in range(len(self.pimy)):
            self.pimy[i].commit(self.stage)
        for i in range(len(self.pdmy)):
            self.pdmy[i].commit(self.stage)

    def initial_stiffness_difference(
        mut self,
        pimy_definitions: List[PressureIndependMultiYieldDef],
        pdmy_definitions: List[PressureDependMultiYieldDef],
        mut difference: List[Float64],
    ):
        # OpenSees caches getInitialStiff() on its first use. Subtract the
        # already-assembled current stiffness while retaining the cached one.
        var initialize = len(self.initial_stiffness) == 0
        var entries = self.dofs * self.dofs
        self.initial_stiffness.resize(entries, 0.0)
        difference.resize(entries, 0.0)
        for i in range(entries):
            difference[i] = 0.0
        if self.stabilized:
            return
        if self.mixed:
            self._mixed_initial_difference(
                pimy_definitions, pdmy_definitions, initialize, difference
            )
            return
        for i in range(len(self.solid_points)):
            var point = self.solid_points[i]
            var current = self.elastic_tangent
            var initial = self.elastic_tangent
            if len(self.manzari) != 0:
                current = quad4_plane_tangent(self.manzari[i].tangent())
                if initialize:
                    initial = quad4_plane_tangent(self.manzari[i].tangent(initial=True))
            elif len(self.pm4sand) != 0:
                current = pm4sand_plane_tangent(self.pm4sand[i])
                if initialize:
                    initial = pm4sand_plane_tangent(self.pm4sand[i], initial=True)
            elif self.pimy_definition >= 0:
                ref material = pimy_definitions[self.pimy_definition]
                ref state = self.pimy[i]
                current = quad4_plane_tangent(state.tangent(material, self.stage))
                if initialize:
                    initial = quad4_plane_tangent(state.initial_tangent())
            elif self.pdmy_definition >= 0:
                ref material = pdmy_definitions[self.pdmy_definition]
                ref state = self.pdmy[i]
                current = quad4_plane_tangent(state.tangent(material, self.stage, 2))
                if initialize:
                    initial = quad4_plane_tangent(state.tangent(material, self.stage, 2, True))
            elif self.soil_points.active():
                current = quad4_plane_tangent(self.soil_points.tangent(i))
                initial = quad4_plane_tangent(self.soil_points.initial_tangent(i))
            if self.porous.stage != 0:
                current[0] += self.porous.bulk
                current[1] += self.porous.bulk
                current[3] += self.porous.bulk
                current[4] += self.porous.bulk
            point.add_stiffness(self.nodes, self.dofs, current, difference)
            if initialize:
                point.add_stiffness(self.nodes, self.dofs, initial, self.initial_stiffness)
        for i in range(entries):
            difference[i] = self.initial_stiffness[i] - difference[i]

    def _mixed_initial_difference(
        mut self,
        pimy_definitions: List[PressureIndependMultiYieldDef],
        pdmy_definitions: List[PressureDependMultiYieldDef],
        initialize: Bool,
        mut difference: List[Float64],
    ):
        for i in range(len(self.mixed_points)):
            var current = bbar_quad_up_elastic_tangent(self.elastic_tangent)
            var initial = current
            if self.pimy_definition >= 0:
                ref material = pimy_definitions[self.pimy_definition]
                ref state = self.pimy[i]
                current = bbar_quad_up_soil_tangent(state.tangent(material, self.stage))
                if initialize:
                    initial = bbar_quad_up_soil_tangent(state.initial_tangent())
            elif self.pdmy_definition >= 0:
                ref material = pdmy_definitions[self.pdmy_definition]
                ref state = self.pdmy[i]
                current = bbar_quad_up_soil_tangent(state.tangent(material, self.stage, 3))
                if initialize:
                    initial = bbar_quad_up_soil_tangent(
                        state.tangent(material, self.stage, 3, True)
                    )
            self.mixed_points[i].add_stiffness(current, difference)
            if initialize:
                self.mixed_points[i].add_stiffness(initial, self.initial_stiffness)
        for i in range(len(difference)):
            difference[i] = self.initial_stiffness[i] - difference[i]

    def record(
        self,
        point: Int,
        want_stress: Bool,
        components: Int,
        u: QuadUPVector,
        pdmy_definitions: List[PressureDependMultiYieldDef],
    ) -> List[Float64]:
        if point < 0 or point >= len(self.solid_points):
            abort("u-p material recorder integration point out of range")
        if self.soil_points.active():
            return self.soil_points.record(point, want_stress, 2)
        if len(self.pm4sand) != 0:
            ref state = self.pm4sand[point]
            var value = -(
                state.committed.stress + state.offset
            ) if want_stress else -state.committed_strain
            return [value[0], value[1], value[2]]
        if len(self.manzari) != 0:
            return manzari_record(self.manzari[point], want_stress, True)
        if self.pimy_definition >= 0:
            ref state = self.pimy[point]
            if want_stress:
                var stress = state.stress_c.vector()
                if self.porous.tag >= 0 or state.clay or (self.stabilized and components == 3):
                    return [stress[0], stress[1], stress[3]]
                return [
                    stress[0],
                    stress[1],
                    stress[2],
                    stress[3],
                    state.committed_stress_ratio(self.stage),
                ]
            var strain = state.strain_c
            return [strain[0], strain[1], strain[3]]
        if self.pdmy_definition >= 0:
            ref state = self.pdmy[point]
            if want_stress:
                var stress = state.stress_c.vector()
                if self.porous.tag >= 0 or components == 3:
                    return [stress[0], stress[1], stress[3]]
                if components == 4:
                    return [stress[0], stress[1], stress[2], stress[3]]
                ref defn = pdmy_definitions[self.pdmy_definition]
                return [
                    stress[0],
                    stress[1],
                    stress[2],
                    stress[3],
                    state.committed_stress_ratio(defn, self.stage),
                ]
            var strain = state.strain_c.vector()
            return [strain[0], strain[1], 2.0 * strain[3]]
        var strain = self.point_strain(point, u)
        if not want_stress:
            return [strain[0], strain[1], strain[3]]
        var tangent = self.elastic_tangent
        return [
            tangent[0] * strain[0] + tangent[1] * strain[1],
            tangent[3] * strain[0] + tangent[4] * strain[1],
            tangent[8] * strain[3],
        ]
