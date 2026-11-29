from solver.assembly.coupled_section_cache import CoupledSectionCache
from solver.assembly.frame_mass import FrameMass
from elements.beam_contact2d import BeamContact2D, ContactDofs, ContactVector, Point2d
from tag_types import ElementTypeTag
from solver.assembly.continuum_cache import ContinuumAssemblyCache
from solver.assembly.parallel_elements import ParallelElementWork
from std.collections import List
from std.os import abort
from materials.fluid_solid_porous import FluidSolidPorousPoints
from materials.soil_material_points import SoilMaterialPoints
from materials.initial_state_analysis import InitialStateAnalysisPoint

from elements.quad4 import (
    PlaneMatrix,
    QuadMatrix,
    QuadPoint,
    QuadVector,
    quad4_elastic_tangent,
    quad4_plane_tangent,
    quad4_points,
)
from materials.pressure_depend_multi_yield import (
    PressureDependMultiYieldDef,
    PressureDependMultiYieldState,
)
from materials.pressure_independ_multi_yield import (
    PressureIndependMultiYieldDef,
    PressureIndependMultiYieldState,
)
from elements.quad_up import QuadUPVector
from elements.ssp_brick_up import BrickUPVector
from solver.assembly.ssp_brick_up_cache import SSPBrickUPAssemblyEntry
from solver.assembly.quad_up_cache import QuadUPAssemblyEntry
from solver.assembly.shell_cache import ShellAssemblyCache
from solver.sparse_pattern import SparseAssembler, zero_values
from solver.run_case.input_types import ElementInput, MaterialInput, NodeInput
from solver.assembly.stiffness_internal_shared import _elem_dof


struct QuadAssemblyEntry(Copyable, Movable):
    var points: List[QuadPoint]
    var elastic_tangent: PlaneMatrix
    var soil: List[PressureIndependMultiYieldState]
    var pressure_dependent_soil: List[PressureDependMultiYieldState]
    var initial_state_points: List[InitialStateAnalysisPoint]
    var material: Int
    var soil_definition: Int
    var pressure_dependent_definition: Int
    var stage: Int
    var soil_points: SoilMaterialPoints
    var porous: FluidSolidPorousPoints
    var body_x: Float64
    var body_y: Float64
    var pressure_force: QuadVector
    var mass: QuadVector

    def __init__(
        out self,
        elem: ElementInput,
        nodes: List[NodeInput],
        material: MaterialInput,
        soil_definitions: List[PressureIndependMultiYieldDef],
        pressure_dependent_definitions: List[PressureDependMultiYieldDef],
    ):
        var x: List[_] = [
            nodes[elem.node_index_1].x,
            nodes[elem.node_index_2].x,
            nodes[elem.node_index_3].x,
            nodes[elem.node_index_4].x,
        ]
        var y: List[_] = [
            nodes[elem.node_index_1].y,
            nodes[elem.node_index_2].y,
            nodes[elem.node_index_3].y,
            nodes[elem.node_index_4].y,
        ]
        self.points = quad4_points(x, y, elem.thickness)
        var wraps_initial_state = material.type == "InitialStateAnalysisWrapper"
        var wraps_porous = material.type == "FluidSolidPorous"
        self.material = (
            material.base_material if wraps_initial_state or wraps_porous else elem.material
        )
        self.porous = FluidSolidPorousPoints(
            elem.material if wraps_porous else -1,
            2,
            material.porous_bulk,
            material.porous_atmospheric,
            4,
        )
        self.soil_definition = material.pimy_index
        self.pressure_dependent_definition = material.pdmy_index
        self.stage = 0
        self.soil_points = SoilMaterialPoints(
            material.bounding_cam_clay,
            material.j2_cyclic_bounding_surface,
            4,
            cyc_liq_cp_definition=material.cyc_liq_cp,
            cyc_liq_cpsp_definition=material.cyc_liq_cpsp,
            plane_strain=True,
        )
        self.body_x = elem.quad_body_x
        self.body_y = elem.quad_body_y
        self.pressure_force = QuadVector(fill=0.0)
        self.mass = QuadVector(fill=0.0)
        self.soil = []
        self.pressure_dependent_soil = []
        self.initial_state_points = []
        if wraps_initial_state:
            self.initial_state_points.resize(4, InitialStateAnalysisPoint())
        self.elastic_tangent = PlaneMatrix(fill=0.0)
        if self.soil_definition >= 0:
            ref definition = soil_definitions[self.soil_definition]
            for _ in range(4):
                self.soil.append(PressureIndependMultiYieldState(definition))
        elif self.pressure_dependent_definition >= 0:
            ref definition = pressure_dependent_definitions[self.pressure_dependent_definition]
            for _ in range(4):
                self.pressure_dependent_soil.append(PressureDependMultiYieldState(definition))
        elif not self.soil_points.active():
            self.elastic_tangent = quad4_elastic_tangent(
                material.E, material.nu, elem.formulation == "PlaneStrain"
            )

        var density = material.rho
        if elem.quad_density != 0.0:
            density = elem.quad_density
        for i in range(4):
            var j = (i + 1) % 4
            var fx = 0.5 * elem.quad_pressure * (y[j] - y[i])
            var fy = -0.5 * elem.quad_pressure * (x[j] - x[i])
            self.pressure_force[2 * i] += fx
            self.pressure_force[2 * j] += fx
            self.pressure_force[2 * i + 1] += fy
            self.pressure_force[2 * j + 1] += fy
            for point in self.points:
                var mass = point.shape[i] * (density * point.weight)
                self.mass[2 * i] += mass
                self.mass[2 * i + 1] += mass

    def evaluate(
        mut self,
        soil_definitions: List[PressureIndependMultiYieldDef],
        pressure_dependent_definitions: List[PressureDependMultiYieldDef],
        u: QuadVector,
        form_tangent: Bool,
        mut force: QuadVector,
        mut matrix: QuadMatrix,
    ):
        var tangent = self.elastic_tangent
        for i in range(8):
            force[i] = -self.pressure_force[i]
        for i in range(4):
            var point = self.points[i]
            var strain = point.strain(u)
            if len(self.initial_state_points) != 0:
                strain = self.initial_state_points[i].material_strain(strain)
            var stress = strain
            if self.soil_definition >= 0:
                ref definition = soil_definitions[self.soil_definition]
                ref state = self.soil[i]
                state.set_trial_strain(definition, self.stage, strain)
                stress = state.stress_t.vector()
                if form_tangent:
                    tangent = quad4_plane_tangent(state.tangent(definition, self.stage))
            elif self.pressure_dependent_definition >= 0:
                ref definition = pressure_dependent_definitions[self.pressure_dependent_definition]
                ref state = self.pressure_dependent_soil[i]
                state.set_trial_strain(definition, self.stage, strain)
                stress = state.stress_t.vector()
                if form_tangent:
                    tangent = quad4_plane_tangent(state.tangent(definition, self.stage, 2))
            elif self.soil_points.active():
                self.soil_points.step(i, strain)
                stress = self.soil_points.stress(i)
                if form_tangent:
                    tangent = quad4_plane_tangent(self.soil_points.tangent(i))
            else:
                stress[0] = tangent[0] * strain[0] + tangent[1] * strain[1]
                stress[1] = tangent[3] * strain[0] + tangent[4] * strain[1]
                stress[3] = tangent[8] * strain[3]
            var pressure = self.porous.trial_pressure(i, strain, stress)
            stress[0] += pressure
            stress[1] += pressure
            if self.porous.stage != 0:
                tangent[0] += self.porous.bulk
                tangent[1] += self.porous.bulk
                tangent[3] += self.porous.bulk
                tangent[4] += self.porous.bulk
            point.add_force(stress, self.body_x, self.body_y, force)
            if form_tangent:
                point.add_stiffness(tangent, matrix)

    def record(
        self,
        point: Int,
        want_stress: Bool,
        stress_components: Int,
        u: QuadVector,
        pressure_dependent_definitions: List[PressureDependMultiYieldDef],
    ) -> List[Float64]:
        if self.soil_points.active():
            return self.soil_points.record(point, want_stress, 2)
        if self.soil_definition >= 0:
            ref state = self.soil[point]
            if want_stress:
                var s = state.stress_c.vector()
                if self.porous.tag >= 0 or state.clay or stress_components == 3:
                    return [s[0], s[1], s[3]]
                if stress_components == 4:
                    return [s[0], s[1], s[2], s[3]]
                return [s[0], s[1], s[2], s[3], state.committed_stress_ratio(self.stage)]
            var strain = state.strain_c
            return [strain[0], strain[1], strain[3]]
        if self.pressure_dependent_definition >= 0:
            ref state = self.pressure_dependent_soil[point]
            if want_stress:
                var s = state.stress_c.vector()
                if self.porous.tag >= 0 or stress_components == 3:
                    return [s[0], s[1], s[3]]
                if stress_components == 4:
                    return [s[0], s[1], s[2], s[3]]
                ref definition = pressure_dependent_definitions[self.pressure_dependent_definition]
                return [
                    s[0],
                    s[1],
                    s[2],
                    s[3],
                    state.committed_stress_ratio(definition, self.stage),
                ]
            var strain = state.strain_c.vector()
            return [strain[0], strain[1], 2.0 * strain[3]]
        var strain = self.points[point].strain(u)
        if not want_stress:
            return [strain[0], strain[1], strain[3]]
        var D = self.elastic_tangent
        return [
            D[0] * strain[0] + D[1] * strain[1],
            D[3] * strain[0] + D[4] * strain[1],
            D[8] * strain[3],
        ]

    def commit(mut self):
        self.porous.commit()
        self.soil_points.commit()
        for i in range(len(self.soil)):
            self.soil[i].commit(self.stage)
        for i in range(len(self.pressure_dependent_soil)):
            self.pressure_dependent_soil[i].commit(self.stage)


struct SurfaceAssemblyCache(Movable):
    var material_committed_time: Float64
    var material_trial_time: Float64
    var coupled_sections: CoupledSectionCache
    var shell: ShellAssemblyCache
    var frame_masses: List[FrameMass]
    var continuum: ContinuumAssemblyCache
    var sfi_wall_indices: List[Int]
    var quad_work: ParallelElementWork
    var quads: List[QuadAssemblyEntry]
    var contacts: List[BeamContact2D]
    var contact_index: List[Int]
    var contact_friction: Bool
    var quad_index: List[Int]
    var up_quads: List[QuadUPAssemblyEntry]
    var up_quad_index: List[Int]
    var up_bricks: List[SSPBrickUPAssemblyEntry]
    var up_brick_index: List[Int]
    var has_soil_points: Bool
    var has_cyclic_soil: Bool
    var has_viscous_j2: Bool
    var j2_time: Float64
    var j2_committed_time: Float64
    var pimy_definitions: List[PressureIndependMultiYieldDef]
    var pdmy_definitions: List[PressureDependMultiYieldDef]

    def __init__(out self):
        self.material_committed_time = 0.0
        self.material_trial_time = 0.0
        self.coupled_sections = CoupledSectionCache()
        self.shell = ShellAssemblyCache()
        self.frame_masses = []
        self.continuum = ContinuumAssemblyCache()
        self.sfi_wall_indices = []
        self.quad_work = ParallelElementWork()
        self.quads = []
        self.contacts = []
        self.contact_index = []
        self.contact_friction = True
        self.quad_index = []
        self.up_quads = []
        self.up_quad_index = []
        self.up_bricks = []
        self.up_brick_index = []
        self.has_soil_points = False
        self.has_cyclic_soil = False
        self.has_viscous_j2 = False
        self.j2_time = 0.0
        self.j2_committed_time = 0.0
        self.pimy_definitions = []
        self.pdmy_definitions = []

    def prepare_quads(
        mut self,
        indices: List[Int],
        elements: List[ElementInput],
        nodes: List[NodeInput],
        materials: List[MaterialInput],
        node_offsets: List[Int],
        node_pool: List[Int],
    ):
        for material in materials:
            self.has_soil_points = (
                self.has_soil_points
                or Bool(material.bounding_cam_clay)
                or Bool(material.j2_cyclic_bounding_surface)
            )
            self.has_cyclic_soil = (
                self.has_cyclic_soil or Bool(material.cyc_liq_cp) or Bool(material.cyc_liq_cpsp)
            )
            self.has_soil_points = (
                self.has_soil_points
                or Bool(material.pressure_dependent_elastic)
                or self.has_cyclic_soil
            )
            if (
                material.j2_cyclic_bounding_surface
                and material.j2_cyclic_bounding_surface.value().viscosity != 0.0
            ):
                self.has_viscous_j2 = True
        if len(indices) == 0:
            return
        self.quad_index.resize(len(elements), -1)
        self.contact_index.resize(len(elements), -1)
        self.up_quad_index.resize(len(elements), -1)
        self.up_brick_index.resize(len(elements), -1)
        for e in indices:
            ref elem = elements[e]
            if elem.type_tag == ElementTypeTag.SSPBrickUP:
                self.up_brick_index[e] = len(self.up_bricks)
                self.up_bricks.append(
                    SSPBrickUPAssemblyEntry(
                        e,
                        elem,
                        nodes,
                        node_pool,
                        node_offsets[e],
                        materials[elem.material],
                        self.pimy_definitions,
                        self.pdmy_definitions,
                    )
                )
                continue
            if elem.type_tag == ElementTypeTag.QuadUP:
                self.up_quad_index[e] = len(self.up_quads)
                self.up_quads.append(
                    QuadUPAssemblyEntry(
                        e,
                        elem,
                        nodes,
                        node_pool,
                        node_offsets[e],
                        materials[elem.material],
                        self.pimy_definitions,
                        self.pdmy_definitions,
                    )
                )
                continue
            if elem.type_tag == ElementTypeTag.BeamContact2D:
                self.contact_index[e] = len(self.contacts)
                var dofs = ContactDofs(fill=0)
                for i in range(10):
                    dofs[i] = _elem_dof(elem, i)
                var a = nodes[elem.node_index_1]
                var b = nodes[elem.node_index_2]
                var secondary = nodes[elem.node_index_3]
                ref parameters = materials[elem.material].contact_parameters
                self.contacts.append(
                    BeamContact2D(
                        e,
                        dofs,
                        Point2d(a.x, a.y),
                        Point2d(b.x, b.y),
                        Point2d(secondary.x, secondary.y),
                        elem.thickness,
                        elem.contact_gap_tol,
                        elem.contact_force_tol,
                        elem.contact_initial,
                        parameters[0],
                        parameters[1],
                        parameters[2],
                        parameters[3],
                    )
                )
                continue
            if elem.type_tag != ElementTypeTag.FourNodeQuad:
                continue
            self.quad_index[e] = len(self.quads)
            self.quads.append(
                QuadAssemblyEntry(
                    elem,
                    nodes,
                    materials[elem.material],
                    self.pimy_definitions,
                    self.pdmy_definitions,
                )
            )

        var max_dofs = 0
        for e in indices:
            max_dofs = max(max_dofs, elements[e].dof_count)
        # Bound a batch of 32-DOF u-p matrices to about 2 MB.
        self.quad_work = ParallelElementWork(
            min(256, len(indices)), max_dofs * max_dofs, max_dofs, 0, 512
        )
        self.quad_work.plan.cumulative.reserve(len(indices) + 1)
        for e in indices:
            ref elem = elements[e]
            var work = elem.dof_count * elem.dof_count // 4
            if self.quad_index[e] >= 0:
                ref quad = self.quads[self.quad_index[e]]
                work += 256 * (len(quad.soil) + len(quad.pressure_dependent_soil))
            elif self.up_quad_index[e] >= 0:
                ref quad = self.up_quads[self.up_quad_index[e]]
                work += 256 * (len(quad.pimy) + len(quad.pdmy))
            elif self.up_brick_index[e] >= 0:
                work += 256 * len(self.up_bricks[self.up_brick_index[e]].pdmy)
            self.quad_work.plan.append(work)

    def evaluate_contact(
        mut self, element: Int, u: List[Float64], form_tangent: Bool, mut tangent: List[Float64]
    ) -> ContactVector:
        return self.contacts[self.contact_index[element]].evaluate(
            u, self.contact_friction, form_tangent, tangent
        )

    def evaluate_up(
        mut self,
        element: Int,
        dof_offset: Int,
        dof_pool: List[Int],
        u: List[Float64],
        tangent: Bool,
        mut force: QuadUPVector,
        mut matrix: List[Float64],
    ):
        ref entry = self.up_quads[self.up_quad_index[element]]
        var local_u = QuadUPVector(fill=0.0)
        for i in range(entry.dofs):
            local_u[i] = u[dof_pool[dof_offset + i]]
        entry.evaluate(
            self.pimy_definitions, self.pdmy_definitions, local_u, tangent, force, matrix
        )

    def evaluate_brick_up(
        mut self,
        element: Int,
        dof_offset: Int,
        dof_pool: List[Int],
        u: List[Float64],
        tangent: Bool,
        mut force: BrickUPVector,
        mut matrix: List[Float64],
    ):
        ref entry = self.up_bricks[self.up_brick_index[element]]
        var local_u = BrickUPVector(fill=0.0)
        for i in range(32):
            local_u[i] = u[dof_pool[dof_offset + i]]
        entry.evaluate(
            self.pimy_definitions, self.pdmy_definitions, local_u, tangent, force, matrix
        )

    def add_up_transient_matrices(
        self,
        mut assembler: SparseAssembler,
        dof_offsets: List[Int],
        free_dof_pool: List[Int],
        mut mass: List[Float64],
        mut mass_rayleigh: List[Float64],
        mut damping: List[Float64],
    ):
        zero_values(assembler.values, len(mass))
        for entry in self.up_quads:
            assembler.add_element_matrix_flat(
                entry.element, free_dof_pool, dof_offsets[entry.element], entry.dofs, entry.mass
            )
        for brick in self.up_bricks:
            assembler.add_element_matrix_flat(
                brick.element, free_dof_pool, dof_offsets[brick.element], 32, brick.mass
            )
        for i in range(len(mass)):
            mass[i] += assembler.values[i]

        if len(mass_rayleigh) > 0:
            zero_values(assembler.values, len(mass_rayleigh))
            for entry in self.up_quads:
                assembler.add_element_matrix_flat(
                    entry.element,
                    free_dof_pool,
                    dof_offsets[entry.element],
                    entry.dofs,
                    entry.solid_mass,
                )
            for brick in self.up_bricks:
                assembler.add_element_matrix_flat(
                    brick.element, free_dof_pool, dof_offsets[brick.element], 32, brick.solid_mass
                )
            for i in range(len(mass_rayleigh)):
                mass_rayleigh[i] += assembler.values[i]

        zero_values(assembler.values, len(mass))
        for entry in self.up_quads:
            assembler.add_element_matrix_flat(
                entry.element, free_dof_pool, dof_offsets[entry.element], entry.dofs, entry.damping
            )
        for brick in self.up_bricks:
            assembler.add_element_matrix_flat(
                brick.element, free_dof_pool, dof_offsets[brick.element], 32, brick.damping
            )
        damping = assembler.values.copy()

    def add_up_excitation_mass(
        self, dof_offsets: List[Int], dof_pool: List[Int], mut mass: List[Float64]
    ):
        for entry in self.up_quads:
            for i in range(entry.dofs):
                mass[dof_pool[dof_offsets[entry.element] + i]] += entry.solid_row_mass[i]

        for brick in self.up_bricks:
            for i in range(32):
                mass[dof_pool[dof_offsets[brick.element] + i]] += brick.solid_mass[32 * i + i]

    def replace_quad_up_stiffness_with_initial(
        mut self,
        mut assembler: SparseAssembler,
        dof_offsets: List[Int],
        free_dof_pool: List[Int],
    ):
        var difference: List[Float64] = []
        for i in range(len(self.up_quads)):
            ref entry = self.up_quads[i]
            entry.initial_stiffness_difference(
                self.pimy_definitions, self.pdmy_definitions, difference
            )
            assembler.add_element_matrix_flat(
                entry.element, free_dof_pool, dof_offsets[entry.element], entry.dofs, difference
            )

    def add_up_prescribed_pressure_load(
        self,
        dof_offsets: List[Int],
        dof_pool: List[Int],
        velocity: List[Float64],
        acceleration: List[Float64],
        mut force: List[Float64],
    ):
        for entry in self.up_quads:
            _subtract_prescribed_pressure_force(
                dof_offsets[entry.element],
                dof_pool,
                entry.dofs,
                entry.damping,
                entry.mass,
                velocity,
                acceleration,
                force,
            )
        for brick in self.up_bricks:
            _subtract_prescribed_pressure_force(
                dof_offsets[brick.element],
                dof_pool,
                32,
                brick.damping,
                brick.mass,
                velocity,
                acceleration,
                force,
            )

    def has_coupled_elements(self) -> Bool:
        return len(self.up_quads) > 0 or len(self.up_bricks) > 0

    def has_soil_materials(self) -> Bool:
        return (
            self.has_soil_points or len(self.pimy_definitions) > 0 or len(self.pdmy_definitions) > 0
        )

    def revert_trial(mut self):
        self.shell.revert_trial()
        self.continuum.revert_trial()

    def asd_update_failed(self) -> Bool:
        return self.continuum.asd_update_failed()

    def start_material_time(mut self, time: Float64):
        self.material_committed_time = time
        self.set_material_time(time)

    def set_material_time(mut self, time: Float64):
        self.material_trial_time = time
        var increment = time - self.material_committed_time
        self.shell.material_dt = increment
        self.continuum.material_dt = increment

    def capture_initial_state(mut self):
        for i in range(len(self.quads)):
            ref quad = self.quads[i]
            for gp in range(len(quad.initial_state_points)):
                var strain = quad.soil[gp].strain_c if quad.soil_definition >= 0 else (
                    quad.pressure_dependent_soil[gp].strain_c.vector()
                )
                if quad.pressure_dependent_definition >= 0:
                    for j in range(3, 6):
                        strain[j] *= 2.0
                quad.initial_state_points[gp].capture(strain)

    def commit(mut self, time: Optional[Float64] = None):
        for i in range(len(self.contacts)):
            if not self.contacts[i].removed:
                self.contacts[i].commit()
        self.material_committed_time = time.value() if time else self.material_trial_time
        self.coupled_sections.commit()
        self.shell.commit_layered_states()
        self.continuum.commit()
        if self.has_soil_materials():
            for i in range(len(self.quads)):
                self.quads[i].commit()
            for i in range(len(self.up_quads)):
                self.up_quads[i].commit()
            for i in range(len(self.up_bricks)):
                self.up_bricks[i].commit()

    def record_quad(
        self,
        element: Int,
        point: Int,
        want_stress: Bool,
        stress_components: Int,
        dof_offset: Int,
        elem_dof_pool: List[Int],
        u: List[Float64],
        want_state: Bool = False,
    ) -> List[Float64]:
        if element < len(self.up_brick_index) and self.up_brick_index[element] >= 0:
            if want_state:
                ref entry = self.up_bricks[self.up_brick_index[element]]
                if entry.porous.tag >= 0:
                    return entry.porous.record(0)
                return entry.soil_points.record(0, False, 3, True)
            var local_u = BrickUPVector(fill=0.0)
            for i in range(32):
                local_u[i] = u[elem_dof_pool[dof_offset + i]]
            return self.up_bricks[self.up_brick_index[element]].record(
                want_stress, stress_components, local_u, self.pdmy_definitions
            )
        if element < len(self.up_quad_index) and self.up_quad_index[element] >= 0:
            ref entry = self.up_quads[self.up_quad_index[element]]
            if want_state:
                if entry.porous.tag >= 0:
                    return entry.porous.record(point)
                return entry.soil_points.record(point, False, 2, True)
            var local_u = QuadUPVector(fill=0.0)
            for i in range(entry.dofs):
                local_u[i] = u[elem_dof_pool[dof_offset + i]]
            return entry.record(
                point, want_stress, stress_components, local_u, self.pdmy_definitions
            )
        if self.continuum.contains(element):
            return self.continuum.response(
                element, point, want_stress, stress_components, u, want_state
            )
        if element >= len(self.quad_index) or self.quad_index[element] < 0:
            abort("material recorder requires a supported solid element")
        if want_state:
            ref entry = self.quads[self.quad_index[element]]
            if entry.porous.tag >= 0:
                return entry.porous.record(point)
            return entry.soil_points.record(point, False, 2, True)
        if point < 0 or point >= 4:
            abort("fourNodeQuad material recorder integration point out of range")
        var local_u = QuadVector(fill=0.0)
        for i in range(8):
            local_u[i] = u[elem_dof_pool[dof_offset + i]]
        return self.quads[self.quad_index[element]].record(
            point, want_stress, stress_components, local_u, self.pdmy_definitions
        )

    def reset_j2_time(mut self, time: Float64):
        self.j2_time = time
        self.j2_committed_time = time

    def update_j2_time(mut self, time: Float64, dt: Float64):
        self.j2_time = time
        var increment = dt if dt > 0.0 else time - self.j2_committed_time
        for i in range(len(self.quads)):
            self.quads[i].soil_points.dt = increment
        for i in range(len(self.up_quads)):
            self.up_quads[i].soil_points.dt = increment
        for i in range(len(self.up_bricks)):
            self.up_bricks[i].soil_points.dt = increment
        for i in self.continuum.nonlinear:
            ref soil = self.continuum.entries[i].element.soil
            if soil:
                soil.value().soil_points.dt = increment

    def update_bounding_surface_stage(mut self, stage: Int, cam_clay: Bool):
        for i in range(len(self.quads)):
            _update_bounding_surface_stage(self.quads[i].soil_points, stage, cam_clay)
        for i in range(len(self.up_quads)):
            _update_bounding_surface_stage(self.up_quads[i].soil_points, stage, cam_clay)
        for i in range(len(self.up_bricks)):
            _update_bounding_surface_stage(self.up_bricks[i].soil_points, stage, cam_clay)
        for i in self.continuum.nonlinear:
            ref soil = self.continuum.entries[i].element.soil
            if soil:
                _update_bounding_surface_stage(soil.value().soil_points, stage, cam_clay)

    def configure_cpsp_transformation(
        mut self,
        transformation: Bool,
        offsets: List[Int],
        dofs: List[Int],
        constrained: List[Bool],
        slave: List[Bool],
    ):
        if not self.has_cyclic_soil:
            return
        for e in range(len(self.quad_index)):
            if self.quad_index[e] >= 0:
                ref soil = self.quads[self.quad_index[e]].soil_points
                if soil.cyc_liq_cpsp_definition:
                    soil.cpsp_transformed = transformation and _has_constrained_dof(
                        e, offsets, dofs, constrained, slave
                    )
        for i in range(len(self.up_quads)):
            ref entry = self.up_quads[i]
            if entry.soil_points.cyc_liq_cpsp_definition:
                entry.soil_points.cpsp_transformed = transformation and _has_constrained_dof(
                    entry.element, offsets, dofs, constrained, slave
                )
        for i in range(len(self.up_bricks)):
            ref entry = self.up_bricks[i]
            if entry.soil_points.cyc_liq_cpsp_definition:
                entry.soil_points.cpsp_transformed = transformation and _has_constrained_dof(
                    entry.element, offsets, dofs, constrained, slave
                )
        for i in self.continuum.nonlinear:
            ref entry = self.continuum.entries[i]
            ref soil = entry.element.soil
            if soil and soil.value().soil_points.cyc_liq_cpsp_definition:
                soil.value().soil_points.cpsp_transformed = transformation and _has_constrained_dof(
                    entry.index, offsets, dofs, constrained, slave
                )

    def set_cyclic_soil_trial_mode(mut self, reuse: Bool, reference: Bool):
        if not self.has_cyclic_soil:
            return
        for i in range(len(self.quads)):
            _set_cyclic_trial_mode(self.quads[i].soil_points, reuse, reference)
        for i in range(len(self.up_quads)):
            _set_cyclic_trial_mode(self.up_quads[i].soil_points, reuse, reference)
        for i in range(len(self.up_bricks)):
            _set_cyclic_trial_mode(self.up_bricks[i].soil_points, reuse, reference)
        for i in self.continuum.nonlinear:
            ref soil = self.continuum.entries[i].element.soil
            if soil:
                _set_cyclic_trial_mode(soil.value().soil_points, reuse, reference)

    def update_cyclic_soil_stage(mut self, stage: Int, use_cpsp: Bool):
        for i in range(len(self.quads)):
            self.quads[i].soil_points.update_cyclic_soil_stage(stage, use_cpsp)
        for i in range(len(self.up_quads)):
            self.up_quads[i].soil_points.update_cyclic_soil_stage(stage, use_cpsp)
        for i in range(len(self.up_bricks)):
            self.up_bricks[i].soil_points.update_cyclic_soil_stage(stage, use_cpsp)
        for i in self.continuum.nonlinear:
            ref soil = self.continuum.entries[i].element.soil
            if soil:
                soil.value().soil_points.update_cyclic_soil_stage(stage, use_cpsp)

    def update_soil_parameter(mut self, element: Int, point: Int, name: String, value: Float64):
        if name == "combinedBulkModulus":
            self.update_porous_bulk(self.porous_tag(element), value)
            return
        if element < len(self.quad_index) and self.quad_index[element] >= 0:
            ref entry = self.quads[self.quad_index[element]]
            if entry.soil_definition < 0:
                abort("soil parameter update does not match the element material")
            ref definition = self.pimy_definitions[entry.soil_definition]
            _update_clay_points(entry.soil, definition, point, name, value)
        elif element < len(self.up_quad_index) and self.up_quad_index[element] >= 0:
            ref entry = self.up_quads[self.up_quad_index[element]]
            if entry.pimy_definition < 0:
                abort("soil parameter update does not match the element material")
            ref definition = self.pimy_definitions[entry.pimy_definition]
            _update_clay_points(entry.pimy, definition, point, name, value)
        elif element < len(self.up_brick_index) and self.up_brick_index[element] >= 0:
            ref entry = self.up_bricks[self.up_brick_index[element]]
            if entry.soil_points.pressure_elastic_definition:
                if point < 0 or point > 1:
                    abort("invalid PressureDependentElastic3D parameter point")
                entry.update_pressure_elastic_parameter(name, value)
                return
            if entry.pimy_definition < 0:
                abort("soil parameter update does not match the element material")
            ref definition = self.pimy_definitions[entry.pimy_definition]
            _update_clay_points(entry.pimy, definition, point, name, value)
        elif self.continuum.contains(element):
            ref solid = self.continuum.entries[self.continuum.index_by_element[element]].element
            ref soil = solid.soil
            if soil and soil.value().soil_points.pressure_elastic_definition:
                solid.update_pressure_elastic_parameter(point, name, value)
                return
            if not soil or not soil.value().pimy:
                abort("clay parameter update requires MultiYieldSurfaceClay")
            ref material = soil.value()
            _update_clay_points(material.independent, material.pimy.value(), point, name, value)
        else:
            abort("clay parameter update requires a soil element")

    def porous_tag(self, element: Int) -> Int:
        if element < len(self.quad_index) and self.quad_index[element] >= 0:
            return self.quads[self.quad_index[element]].porous.tag
        if element < len(self.up_quad_index) and self.up_quad_index[element] >= 0:
            return self.up_quads[self.up_quad_index[element]].porous.tag
        if element < len(self.up_brick_index) and self.up_brick_index[element] >= 0:
            return self.up_bricks[self.up_brick_index[element]].porous.tag
        if self.continuum.contains(element):
            ref solid = self.continuum.entries[self.continuum.index_by_element[element]].element
            if solid.soil:
                return solid.soil.value().porous.tag
        return -1

    def update_porous_bulk(mut self, tag: Int, value: Float64):
        if tag < 0:
            abort("combinedBulkModulus requires FluidSolidPorous")
        for i in range(len(self.quads)):
            if self.quads[i].porous.tag == tag:
                self.quads[i].porous.bulk = value
        for i in range(len(self.up_quads)):
            if self.up_quads[i].porous.tag == tag:
                self.up_quads[i].porous.bulk = value
        for i in range(len(self.up_bricks)):
            if self.up_bricks[i].porous.tag == tag:
                self.up_bricks[i].porous.bulk = value
        for i in self.continuum.nonlinear:
            ref soil = self.continuum.entries[i].element.soil
            if soil and soil.value().porous.tag == tag:
                soil.value().porous.bulk = value

    def update_material_stage(mut self, material: Int, stage: Int):
        self.continuum.update_material_stage(material, stage)
        for i in range(len(self.quads)):
            if self.quads[i].material == material:
                self.quads[i].stage = stage
            if self.quads[i].porous.tag == material:
                self.quads[i].porous.stage = stage
        for i in range(len(self.up_quads)):
            if self.up_quads[i].material == material:
                self.up_quads[i].stage = stage
            if self.up_quads[i].porous.tag == material:
                self.up_quads[i].porous.stage = stage
        for i in range(len(self.up_bricks)):
            if self.up_bricks[i].material == material:
                self.up_bricks[i].stage = stage
            if self.up_bricks[i].porous.tag == material:
                self.up_bricks[i].porous.stage = stage


def _update_bounding_surface_stage(mut points: SoilMaterialPoints, stage: Int, cam_clay: Bool):
    if cam_clay and points.cam_definition or not cam_clay and points.j2_definition:
        points.stage = stage


def _update_clay_points(
    mut states: List[PressureIndependMultiYieldState],
    mut definition: PressureIndependMultiYieldDef,
    point: Int,
    name: String,
    value: Float64,
):
    if not definition.clay or point < 0 or point > len(states):
        abort("invalid MultiYieldSurfaceClay parameter target")
    if point == 0:
        for i in range(len(states)):
            states[i].update_clay_parameter(definition, name, value)
    else:
        states[point - 1].update_clay_parameter(definition, name, value)


def _subtract_prescribed_pressure_force(
    offset: Int,
    dof_pool: List[Int],
    dof_count: Int,
    damping: List[Float64],
    mass: List[Float64],
    velocity: List[Float64],
    acceleration: List[Float64],
    mut force: List[Float64],
):
    for j in range(dof_count):
        var dof = dof_pool[offset + j]
        var v = velocity[dof]
        var a = acceleration[dof]
        if v != 0.0 or a != 0.0:
            for i in range(dof_count):
                var slot = dof_count * i + j
                force[dof_pool[offset + i]] -= damping[slot] * v + mass[slot] * a


def _has_constrained_dof(
    element: Int, offsets: List[Int], dofs: List[Int], constrained: List[Bool], slave: List[Bool]
) -> Bool:
    for i in range(offsets[element], offsets[element + 1]):
        var dof = dofs[i]
        if constrained[dof] or slave[dof]:
            return True
    return False


def _set_cyclic_trial_mode(mut soil: SoilMaterialPoints, reuse: Bool, reference: Bool):
    soil.reuse_cyclic_trial = reuse
    soil.cyclic_reference_trial = reference
