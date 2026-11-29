from elements.zero_length_contact import (
    ZeroLengthContact2D,
    ZeroLengthContact3D,
    ContactPoint3D,
    ContactNodeDofs,
    ZeroLengthContactVector,
)
from std.math import sqrt, tan
from elements.asd_embedded_node import embedded_node_stiffness
from elements.pile_toe3d import pile_toe_stiffness
from elements.asd_zero_length_contact import ASDZeroLengthContact
from elements.segment_contact2d import SegmentContact2D, SegmentContactPoint
from elements.beam_contact2d import BeamContact2D, ContactDofs, ContactVector, Point2d
from tag_types import ElementTypeTag
from solver.assembly.continuum_cache import ContinuumAssemblyCache
from solver.assembly.parallel_elements import ParallelElementWork
from std.collections import List
from std.os import abort
from materials.initial_state_analysis import InitialStateAnalysisPoint
from materials.fluid_solid_porous import FluidSolidPorousPoint
from materials.multi_yield import SoilVector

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
from solver.run_case.input_types import ElementInput, ElementLoadInput, MaterialInput, NodeInput
from solver.assembly.stiffness_internal_shared import _elem_dof
from solver.time_series import TimeSeriesInput, eval_time_series_input, find_time_series_input


def _liq_soil_class(kind: String) -> Int:
    if kind == "quadUP":
        return 1
    if kind == "9_4_QuadUP":
        return 2
    if kind == "SSPquadUP":
        return 3
    if kind == "SSPquad":
        return 4
    if kind == "fourNodeQuad":
        return 0
    abort("unsupported soil element type in liquefied spring: " + kind)


struct QuadAssemblyEntry(Copyable, Movable):
    var points: List[QuadPoint]
    var elastic_tangent: PlaneMatrix
    var soil: List[PressureIndependMultiYieldState]
    var pressure_dependent_soil: List[PressureDependMultiYieldState]
    var initial_state_points: List[InitialStateAnalysisPoint]
    var porous_points: List[FluidSolidPorousPoint]
    var porous_material: Int
    var porous_stage: Int
    var porous_bulk: Float64
    var porous_atmospheric: Float64
    var material: Int
    var soil_definition: Int
    var pressure_dependent_definition: Int
    var stage: Int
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
        self.porous_material = elem.material if wraps_porous else -1
        self.porous_stage = 0
        self.porous_bulk = material.porous_bulk
        self.porous_atmospheric = material.porous_atmospheric
        self.porous_points = []
        if wraps_porous:
            self.porous_points.resize(4, FluidSolidPorousPoint())
        self.soil_definition = material.pimy_index
        self.pressure_dependent_definition = material.pdmy_index
        self.stage = 0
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
        else:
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
            else:
                stress[0] = tangent[0] * strain[0] + tangent[1] * strain[1]
                stress[1] = tangent[3] * strain[0] + tangent[4] * strain[1]
                stress[3] = tangent[8] * strain[3]
            if len(self.porous_points) > 0:
                ref porous = self.porous_points[i]
                porous.update_pressure(
                    strain, stress, self.porous_bulk, self.porous_atmospheric, self.porous_stage
                )
                if self.porous_stage != 0:
                    stress[0] += porous.pressure
                    stress[1] += porous.pressure
                    tangent[0] += self.porous_bulk
                    tangent[1] += self.porous_bulk
                    tangent[3] += self.porous_bulk
                    tangent[4] += self.porous_bulk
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
        if self.soil_definition >= 0:
            ref state = self.soil[point]
            if want_stress:
                var s = state.stress_c.vector()
                if stress_components == 3:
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
                if stress_components == 3:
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

    def accumulate_porous_soil_stress(
        mut self,
        updated: Bool,
        u: QuadVector,
        soil_definitions: List[PressureIndependMultiYieldDef],
        pdmy_definitions: List[PressureDependMultiYieldDef],
        mut mean: Float64,
    ):
        if len(self.porous_points) == 0:
            abort("liquefied spring requires FluidSolidPorous for a plain quad")
        for i in range(4):
            var strain = self.points[i].strain(u)
            var stress: SoilVector
            if self.soil_definition >= 0:
                ref state = self.soil[i]
                if updated:
                    state.set_trial_strain(
                        soil_definitions[self.soil_definition], self.stage, strain
                    )
                stress = state.stress_t.vector()
            else:
                ref state = self.pressure_dependent_soil[i]
                if updated:
                    state.set_trial_strain(
                        pdmy_definitions[self.pressure_dependent_definition], self.stage, strain
                    )
                stress = state.stress_t.vector()
            ref porous = self.porous_points[i]
            if updated:
                porous.update_pressure(
                    strain, stress, self.porous_bulk, self.porous_atmospheric, self.porous_stage
                )
            if self.porous_stage != 0:
                stress[0] += porous.pressure
                stress[1] += porous.pressure
            mean += (1.0 / 8.0) * (
                (2.0 / 3.0) * stress[0] + (1.0 / 3.0) * stress[1] - porous.pressure
            )

    def commit(mut self):
        for i in range(len(self.porous_points)):
            self.porous_points[i].commit(self.porous_stage)
        for i in range(len(self.soil)):
            self.soil[i].commit(self.stage)
        for i in range(len(self.pressure_dependent_soil)):
            self.pressure_dependent_soil[i].commit(self.stage)


struct SurfaceAssemblyCache(Movable):
    var shell: ShellAssemblyCache
    var continuum: ContinuumAssemblyCache
    var sfi_wall_indices: List[Int]
    var quad_work: ParallelElementWork
    var quads: List[QuadAssemblyEntry]
    var contacts: List[BeamContact2D]
    var contact_index: List[Int]
    var zero_length_contacts: List[ZeroLengthContact2D]
    var zero_length_contact_index: List[Int]
    var zero_length_contact_elements: List[Int]
    var spatial_contacts: List[ZeroLengthContact3D]
    var spatial_contact_index: List[Int]
    var segment_contacts: List[SegmentContact2D]
    var segment_contact_index: List[Int]
    var pile_toe_elements: List[Int]
    var penalty_matrices: List[List[Float64]]
    var penalty_matrix_index: List[Int]
    var asd_contacts: List[ASDZeroLengthContact]
    var asd_contact_index: List[Int]
    var contact_friction: Bool
    var quad_index: List[Int]
    var up_quads: List[QuadUPAssemblyEntry]
    var up_quad_index: List[Int]
    var has_liquefied_springs: Bool
    var py_liq_stage: Int
    var tz_liq_stage: Int
    var has_liq_stress_series: Bool
    var liq_time_series: List[TimeSeriesInput]
    var liq_series_values: List[Float64]
    var liq_series_times: List[Float64]
    var up_bricks: List[SSPBrickUPAssemblyEntry]
    var up_brick_index: List[Int]
    var pimy_definitions: List[PressureIndependMultiYieldDef]
    var pdmy_definitions: List[PressureDependMultiYieldDef]

    def __init__(out self):
        self.shell = ShellAssemblyCache()
        self.continuum = ContinuumAssemblyCache()
        self.sfi_wall_indices = []
        self.quad_work = ParallelElementWork()
        self.quads = []
        self.contacts = []
        self.contact_index = []
        self.zero_length_contacts = []
        self.zero_length_contact_index = []
        self.zero_length_contact_elements = []
        self.spatial_contacts = []
        self.spatial_contact_index = []
        self.segment_contacts = []
        self.segment_contact_index = []
        self.pile_toe_elements = []
        self.penalty_matrices = []
        self.penalty_matrix_index = []
        self.asd_contacts = []
        self.asd_contact_index = []
        self.contact_friction = True
        self.quad_index = []
        self.up_quads = []
        self.up_quad_index = []
        self.has_liquefied_springs = False
        self.py_liq_stage = 0
        self.tz_liq_stage = 0
        self.has_liq_stress_series = False
        self.liq_time_series = []
        self.liq_series_values = []
        self.liq_series_times = []
        self.up_bricks = []
        self.up_brick_index = []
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
        ndm: Int,
    ):
        if len(indices) == 0:
            return
        self.quad_index.resize(len(elements), -1)
        self.contact_index.resize(len(elements), -1)
        self.zero_length_contact_index.resize(len(elements), -1)
        self.spatial_contact_index.resize(len(elements), -1)
        self.segment_contact_index.resize(len(elements), -1)
        self.penalty_matrix_index.resize(len(elements), -1)
        self.asd_contact_index.resize(len(elements), -1)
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
            if elem.type_tag == ElementTypeTag.ASDEmbeddedNode:
                var points = List[ContactPoint3D](capacity=elem.node_count)
                var dof_counts = List[Int](capacity=elem.node_count)
                for i in range(elem.node_count):
                    ref node = nodes[node_pool[node_offsets[e] + i]]
                    points.append(ContactPoint3D(node.x, node.y, node.z, 0.0))
                    dof_counts.append(node.ndf)
                self.penalty_matrix_index[e] = len(self.penalty_matrices)
                self.penalty_matrices.append(
                    embedded_node_stiffness(
                        points,
                        dof_counts,
                        ndm,
                        elem.embedded_rotations,
                        elem.embedded_pressure,
                        elem.embedded_penalty,
                        elem.embedded_pressure_penalty,
                    )
                )
                self.zero_length_contact_elements.append(e)
                continue
            if elem.type_tag == ElementTypeTag.PileToe3D:
                self.pile_toe_elements.append(e)
                self.penalty_matrix_index[e] = len(self.penalty_matrices)
                self.penalty_matrices.append(
                    pile_toe_stiffness(elem.pile_toe_radius, elem.pile_toe_subgrade)
                )
                continue
            if elem.type_tag == ElementTypeTag.ZeroLengthContactASDimplex:
                ref first = nodes[elem.node_index_1]
                ref second = nodes[elem.node_index_2]
                var dimension = ndm
                var dofs = ContactNodeDofs(fill=0)
                for i in range(elem.dof_count):
                    dofs[i] = _elem_dof(elem, i)
                var normal = ContactPoint3D(
                    elem.contact_normal_x, elem.contact_normal_y, elem.contact_normal_z, 0.0
                )
                if (
                    sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                    < 1.0e-6
                ):
                    abort("zeroLengthContactASDimplex orientation vector is too small")
                var gap = ContactPoint3D(
                    second.x - first.x,
                    second.y - first.y,
                    second.z - first.z if dimension == 3 else 0.0,
                    0.0,
                )
                self.zero_length_contact_elements.append(e)
                self.asd_contact_index[e] = len(self.asd_contacts)
                self.asd_contacts.append(
                    ASDZeroLengthContact(
                        dofs^,
                        dimension,
                        first.ndf,
                        elem.dof_count,
                        normal,
                        gap,
                        elem.contact_normal_stiffness,
                        elem.contact_tangential_stiffness,
                        elem.contact_friction_ratio,
                        elem.contact_implex,
                    )
                )
                continue
            if (
                elem.type_tag == ElementTypeTag.ZeroLengthContactNTS2D
                or elem.type_tag == ElementTypeTag.ZeroLengthInterface2D
            ):
                var points = List[SegmentContactPoint](capacity=elem.node_count)
                for i in range(elem.node_count):
                    ref node = nodes[node_pool[node_offsets[e] + i]]
                    points.append(SegmentContactPoint(node.x, node.y))
                self.zero_length_contact_elements.append(e)
                self.segment_contact_index[e] = len(self.segment_contacts)
                self.segment_contacts.append(
                    SegmentContact2D(
                        points^,
                        elem.variable_dofs.value().copy(),
                        elem.contact_secondary_count,
                        elem.contact_normal_stiffness,
                        elem.contact_tangential_stiffness,
                        tan(elem.contact_friction_ratio * 3.141592653589793 / 180.0),
                        elem.contact_secondary_dof,
                        elem.contact_primary_dof,
                        elem.type_tag == ElementTypeTag.ZeroLengthContactNTS2D,
                    )
                )
                continue
            if elem.type_tag == ElementTypeTag.ZeroLengthContact3D:
                ref first = nodes[elem.node_index_1]
                ref second = nodes[elem.node_index_2]
                var dofs = ContactNodeDofs(fill=0)
                for i in range(6):
                    dofs[i] = _elem_dof(elem, i)
                var direction = elem.contact_direction
                if direction < 0 or direction > 3:
                    direction = 0
                self.zero_length_contact_elements.append(e)
                self.spatial_contact_index[e] = len(self.spatial_contacts)
                self.spatial_contacts.append(
                    ZeroLengthContact3D(
                        dofs^,
                        ContactPoint3D(first.x, first.y, first.z, 0.0),
                        ContactPoint3D(second.x, second.y, second.z, 0.0),
                        ContactPoint3D(elem.contact_origin_x, elem.contact_origin_y, 0.0, 0.0),
                        direction,
                        elem.contact_normal_stiffness,
                        elem.contact_tangential_stiffness,
                        elem.contact_friction_ratio,
                        elem.contact_cohesion,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        False,
                    )
                )
                continue
            if elem.type_tag == ElementTypeTag.ZeroLengthContact2D:
                self.zero_length_contact_elements.append(e)
                ref first = nodes[elem.node_index_1]
                ref second = nodes[elem.node_index_2]
                var dofs = ContactNodeDofs(fill=0)
                for i in range(elem.dof_count):
                    dofs[i] = _elem_dof(elem, i)
                var nx = elem.contact_normal_x
                var ny = elem.contact_normal_y
                var norm = sqrt(nx * nx + ny * ny)
                self.zero_length_contact_index[e] = len(self.zero_length_contacts)
                self.zero_length_contacts.append(
                    ZeroLengthContact2D(
                        e,
                        first.ndf,
                        dofs^,
                        first.x,
                        first.y,
                        second.x,
                        second.y,
                        nx / norm,
                        ny / norm,
                        elem.contact_normal_stiffness,
                        elem.contact_tangential_stiffness,
                        elem.contact_friction_ratio,
                        0.0,
                        0.0,
                        0.0,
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

    def apply_ssp_quad_up_self_weight(
        mut self,
        loads: List[ElementLoadInput],
        load_offsets: List[Int],
        load_pool: List[Int],
    ):
        for i in range(len(self.up_quads)):
            ref entry = self.up_quads[i]
            if not entry.stabilized:
                continue
            var x_factor = 1.0
            var y_factor = 1.0
            var e = entry.element
            if len(load_offsets) > e + 1:
                var first = load_offsets[e]
                var last = load_offsets[e + 1]
                if first < last:
                    x_factor = 0.0
                    y_factor = 0.0
                    for j in range(first, last):
                        ref load = loads[load_pool[j]]
                        x_factor += load.wx
                        y_factor += load.wy
            entry.apply_body_factors(x_factor, y_factor)

    def evaluate_zero_length_contact(
        mut self,
        element: Int,
        u: List[Float64],
        tangent: Bool,
        mut matrix: List[Float64],
        initial: Bool = False,
    ) -> ZeroLengthContactVector:
        if self.asd_contact_index[element] >= 0:
            return self.asd_contacts[self.asd_contact_index[element]].evaluate(
                u, tangent, matrix, initial
            )
        if self.spatial_contact_index[element] >= 0:
            return self.spatial_contacts[self.spatial_contact_index[element]].evaluate(
                u, tangent, matrix
            )
        return self.zero_length_contacts[self.zero_length_contact_index[element]].evaluate(
            u, tangent, matrix
        )

    def evaluate_segment_contact(
        mut self, element: Int, u: List[Float64], tangent: Bool, mut matrix: List[Float64]
    ) -> List[Float64]:
        return self.segment_contacts[self.segment_contact_index[element]].evaluate(
            u, tangent, matrix
        )

    def segment_contact_response(
        self, element: Int, kind: String, u: List[Float64]
    ) -> List[Float64]:
        return self.segment_contacts[self.segment_contact_index[element]].response(kind, u)

    def asd_contact_response(self, element: Int, kind: String) -> List[Float64]:
        return self.asd_contacts[self.asd_contact_index[element]].response(kind)

    def committed_asd_contact_force(self, element: Int) -> List[Float64]:
        return self.asd_contacts[self.asd_contact_index[element]].global_force_response()

    def commit_zero_length_contacts(mut self, u: List[Float64]):
        for i in range(len(self.asd_contacts)):
            self.asd_contacts[i].commit(u)
        for i in range(len(self.segment_contacts)):
            self.segment_contacts[i].commit(u)
        for i in range(len(self.zero_length_contacts)):
            self.zero_length_contacts[i].commit(u)
        for i in range(len(self.spatial_contacts)):
            self.spatial_contacts[i].commit(u)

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

    def liquefied_spring_series_stress(self, tag: Int, domain_time: Float64) raises -> Float64:
        var i = find_time_series_input(self.liq_time_series, tag)
        if i < 0:
            abort("liquefied spring references a missing effective stress time series")
        return eval_time_series_input(
            self.liq_time_series[i], domain_time, self.liq_series_values, self.liq_series_times
        )

    def liquefied_spring_soil_stress(
        mut self,
        first: Int,
        second: Int,
        spring_tag: Int,
        elements: List[ElementInput],
        dof_offsets: List[Int],
        dof_pool: List[Int],
        u: List[Float64],
    ) -> Float64:
        var mean = 0.0
        var reverse = _liq_soil_class(elements[first].type) > _liq_soil_class(elements[second].type)
        for i in range(2):
            var use_first = (i == 0) != reverse
            if use_first:
                mean = 0.0
            var element = first if use_first else second
            # Domain::update visits element tags in ascending order.
            self.accumulate_liquefied_spring_soil_stress(
                element,
                elements[element].id < spring_tag,
                dof_offsets[element],
                dof_pool,
                u,
                mean,
            )
        return mean

    def accumulate_liquefied_spring_soil_stress(
        mut self,
        element: Int,
        updated: Bool,
        dof_offset: Int,
        dof_pool: List[Int],
        u: List[Float64],
        mut mean: Float64,
    ):
        if self.quad_index[element] >= 0:
            var local_u = QuadVector(fill=0.0)
            for i in range(8):
                local_u[i] = u[dof_pool[dof_offset + i]]
            self.quads[self.quad_index[element]].accumulate_porous_soil_stress(
                updated, local_u, self.pimy_definitions, self.pdmy_definitions, mean
            )
            return
        if self.continuum.contains(element):
            mean += self.continuum.liquefied_spring_soil_stress(element, updated, u)
            return
        if self.up_quad_index[element] < 0:
            abort("liquefied spring requires an adjacent quadUP or 9_4_QuadUP element")
        ref entry = self.up_quads[self.up_quad_index[element]]
        if entry.pdmy_definition < 0:
            abort(
                "liquefied spring adjacent soil requires PressureDependMultiYield or"
                " PressureDependMultiYield02"
            )
        var local_u = QuadUPVector(fill=0.0)
        if updated:
            for i in range(entry.dofs):
                local_u[i] = u[dof_pool[dof_offset + i]]
        var weight = 1.0 / Float64(2 * len(entry.solid_points))
        ref definition = self.pdmy_definitions[entry.pdmy_definition]
        for i in range(len(entry.solid_points)):
            ref state = entry.pdmy[i]
            if updated:
                state.set_trial_strain(definition, entry.stage, entry.material_strain(i, local_u))
            var stress = state.stress_t.vector()
            mean += weight * ((2.0 / 3.0) * stress[0] + (1.0 / 3.0) * stress[1])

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
        entry.evaluate(self.pdmy_definitions, local_u, tangent, force, matrix)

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
        return len(self.pimy_definitions) > 0 or len(self.pdmy_definitions) > 0

    def capture_initial_state(mut self):
        for i in range(len(self.up_quads)):
            self.up_quads[i].capture_initial_state()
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

    def commit(mut self):
        for i in range(len(self.contacts)):
            if not self.contacts[i].removed:
                self.contacts[i].commit()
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
            var local_u = BrickUPVector(fill=0.0)
            for i in range(32):
                local_u[i] = u[elem_dof_pool[dof_offset + i]]
            return self.up_bricks[self.up_brick_index[element]].record(
                want_stress, stress_components, local_u, self.pdmy_definitions
            )
        if element < len(self.up_quad_index) and self.up_quad_index[element] >= 0:
            ref entry = self.up_quads[self.up_quad_index[element]]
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
        if want_state:
            abort("material state recorder requires DruckerPrager")
        if element >= len(self.quad_index) or self.quad_index[element] < 0:
            abort("material recorder requires a supported solid element")
        if point < 0 or point >= 4:
            abort("fourNodeQuad material recorder integration point out of range")
        var local_u = QuadVector(fill=0.0)
        for i in range(8):
            local_u[i] = u[elem_dof_pool[dof_offset + i]]
        return self.quads[self.quad_index[element]].record(
            point, want_stress, stress_components, local_u, self.pdmy_definitions
        )

    def update_material_stage(mut self, material: Int, stage: Int):
        self.continuum.update_material_stage(material, stage)
        for i in range(len(self.quads)):
            if self.quads[i].material == material:
                self.quads[i].stage = stage
            elif self.quads[i].porous_material == material:
                self.quads[i].porous_stage = stage
        for i in range(len(self.up_quads)):
            if self.up_quads[i].material == material:
                self.up_quads[i].stage = stage
        for i in range(len(self.up_bricks)):
            if self.up_bricks[i].material == material:
                self.up_bricks[i].stage = stage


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
