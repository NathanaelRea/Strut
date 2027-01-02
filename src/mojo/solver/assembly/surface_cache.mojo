from solver.threads import assembly_batch_capacity, positive_hint
from tuning.assembly import (
    SURFACE_BATCH_MATRIX_ENTRIES,
    SURFACE_BATCH_SIZE,
    SURFACE_MATRIX_WORK_DIVISOR,
    SURFACE_MINIMUM_WORK,
    SURFACE_NONLINEAR_POINT_WORK,
)
from materials.uniaxial.core import UniMaterialState, asd_concrete_1d_update_failed
from elements.quad_beam_embed_contact import QuadBeamEmbedContact, EmbedDofs, EmbedNodes, EmbedPoint
from sections.shell_layered import LayeredShellSectionDef
from solver.assembly.coupled_section_cache import CoupledSectionCache
from solver.assembly.frame_mass import FrameMass, clear_frame_excitation
from materials.manzari_dafalias import ManzariState
from elements.manzari_response import manzari_parameter, manzari_record, manzari_trial
from materials.pm4sand import PM4SandState, PM4SandTensor, pm4sand_parameter
from elements.pm4sand_plane import pm4sand_plane_tangent
from elements.zero_length_contact import (
    ZeroLengthContact2D,
    ZeroLengthContact3D,
    ImpactNormal,
    ContactPoint3D,
    ContactNodeDofs,
    ZeroLengthContactVector,
)
from std.math import sqrt, tan
from elements.asd_embedded_node import embedded_node_stiffness
from elements.pile_toe3d import pile_toe_stiffness
from elements.asd_zero_length_contact import ASDZeroLengthContact
from elements.segment_contact2d import SegmentContact2D, SegmentContactPoint
from elements.simple_contact2d import SimpleContact2D
from elements.simple_contact3d import SimpleContact3D, _ContactCoordinates, _ContactPoint
from elements.beam3d import _beam3d_rotation
from elements.beam_contact3d import (
    BeamContact3D,
    BeamContactAxes,
    BeamContactDofs,
    BeamContactPoint,
)
from elements.beam_contact2d import BeamContact2D, ContactDofs, ContactVector, Point2d
from tag_types import ElementTypeTag
from solver.assembly.continuum_cache import ContinuumAssemblyCache
from solver.assembly.parallel_elements import ParallelElementWork
from std.collections import List
from std.os import abort
from materials.fluid_solid_porous import FluidSolidPorousPoints
from materials.soil_material_points import SoilMaterialPoints
from materials.initial_state_analysis import InitialStateAnalysisPoint
from materials.multi_yield import SoilVector

from elements.tri31 import tri31_elastic_stiffness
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
from elements.continuum import ContinuumVector
from elements.asd_absorbing_boundary import ASDAbsorbingBoundary, BoundaryVector
from elements.pml import PMLElement, PMLProperties
from elements.lysmer_triangle import LysmerTriangle, LysmerTriangleVector
from elements.quad_up import QuadUPVector
from elements.ssp_brick_up import BrickUPVector, SpatialVector
from solver.assembly.ssp_brick_up_cache import SSPBrickUPAssemblyEntry
from solver.assembly.quad_up_cache import QuadUPAssemblyEntry
from solver.assembly.shell_cache import ShellAssemblyCache
from solver.time_series import TimeSeriesInput, eval_time_series_input, find_time_series_input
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


def _asd_base_velocity(
    tag: Int,
    t: Float64,
    series: List[TimeSeriesInput],
    values: List[Float64],
    times: List[Float64],
) raises -> Float64:
    if tag < 0:
        return 0.0
    var index = find_time_series_input(series, tag)
    if index < 0:
        abort("ASD boundary velocity time series is missing")
    return eval_time_series_input(series[index], t, values, times)


struct QuadAssemblyEntry(Copyable, Movable):
    var points: List[QuadPoint]
    var pm4sand: List[PM4SandState]
    var manzari: List[ManzariState]
    var elastic_tangent: PlaneMatrix
    var soil: List[PressureIndependMultiYieldState]
    var pressure_dependent_soil: List[PressureDependMultiYieldState]
    var initial_state_points: List[InitialStateAnalysisPoint]
    var material: Int
    var soil_definition: Int
    var pressure_dependent_definition: Int
    var preserve_linear_soil_stress: Bool
    var reuse_committed_strain_rate: Bool
    var has_committed_strain_rate: Bool
    var stage: Int
    var soil_points: SoilMaterialPoints
    var porous: FluidSolidPorousPoints
    var body_x: Float64
    var body_y: Float64
    var pressure_force: QuadVector
    var pressure_unit: QuadVector
    var elastic_properties: Array[Float64, 2]
    var mass: QuadVector
    var local_force: QuadVector
    var local_tangent: List[Float64]
    var local_initial_tangent: QuadMatrix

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
        self.preserve_linear_soil_stress = False
        self.reuse_committed_strain_rate = False
        self.has_committed_strain_rate = False
        self.stage = 1 if material.manzari else 0
        self.pm4sand = []
        self.manzari = []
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
        self.pressure_unit = QuadVector(fill=0.0)
        self.elastic_properties = [material.E, material.nu]
        self.mass = QuadVector(fill=0.0)
        self.local_force = QuadVector(fill=0.0)
        self.local_tangent = []
        self.local_initial_tangent = QuadMatrix(fill=0.0)
        self.soil = []
        self.pressure_dependent_soil = []
        self.initial_state_points = []
        if wraps_initial_state:
            self.initial_state_points.resize(4, InitialStateAnalysisPoint())
        self.elastic_tangent = PlaneMatrix(fill=0.0)
        if material.manzari:
            for _ in range(4):
                self.manzari.append(ManzariState(material.manzari.value()))
        elif material.pm4sand:
            for _ in range(4):
                self.pm4sand.append(PM4SandState(material.pm4sand.value()))
        elif self.soil_definition >= 0:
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
            if elem.type == "quadWithSensitivity":
                self.pressure_unit[2 * i] += 0.5 * (y[j] - y[i])
                self.pressure_unit[2 * j] += 0.5 * (y[j] - y[i])
                self.pressure_unit[2 * i + 1] -= 0.5 * (x[j] - x[i])
                self.pressure_unit[2 * j + 1] -= 0.5 * (x[j] - x[i])
            for point in self.points:
                var mass = point.shape[i] * (density * point.weight)
                self.mass[2 * i] += mass
                self.mass[2 * i + 1] += mass

    def save_initial_soil_tangent(mut self):
        self.local_initial_tangent = QuadMatrix(fill=0.0)
        for i in range(len(self.soil)):
            var tangent = quad4_plane_tangent(self.soil[i].initial_tangent())
            self.points[i].add_stiffness(tangent, self.local_initial_tangent)

    def update_sensitivity_density(mut self, density: Float64):
        self.mass = QuadVector(fill=0.0)
        for point in self.points:
            for i in range(4):
                var lump = density * point.weight * point.shape[i]
                self.mass[2 * i] += lump
                self.mass[2 * i + 1] += lump

    def update_sensitivity_parameter(mut self, name: String, value: Float64, plane_strain: Bool):
        if name == "pressure":
            for i in range(8):
                self.pressure_force[i] = value * self.pressure_unit[i]
        elif name in ["E", "nu"]:
            self.elastic_properties[0 if name == "E" else 1] = value
            self.elastic_tangent = quad4_elastic_tangent(
                self.elastic_properties[0], self.elastic_properties[1], plane_strain
            )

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
        var reuse_strain_rate = self.reuse_committed_strain_rate and self.has_committed_strain_rate
        # Unrolled: a runtime-indexed StaticTuple loop stalls on store forwarding (see quad4.mojo).
        comptime for i in range(8):
            force[i] = -self.pressure_force[i]
        for i in range(4):
            var point = self.points[i]
            var strain = point.strain(u)
            if len(self.initial_state_points) != 0:
                ref wrapper = self.initial_state_points[i]
                comptime for j in range(6):
                    strain[j] += wrapper.offset[j]
                if not reuse_strain_rate:
                    wrapper.trial_strain = strain
            var stress = strain
            if len(self.pm4sand) != 0:
                ref state = self.pm4sand[i]
                state.set_trial(
                    PM4SandTensor(strain[0], strain[1], strain[3], 0.0), self.stage == 0
                )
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
                    tangent = quad4_plane_tangent(state.tangent())
            elif self.soil_definition >= 0:
                ref definition = soil_definitions[self.soil_definition]
                ref state = self.soil[i]
                state.set_trial_strain(definition, self.stage, strain)
                stress = state.stress_t.vector()
                if form_tangent:
                    tangent = quad4_plane_tangent(state.tangent(definition, self.stage))
            elif self.pressure_dependent_definition >= 0:
                ref definition = pressure_dependent_definitions[self.pressure_dependent_definition]
                ref state = self.pressure_dependent_soil[i]
                var assembled_stress = state.stress_t
                if reuse_strain_rate:
                    # The material clears its strain increment on commit. LoadControl
                    # can ask for stress again before the element receives a new strain.
                    strain = state.strain_c.vector()
                    for j in range(3, 6):
                        strain[j] *= 2.0
                state.set_trial_strain(definition, self.stage, strain)
                if self.preserve_linear_soil_stress:
                    # FourNodeQuad::update sets the new strain, and Linear
                    # commits without asking the material for a new stress.
                    state.stress_t = assembled_stress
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
        if self.local_tangent:
            self.local_force = force
            if form_tangent:
                for i in range(len(matrix)):
                    self.local_tangent[i] = matrix[i]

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
        if len(self.pm4sand) != 0:
            ref state = self.pm4sand[point]
            var value = -(
                state.committed.stress + state.offset
            ) if want_stress else -state.committed_strain
            return [value[0], value[1], value[2]]
        if len(self.manzari) != 0:
            return manzari_record(self.manzari[point], want_stress, True)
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

    def accumulate_porous_soil_stress(
        mut self,
        updated: Bool,
        u: QuadVector,
        soil_definitions: List[PressureIndependMultiYieldDef],
        pdmy_definitions: List[PressureDependMultiYieldDef],
        mut mean: Float64,
    ):
        if self.porous.tag < 0:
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
            if updated:
                _ = self.porous.trial_pressure(i, strain, stress)
            if self.porous.stage != 0:
                stress[0] += self.porous.points[i].pressure
                stress[1] += self.porous.points[i].pressure
            mean += (1.0 / 8.0) * (
                (2.0 / 3.0) * stress[0] + (1.0 / 3.0) * stress[1] - self.porous.points[i].pressure
            )

    def apply_pm4sand_parameter(mut self, name: String, value: Float64, point: Int):
        for i in range(len(self.pm4sand)):
            if point < 0 or point == i:
                pm4sand_parameter(self.pm4sand[i], name, value, self.stage == 0)

    def commit(mut self):
        self.porous.commit()
        self.soil_points.commit()
        for i in range(len(self.manzari)):
            self.manzari[i].commit(self.stage == 0)
        for i in range(len(self.pm4sand)):
            self.pm4sand[i].commit(self.stage == 0)
        for i in range(len(self.soil)):
            self.soil[i].commit(self.stage)
        for i in range(len(self.pressure_dependent_soil)):
            self.pressure_dependent_soil[i].commit(self.stage)
        self.has_committed_strain_rate = True


struct SurfaceAssemblyCache(Movable):
    var asd_concrete_1d_indices: List[Int]
    var reuse_asd_1d_response: Bool
    var limit_state_indices: List[Int]
    var pinching_limit_state_indices: List[Int]
    var material_committed_time: Float64
    var material_trial_time: Float64
    var coupled_sections: CoupledSectionCache
    var shell: ShellAssemblyCache
    var excitation_reaction_correction: List[Float64]
    var frame_masses: List[FrameMass]
    var continuum: ContinuumAssemblyCache
    var sfi_wall_indices: List[Int]
    var quad_work: ParallelElementWork
    var quads: List[QuadAssemblyEntry]
    var acoustic_boundaries: List[Int]
    var simple_contacts_3d: List[SimpleContact3D]
    var simple_contacts: List[SimpleContact2D]
    var simple_contact_index: List[Int]
    var contacts: List[BeamContact2D]
    var quad_beam_contacts: List[QuadBeamEmbedContact]
    var quad_beam_contact_index: List[Int]
    var beam_contacts_3d: List[BeamContact3D]
    var beam_contact_3d_index: List[Int]
    var beam_contact_3d_elements: List[Int]
    var contact_index: List[Int]
    var sand_points_present: Bool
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
    var reuse_static_beam_contact_trial: Bool
    var quad_index: List[Int]
    var pml_elements: List[PMLElement]
    var pml_index: List[Int]
    var asd_boundaries: List[ASDAbsorbingBoundary]
    var asd_boundary_index: List[Int]
    var lysmer_triangles: List[LysmerTriangle]
    var lysmer_triangle_index: List[Int]
    var up_quads: List[QuadUPAssemblyEntry]
    var up_quad_index: List[Int]
    var has_liquefied_springs: Bool
    var py_liq_stage: Int
    var tz_liq_stage: Int
    var qz_liq_stage: Int
    var has_liq_stress_series: Bool
    var liq_time_series: List[TimeSeriesInput]
    var liq_series_values: List[Float64]
    var liq_series_times: List[Float64]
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
        self.excitation_reaction_correction = []
        self.frame_masses = []
        self.continuum = ContinuumAssemblyCache()
        self.sfi_wall_indices = []
        self.quad_work = ParallelElementWork()
        self.quads = []
        self.acoustic_boundaries = []
        self.simple_contacts_3d = []
        self.simple_contacts = []
        self.simple_contact_index = []
        self.contacts = []
        self.quad_beam_contacts = []
        self.quad_beam_contact_index = []
        self.beam_contacts_3d = []
        self.beam_contact_3d_index = []
        self.beam_contact_3d_elements = []
        self.contact_index = []
        self.sand_points_present = False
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
        self.reuse_static_beam_contact_trial = False
        self.quad_index = []
        self.pml_elements = []
        self.pml_index = []
        self.asd_boundaries = []
        self.asd_boundary_index = []
        self.lysmer_triangles = []
        self.lysmer_triangle_index = []
        self.up_quads = []
        self.up_quad_index = []
        self.has_liquefied_springs = False
        self.asd_concrete_1d_indices = []
        self.reuse_asd_1d_response = False
        self.limit_state_indices = []
        self.pinching_limit_state_indices = []
        self.py_liq_stage = 0
        self.tz_liq_stage = 0
        self.qz_liq_stage = 0
        self.has_liq_stress_series = False
        self.liq_time_series = []
        self.liq_series_values = []
        self.liq_series_times = []
        self.up_bricks = []
        self.up_brick_index = []
        self.has_soil_points = False
        self.has_cyclic_soil = False
        self.has_viscous_j2 = False
        self.j2_time = 0.0
        self.j2_committed_time = 0.0
        self.pimy_definitions = []
        self.pdmy_definitions = []

    def clear_excitation(mut self):
        clear_frame_excitation(self.frame_masses)
        self.continuum.clear_brick_excitation()
        self.excitation_reaction_correction.clear()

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
        self.simple_contact_index.resize(len(elements), -1)
        self.contact_index.resize(len(elements), -1)
        self.quad_beam_contact_index.resize(len(elements), -1)
        self.beam_contact_3d_index.resize(len(elements), -1)
        self.zero_length_contact_index.resize(len(elements), -1)
        self.spatial_contact_index.resize(len(elements), -1)
        self.segment_contact_index.resize(len(elements), -1)
        self.penalty_matrix_index.resize(len(elements), -1)
        self.asd_contact_index.resize(len(elements), -1)
        self.up_quad_index.resize(len(elements), -1)
        self.up_brick_index.resize(len(elements), -1)
        self.pml_index.resize(len(elements), -1)
        self.asd_boundary_index.resize(len(elements), -1)
        self.lysmer_triangle_index.resize(len(elements), -1)
        for e in indices:
            ref elem = elements[e]
            if elem.type_tag == ElementTypeTag.PML:
                var points: List[ContinuumVector] = []
                for j in range(elem.node_count if elem.type != "PML2D_12" else 4):
                    ref node = nodes[node_pool[node_offsets[e] + j]]
                    points.append(ContinuumVector(node.x, node.y, node.z, 0.0))
                self.pml_index[e] = len(self.pml_elements)
                var properties = PMLProperties(fill=0.0)
                var solid_material = ContinuumVector(0.0)
                if elem.pml_3d_properties:
                    ref material = materials[elem.material]
                    solid_material = ContinuumVector(material.E, material.nu, material.rho, 0.0)
                else:
                    properties = elem.pml_properties.value()
                self.pml_elements.append(
                    PMLElement(
                        e,
                        points,
                        properties,
                        elem.type,
                        elem.pml_history,
                        elem.pml_3d_properties,
                        solid_material,
                    )
                )
                continue
            if elem.type_tag == ElementTypeTag.ASDAbsorbingBoundary:
                var points: List[ContinuumVector] = []
                for j in range(elem.node_count):
                    ref node = nodes[node_pool[node_offsets[e] + j]]
                    points.append(ContinuumVector(node.x, node.y, node.z, 0.0))
                self.asd_boundary_index[e] = len(self.asd_boundaries)
                self.asd_boundaries.append(
                    ASDAbsorbingBoundary(
                        e,
                        points^,
                        elem.asd_boundary.value(),
                        elem.asd_boundary_flags,
                        elem.dof_count // elem.node_count,
                    )
                )
                continue
            if elem.type_tag == ElementTypeTag.LysmerTriangle:
                var offset = node_offsets[e]
                ref a = nodes[node_pool[offset]]
                ref b = nodes[node_pool[offset + 1]]
                ref c = nodes[node_pool[offset + 2]]
                self.lysmer_triangle_index[e] = len(self.lysmer_triangles)
                self.lysmer_triangles.append(
                    LysmerTriangle(
                        e,
                        ContinuumVector(a.x, a.y, a.z, 0.0),
                        ContinuumVector(b.x, b.y, b.z, 0.0),
                        ContinuumVector(c.x, c.y, c.z, 0.0),
                        elem.lysmer_triangle.value(),
                    )
                )
                continue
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
            if elem.type_tag == ElementTypeTag.Tri31:
                var x: List[Float64] = []
                var y: List[Float64] = []
                for i in range(3):
                    ref node = nodes[node_pool[node_offsets[e] + i]]
                    x.append(node.x)
                    y.append(node.y)
                ref material = materials[elem.material]
                var matrix = tri31_elastic_stiffness(
                    material.E, material.nu, elem.thickness, elem.formulation == "PlaneStrain", x, y
                )
                var flat = List[Float64](capacity=36)
                for row in matrix:
                    for value in row:
                        flat.append(value)
                self.penalty_matrix_index[e] = len(self.penalty_matrices)
                self.penalty_matrices.append(flat^)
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
                var impact: Optional[ImpactNormal] = None
                if elem.impact_normal:
                    var (initial_gap, secondary, yield_gap) = elem.impact_normal.value()
                    impact = ImpactNormal(
                        initial_gap, secondary, yield_gap, elem.contact_normal_stiffness
                    )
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
                        impact^,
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
            if elem.acoustic_matrices:
                self.penalty_matrix_index[e] = len(self.penalty_matrices)
                self.penalty_matrices.append(elem.acoustic_matrices.value().stiffness.copy())
                if elem.type in ["FSIFluidBoundaryElement2D", "AV3D4", "VS3D4"]:
                    self.acoustic_boundaries.append(e)
                continue
            if elem.type_tag == ElementTypeTag.SimpleContact3D:
                self.simple_contact_index[e] = len(self.simple_contacts_3d)
                var dofs = Array[Int, 18](fill=0)
                for i in range(18):
                    dofs[i] = _elem_dof(elem, i)
                var points = _ContactCoordinates(fill=_ContactPoint(0.0))
                for j in range(5):
                    ref node = nodes[node_pool[node_offsets[e] + j]]
                    points[j] = _ContactPoint(node.x, node.y, node.z, 0.0)
                self.simple_contacts_3d.append(
                    SimpleContact3D(
                        dofs^,
                        points^,
                        elem.contact_gap_tol,
                        elem.contact_force_tol,
                        materials[elem.material].contact_parameters,
                    )
                )
                continue
            if elem.type_tag == ElementTypeTag.QuadBeamEmbedContact:
                var dofs = EmbedDofs(fill=0)
                var coordinates = EmbedNodes(fill=EmbedPoint(0.0))
                for j in range(14):
                    dofs[j] = _elem_dof(elem, j)
                for j in range(6):
                    ref node = nodes[node_pool[node_offsets[e] + j]]
                    coordinates[j] = EmbedPoint(node.x, node.y)
                self.quad_beam_contact_index[e] = len(self.quad_beam_contacts)
                self.quad_beam_contacts.append(
                    QuadBeamEmbedContact(dofs, coordinates, elem.quad_beam_embed.value())
                )
                continue
            if elem.type_tag == ElementTypeTag.SimpleContact2D:
                self.simple_contact_index[e] = len(self.simple_contacts)
                var dofs = ContactDofs(fill=0)
                for i in range(8):
                    dofs[i] = _elem_dof(elem, i)
                ref a = nodes[elem.node_index_1]
                ref b = nodes[elem.node_index_2]
                ref s = nodes[elem.node_index_3]
                self.simple_contacts.append(
                    SimpleContact2D(
                        dofs^,
                        Point2d(a.x, a.y),
                        Point2d(b.x, b.y),
                        Point2d(s.x, s.y),
                        elem.contact_gap_tol,
                        elem.contact_force_tol,
                        materials[elem.material].contact_parameters,
                    )
                )
                continue
            if elem.type_tag == ElementTypeTag.BeamContact3D:
                self.beam_contact_3d_index[e] = len(self.beam_contacts_3d)
                self.beam_contact_3d_elements.append(e)
                var dofs = BeamContactDofs(fill=0)
                for i in range(elem.dof_count):
                    dofs[i] = _elem_dof(elem, i)
                ref a = nodes[elem.node_index_1]
                ref b = nodes[elem.node_index_2]
                ref secondary = nodes[elem.node_index_3]
                var points: BeamContactAxes = [
                    BeamContactPoint(a.x, a.y, a.z, 0.0),
                    BeamContactPoint(b.x, b.y, b.z, 0.0),
                    BeamContactPoint(secondary.x, secondary.y, secondary.z, 0.0),
                ]
                var rotation = _beam3d_rotation(
                    a.x,
                    a.y,
                    a.z,
                    b.x,
                    b.y,
                    b.z,
                    elem.has_geom_vecxz,
                    elem.geom_vecxz_1,
                    elem.geom_vecxz_2,
                    elem.geom_vecxz_3,
                )
                var axes = BeamContactAxes(fill=BeamContactPoint(0.0))
                for i in range(3):
                    for j in range(3):
                        axes[i][j] = rotation[i][j]
                var penalty: Optional[Float64] = None
                if elem.type == "BeamContact3Dp":
                    penalty = elem.contact_normal_stiffness
                self.beam_contacts_3d.append(
                    BeamContact3D(
                        dofs,
                        points,
                        axes,
                        elem.thickness,
                        elem.contact_gap_tol,
                        elem.contact_force_tol,
                        elem.contact_initial,
                        materials[elem.material].contact_parameters,
                        penalty,
                    )
                )
                continue
            if elem.type_tag == ElementTypeTag.BeamContact2D:
                self.contact_index[e] = len(self.contacts)
                var dofs = ContactDofs(fill=0)
                for i in range(elem.dof_count):
                    dofs[i] = _elem_dof(elem, i)
                var a = nodes[elem.node_index_1]
                var b = nodes[elem.node_index_2]
                var secondary = nodes[elem.node_index_3]
                ref parameters = materials[elem.material].contact_parameters
                var penalty: Optional[Float64] = None
                if elem.type == "BeamContact2Dp":
                    penalty = elem.contact_normal_stiffness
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
                        penalty,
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
        var matrix_size = max_dofs * max_dofs
        var capacity = min(
            assembly_batch_capacity(SURFACE_BATCH_SIZE, matrix_size + max_dofs),
            SURFACE_BATCH_MATRIX_ENTRIES // matrix_size,
            len(indices),
        )
        self.quad_work = ParallelElementWork(
            capacity,
            matrix_size,
            max_dofs,
            0,
            positive_hint["STRUT_SURFACE_MIN_WORK", 1 << 30](SURFACE_MINIMUM_WORK),
        )
        self.quad_work.plan.cumulative.reserve(len(indices) + 1)
        for e in indices:
            ref elem = elements[e]
            var work = elem.dof_count * elem.dof_count // SURFACE_MATRIX_WORK_DIVISOR
            if self.quad_index[e] >= 0:
                ref quad = self.quads[self.quad_index[e]]
                self.sand_points_present = (
                    self.sand_points_present or len(quad.pm4sand) > 0 or len(quad.manzari) > 0
                )
                work += SURFACE_NONLINEAR_POINT_WORK * (
                    len(quad.soil)
                    + len(quad.pressure_dependent_soil)
                    + len(quad.pm4sand)
                    + len(quad.manzari)
                )
            elif self.up_quad_index[e] >= 0:
                ref quad = self.up_quads[self.up_quad_index[e]]
                self.sand_points_present = (
                    self.sand_points_present or len(quad.pm4sand) > 0 or len(quad.manzari) > 0
                )
                work += SURFACE_NONLINEAR_POINT_WORK * (
                    len(quad.pimy) + len(quad.pdmy) + len(quad.pm4sand) + len(quad.manzari)
                )
            elif self.up_brick_index[e] >= 0:
                ref brick = self.up_bricks[self.up_brick_index[e]]
                self.sand_points_present = self.sand_points_present or Bool(brick.manzari)
                work += SURFACE_NONLINEAR_POINT_WORK * (len(brick.pdmy) + Int(Bool(brick.manzari)))
            self.quad_work.plan.append(work)
        self.quad_work.finish_plan()

    def apply_up_self_weight(
        mut self,
        loads: List[ElementLoadInput],
        load_offsets: List[Int],
        load_pool: List[Int],
    ):
        self.continuum.apply_element_loads(loads, load_offsets, load_pool)
        for i in range(len(self.up_quads)):
            ref entry = self.up_quads[i]
            if not (entry.stabilized or entry.mixed):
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

        for i in range(len(self.up_bricks)):
            ref entry = self.up_bricks[i]
            if not entry.standard:
                continue
            var factors = SpatialVector(fill=1.0)
            var e = entry.element
            if len(load_offsets) > e + 1:
                var first = load_offsets[e]
                var last = load_offsets[e + 1]
                if first < last:
                    factors = SpatialVector(fill=0.0)
                    for j in range(first, last):
                        ref load = loads[load_pool[j]]
                        factors[0] += load.wx
                        factors[1] += load.wy
                        factors[2] += load.wz
            entry.apply_body_factors(factors)

    def update_asd_base_motion(
        mut self,
        time: Float64,
        series: List[TimeSeriesInput],
        values: List[Float64],
        times: List[Float64],
    ) raises:
        for i in range(len(self.asd_boundaries)):
            ref entry = self.asd_boundaries[i]
            if entry.absorbing and entry.properties.bottom:
                entry.set_base_velocity(
                    _asd_base_velocity(entry.properties.series_x, time, series, values, times),
                    _asd_base_velocity(entry.properties.series_y, time, series, values, times),
                    _asd_base_velocity(entry.properties.series_z, time, series, values, times),
                )

    def evaluate_asd_boundary(
        self,
        element: Int,
        dof_offset: Int,
        dof_pool: List[Int],
        u: List[Float64],
        tangent: Bool,
        mut matrix: List[Float64],
    ) -> BoundaryVector:
        ref entry = self.asd_boundaries[self.asd_boundary_index[element]]
        var local_u = BoundaryVector(fill=0.0)
        for i in range(entry.dofs):
            local_u[i] = u[dof_pool[dof_offset + entry.input_dof(i)]]
        var local = entry.resisting_force(local_u)
        var force = BoundaryVector(fill=0.0)
        for i in range(entry.dofs):
            force[entry.input_dof(i)] = local[i]
        if tangent:
            matrix = entry.input_matrix(entry.stiffness)
        return force

    def evaluate_lysmer_triangle(
        mut self,
        element: Int,
        dof_offset: Int,
        dof_pool: List[Int],
        u: List[Float64],
        tangent: Bool,
        mut force: LysmerTriangleVector,
        mut matrix: List[Float64],
    ):
        var displacement = LysmerTriangleVector(fill=0.0)
        for i in range(9):
            displacement[i] = u[dof_pool[dof_offset + i]]
        self.lysmer_triangles[self.lysmer_triangle_index[element]].evaluate(
            displacement, tangent, force, matrix
        )

    def form_lysmer_matrix[
        stiffness: Bool
    ](
        self,
        mut assembler: SparseAssembler,
        dof_offsets: List[Int],
        free_dof_pool: List[Int],
        mut values: List[Float64],
        mut support_values: List[Float64],
    ):
        zero_values(values, len(assembler.values))
        zero_values(support_values, len(assembler.support_values))
        swap(assembler.values, values)
        swap(assembler.support_values, support_values)
        for entry in self.lysmer_triangles:
            ref matrix = (Pointer(to=entry.stiffness) if stiffness else Pointer(to=entry.damping))[]
            assembler.add_element_matrix_flat(
                entry.element, free_dof_pool, dof_offsets[entry.element], 9, matrix
            )
        swap(assembler.values, values)
        swap(assembler.support_values, support_values)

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
        if self.simple_contact_index[element] >= 0:
            return self.simple_contacts[self.simple_contact_index[element]].evaluate(
                u, self.contact_friction, form_tangent, tangent
            )
        return self.contacts[self.contact_index[element]].evaluate(
            u, self.contact_friction, form_tangent, tangent, self.reuse_static_beam_contact_trial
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
        for i in range(entry.dofs):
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
                brick.element, free_dof_pool, dof_offsets[brick.element], brick.dofs, brick.mass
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
                    brick.element,
                    free_dof_pool,
                    dof_offsets[brick.element],
                    brick.dofs,
                    brick.solid_mass,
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
                brick.element, free_dof_pool, dof_offsets[brick.element], brick.dofs, brick.damping
            )
        damping = assembler.values.copy()

    def add_up_excitation_mass(
        self, dof_offsets: List[Int], dof_pool: List[Int], mut mass: List[Float64]
    ):
        for entry in self.up_quads:
            for i in range(entry.dofs):
                mass[dof_pool[dof_offsets[entry.element] + i]] += entry.solid_row_mass[i]

        for brick in self.up_bricks:
            for i in range(brick.dofs):
                mass[dof_pool[dof_offsets[brick.element] + i]] += brick.row_mass[i]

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

        for i in range(len(self.up_bricks)):
            ref brick = self.up_bricks[i]
            if brick.standard:
                brick.standard.value().initial_stiffness_difference(difference)
                assembler.add_element_matrix_flat(
                    brick.element, free_dof_pool, dof_offsets[brick.element], brick.dofs, difference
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
                brick.dofs,
                brick.damping,
                brick.mass,
                velocity,
                acceleration,
                force,
            )

    def has_coupled_elements(self) -> Bool:
        return len(self.up_quads) > 0 or len(self.up_bricks) > 0

    def has_soil_materials(self) -> Bool:
        for brick in self.up_bricks:
            if brick.standard and brick.standard.value().solid.is_nonlinear():
                return True
        return (
            self.sand_points_present
            or self.has_soil_points
            or len(self.pimy_definitions) > 0
            or len(self.pdmy_definitions) > 0
        )

    def revert_trial(mut self):
        for i in range(len(self.quad_beam_contacts)):
            self.quad_beam_contacts[i].revert()
        for i in range(len(self.spatial_contacts)):
            if self.spatial_contacts[i].impact:
                self.spatial_contacts[i].impact.value().revert()
        self.shell.revert_trial()
        self.continuum.revert_trial()

    def set_pinching_limit_state_flex(
        self,
        u: List[Float64],
        mut uniaxial_states: List[UniMaterialState],
    ):
        for i in self.pinching_limit_state_indices:
            ref history = uniaxial_states[i].pinching_limit_state[0]
            history.current_flex = u[history.flex_i] - u[history.flex_j]

    def asd_update_failed(self, uniaxial_states: List[UniMaterialState]) -> Bool:
        for state in self.asd_concrete_1d_indices:
            if asd_concrete_1d_update_failed(uniaxial_states[state]):
                return True
        return self.continuum.asd_update_failed()

    def start_material_time(mut self, time: Float64):
        self.material_committed_time = time
        self.set_material_time(time)

    def set_material_time(mut self, time: Float64):
        self.material_trial_time = time
        var increment = time - self.material_committed_time
        self.shell.material_dt = increment
        self.continuum.material_dt = increment
        self.continuum.set_rocking_time(time)

    def capture_initial_state(mut self):
        for i in range(len(self.up_quads)):
            self.up_quads[i].capture_initial_state()
        for i in range(len(self.quads)):
            ref quad = self.quads[i]
            quad.has_committed_strain_rate = False
            for gp in range(len(quad.initial_state_points)):
                ref wrapper = quad.initial_state_points[gp]
                # OpenSees captures the last strain passed to the wrapper. A
                # constitutive model can reconstruct a different committed strain.
                var material_strain = wrapper.trial_strain
                wrapper.capture(material_strain)

    def commit(mut self, time: Optional[Float64] = None, velocity: List[Float64] = []):
        for i in range(len(self.quad_beam_contacts)):
            self.quad_beam_contacts[i].commit()
        for i in range(len(self.beam_contacts_3d)):
            self.beam_contacts_3d[i].commit()
        for i in range(len(self.simple_contacts_3d)):
            self.simple_contacts_3d[i].commit(self.contact_friction)
        for i in range(len(self.simple_contacts)):
            self.simple_contacts[i].commit(self.contact_friction)
        for i in range(len(self.contacts)):
            if not self.contacts[i].removed:
                self.contacts[i].commit()
        self.material_committed_time = time.value() if time else self.material_trial_time
        self.coupled_sections.commit()
        self.shell.commit_layered_states()
        self.continuum.commit(velocity)
        if self.has_soil_materials():
            for i in range(len(self.quads)):
                self.quads[i].commit()
            for i in range(len(self.up_quads)):
                self.up_quads[i].commit()
            for i in range(len(self.up_bricks)):
                self.up_bricks[i].commit()

    def record_quad_field(
        self,
        element: Int,
        stress: Bool,
        extrapolate: Bool,
        dof_offset: Int,
        elem_dof_pool: List[Int],
        u: List[Float64],
        triangle: Bool = False,
    ) -> List[Float64]:
        var points = 3 if triangle else 4
        var field: List[Float64] = List[Float64](capacity=3 * points)
        for p in range(points):
            var values = self.record_quad(element, p, stress, 3, dof_offset, elem_dof_pool, u)
            for j in range(3):
                field.append(values[j])
        if not extrapolate:
            return field^

        if triangle:
            # SixNodeTri::getResponse extrapolates from its three material points.
            var rows: List[Float64] = [
                5.0 / 3.0,
                -1.0 / 3.0,
                -1.0 / 3.0,
                -1.0 / 3.0,
                5.0 / 3.0,
                -1.0 / 3.0,
                -1.0 / 3.0,
                -1.0 / 3.0,
                5.0 / 3.0,
                2.0 / 3.0,
                2.0 / 3.0,
                -1.0 / 3.0,
                -1.0 / 3.0,
                2.0 / 3.0,
                2.0 / 3.0,
                2.0 / 3.0,
                -1.0 / 3.0,
                2.0 / 3.0,
            ]
            var nodal = List[Float64](length=18, fill=0.0)
            for i in range(6):
                for j in range(3):
                    for p in range(3):
                        nodal[3 * i + j] += rows[3 * i + p] * field[3 * p + j]
            return nodal^

        # FourNodeQuad uses the same counterclockwise order for Gauss points
        # and nodes. Each row of its extrapolation matrix rotates the first.
        var weights: List[Float64] = [1.8660254037844386, -0.5, 0.1339745962155614, -0.5]
        var nodal = List[Float64](length=12, fill=0.0)
        for i in range(4):
            for j in range(3):
                for p in range(4):
                    nodal[3 * i + j] += weights[(p + 4 - i) % 4] * field[3 * p + j]
        return nodal^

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
            ref entry = self.up_bricks[self.up_brick_index[element]]
            var local_u = BrickUPVector(fill=0.0)
            for i in range(entry.dofs):
                local_u[i] = u[elem_dof_pool[dof_offset + i]]
            return entry.record(
                point, want_stress, want_state, stress_components, local_u, self.pdmy_definitions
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
            if want_state and point >= 0 and point < len(entry.manzari):
                return manzari_record(entry.manzari[point], want_stress, True, True)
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
        ref quad = self.quads[self.quad_index[element]]
        if want_state:
            if point < len(quad.manzari):
                return manzari_record(quad.manzari[point], want_stress, True, True)
            abort("material state recorder requires a supported material")
        return quad.record(point, want_stress, stress_components, local_u, self.pdmy_definitions)

    def apply_pdmy03_parameter(
        mut self,
        element: Int,
        material: Int,
        definition_index: Int,
        point: Int,
        name: String,
        value: Float64,
    ):
        var definition = self.pdmy_definitions[definition_index].copy()
        definition.update_03_parameter(name, value)
        self.pdmy_definitions[definition_index] = definition.copy()
        self.continuum.replace_pdmy03_definition(material, definition)
        if name != "frictionAngle" and name != "cohesion":
            return
        if element < len(self.quad_index):
            var quad = self.quad_index[element]
            if quad >= 0 and self.quads[quad].material == material:
                ref points = self.quads[quad].pressure_dependent_soil
                for i in range(len(points)):
                    if point < 0 or point == i:
                        points[i].rebuild_03_surfaces(definition)
                return
            var up = self.up_quad_index[element]
            if up >= 0 and self.up_quads[up].material == material:
                ref points = self.up_quads[up].pdmy
                for i in range(len(points)):
                    if point < 0 or point == i:
                        points[i].rebuild_03_surfaces(definition)
                return
            var brick = self.up_brick_index[element]
            if brick >= 0 and self.up_bricks[brick].material == material and point <= 0:
                self.up_bricks[brick].pdmy[0].rebuild_03_surfaces(definition)
                return
        self.continuum.rebuild_pdmy03_points(element, material, point)

    def _matching_manzari(self, element: Int, material: Int) -> Bool:
        if element < len(self.quad_index):
            var quad = self.quad_index[element]
            if quad >= 0:
                return self.quads[quad].material == material and len(self.quads[quad].manzari) > 0
            var up = self.up_quad_index[element]
            if up >= 0:
                return self.up_quads[up].material == material and len(self.up_quads[up].manzari) > 0
            var brick = self.up_brick_index[element]
            if brick >= 0:
                return self.up_bricks[brick].material == material and self.up_bricks[brick].manzari
        return self.continuum.matching_manzari(element, material)

    def update_manzari_stage(
        mut self,
        material: Int,
        input_stage: Int,
        element: Int = -1,
        point: Int = -1,
        memory: Bool = False,
    ):
        var selected = element
        if selected < 0:
            var n = max(len(self.quad_index), len(self.continuum.index_by_element))
            for i in range(n):
                if self._matching_manzari(i, material):
                    selected = i
                    break
        if selected < 0 or not self._matching_manzari(selected, material):
            return
        var stage = Int(UInt8(input_stage))
        for i in range(len(self.quads)):
            if len(self.quads[i].manzari) > 0 and (
                Bool(self.quads[i].manzari[0].params.memory) == memory
            ):
                self.quads[i].stage = stage
        for i in range(len(self.up_quads)):
            if len(self.up_quads[i].manzari) > 0 and (
                Bool(self.up_quads[i].manzari[0].params.memory) == memory
            ):
                self.up_quads[i].stage = stage
        for i in range(len(self.up_bricks)):
            if self.up_bricks[i].manzari and (
                Bool(self.up_bricks[i].manzari.value().params.memory) == memory
            ):
                self.up_bricks[i].stage = stage
        self.continuum.broadcast_manzari_stage(stage, memory)
        if stage == 1 and not memory:
            self.apply_manzari_parameter(selected, material, point, "stage", 1.0)

    def apply_manzari_parameter(
        mut self, element: Int, material: Int, point: Int, name: String, value: Float64
    ):
        if not self._matching_manzari(element, material):
            return
        if element < len(self.quad_index):
            var quad = self.quad_index[element]
            if quad >= 0:
                for i in range(len(self.quads[quad].manzari)):
                    if point < 0 or point == i:
                        _apply_manzari_point_parameter(self.quads[quad].manzari[i], name, value)
                return
            var up = self.up_quad_index[element]
            if up >= 0:
                for i in range(len(self.up_quads[up].manzari)):
                    if point < 0 or point == i:
                        _apply_manzari_point_parameter(self.up_quads[up].manzari[i], name, value)
                return
            var brick = self.up_brick_index[element]
            if brick >= 0 and point <= 0:
                _apply_manzari_point_parameter(self.up_bricks[brick].manzari.value(), name, value)
                return
        self.continuum.apply_manzari_parameter(element, material, point, name, value)

    def _has_pm4sand_material(self, material: Int) -> Bool:
        for quad in self.quads:
            if quad.material == material and len(quad.pm4sand) > 0:
                return True
        for quad in self.up_quads:
            if quad.material == material and len(quad.pm4sand) > 0:
                return True
        return self.continuum.has_pm4sand_material(material)

    def update_stress_density_stage(mut self, stage: Int):
        var n = max(len(self.quad_index), len(self.continuum.index_by_element))
        for element in range(n):
            var material = self.continuum.stress_density_material(element)
            if element < len(self.quad_index):
                var quad = self.quad_index[element]
                var up = self.up_quad_index[element]
                if (
                    quad >= 0
                    and len(self.quads[quad].pm4sand) > 0
                    and (self.quads[quad].pm4sand[0].density_model)
                ):
                    material = self.quads[quad].material
                elif (
                    up >= 0
                    and len(self.up_quads[up].pm4sand) > 0
                    and (self.up_quads[up].pm4sand[0].density_model)
                ):
                    material = self.up_quads[up].material
            if material >= 0:
                self.apply_pm4sand_parameter(
                    element, material, -1, "updateMaterialStage", Float64(stage)
                )
                return

    def update_pm4sand_stage(mut self, material: Int, input_stage: Int, silt: Bool):
        if not self._has_pm4sand_material(material):
            return
        var stage = Int(UInt8(input_stage))
        self.continuum.update_pm4sand_stage(stage, silt)
        for i in range(len(self.quads)):
            if len(self.quads[i].pm4sand) != 0 and (
                Bool(self.quads[i].pm4sand[0].definition.silt) == silt
            ):
                self.quads[i].stage = stage
        for i in range(len(self.up_quads)):
            if len(self.up_quads[i].pm4sand) != 0 and (
                Bool(self.up_quads[i].pm4sand[0].definition.silt) == silt
            ):
                self.up_quads[i].stage = stage

    def apply_pm4sand_parameter(
        mut self, element: Int, material: Int, point: Int, name: String, value: Float64
    ):
        var quad = self.quad_index[element] if element < len(self.quad_index) else -1
        var up = self.up_quad_index[element] if element < len(self.up_quad_index) else -1
        if quad >= 0 and self.quads[quad].material == material:
            self.quads[quad].apply_pm4sand_parameter(name, value, point)
        elif up >= 0 and self.up_quads[up].material == material:
            self.up_quads[up].apply_pm4sand_parameter(name, value, point)
        else:
            self.continuum.apply_pm4sand_parameter(element, material, point, name, value)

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

    def update_von_papa(
        mut self,
        element: Int,
        point: Int,
        name: String,
        value: Float64,
        definitions: List[LayeredShellSectionDef],
    ):
        if (
            element < len(self.continuum.index_by_element)
            and self.continuum.index_by_element[element] >= 0
        ):
            ref membrane_points = self.continuum.entries[
                self.continuum.index_by_element[element]
            ].element.membrane_points
            for i in range(len(membrane_points)):
                if point < 0 or point == i:
                    membrane_points[i].update_von_papa(name, value)
        elif (
            element < len(self.shell.entry_by_element) and self.shell.entry_by_element[element] >= 0
        ):
            ref entry = self.shell.entries[self.shell.entry_by_element[element]]
            if entry.section < 0:
                return
            ref layers = definitions[entry.section].j2_layers
            for gp in range(entry.dof_count // 6):
                for i in range(len(layers)):
                    if layers[i].von_papa and (point < 0 or point == i):
                        ref state = self.shell.j2_states[entry.j2_offset + gp * len(layers) + i]
                        state.von_papa[0].update(name, value)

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
            if len(solid.initial_nd_offsets) > 0 and name in [
                "eps0",
                "eps0_11",
                "eps0_22",
                "eps0_33",
                "eps0_12",
                "eps0_23",
                "eps0_13",
            ]:
                solid.update_initial_nd_parameter(point, name, value)
                return
            if solid.ggmax:
                solid.update_ggmax_parameter(point, name, value)
                return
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


def _apply_manzari_point_parameter(mut state: ManzariState, name: String, value: Float64):
    if name == "stage":
        state.elastic_to_plastic()
    else:
        manzari_parameter(state, name, value)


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
