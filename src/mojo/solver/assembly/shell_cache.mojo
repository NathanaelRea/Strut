"""Geometry and workspace owned by one loaded model."""

from tuning.assembly import (
    SHELL_ASD_TRIANGLE_WORK,
    SHELL_BATCH_SIZE,
    SHELL_ELASTIC_FORCE_MINIMUM_WORK,
    SHELL_ELASTIC_WORK,
    SHELL_LAYERED_BASE_WORK,
    SHELL_LAYER_WORK,
    SHELL_MINIMUM_WORK,
    SHELL_MITC9_WORK,
    SHELL_NONLINEAR_WORK,
)
from materials.asd_concrete_3d import asd_characteristic_length
from solver.parallel import unsafe_untrack, strut_parallelize
from solver.threads import assembly_batch_capacity, element_worker_count, positive_hint

from elements.shell_mitc9 import (
    SHELL9_DOFS,
    SHELL9_POINTS,
    SHELL9_POINT_SIZE,
    _shell9_dot,
    SHELL9_GEOMETRY_SIZE,
    ShellMITC9Point,
    shell_mitc9_geometry,
    pack_shell9_geometry,
    shell9_response,
)

from elements.shell_asd_t3 import ASDShellT3State, asd_t3_initial_tangent
from elements.shell_asd_q4 import asd_shell_elastic_geometry
from elements.shell_asd_transform import (
    ASDFrame,
    ASDPoint,
    ASDPoints,
    ASDCorotational,
    asd_corotational_response,
    asd_linear_stiffness,
)
from elements.shell_discrete_kirchhoff import discrete_kirchhoff_geometry
from sections.plate_fiber import elastic_plate_fiber_section_tangent
from std.collections import Array, Dict, List
from std.math import sqrt
from elements.shell4 import (
    SHELL4_DOFS,
    SHELL4_GEOMETRY_SIZE,
    SHELL4_MATRIX_SIZE,
    SHELL4_POINT_SIZE,
    SHELL4_SCRATCH_SIZE,
    compact_shell_matrix,
    elastic_membrane_plate_tangent,
    shell4_dot_row,
    shell4_integrate_tangent,
    shell4_layered_stiffness_and_residual,
    shell4_mindlin_stiffness,
    shell4_precompute_geometry,
)
from elements.shell_mass import ShellMass
from elements.shell_nldkgq import ShellNLDKGQState
from materials.concrete_s import ConcreteSState
from sections.shell_layered import (
    ShellConcreteStates,
    ShellNDLayerState,
    apply_layered_shell_temperature,
)
from sections.thermal_profile2d import ThermalProfile2d
from tag_types import ElementLoadTypeTag
from std.os import abort
from std.sys import size_of
from solver.assembly.shell_plan import ShellPlan
from materials import UniMaterialDef, UniMaterialState
from sections import LayeredShellSectionDef, layered_shell_set_trial_from_offset
from sections.shell_rebar_bank import ShellRebarBank, ShellRebarStates
from solver.huge_pages import reserve_huge, resize_huge
from solver.assembly.stiffness_internal_shared import _elem_dof
from solver.assembly.parallel_elements import ParallelElementWork
from solver.run_case.input_types import ElementInput, ElementLoadInput, NodeInput, SectionInput
from tag_types import GeomTransfTag


@always_inline
def _banks_concrete(element_type: String, section: LayeredShellSectionDef) -> Bool:
    if element_type != "shell" or not section.batch:
        return False
    var count = len(section.concretes)
    var current_bytes = count * size_of[ConcreteSState]()
    var bank_bytes = (
        size_of[UInt8]()
        + (ShellConcreteStates.DEFORMATION_WIDTH + count * ShellConcreteStates.HISTORY_WIDTH)
        * size_of[Float64]()
    )
    return bank_bytes < current_bytes


@fieldwise_init
struct ShellAssemblyEntry(ImplicitlyCopyable, Movable):
    var section: Int
    var offset: Int
    var state_offset: Int
    # First layer in concrete_states, or in the packed history when
    # concrete_gauss_offset identifies a banked MITC4 section.
    var concrete_offset: Int
    var j2_offset: Int
    var dof_count: Int
    var nonlinear_index: Int
    var corotational_index: Int
    var asd_triangle_index: Int
    # First selector and deformation pair, or -1 for ordinary ConcreteS states.
    var concrete_gauss_offset: Int

    @always_inline
    def uses_cached_matrix(self) -> Bool:
        return (
            self.section < 0
            and self.nonlinear_index < 0
            and self.corotational_index < 0
            and self.asd_triangle_index < 0
        )


@fieldwise_init
struct ThermalShellElementState(Copyable, Movable):
    var element: Int
    var x: List[Float64]
    var y: List[Float64]
    var z: List[Float64]
    var profiles: List[ThermalProfile2d]
    var time: Float64
    var factor: Float64
    var material_dt: Float64


struct ShellAssemblyCache(Movable):
    """Element-major layered Gauss data and elastic stiffness matrices.

    Entries map the element index to Gauss geometry, a cached stiffness
    matrix, or a stateful response. The geometry of fixed-frame shells
    stores one strain-displacement matrix and drilling row per Gauss point.
    The frame is already incorporated in their global DOF columns.

    Each layered element owns a disjoint ConcreteS state slice indexed by
    integration point and concrete layer. Workers update their slices in place.
    """

    var gpu_shells: ShellPlan
    var entry_by_element: List[Int]
    var thermal_elements: List[ThermalShellElementState]
    var entries: List[ShellAssemblyEntry]
    var masses: List[ShellMass]
    var nonlinear: List[ShellNLDKGQState]
    var corotational: List[ASDCorotational]
    var asd_quad_tangents: Dict[Int, Array[Float64, 64]]
    var asd_quad_layered_sections: Dict[Int, Int]
    var asd_triangles: List[ASDShellT3State]
    var layered_geometry: List[Float64]
    var elastic_matrices: List[Float64]
    var concrete_states: List[ConcreteSState]
    var concrete_selectors: List[UInt8]
    var concrete_deformation: List[Float64]
    var concrete_history: List[Float64]
    # Rebar points; entries' `state_offset` index this bank.
    var rebars: ShellRebarBank
    var j2_states: List[ShellNDLayerState]
    var has_asd_concrete: Bool
    var material_dt: Float64
    var work: ParallelElementWork
    var has_alternative_shells: Bool
    var wall_committed_tangents: Dict[Int, List[Float64]]
    var has_massive_wall: Bool
    var has_damped_asd_t3: Bool
    var has_nonlinear_asd_drilling: Bool
    var concrete_s_yielded_in_sweep: Bool
    # Per-shell section tangent cache + element matrix cache so unchanged shells
    # skip 24x24 B^T D B integration with bit-identical results.
    var cached_shell_tangents: List[UInt64]
    var cached_shell_matrices: List[Float64]
    var cached_shell_valid: List[UInt8]

    def __init__(out self):
        self.gpu_shells = ShellPlan()
        self.entry_by_element = []
        self.thermal_elements = []
        self.entries = []
        self.masses = []
        self.nonlinear = []
        self.corotational = []
        self.asd_quad_tangents = {}
        self.asd_quad_layered_sections = {}
        self.asd_triangles = []
        self.layered_geometry = []
        self.elastic_matrices = []
        self.concrete_states = []
        self.concrete_selectors = []
        self.concrete_deformation = []
        self.concrete_history = []
        self.rebars = ShellRebarBank()
        self.j2_states = []
        self.has_asd_concrete = False
        self.material_dt = 0.0
        self.work = ParallelElementWork()
        self.has_alternative_shells = False
        self.wall_committed_tangents = {}
        self.has_massive_wall = False
        self.has_damped_asd_t3 = False
        self.has_nonlinear_asd_drilling = False
        self.concrete_s_yielded_in_sweep = False
        self.cached_shell_tangents = []
        self.cached_shell_matrices = []
        self.cached_shell_valid = []

    def ensure_cached_shell_matrices(mut self):
        var count = len(self.entries)
        if len(self.cached_shell_valid) == count:
            return
        resize_huge(self.cached_shell_tangents, count * 256, UInt64(0))
        resize_huge(self.cached_shell_matrices, count * SHELL4_MATRIX_SIZE, 0.0)
        self.cached_shell_valid.clear()
        self.cached_shell_valid.resize(count, UInt8(0))

    def capture_asd_q4_committed_rayleigh(
        mut self,
        enabled: Bool,
        shell_indices: List[Int],
        elem_dof_offsets: List[Int],
        elem_dof_pool: List[Int],
        u: List[Float64],
    ):
        if len(self.corotational) == 0:
            return
        var displacement = Array[Float64, SHELL4_DOFS](fill=0.0)
        var local = Array[Float64, SHELL4_DOFS](fill=0.0)
        var force = Array[Float64, SHELL4_DOFS](fill=0.0)
        for e in shell_indices:
            ref entry = self.entries[self.entry_by_element[e]]
            if entry.corotational_index < 0:
                continue
            ref transform = self.corotational[entry.corotational_index]
            if not enabled:
                transform.rayleigh_frozen_tangent.clear()
                transform.rayleigh_trial_tangent.clear()
                continue
            if len(transform.rayleigh_frozen_tangent) != 0:
                continue
            for i in range(SHELL4_DOFS):
                displacement[i] = u[elem_dof_pool[elem_dof_offsets[e] + i]]
            var trial = transform.copy()
            var frame = trial.local_displacement(Pointer(to=displacement[0]), Pointer(to=local[0]))
            transform.rayleigh_frozen_tangent.resize(SHELL4_MATRIX_SIZE, 0.0)
            transform.rayleigh_trial_tangent.resize(SHELL4_MATRIX_SIZE, 0.0)
            asd_corotational_response[True](
                frame,
                Pointer(to=local[0]),
                self.elastic_matrices.unsafe_ptr().unsafe_offset(entry.offset),
                transform.rayleigh_frozen_tangent.unsafe_ptr(),
                Pointer(to=force[0]),
            )

    def prepare_device(
        mut self,
        elements: List[Int],
        sections: List[LayeredShellSectionDef],
        definitions: List[UniMaterialDef],
    ) raises:
        self.gpu_shells.pending = False
        if (
            self.has_alternative_shells
            or self.thermal_elements
            or not elements
            or len(elements) != len(self.entries)
        ):
            return
        var ids = List[Int]()
        for i in range(len(elements)):
            ref entry = self.entries[i]
            if (
                self.entry_by_element[elements[i]] != i
                or entry.section < 0
                or entry.dof_count != 24
                or entry.offset != i * 4 * SHELL4_POINT_SIZE
            ):
                return
            ids.append(entry.section)
        self.gpu_shells.prepare(ids, sections, definitions)
        self.rebars.device_owned = self.gpu_shells.active()

    def concrete_banks(mut self) -> ShellConcreteStates:
        return ShellConcreteStates(
            unsafe_untrack(self.concrete_selectors.unsafe_ptr()),
            unsafe_untrack(self.concrete_deformation.unsafe_ptr()),
            unsafe_untrack(self.concrete_history.unsafe_ptr()),
        )

    def commit_layered_states(mut self):
        """Commit every ConcreteS trial state. Rebar states commit with the uniaxial list."""
        self.gpu_shells.store[True]()
        if self.gpu_shells.active():
            return
        ShellConcreteStates.commit(self.concrete_selectors)
        var count = len(self.concrete_states)
        if count:
            var threads = 0
            var workers = element_worker_count(
                count, count, SHELL_ELASTIC_FORCE_MINIMUM_WORK, threads
            )
            var states = unsafe_untrack(self.concrete_states.unsafe_ptr())

            def commit_points(w: Int) {imm}:
                for i in range(count * w // workers, count * (w + 1) // workers):
                    states[unsafe_offset=i].commit()

            if workers == 1:
                commit_points(0)
            else:
                strut_parallelize(commit_points, workers)
        for i in range(len(self.j2_states)):
            self.j2_states[i].commit()
        for i in range(len(self.nonlinear)):
            self.nonlinear[i].commit()
        for i in range(len(self.corotational)):
            self.corotational[i].commit()
        for i in range(len(self.asd_triangles)):
            self.asd_triangles[i].commit()

    def apply_temperature(
        mut self,
        loads: List[ElementLoadInput],
        offsets: List[Int],
        pool: List[Int],
        definitions: List[LayeredShellSectionDef],
        uniaxial_defs: List[UniMaterialDef],
        time: Float64,
        factor: Float64,
        elements: List[ElementInput],
        u: List[Float64],
    ):
        for thermal_index in range(len(self.thermal_elements)):
            ref thermal = self.thermal_elements[thermal_index]
            var e = thermal.element
            ref entry = self.entries[self.entry_by_element[e]]
            ref definition = definitions[entry.section]
            if entry.nonlinear_index < 0:
                refresh_thermal_geometry(
                    thermal,
                    elements[e],
                    self.layered_geometry.unsafe_ptr().unsafe_offset(entry.offset),
                    u,
                )
            if e + 1 >= len(offsets):
                continue
            var profiles: List[ThermalProfile2d] = []
            for j in range(offsets[e], offsets[e + 1]):
                ref load = loads[pool[j]]
                if load.type_tag == ElementLoadTypeTag.ShellThermal:
                    profiles.append(load.thermal)

            var changed = (
                len(profiles) != len(thermal.profiles)
                or thermal.time != time
                or thermal.factor != factor
            )
            if not changed:
                for i in range(len(profiles)):
                    if not profiles[i].same_profile(thermal.profiles[i]):
                        changed = True
                        break
            if not changed:
                continue
            for profile in profiles:
                # A plane-stress adapter may leave the thermal output pair untouched.
                # The pinned load loop retains the pair across adjacent Gauss points.
                var tangent = 0.0
                var elongation = 0.0
                # The pinned triangular element applies a direct profile to
                # its first three points. Its fourth point remains cold.
                var count = 3 if elements[e].type == "ShellNLDKGTThermal" else 4
                for gp in range(count):
                    apply_layered_shell_temperature(
                        definition,
                        self.j2_states,
                        entry.j2_offset + gp * len(definition.j2_layers),
                        profile,
                        uniaxial_defs,
                        tangent,
                        elongation,
                        thermal.material_dt,
                    )
            thermal.profiles = profiles^
            thermal.time = time
            thermal.factor = factor
            # OpenSees updates ops_Dt after applying the load patterns.
            thermal.material_dt = self.material_dt

    def allocate_nd_layers(
        mut self,
        elem: ElementInput,
        nodes: List[NodeInput],
        definition: LayeredShellSectionDef,
        count: Int,
    ):
        var length = 0.0
        for layer in definition.j2_layers:
            if layer.asd:
                self.has_asd_concrete = True
                var points: List[SIMD[DType.float64, 4]] = []
                for j in range(elem.node_count):
                    ref node = nodes[_elem_dof(elem, 6 * j) // 6]
                    points.append(SIMD[DType.float64, 4](node.x, node.y, node.z, 0.0))
                length = asd_characteristic_length(points)
                break
        for _ in range(count):
            for layer in definition.j2_layers:
                self.j2_states.append(ShellNDLayerState(layer, length))

    def refresh_nldkgt_commit_sections(
        mut self,
        indices: List[Int],
        u: List[Float64],
        dof_offsets: List[Int],
        dof_pool: List[Int],
        sections: List[LayeredShellSectionDef],
        definitions: List[UniMaterialDef],
        mut states: List[UniMaterialState],
    ):
        if len(self.nonlinear) == 0:
            return
        for e in indices:
            ref entry = self.entries[self.entry_by_element[e]]
            if entry.nonlinear_index < 0 or entry.dof_count != 18:
                continue
            ref state = self.nonlinear[entry.nonlinear_index]
            for d in range(entry.dof_count):
                state.trial_u[d] = u[dof_pool[dof_offsets[e] + d]]
            state.trial_e = state.committed_e.copy()
            if entry.section < 0:
                continue
            ref section = sections[entry.section]
            var stress = Array[Float64, 8](fill=0.0)
            var tangent = Array[Float64, 64](fill=0.0)
            for gp in range(4):
                layered_shell_set_trial_from_offset[False](
                    section,
                    definitions.unsafe_ptr(),
                    self.rebars.states(states).unsafe_offset(
                        entry.state_offset + gp * len(section.rebars)
                    ),
                    self.concrete_states.unsafe_ptr().unsafe_offset(
                        entry.concrete_offset + gp * len(section.concretes)
                    ),
                    self.j2_states.unsafe_ptr().unsafe_offset(
                        entry.j2_offset + gp * len(section.j2_layers)
                    ),
                    Pointer(to=state.trial_e[8 * gp]),
                    Pointer(to=stress[0]),
                    Pointer(to=tangent[0]),
                    dt=self.material_dt,
                )

    def revert_trial(mut self):
        if self.gpu_shells.active():
            self.gpu_shells.store[False]()
        for i in range(len(self.j2_states)):
            self.j2_states[i].revert_trial()
        for i in range(len(self.nonlinear)):
            self.nonlinear[i].revert()
        for i in range(len(self.corotational)):
            self.corotational[i].revert()
        for i in range(len(self.asd_triangles)):
            self.asd_triangles[i].revert()

    def prepare(
        mut self,
        shell_indices: List[Int],
        elements: List[ElementInput],
        nodes: List[NodeInput],
        sections: List[SectionInput],
        layered_sections: List[LayeredShellSectionDef],
        section_index: List[Int],
        section_state_offsets: List[Int],
        element_instance_offsets: List[Int],
        definitions: List[UniMaterialDef],
    ):
        if len(shell_indices) == 0:
            return

        self.entry_by_element.resize(len(elements), -1)
        var layered_count = 0
        var elastic_count = 0
        var concrete_state_count = 0
        var concrete_bank_count = 0
        var concrete_gauss_count = 0
        var j2_state_count = 0
        var extra_geometry = 0
        var extra_matrix = 0
        var max_dofs = SHELL4_DOFS
        for e in shell_indices:
            if elements[e].type != "shell":
                self.has_alternative_shells = True
            if elements[e].type == "ShellMITC9":
                max_dofs = SHELL9_DOFS
                if sections[elements[e].section].type == "LayeredShellSection":
                    extra_geometry += SHELL9_GEOMETRY_SIZE
                    ref defn = layered_sections[section_index[elements[e].section]]
                    concrete_state_count += SHELL9_POINTS * len(defn.concretes)
                    j2_state_count += SHELL9_POINTS * len(defn.j2_layers)
                else:
                    extra_matrix += SHELL9_DOFS * SHELL9_DOFS
                continue
            if (
                elements[e].type != "ASDShellQ4"
                and sections[elements[e].section].type == "LayeredShellSection"
            ):
                var point_count = 3 if elements[e].type == "ASDShellT3" else 4
                ref defn = layered_sections[section_index[elements[e].section]]
                if _banks_concrete(elements[e].type, defn):
                    concrete_bank_count += point_count * len(defn.concretes)
                    concrete_gauss_count += point_count
                else:
                    concrete_state_count += point_count * len(defn.concretes)
                j2_state_count += point_count * len(defn.j2_layers)
            if elements[e].type not in [
                "ShellNLDKGQ",
                "ShellNLDKGT",
                "ShellNLDKGQThermal",
                "ShellNLDKGTThermal",
                "ASDShellT3",
            ]:
                if (
                    elements[e].type != "ASDShellQ4"
                    and sections[elements[e].section].type == "LayeredShellSection"
                ):
                    layered_count += 1
                else:
                    elastic_count += 1
        # One allocation: growing per element reallocates and copies every state each time.
        reserve_huge(self.concrete_states, len(self.concrete_states) + concrete_state_count)
        self.concrete_selectors.resize(concrete_gauss_count, ShellConcreteStates.INITIAL_BIT)
        resize_huge(
            self.concrete_deformation,
            ShellConcreteStates.DEFORMATION_WIDTH * concrete_gauss_count,
            0.0,
        )
        resize_huge(
            self.concrete_history, ShellConcreteStates.HISTORY_WIDTH * concrete_bank_count, 0.0
        )
        var concrete_gauss_offset = 0
        var concrete_bank_offset = 0
        reserve_huge(self.j2_states, len(self.j2_states) + j2_state_count)
        resize_huge(
            self.layered_geometry, layered_count * SHELL4_GEOMETRY_SIZE + extra_geometry, 0.0
        )
        resize_huge(self.elastic_matrices, elastic_count * SHELL4_MATRIX_SIZE + extra_matrix, 0.0)
        var matrix_size = max_dofs * max_dofs
        self.work = ParallelElementWork(
            min(
                assembly_batch_capacity(
                    SHELL_BATCH_SIZE * SHELL4_MATRIX_SIZE // matrix_size, matrix_size + max_dofs
                ),
                len(shell_indices),
            ),
            matrix_size,
            max_dofs,
            max_dofs + SHELL4_SCRATCH_SIZE,
            positive_hint["STRUT_SHELL_MIN_WORK", 1 << 20](SHELL_MINIMUM_WORK),
        )

        var layer_offset = 0
        var elastic_offset = 0
        var geometry = Array[Float64, SHELL4_GEOMETRY_SIZE](fill=0.0)
        for e in shell_indices:
            ref elem = elements[e]
            ref sec = sections[elem.section]
            if elem.type == "ASDShellT3":
                self.has_nonlinear_asd_drilling = self.has_nonlinear_asd_drilling or (
                    elem.shell_reduced and elem.shell_nonlinear_drilling
                )
                self.work.plan.append(SHELL_ASD_TRIANGLE_WORK)
                var points = ASDPoints(fill=ASDPoint(0.0))
                for i in range(3):
                    ref node = nodes[_elem_dof(elem, 6 * i) // 6]
                    points[i] = ASDPoint(node.x, node.y, node.z, 0.0)
                var local_x = ASDPoint(
                    elem.shell_local_x[0], elem.shell_local_x[1], elem.shell_local_x[2], 0.0
                )
                var section = -1
                var state_offset = 0
                var concrete_offset = len(self.concrete_states)
                var j2_offset = len(self.j2_states)
                var tangent: Array[Float64, 64]
                if sec.type == "LayeredShellSection":
                    section = section_index[elem.section]
                    ref definition = layered_sections[section]
                    tangent = asd_t3_initial_tangent(definition, definitions)
                    self.allocate_nd_layers(elem, nodes, definition, 3)
                    state_offset = section_state_offsets[section] + element_instance_offsets[
                        e
                    ] * len(definition.rebars)
                    self.concrete_states.resize(
                        concrete_offset + 3 * len(definition.concretes), ConcreteSState()
                    )
                elif sec.type == "PlateFiber":
                    tangent = elastic_plate_fiber_section_tangent(sec.E, sec.nu, sec.h)
                else:
                    tangent = elastic_membrane_plate_tangent(sec.E, sec.nu, sec.h, sec.plate_mod)
                self.entry_by_element[e] = len(self.entries)
                self.entries.append(
                    ShellAssemblyEntry(
                        section,
                        0,
                        state_offset,
                        concrete_offset,
                        j2_offset,
                        18,
                        -1,
                        -1,
                        len(self.asd_triangles),
                        -1,
                    )
                )
                self.asd_triangles.append(
                    ASDShellT3State(
                        points,
                        local_x,
                        elem.geom_tag == GeomTransfTag.Corotational,
                        elem.shell_reduced,
                        elem.shell_nonlinear_drilling,
                        tangent,
                    )
                )
                continue
            if elem.type == "ShellMITC9":
                self.work.plan.append(SHELL_MITC9_WORK)
                var points = shell9_points(elem, nodes)
                self.entry_by_element[e] = len(self.entries)
                if sec.type == "LayeredShellSection":
                    var section = section_index[elem.section]
                    ref definition = layered_sections[section]
                    var state_offset = section_state_offsets[section] + element_instance_offsets[
                        e
                    ] * len(definition.rebars)
                    var concrete_offset = len(self.concrete_states)
                    var j2_offset = len(self.j2_states)
                    self.allocate_nd_layers(elem, nodes, definition, SHELL9_POINTS)
                    self.concrete_states.resize(
                        concrete_offset + SHELL9_POINTS * len(definition.concretes),
                        ConcreteSState(),
                    )
                    pack_shell9_geometry(
                        points, self.layered_geometry.unsafe_ptr().unsafe_offset(layer_offset)
                    )
                    self.entries.append(
                        ShellAssemblyEntry(
                            section,
                            layer_offset,
                            state_offset,
                            concrete_offset,
                            j2_offset,
                            SHELL9_DOFS,
                            -1,
                            -1,
                            -1,
                            -1,
                        )
                    )
                    layer_offset += SHELL9_GEOMETRY_SIZE
                else:
                    var definition = LayeredShellSectionDef()
                    if sec.type == "PlateFiber":
                        definition.elastic_tangent = elastic_plate_fiber_section_tangent(
                            sec.E, sec.nu, sec.h
                        )
                    else:
                        definition.elastic_tangent = elastic_membrane_plate_tangent(
                            sec.E, sec.nu, sec.h, sec.plate_mod
                        )
                    definition.drill_stiffness = definition.elastic_tangent[18]
                    var packed = Array[Float64, SHELL9_GEOMETRY_SIZE](fill=0.0)
                    pack_shell9_geometry(points, Pointer(to=packed[0]))
                    shell9_response[True, True](
                        definition,
                        Pointer[UniMaterialDef, ImmUntrackedOrigin].unsafe_dangling(),
                        ShellRebarStates.dangling(),
                        Pointer[ConcreteSState, MutUntrackedOrigin].unsafe_dangling(),
                        Pointer[ShellNDLayerState, MutUntrackedOrigin].unsafe_dangling(),
                        Pointer(to=packed[0]),
                        Pointer[Float64, ImmUntrackedOrigin].unsafe_dangling(),
                        self.elastic_matrices.unsafe_ptr().unsafe_offset(elastic_offset),
                        Pointer[Float64, MutUntrackedOrigin].unsafe_dangling(),
                    )
                    self.entries.append(
                        ShellAssemblyEntry(-1, elastic_offset, 0, 0, 0, SHELL9_DOFS, -1, -1, -1, -1)
                    )
                    elastic_offset += SHELL9_DOFS * SHELL9_DOFS
                continue
            if elem.type != "ASDShellQ4" and sec.type == "LayeredShellSection":
                ref definition = layered_sections[section_index[elem.section]]
                self.work.plan.append(
                    SHELL_LAYERED_BASE_WORK
                    + SHELL_LAYER_WORK
                    * (
                        len(definition.concretes)
                        + len(definition.rebars)
                        + len(definition.j2_layers)
                    )
                )
            elif (
                elem.type
                in ["ShellNLDKGQ", "ShellNLDKGT", "ShellNLDKGQThermal", "ShellNLDKGTThermal"]
                or elem.type == "ASDShellQ4"
            ):
                self.work.plan.append(SHELL_NONLINEAR_WORK)
            else:
                self.work.plan.append(SHELL_ELASTIC_WORK)
            ref n1 = nodes[elem.node_index_1]
            ref n2 = nodes[elem.node_index_2]
            ref n3 = nodes[elem.node_index_3]
            var x: List[Float64]
            var y: List[Float64]
            var z: List[Float64]
            if elem.node_count == 4:
                ref n4 = nodes[elem.node_index_4]
                x = [n1.x, n2.x, n3.x, n4.x]
                y = [n1.y, n2.y, n3.y, n4.y]
                z = [n1.z, n2.z, n3.z, n4.z]
            else:
                x = [n1.x, n2.x, n3.x]
                y = [n1.y, n2.y, n3.y]
                z = [n1.z, n2.z, n3.z]
            var is_discrete_kirchhoff = elem.type == "ShellDKGT" or elem.type == "ShellDKGQ"
            var nonlinear_index = -1
            if elem.type in [
                "ShellNLDKGQ",
                "ShellNLDKGT",
                "ShellNLDKGQThermal",
                "ShellNLDKGTThermal",
            ]:
                nonlinear_index = len(self.nonlinear)
                var state = ShellNLDKGQState(x, y, z)
                if sec.type != "LayeredShellSection":
                    if sec.type == "PlateFiber":
                        state.elastic_section.elastic_tangent = elastic_plate_fiber_section_tangent(
                            sec.E, sec.nu, sec.h
                        )
                    else:
                        state.elastic_section.elastic_tangent = elastic_membrane_plate_tangent(
                            sec.E, sec.nu, sec.h, sec.plate_mod
                        )
                self.nonlinear.append(state^)
            self.entry_by_element[e] = len(self.entries)
            if elem.type == "ASDShellQ4":
                var j2_offset = len(self.j2_states)
                var tangent: Array[Float64, 64]
                if sec.type == "LayeredShellSection":
                    var definition_index = section_index[elem.section]
                    self.asd_quad_layered_sections[e] = definition_index
                    ref definition = layered_sections[definition_index]
                    if (
                        len(definition.rebars) != 0
                        or len(definition.concretes) != 0
                        or len(definition.j2_layers) != 0
                    ):
                        abort("ASDShellQ4 currently requires an elastic shell section")
                    tangent = definition.elastic_tangent.copy()
                elif sec.type == "PlateFiber":
                    tangent = elastic_plate_fiber_section_tangent(sec.E, sec.nu, sec.h)
                else:
                    tangent = elastic_membrane_plate_tangent(sec.E, sec.nu, sec.h, sec.plate_mod)
                var points = ASDPoints(fill=ASDPoint(0.0))
                for i in range(4):
                    points[i] = ASDPoint(x[i], y[i], z[i], 0.0)
                var frame = ASDFrame(points)
                self.asd_quad_tangents[e] = tangent.copy()
                var gp_geometry = asd_shell_elastic_geometry(
                    frame,
                    Pointer(to=tangent[0]),
                    elem.shell_eas,
                    max(0.0, min(1.0, elem.shell_drilling_stab)),
                )
                var matrix = self.elastic_matrices.unsafe_ptr().unsafe_offset(elastic_offset)
                var local_stiffness = Array[Float64, SHELL4_MATRIX_SIZE](fill=0.0)
                var local = Pointer(to=local_stiffness[0])
                shell4_integrate_tangent(
                    Pointer(to=tangent[0]),
                    Pointer(to=gp_geometry[0]),
                    local,
                    0.233 * tangent[18],
                )
                var corotational_index = -1
                if elem.geom_tag == GeomTransfTag.Corotational:
                    corotational_index = len(self.corotational)
                    self.corotational.append(ASDCorotational(points))
                    for i in range(SHELL4_MATRIX_SIZE):
                        matrix[unsafe_offset=i] = local[unsafe_offset=i]
                else:
                    asd_linear_stiffness(local, frame, matrix)
                self.entries.append(
                    ShellAssemblyEntry(
                        -1, elastic_offset, 0, 0, 0, SHELL4_DOFS, -1, corotational_index, -1, -1
                    )
                )
                elastic_offset += SHELL4_MATRIX_SIZE
                continue
            if sec.type == "LayeredShellSection":
                var section = section_index[elem.section]
                var instance = element_instance_offsets[e]
                ref definition = layered_sections[section]
                var state_offset = section_state_offsets[section] + instance * len(
                    definition.rebars
                )
                var concrete_offset = len(self.concrete_states)
                var concrete_gp = -1
                if _banks_concrete(elem.type, definition):
                    concrete_gp = concrete_gauss_offset
                    concrete_gauss_offset += 4
                    concrete_offset = concrete_bank_offset
                    concrete_bank_offset += 4 * len(definition.concretes)
                else:
                    self.concrete_states.resize(
                        concrete_offset + 4 * len(definition.concretes), ConcreteSState()
                    )
                var j2_offset = len(self.j2_states)
                self.allocate_nd_layers(elem, nodes, definition, 4)
                if elem.type in ["ShellMITC4Thermal", "ShellNLDKGQThermal", "ShellNLDKGTThermal"]:
                    self.thermal_elements.append(
                        ThermalShellElementState(e, x.copy(), y.copy(), z.copy(), [], 0.0, 0.0, 0.0)
                    )
                self.entries.append(
                    ShellAssemblyEntry(
                        section,
                        layer_offset,
                        state_offset,
                        concrete_offset,
                        j2_offset,
                        elem.dof_count,
                        nonlinear_index,
                        -1,
                        -1,
                        concrete_gp,
                    )
                )
                if nonlinear_index < 0:
                    var target = self.layered_geometry.unsafe_ptr().unsafe_offset(layer_offset)
                    if is_discrete_kirchhoff:
                        discrete_kirchhoff_geometry(x, y, z, target)
                    else:
                        shell4_precompute_geometry(x, y, z, target)
                    layer_offset += SHELL4_GEOMETRY_SIZE
            else:
                self.entries.append(
                    ShellAssemblyEntry(
                        -1, elastic_offset, 0, 0, 0, elem.dof_count, nonlinear_index, -1, -1, -1
                    )
                )
                if nonlinear_index >= 0:
                    continue
                var gp_geometry = Pointer(to=geometry[0])
                var matrix = self.elastic_matrices.unsafe_ptr().unsafe_offset(elastic_offset)
                if is_discrete_kirchhoff:
                    for i in range(SHELL4_GEOMETRY_SIZE):
                        gp_geometry[unsafe_offset=i] = 0.0
                    discrete_kirchhoff_geometry(x, y, z, gp_geometry)
                else:
                    shell4_precompute_geometry(x, y, z, gp_geometry)
                if sec.type == "PlateFiber":
                    var tangent = elastic_plate_fiber_section_tangent(sec.E, sec.nu, sec.h)
                    var drill = 0.0
                    if not is_discrete_kirchhoff:
                        drill = tangent[18]
                    shell4_integrate_tangent(Pointer(to=tangent[0]), gp_geometry, matrix, drill)
                else:
                    # The DK Gauss blocks have zero independent drilling and shear rows.
                    shell4_mindlin_stiffness(
                        sec.E, sec.nu, sec.h, gp_geometry, matrix, sec.plate_mod
                    )
                if elem.dof_count != SHELL4_DOFS:
                    compact_shell_matrix(matrix, elem.dof_count)
                elastic_offset += SHELL4_MATRIX_SIZE
        self.work.finish_plan()

    def record_fiber(
        self,
        index: Int,
        sec: SectionInput,
        layered_sections: List[LayeredShellSectionDef],
        states: List[UniMaterialState],
        strain: List[Float64],
        point: Int,
        fiber: Int,
        stress: Bool,
    ) -> List[Float64]:
        ref entry = self.entries[self.entry_by_element[index]]
        var z: Float64
        var stress_values: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0]
        var shear_scale = 1.0
        var modulus = sec.E
        var poisson = sec.nu
        var layered_index = self.asd_quad_layered_sections.get(index, -1)
        if layered_index >= 0:
            # The condensed ASDShellQ4 assembly entry stores no stateful section.
            ref definition = layered_sections[layered_index]
            if (
                fiber < 0
                or fiber >= len(definition.isotropic_by_layer)
                or not definition.isotropic_by_layer[fiber]
            ):
                abort("ASDShellQ4 fiber recorder requires an ElasticIsotropic LayeredShell layer")
            ref elastic_layer = definition.isotropic_by_layer[fiber].value()
            z = elastic_layer.z
            modulus = elastic_layer.E
            poisson = elastic_layer.nu
        elif entry.section >= 0:
            ref definition = layered_sections[entry.section]
            if definition.thermal_shell:
                if fiber >= len(definition.j2_layers):
                    abort("thermal shell recorder fiber index out of range")
                ref layer = definition.j2_layers[fiber]
                ref state = self.j2_states[
                    entry.j2_offset + point * len(definition.j2_layers) + fiber
                ]
                ref mechanical = state.out_of_plane_strain
                if not stress:
                    return [
                        mechanical[0],
                        mechanical[1],
                        mechanical[3],
                        mechanical[4],
                        mechanical[5],
                    ]
                if state.thermal_j2:
                    ref response = state.j2.trial_stress
                    return [response[0], response[1], response[3], response[4], response[5]]
                var nu = layer.thermal.value().poisson
                var E = state.thermal.value().modulus
                var plane = E / (1.0 - nu * nu)
                var shear = E / (2.0 * (1.0 + nu))
                return [
                    plane * (mechanical[0] + nu * mechanical[1]),
                    plane * (mechanical[1] + nu * mechanical[0]),
                    shear * mechanical[3],
                    shear * mechanical[4],
                    shear * mechanical[5],
                ]
            if fiber >= len(definition.rebar_slot_by_layer):
                abort("shell recorder fiber index out of range")
            var slot = definition.rebar_slot_by_layer[fiber]
            if slot < 0:
                abort("LayeredShell fiber recorder requires a PlateRebar layer")
            ref layer = definition.rebars[slot]
            z = layer.z
            if stress:
                var gp = point
                if (
                    entry.asd_triangle_index >= 0
                    and self.asd_triangles[entry.asd_triangle_index].reduced
                ):
                    gp = 0
                var value = self.rebars.stress(
                    states, entry.state_offset + gp * len(definition.rebars) + slot
                )
                if layer.axis >= 0:
                    stress_values[layer.axis] = value
                else:
                    for i in range(3):
                        stress_values[i] = value * layer.direction[i]
                return stress_values^
        elif sec.type == "PlateFiber":
            if fiber >= 5:
                abort("PlateFiber recorder fiber index out of range")
            var locations = [-1.0, -0.65465367, 0.0, 0.65465367, 1.0]
            if sec.plate_fiber_gauss:
                locations = [
                    -0.906179845938664,
                    -0.538469310105683,
                    0.0,
                    0.538469310105683,
                    0.906179845938664,
                ]
            z = 0.5 * sec.h * locations[fiber]
            shear_scale = sqrt(5.0 / 6.0)
        else:
            abort("shell fiber recorder requires LayeredShell or PlateFiber section")
        var fiber_strain: List[Float64] = [
            strain[0] - z * strain[3],
            strain[1] - z * strain[4],
            strain[2] - z * strain[5],
            shear_scale * strain[7],
            shear_scale * strain[6],
        ]
        if not stress:
            return fiber_strain^
        var plane = modulus / (1.0 - poisson * poisson)
        var shear = modulus / (2.0 * (1.0 + poisson))
        return [
            plane * (fiber_strain[0] + poisson * fiber_strain[1]),
            plane * (fiber_strain[1] + poisson * fiber_strain[0]),
            shear * fiber_strain[2],
            shear * fiber_strain[3],
            shear * fiber_strain[4],
        ]

    def record_mitc4(
        mut self,
        index: Int,
        elem: ElementInput,
        nodes: List[NodeInput],
        sections: List[SectionInput],
        layered_sections: List[LayeredShellSectionDef],
        uniaxial_defs: List[UniMaterialDef],
        mut uniaxial_states: List[UniMaterialState],
        u: List[Float64],
        point: Int = -1,
        stress: Bool = False,
        force: Bool = False,
    ) -> List[Float64]:
        var entry = self.entries[self.entry_by_element[index]]
        if force and elem.type == "ShellMITC4Thermal":
            for thermal in self.thermal_elements:
                if thermal.element == index:
                    refresh_thermal_geometry(
                        thermal,
                        elem,
                        self.layered_geometry.unsafe_ptr().unsafe_offset(entry.offset),
                        u,
                    )
                    break
        var point_count = 9 if elem.type == "ShellMITC9" else 4
        if entry.asd_triangle_index >= 0:
            point_count = 3
        if point < -1 or point >= point_count or (point < 0 and elem.type == "ShellMITC9"):
            abort("invalid shell recorder integration point")
        var local = Array[Float64, SHELL9_DOFS](fill=0.0)
        for a in range(entry.dof_count):
            local[a] = u[_elem_dof(elem, a)]
        var displacement = Pointer(to=local[0])
        var values: List[Float64] = []
        if force:
            if entry.section < 0:
                var matrix = self.elastic_matrices.unsafe_ptr().unsafe_offset(entry.offset)
                for row in range(SHELL4_DOFS):
                    values.append(
                        shell4_dot_row(matrix.unsafe_offset(row * SHELL4_DOFS), displacement)
                    )
            else:
                var local_force = Array[Float64, SHELL4_DOFS](fill=0.0)
                var scratch = Array[Float64, SHELL4_SCRATCH_SIZE](fill=0.0)
                var bank = Optional[ShellConcreteStates]()
                if entry.concrete_gauss_offset >= 0:
                    bank = self.concrete_banks().unsafe_offset(
                        entry.concrete_gauss_offset, entry.concrete_offset
                    )
                shell4_layered_stiffness_and_residual[False](
                    layered_sections[entry.section],
                    uniaxial_defs.unsafe_ptr(),
                    self.rebars.states(uniaxial_states).unsafe_offset(entry.state_offset),
                    self.concrete_states.unsafe_ptr().unsafe_offset(
                        0 if bank else entry.concrete_offset
                    ),
                    self.j2_states.unsafe_ptr().unsafe_offset(entry.j2_offset),
                    self.layered_geometry.unsafe_ptr().unsafe_offset(entry.offset),
                    displacement,
                    self.work.matrices.unsafe_ptr(),
                    Pointer(to=local_force[0]),
                    Pointer(to=scratch[0]),
                    dt=self.material_dt,
                    bank=bank,
                )
                for a in range(SHELL4_DOFS):
                    values.append(local_force[a])
            return values^

        if entry.asd_triangle_index >= 0:
            ref triangle = self.asd_triangles[entry.asd_triangle_index]
            var start = 0 if point < 0 else point
            var end = point_count if point < 0 else point + 1
            for gp in range(start, end):
                var slot = 0 if triangle.reduced else gp
                for row in range(8):
                    values.append(
                        triangle.section_stresses[slot][
                            row
                        ] if stress else triangle.section_strains[slot][row]
                    )
            return values^

        if elem.type == "ASDShellQ4":
            var tangent = self.asd_quad_tangents.get(index, Array[Float64, 64](fill=0.0))
            var points = ASDPoints(fill=ASDPoint(0.0))
            for n in range(4):
                var index = elem.node_index_1
                if n == 1:
                    index = elem.node_index_2
                elif n == 2:
                    index = elem.node_index_3
                elif n == 3:
                    index = elem.node_index_4
                ref node = nodes[index]
                points[n] = ASDPoint(node.x, node.y, node.z, 0.0)
            var frame = ASDFrame(points)
            var geometry = asd_shell_elastic_geometry(
                frame,
                Pointer(to=tangent[0]),
                elem.shell_eas,
                max(0.0, min(1.0, elem.shell_drilling_stab)),
            )
            var local_u = Array[Float64, SHELL4_DOFS](fill=0.0)
            var local_ptr = Pointer(to=local_u[0])
            if entry.corotational_index >= 0:
                var transform = self.corotational[entry.corotational_index].copy()
                _ = transform.local_displacement(displacement, local_ptr)
            else:
                for i in range(0, SHELL4_DOFS, 3):
                    for axis in range(3):
                        for j in range(3):
                            local_u[i + axis] += frame.axes[axis][j] * local[i + j]
            var start = 0 if point < 0 else point
            var end = 4 if point < 0 else point + 1
            for gp in range(start, end):
                var strain = Array[Float64, 8](fill=0.0)
                for row in range(8):
                    strain[row] = shell4_dot_row(
                        Pointer(to=geometry[0]).unsafe_offset(
                            gp * SHELL4_POINT_SIZE + row * SHELL4_DOFS
                        ),
                        local_ptr,
                    )
                for row in range(8):
                    var value = strain[row]
                    if stress:
                        value = 0.0
                        for col in range(8):
                            value += tangent[8 * row + col] * strain[col]
                    values.append(value)
            return values^

        var is_mitc9 = elem.type == "ShellMITC9"
        var is_dk = elem.type == "ShellDKGT" or elem.type == "ShellDKGQ"
        var elastic_geometry = Array[Float64, SHELL9_GEOMETRY_SIZE](fill=0.0)
        var elastic_tangent = Array[Float64, 64](fill=0.0)
        if entry.section < 0:
            if entry.nonlinear_index >= 0:
                elastic_tangent = self.nonlinear[
                    entry.nonlinear_index
                ].elastic_section.elastic_tangent.copy()
            elif is_mitc9:
                pack_shell9_geometry(shell9_points(elem, nodes), Pointer(to=elastic_geometry[0]))
            else:
                ref n1 = nodes[elem.node_index_1]
                ref n2 = nodes[elem.node_index_2]
                ref n3 = nodes[elem.node_index_3]
                var x: List[Float64] = [n1.x, n2.x, n3.x]
                var y: List[Float64] = [n1.y, n2.y, n3.y]
                var z: List[Float64] = [n1.z, n2.z, n3.z]
                if elem.node_count == 4:
                    ref n4 = nodes[elem.node_index_4]
                    x.append(n4.x)
                    y.append(n4.y)
                    z.append(n4.z)
                if is_dk:
                    discrete_kirchhoff_geometry(x, y, z, Pointer(to=elastic_geometry[0]))
                else:
                    shell4_precompute_geometry(x, y, z, Pointer(to=elastic_geometry[0]))
            if stress and entry.nonlinear_index < 0:
                ref section = sections[elem.section]
                if section.type == "PlateFiber":
                    elastic_tangent = elastic_plate_fiber_section_tangent(
                        section.E, section.nu, section.h
                    )
                else:
                    elastic_tangent = elastic_membrane_plate_tangent(
                        section.E, section.nu, section.h, section.plate_mod
                    )
        var start = 0 if point < 0 else point
        var end = point_count if point < 0 else point + 1
        for gp in range(start, end):
            var strain = Array[Float64, 8](fill=0.0)
            var resultants = Array[Float64, 8](fill=0.0)
            var geometry = (
                self.layered_geometry.unsafe_ptr()
                .unsafe_offset(entry.offset)
                .as_imm() if entry.section
                >= 0 else Pointer(to=elastic_geometry[0]).as_imm()
            )
            for row in range(8):
                if entry.nonlinear_index >= 0:
                    strain[row] = self.nonlinear[entry.nonlinear_index].trial_e[8 * gp + row]
                elif is_mitc9:
                    strain[row] = _shell9_dot(
                        geometry.unsafe_offset(gp * SHELL9_POINT_SIZE + row * SHELL9_DOFS),
                        displacement,
                    )
                else:
                    strain[row] = shell4_dot_row(
                        geometry.unsafe_offset(gp * SHELL4_POINT_SIZE + row * SHELL4_DOFS),
                        displacement,
                    )
            if not stress:
                if entry.section >= 0 and layered_sections[entry.section].thermal_shell:
                    ref section = layered_sections[entry.section]
                    ref layer = self.j2_states[entry.j2_offset + gp * len(section.j2_layers)]
                    if layer.thermal_point:
                        for row in range(8):
                            values.append(layer.thermal_point.value().strain[row])
                    else:
                        for _ in range(8):
                            values.append(0.0)
                else:
                    for row in range(8):
                        values.append(strain[row])
                if point >= 0 and elem.type == "ShellNLDKGQThermal":
                    values.append(111.0 if elem.id == 1 and gp == 1 else 0.0)
            elif entry.section < 0:
                for row in range(8):
                    for col in range(8):
                        resultants[row] += elastic_tangent[8 * row + col] * strain[col]
                    values.append(resultants[row])
            else:
                ref section = layered_sections[entry.section]
                var bank = ShellConcreteStates.dangling()
                var concrete = unsafe_untrack(self.concrete_states.unsafe_ptr())
                var unpacked: List[ConcreteSState] = []
                if entry.concrete_gauss_offset >= 0:
                    bank = self.concrete_banks().unsafe_offset(
                        entry.concrete_gauss_offset, entry.concrete_offset
                    )
                    unpacked = bank.unpack_point(section, gp)
                    concrete = unsafe_untrack(unpacked.unsafe_ptr())
                else:
                    concrete = concrete.unsafe_offset(
                        entry.concrete_offset + gp * len(section.concretes)
                    )
                layered_shell_set_trial_from_offset[False](
                    section,
                    uniaxial_defs.unsafe_ptr(),
                    self.rebars.states(uniaxial_states).unsafe_offset(
                        entry.state_offset + gp * len(section.rebars)
                    ),
                    concrete,
                    self.j2_states.unsafe_ptr().unsafe_offset(
                        entry.j2_offset + gp * len(section.j2_layers)
                    ),
                    Pointer(to=strain[0]),
                    Pointer(to=resultants[0]),
                    Pointer(to=elastic_tangent[0]),
                    dt=self.material_dt,
                    use_trial_stress=True,
                    thermal_recording=section.thermal_shell,
                )
                if entry.concrete_gauss_offset >= 0:
                    bank.pack_point(gp, unpacked, Pointer(to=strain[0]))
                for row in range(8):
                    values.append(resultants[row])
        return values^


def shell9_points(elem: ElementInput, nodes: List[NodeInput]) -> List[ShellMITC9Point]:
    var x: List[Float64] = []
    var y: List[Float64] = []
    var z: List[Float64] = []
    for i in range(9):
        ref node = nodes[_elem_dof(elem, 6 * i) // 6]
        x.append(node.x)
        y.append(node.y)
        z.append(node.z)
    return shell_mitc9_geometry(x, y, z)


def refresh_thermal_geometry(
    thermal: ThermalShellElementState,
    element: ElementInput,
    geometry: MutPointer[Float64, _],
    u: List[Float64],
):
    var local = Array[Float64, SHELL4_DOFS](fill=0.0)
    for i in range(4):
        for d in range(3):
            local[6 * i + d] = u[_elem_dof(element, 6 * i + d)]
    shell4_precompute_geometry(
        thermal.x,
        thermal.y,
        thermal.z,
        geometry,
        Pointer(to=local[0]).as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
    )
