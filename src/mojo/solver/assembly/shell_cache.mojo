"""Geometry and workspace owned by one loaded model."""

from materials.asd_concrete_3d import asd_characteristic_length

from elements.shell_mitc9 import (
    SHELL9_DOFS,
    SHELL9_POINTS,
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
    asd_linear_stiffness,
)
from elements.shell_discrete_kirchhoff import discrete_kirchhoff_geometry
from sections.plate_fiber import elastic_plate_fiber_section_tangent
from std.collections import Array, Dict, List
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
from sections.shell_layered import ShellNDLayerState
from std.os import abort
from materials import UniMaterialDef, UniMaterialState
from sections import LayeredShellSectionDef, layered_shell_set_trial_from_offset
from solver.assembly.stiffness_internal_shared import _elem_dof
from solver.assembly.parallel_elements import ParallelElementWork
from solver.run_case.input_types import ElementInput, NodeInput, SectionInput
from tag_types import GeomTransfTag


# Bound result storage to about 2.5 MB, even for very large models.
comptime _BATCH_SIZE = 512
# The estimate charges for each Gauss point and its nonlinear layers, plus
# the force and tangent work. Cached elastic shells only apply a matrix.
comptime _MINIMUM_WORK = 1024


@fieldwise_init
struct ShellAssemblyEntry(ImplicitlyCopyable, Movable):
    var section: Int
    var offset: Int
    var state_offset: Int
    var concrete_offset: Int
    var j2_offset: Int
    var dof_count: Int
    var nonlinear_index: Int
    var corotational_index: Int
    var asd_triangle_index: Int

    @always_inline
    def uses_cached_matrix(self) -> Bool:
        return (
            self.section < 0
            and self.nonlinear_index < 0
            and self.corotational_index < 0
            and self.asd_triangle_index < 0
        )


struct ShellAssemblyCache(Movable):
    """Element-major layered Gauss data and elastic stiffness matrices.

    Entries map the element index to Gauss geometry, a cached stiffness
    matrix, or a stateful response. The geometry of fixed-frame shells
    stores one strain-displacement matrix and drilling row per Gauss point.
    The frame is already incorporated in their global DOF columns.

    Each layered element owns a disjoint ConcreteS state slice indexed by
    integration point and concrete layer. Workers update their slices in place.
    """

    var entry_by_element: List[Int]
    var entries: List[ShellAssemblyEntry]
    var masses: List[ShellMass]
    var nonlinear: List[ShellNLDKGQState]
    var corotational: List[ASDCorotational]
    var asd_triangles: List[ASDShellT3State]
    var layered_geometry: List[Float64]
    var elastic_matrices: List[Float64]
    var concrete_states: List[ConcreteSState]
    var j2_states: List[ShellNDLayerState]
    var has_asd_concrete: Bool
    var material_dt: Float64
    var work: ParallelElementWork
    var has_alternative_shells: Bool
    var wall_committed_tangents: Dict[Int, List[Float64]]
    var has_massive_wall: Bool
    var has_damped_asd_t3: Bool
    var has_nonlinear_asd_drilling: Bool

    def __init__(out self):
        self.entry_by_element = []
        self.entries = []
        self.masses = []
        self.nonlinear = []
        self.corotational = []
        self.asd_triangles = []
        self.layered_geometry = []
        self.elastic_matrices = []
        self.concrete_states = []
        self.j2_states = []
        self.has_asd_concrete = False
        self.material_dt = 0.0
        self.work = ParallelElementWork()
        self.has_alternative_shells = False
        self.wall_committed_tangents = {}
        self.has_massive_wall = False
        self.has_damped_asd_t3 = False
        self.has_nonlinear_asd_drilling = False

    def commit_layered_states(mut self):
        """Commit every ConcreteS trial state. Rebar states commit with the uniaxial list."""
        for i in range(len(self.concrete_states)):
            self.concrete_states[i].commit()
        for i in range(len(self.j2_states)):
            self.j2_states[i].commit()
        for i in range(len(self.nonlinear)):
            self.nonlinear[i].commit()
        for i in range(len(self.corotational)):
            self.corotational[i].commit()
        for i in range(len(self.asd_triangles)):
            self.asd_triangles[i].commit()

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
                    states.unsafe_ptr().unsafe_offset(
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
                    concrete_state_count += SHELL9_POINTS * len(
                        layered_sections[section_index[elements[e].section]].concretes
                    )
                else:
                    extra_matrix += SHELL9_DOFS * SHELL9_DOFS
                continue
            if (
                elements[e].type != "ASDShellQ4"
                and sections[elements[e].section].type == "LayeredShellSection"
            ):
                var point_count = 3 if elements[e].type == "ASDShellT3" else 4
                concrete_state_count += point_count * len(
                    layered_sections[section_index[elements[e].section]].concretes
                )
            if elements[e].type not in ["ShellNLDKGQ", "ShellNLDKGT", "ASDShellT3"]:
                if (
                    elements[e].type != "ASDShellQ4"
                    and sections[elements[e].section].type == "LayeredShellSection"
                ):
                    layered_count += 1
                else:
                    elastic_count += 1
        # One allocation: growing per element reallocates and copies every state each time.
        self.concrete_states.reserve(len(self.concrete_states) + concrete_state_count)
        self.layered_geometry.resize(layered_count * SHELL4_GEOMETRY_SIZE + extra_geometry, 0.0)
        self.elastic_matrices.resize(elastic_count * SHELL4_MATRIX_SIZE + extra_matrix, 0.0)
        var matrix_size = max_dofs * max_dofs
        self.work = ParallelElementWork(
            min(_BATCH_SIZE * SHELL4_MATRIX_SIZE // matrix_size, len(shell_indices)),
            matrix_size,
            max_dofs,
            max_dofs + SHELL4_SCRATCH_SIZE,
            _MINIMUM_WORK,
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
                self.work.plan.append(256)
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
                self.work.plan.append(512)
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
                        Pointer[UniMaterialState, MutUntrackedOrigin].unsafe_dangling(),
                        Pointer[ConcreteSState, MutUntrackedOrigin].unsafe_dangling(),
                        Pointer[ShellNDLayerState, MutUntrackedOrigin].unsafe_dangling(),
                        Pointer(to=packed[0]),
                        Pointer[Float64, ImmUntrackedOrigin].unsafe_dangling(),
                        self.elastic_matrices.unsafe_ptr().unsafe_offset(elastic_offset),
                        Pointer[Float64, MutUntrackedOrigin].unsafe_dangling(),
                    )
                    self.entries.append(
                        ShellAssemblyEntry(-1, elastic_offset, 0, 0, 0, SHELL9_DOFS, -1, -1, -1)
                    )
                    elastic_offset += SHELL9_DOFS * SHELL9_DOFS
                continue
            if elem.type != "ASDShellQ4" and sec.type == "LayeredShellSection":
                ref definition = layered_sections[section_index[elem.section]]
                self.work.plan.append(
                    32
                    + 8
                    * (
                        len(definition.concretes)
                        + len(definition.rebars)
                        + len(definition.j2_layers)
                    )
                )
            elif (
                elem.type == "ShellNLDKGQ"
                or elem.type == "ShellNLDKGT"
                or elem.type == "ASDShellQ4"
            ):
                self.work.plan.append(128)
            else:
                self.work.plan.append(8)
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
            if elem.type == "ShellNLDKGQ" or elem.type == "ShellNLDKGT":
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
                    ref definition = layered_sections[section_index[elem.section]]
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
                        -1, elastic_offset, 0, 0, 0, SHELL4_DOFS, -1, corotational_index, -1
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
                self.concrete_states.resize(
                    concrete_offset + 4 * len(definition.concretes), ConcreteSState()
                )
                var j2_offset = len(self.j2_states)
                self.allocate_nd_layers(elem, nodes, definition, 4)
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
                        -1, elastic_offset, 0, 0, 0, elem.dof_count, nonlinear_index, -1, -1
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
        self.work.prepare_scratch()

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
        if elem.type != "shell" or point < -1 or point >= 4:
            abort("invalid ShellMITC4 recorder response")
        var entry = self.entries[self.entry_by_element[index]]
        var local = Array[Float64, SHELL4_DOFS](fill=0.0)
        for a in range(SHELL4_DOFS):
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
                shell4_layered_stiffness_and_residual[False](
                    layered_sections[entry.section],
                    uniaxial_defs.unsafe_ptr(),
                    uniaxial_states.unsafe_ptr().unsafe_offset(entry.state_offset),
                    self.concrete_states.unsafe_ptr().unsafe_offset(entry.concrete_offset),
                    self.j2_states.unsafe_ptr().unsafe_offset(entry.j2_offset),
                    self.layered_geometry.unsafe_ptr().unsafe_offset(entry.offset),
                    displacement,
                    self.work.matrices.unsafe_ptr(),
                    Pointer(to=local_force[0]),
                    Pointer(to=scratch[0]),
                    dt=self.material_dt,
                )
                for a in range(SHELL4_DOFS):
                    values.append(local_force[a])
            return values^

        var elastic_geometry = Array[Float64, SHELL4_GEOMETRY_SIZE](fill=0.0)
        var elastic_tangent = Array[Float64, 64](fill=0.0)
        if entry.section < 0:
            ref n1 = nodes[elem.node_index_1]
            ref n2 = nodes[elem.node_index_2]
            ref n3 = nodes[elem.node_index_3]
            ref n4 = nodes[elem.node_index_4]
            shell4_precompute_geometry(
                [n1.x, n2.x, n3.x, n4.x],
                [n1.y, n2.y, n3.y, n4.y],
                [n1.z, n2.z, n3.z, n4.z],
                Pointer(to=elastic_geometry[0]),
            )
            if stress:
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
        var end = 4 if point < 0 else point + 1
        for gp in range(start, end):
            var strain = Array[Float64, 8](fill=0.0)
            var resultants = Array[Float64, 8](fill=0.0)
            var offset = gp * SHELL4_POINT_SIZE
            for row in range(8):
                if entry.section < 0:
                    strain[row] = shell4_dot_row(
                        Pointer(to=elastic_geometry[0]).unsafe_offset(offset + row * SHELL4_DOFS),
                        displacement,
                    )
                else:
                    strain[row] = shell4_dot_row(
                        self.layered_geometry.unsafe_ptr().unsafe_offset(
                            entry.offset + offset + row * SHELL4_DOFS
                        ),
                        displacement,
                    )
            if not stress:
                for row in range(8):
                    values.append(strain[row])
            elif entry.section < 0:
                for row in range(8):
                    for col in range(8):
                        resultants[row] += elastic_tangent[8 * row + col] * strain[col]
                    values.append(resultants[row])
            else:
                ref section = layered_sections[entry.section]
                layered_shell_set_trial_from_offset[False](
                    section,
                    uniaxial_defs.unsafe_ptr(),
                    uniaxial_states.unsafe_ptr().unsafe_offset(
                        entry.state_offset + gp * len(section.rebars)
                    ),
                    self.concrete_states.unsafe_ptr().unsafe_offset(
                        entry.concrete_offset + gp * len(section.concretes)
                    ),
                    self.j2_states.unsafe_ptr().unsafe_offset(
                        entry.j2_offset + gp * len(section.j2_layers)
                    ),
                    Pointer(to=strain[0]),
                    Pointer(to=resultants[0]),
                    Pointer(to=elastic_tangent[0]),
                    dt=self.material_dt,
                    use_trial_stress=True,
                )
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
