from solver.assembly.fiber_plan import FiberPlan
from solver.frequency_damping import FrequencyDampingHistory
from elements.sfi_mvlem import sfi_mvlem_2d_form_tangent
from elements.actuator_channel import ActuatorChannel, AdapterChannel, RemoteElementClient
from std.collections import List
from std.os import abort

from materials import UniMaterialDef, UniMaterialState
from sections import FiberCell, FiberSection2dDef, FiberSection3dDef, LayeredShellSectionDef
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.run_case.input_types import (
    ElementInput,
    ElementLoadInput,
    MaterialInput,
    NodeInput,
    SectionInput,
)


# Topology and definitions borrowed by the element sweeps.
@fieldwise_init
struct LagrangeGroup(Copyable, Movable):
    var element: Int
    var multiplier_dof: Int
    var multiplier_count: Int
    var sp: Bool
    var has_zero_row: Bool
    var tangent: List[Float64]


@fieldwise_init
struct AutoConstraintGroup(Copyable, Movable):
    var element: Int
    var retained: Int
    var constrained: Int
    var tangent: List[Float64]


struct AssemblyModel(Movable):
    var ndm: Int
    var ndf: Int
    var typed_nodes: List[NodeInput]
    var auto_groups: List[AutoConstraintGroup]
    var lagrange_overlay_node_start: Int
    var lagrange_groups: List[LagrangeGroup]
    var lagrange_pattern_sp: Dict[Tuple[Int, Int], Int]
    var lagrange_reaction_terms: Dict[Int, List[Tuple[Int, Float64, Bool]]]
    var node_count: Int
    var joint3d_auxiliary: Dict[Int, Int]
    var id_to_index: List[Int]
    var node_x: List[Float64]
    var node_y: List[Float64]
    var node_z: List[Float64]
    var typed_sections_by_id: List[SectionInput]
    var typed_materials_by_id: List[MaterialInput]
    var fiber_response_material_by_tag: List[Int]
    var material_tags: List[Int]
    var uniaxial_defs: List[UniMaterialDef]
    var uniaxial_state_defs: List[Int]
    var fiber_section_cells: List[FiberCell]
    var fiber_section_index_by_id: List[Int]
    var fiber_section3d_cells: List[FiberCell]
    var fiber_section3d_index_by_id: List[Int]
    var layered_shell_section_defs: List[LayeredShellSectionDef]
    var typed_elements: List[ElementInput]
    var generic_copies: List[Tuple[Int, Int]]
    var elem_id_to_index: List[Int]
    var elem_dof_offsets: List[Int]
    var elem_dof_pool: List[Int]
    var elem_node_offsets: List[Int]
    var elem_node_pool: List[Int]
    var elem_primary_material_ids: List[Int]
    var elem_type_tags: List[Int]
    var elem_geom_tags: List[Int]
    var elem_section_ids: List[Int]
    var elem_integration_tags: List[Int]
    var elem_num_int_pts: List[Int]
    var elem_area: List[Float64]
    var elem_thickness: List[Float64]
    var frame2d_elem_indices: List[Int]
    var frame3d_elem_indices: List[Int]
    var truss_elem_indices: List[Int]
    var zero_length_elem_indices: List[Int]
    var two_node_link_elem_indices: List[Int]
    var zero_length_section_elem_indices: List[Int]
    var quad_elem_indices: List[Int]
    var shell_elem_indices: List[Int]
    var elem_uniaxial_offsets: List[Int]
    var elem_uniaxial_counts: List[Int]
    var elem_uniaxial_state_ids: List[Int]
    var force_basic_offsets: List[Int]
    var force_basic_counts: List[Int]

    def response_source(self, element: Int) -> Int:
        for pair in self.generic_copies:
            if pair[1] == element:
                return pair[0]
        return element

    def spatial_frame_assembly_order(self) -> List[Int]:
        # Keep the parallel element evaluations. The reference SOE accumulates
        # each completed element tangent in ascending tag order.
        var order: List[Int] = []
        if (
            self.ndm != 3
            or len(self.frame3d_elem_indices) == 0
            or len(self.truss_elem_indices) == 0
            or len(self.frame3d_elem_indices)
            + len(self.truss_elem_indices)
            + len(self.zero_length_elem_indices)
            != len(self.typed_elements)
        ):
            return order^

        def before(a: Int, b: Int) {imm} -> Bool:
            return self.typed_elements[a].id < self.typed_elements[b].id

        for e in range(len(self.typed_elements)):
            order.append(e)
        sort(order, before)
        return order^

    def truss_equation_half_width(
        self,
        free_index: List[Int],
        use_mpc: Bool,
        mpc_row_offsets: List[Int],
        mpc_dof_pool: List[Int],
    ) -> Int:
        # OpenSees includes the rotational DOFs of spatial truss end nodes in
        # the SOE graph even though their element tangent entries are zero.
        if self.ndm != 3 or self.ndf < 6:
            return 0
        var width = 0
        for element in self.truss_elem_indices:
            var start = self.elem_node_offsets[element]
            var end = self.elem_node_offsets[element + 1]
            var first = len(free_index)
            var last = -1
            for slot in range(start, end):
                var node = self.elem_node_pool[slot]
                for dof in range(1, self.typed_nodes[node].ndf + 1):
                    var index = self.node_response_dof(node, dof)
                    if use_mpc:
                        for j in range(mpc_row_offsets[index], mpc_row_offsets[index + 1]):
                            var equation = free_index[mpc_dof_pool[j]]
                            if equation >= 0:
                                first = min(first, equation)
                                last = max(last, equation)
                    else:
                        var equation = free_index[index]
                        if equation >= 0:
                            first = min(first, equation)
                            last = max(last, equation)
            width = max(width, last - first)
        return width

    def node_response_dof(self, node: Int, dof: Int) -> Int:
        if dof > 6 and node in self.joint3d_auxiliary and dof <= 9:
            return self.joint3d_auxiliary.get(node, -1) * self.ndf + dof - 7
        if dof < 1 or dof > self.ndf:
            abort("recorder DOF is out of range")
        return node * self.ndf + dof - 1

    def state_counts_tangent_sweeps(self) -> Bool:
        """True when element state depends on whether a sweep forms a tangent.

        OpenSees' thermal shells correct their stress in the first two element
        calls after a temperature change, counting every residual and tangent
        call (ShellMITC4Thermal.cpp:1538 and 1648). A sweep that forms the
        tangent stands for two calls, a force-only sweep for one, so models
        with them keep the tangent in every sweep that formed it before.
        """
        for section in self.layered_shell_section_defs:
            if section.thermal_shell:
                return True
        return False

    def __init__(out self):
        self.ndm = 0
        self.ndf = 0
        self.typed_nodes = []
        self.auto_groups = []
        self.lagrange_overlay_node_start = -1
        self.lagrange_groups = []
        self.lagrange_pattern_sp = {}
        self.lagrange_reaction_terms = {}
        self.node_count = 0
        self.joint3d_auxiliary = {}
        self.id_to_index = []
        self.node_x = []
        self.node_y = []
        self.node_z = []
        self.typed_sections_by_id = []
        self.typed_materials_by_id = []
        self.fiber_response_material_by_tag = []
        self.material_tags = []
        self.uniaxial_defs = []
        self.uniaxial_state_defs = []
        self.fiber_section_cells = []
        self.fiber_section_index_by_id = []
        self.fiber_section3d_cells = []
        self.fiber_section3d_index_by_id = []
        self.layered_shell_section_defs = []
        self.typed_elements = []
        self.generic_copies = []
        self.elem_id_to_index = []
        self.elem_dof_offsets = []
        self.elem_dof_pool = []
        self.elem_node_offsets = []
        self.elem_node_pool = []
        self.elem_primary_material_ids = []
        self.elem_type_tags = []
        self.elem_geom_tags = []
        self.elem_section_ids = []
        self.elem_integration_tags = []
        self.elem_num_int_pts = []
        self.elem_area = []
        self.elem_thickness = []
        self.frame2d_elem_indices = []
        self.frame3d_elem_indices = []
        self.truss_elem_indices = []
        self.zero_length_elem_indices = []
        self.two_node_link_elem_indices = []
        self.zero_length_section_elem_indices = []
        self.quad_elem_indices = []
        self.shell_elem_indices = []
        self.elem_uniaxial_offsets = []
        self.elem_uniaxial_counts = []
        self.elem_uniaxial_state_ids = []
        self.force_basic_offsets = []
        self.force_basic_counts = []


def _has_td_concrete(state: UniMaterialState) -> Bool:
    if len(state.td_concrete) or len(state.creep_wrapper):
        return True
    if state.components:
        for child in state.components.value():
            if len(child.td_concrete) or len(child.creep_wrapper):
                return True
    return False


def _set_td_concrete_state_time(
    mut state: UniMaterialState, time: Float64, creep_enabled: Bool, reuse_response: Bool
):
    if len(state.td_concrete):
        ref history = state.td_concrete[0]
        history.trial_time = time
        history.creep_enabled = creep_enabled
        history.reuse_response = reuse_response
    if len(state.creep_wrapper):
        ref history = state.creep_wrapper[0]
        history.trial_time = time
        history.creep_enabled = creep_enabled
        history.reuse_response = reuse_response
    if state.components:
        ref children = state.components.value()
        for i in range(len(children)):
            if len(children[i].creep_wrapper):
                ref history = children[i].creep_wrapper[0]
                history.trial_time = time
                history.creep_enabled = creep_enabled
                history.reuse_response = reuse_response
            if len(children[i].td_concrete):
                ref history = children[i].td_concrete[0]
                history.trial_time = time
                history.creep_enabled = creep_enabled
                history.reuse_response = reuse_response


def lagrange_constraint_force(
    model: AssemblyModel,
    dof: Int,
    displacement: List[Float64],
    sp: Float64,
    mp: Float64,
) raises -> Float64:
    var force = 0.0
    if dof in model.lagrange_reaction_terms:
        for term in model.lagrange_reaction_terms[dof]:
            force += (sp if term[2] else mp) * term[1] * displacement[term[0]]
    return force


def auto_constraint_force(
    model: AssemblyModel, weights: List[Float64], dof: Int, u: List[Float64]
) -> Float64:
    var force = 0.0
    for i in range(len(weights)):
        ref group = model.auto_groups[i]
        var e = model.elem_id_to_index[group.element]
        var offset = model.elem_dof_offsets[e]
        var width = model.elem_dof_offsets[e + 1] - offset
        for row in range(width):
            if model.elem_dof_pool[offset + row] == dof:
                for column in range(width):
                    force += (
                        weights[i]
                        * group.tangent[row * width + column]
                        * u[model.elem_dof_pool[offset + column]]
                    )
    return force


# Trial and committed element state. Fiber definitions also own mutable
# constitutive data, so they belong with the runtime state.
comptime SparseStageCachePointer = Pointer[UInt8, MutUntrackedOrigin]


def _empty_sparse_stage_cache(pointer: SparseStageCachePointer):
    _ = pointer


struct SparseStageStorage(Movable):
    """Own the backend's optional cache without importing its solver dependencies."""

    var pointer: Optional[SparseStageCachePointer]
    var destroy: def(SparseStageCachePointer) thin -> None

    def __init__(out self):
        self.pointer = None
        self.destroy = _empty_sparse_stage_cache

    def __deinit__(deinit self):
        if self.pointer:
            self.destroy(self.pointer.unsafe_value())


struct AssemblyState(Movable):
    var gpu_fibers: FiberPlan
    var uniaxial_states: List[UniMaterialState]
    var sfi_mvlem_tangents: Dict[Int, List[List[Float64]]]
    var auto_constraint_weights: List[Float64]
    var lagrange_sp: Float64
    var lagrange_mp: Float64
    var lagrange_zero_row: Bool
    var frequency_damping: List[FrequencyDampingHistory]
    var actuators: List[ActuatorChannel]
    var adapters: List[AdapterChannel]
    var clients: List[RemoteElementClient]
    var client_accel: List[Float64]
    var td_concrete_states: List[Int]
    var td_concrete_fibers2d: List[Int]
    var td_concrete_fibers3d: List[Int]
    var creep_enabled: Bool
    var reuse_td_concrete_response: Bool
    var fiber_section_defs: List[FiberSection2dDef]
    var fiber_section3d_defs: List[FiberSection3dDef]
    var shell_cache: SurfaceAssemblyCache
    var force_basic_q: List[Float64]
    var sparse_stage_cache: SparseStageStorage
    var superlu_elimination_tree: List[Int32]

    def __init__(out self):
        self.uniaxial_states = []
        self.gpu_fibers = FiberPlan()
        self.sfi_mvlem_tangents = {}
        self.auto_constraint_weights = []
        self.lagrange_sp = 1.0
        self.lagrange_mp = 1.0
        self.lagrange_zero_row = False
        self.frequency_damping = []
        self.actuators = []
        self.adapters = []
        self.clients = []
        self.client_accel = []
        self.td_concrete_states = []
        self.td_concrete_fibers2d = []
        self.td_concrete_fibers3d = []
        self.creep_enabled = False
        self.reuse_td_concrete_response = False
        self.fiber_section_defs = []
        self.fiber_section3d_defs = []
        self.shell_cache = SurfaceAssemblyCache()
        self.force_basic_q = []
        self.sparse_stage_cache = SparseStageStorage()
        self.superlu_elimination_tree = []

    def initialize_sfi_mvlem_tangent(mut self, model: AssemblyModel, element: Int):
        var tangent = List[List[Float64]]()
        sfi_mvlem_2d_form_tangent(
            model.typed_elements[element].wall,
            model.elem_uniaxial_offsets[element],
            model.elem_uniaxial_state_ids,
            self.uniaxial_states,
            True,
            tangent,
        )
        self.sfi_mvlem_tangents[element] = tangent^

    def initialize_sfi_mvlem_tangents(mut self, model: AssemblyModel):
        for element in model.two_node_link_elem_indices:
            if model.typed_elements[element].type == "SFI_MVLEM":
                self.initialize_sfi_mvlem_tangent(model, element)

    def identify_td_concrete_states(mut self):
        for index in range(len(self.uniaxial_states)):
            if _has_td_concrete(self.uniaxial_states[index]):
                self.td_concrete_states.append(index)
        for index in range(len(self.fiber_section_defs)):
            for state in self.fiber_section_defs[index].runtime_other_states.generic:
                if _has_td_concrete(state):
                    self.td_concrete_fibers2d.append(index)
                    break
        for index in range(len(self.fiber_section3d_defs)):
            for state in self.fiber_section3d_defs[index].runtime_other_states.generic:
                if _has_td_concrete(state):
                    self.td_concrete_fibers3d.append(index)
                    break

    def update_remote_elements(
        mut self,
        time: Float64,
        elements: List[ElementInput],
        u: List[Float64],
        v: List[Float64],
        initial: Bool,
    ):
        for i in range(len(self.clients)):
            ref client = self.clients[i]
            ref properties = elements[client.element].adapter.value()
            ref cache = self.shell_cache.continuum
            ref entry = cache.entries[cache.index_by_element[client.element]]
            client.set_trial(properties, entry.dofs, time, u, v, self.client_accel)
            client.stiffness_and_force(
                properties,
                entry.dofs,
                u,
                entry.element.stiffness,
                entry.element.body_force,
                initial,
            )
        for i in range(len(self.adapters)):
            ref adapter = self.adapters[i]
            ref cache = self.shell_cache.continuum
            ref entry = cache.entries[cache.index_by_element[adapter.element]]
            ref props = elements[adapter.element].adapter.value()
            var width = len(props.directions)
            adapter.server.advance(time, adapter.displacement, adapter.force)
            for j in range(width):
                var dof = entry.dofs[props.directions[j]]
                adapter.control_dofs[j] = dof
                adapter.displacement[j] = u[dof]
            for j in range(width):
                var preload = 0.0
                var force = 0.0
                for k in range(width):
                    var stiffness = props.stiffness[j * width + k]
                    preload += stiffness * adapter.server.control[k]
                    force += stiffness * (adapter.displacement[k] - adapter.server.control[k])
                entry.element.body_force[props.directions[j]] = preload
                adapter.force[j] = force
        for i in range(len(self.actuators)):
            ref channel = self.actuators[i]
            ref point = self.uniaxial_states[channel.state_index]
            channel.server.advance(time, [point.eps_t * channel.length], [point.sig_t])
            point.actuator_control_strain = channel.server.control[0] / channel.length
            point.sig_t = channel.rigidity * (point.eps_t - point.actuator_control_strain)

    def remote_response(
        self, element: Int, elem: ElementInput, name: String, u: List[Float64]
    ) -> List[Float64]:
        if elem.actuator:
            for channel_index in range(len(self.actuators)):
                ref channel = self.actuators[channel_index]
                if channel.element != element:
                    continue
                ref point = self.uniaxial_states[channel.state_index]
                if name == "basicForce":
                    return [point.sig_t]
                if name == "ctrlDisp":
                    return channel.server.control.copy()
                if name == "daqDisp":
                    return [point.eps_t * channel.length]
                var forces = List[Float64](length=elem.dof_count, fill=0.0)
                forces[0] = -point.sig_t
                forces[elem.dof_count // 2] = point.sig_t
                return forces^
        elif elem.type == "adapter":
            for channel_index in range(len(self.adapters)):
                ref adapter = self.adapters[channel_index]
                if adapter.element != element:
                    continue
                ref properties = elem.adapter.value()
                var width = len(properties.directions)
                if name == "ctrlDisp":
                    return adapter.server.control.copy()
                if name == "ctrlVel":
                    return adapter.server.control_velocity.copy() if len(
                        adapter.server.control_velocity
                    ) else List[Float64](length=width, fill=0.0)
                if name == "ctrlAccel":
                    return adapter.server.control_acceleration.copy() if len(
                        adapter.server.control_acceleration
                    ) else List[Float64](length=width, fill=0.0)
                ref cache = self.shell_cache.continuum
                ref entry = cache.entries[cache.index_by_element[element]]
                if name == "daqDisp":
                    var displacements: List[Float64] = []
                    for d in properties.directions:
                        displacements.append(u[entry.dofs[d]])
                    return displacements^
                var basic = name == "basicForce"
                var forces = List[Float64](length=width if basic else len(entry.dofs), fill=0.0)
                for i in range(width):
                    var force = 0.0
                    for j in range(width):
                        force += properties.stiffness[i * width + j] * (
                            u[entry.dofs[properties.directions[j]]] - adapter.server.control[j]
                        )
                    forces[i if basic else properties.directions[i]] += force
                return forces^
        elif elem.type == "genericClient":
            for channel_index in range(len(self.clients)):
                ref client = self.clients[channel_index]
                if client.element != element:
                    continue
                ref properties = elem.adapter.value()
                var width = len(properties.directions)
                if name == "basicForce":
                    return client.force.copy()
                if name in ["ctrlDisp", "ctrlVel", "ctrlAccel"]:
                    var offset = 1
                    if name == "ctrlVel":
                        offset += width
                    elif name == "ctrlAccel":
                        offset += 2 * width
                    var values: List[Float64] = []
                    for i in range(width):
                        values.append(client.send_data[offset + i])
                    return values^
                ref cache = self.shell_cache.continuum
                ref entry = cache.entries[cache.index_by_element[element]]
                var force = List[Float64](length=len(entry.dofs), fill=0.0)
                for i in range(width):
                    force[properties.directions[i]] += client.force[i]
                return force^
        return []

    def adapter_trial_velocity(self, velocity: List[Float64], dof_count: Int) -> List[Float64]:
        var active = False
        for channel_index in range(len(self.adapters)):
            ref adapter = self.adapters[channel_index]
            active = active or len(adapter.server.control_velocity) != 0
        if not active:
            return []
        var result = velocity.copy()
        result.resize(dof_count, 0.0)
        for channel_index in range(len(self.adapters)):
            ref adapter = self.adapters[channel_index]
            for i in range(len(adapter.server.control_velocity)):
                result[adapter.control_dofs[i]] = adapter.server.control_velocity[i]
        return result^

    def adapter_trial_free_kinematics(
        self, dofs: List[Int], trial: List[Float64], acceleration: Bool
    ) -> List[Float64]:
        var active = False
        for channel_index in range(len(self.adapters)):
            ref adapter = self.adapters[channel_index]
            active = active or (
                len(adapter.server.control_acceleration)
                != 0 if acceleration else len(adapter.server.control_velocity)
                != 0
            )
        if not active:
            return []
        var effective = trial.copy()
        for i in range(len(dofs)):
            effective[i] = self.remote_node_kinematics(dofs[i], acceleration, trial[i])
        return effective^

    def remote_node_kinematics(self, dof: Int, acceleration: Bool, value: Float64) -> Float64:
        var result = value
        for channel_index in range(len(self.adapters)):
            ref adapter = self.adapters[channel_index]
            var count = len(adapter.server.control_acceleration) if acceleration else len(
                adapter.server.control_velocity
            )
            if count == 0:
                continue
            for i in range(len(adapter.control_dofs)):
                if adapter.control_dofs[i] == dof:
                    result = adapter.server.control_acceleration[
                        i
                    ] if acceleration else adapter.server.control_velocity[i]
        return result

    def set_td_concrete_time(mut self, time: Float64):
        for index in self.td_concrete_states:
            _set_td_concrete_state_time(
                self.uniaxial_states[index],
                time,
                self.creep_enabled,
                self.reuse_td_concrete_response,
            )
        for index in self.td_concrete_fibers2d:
            ref section = self.fiber_section_defs[index]
            for i in range(len(section.runtime_other_states.generic)):
                _set_td_concrete_state_time(
                    section.runtime_other_states.generic[i],
                    time,
                    self.creep_enabled,
                    self.reuse_td_concrete_response,
                )
            for i in range(len(section.trial_response)):
                section.trial_response[i].valid = False
        for index in self.td_concrete_fibers3d:
            ref section = self.fiber_section3d_defs[index]
            for i in range(len(section.runtime_other_states.generic)):
                _set_td_concrete_state_time(
                    section.runtime_other_states.generic[i],
                    time,
                    self.creep_enabled,
                    self.reuse_td_concrete_response,
                )
            for i in range(len(section.trial_response)):
                section.trial_response[i].valid = False


struct ActiveElementLoadState(Movable):
    var time: Float64
    var factor: Float64
    var element_loads: List[ElementLoadInput]
    var elem_load_offsets: List[Int]
    var elem_load_pool: List[Int]

    def __init__(out self):
        self.time = 0.0
        self.factor = 0.0
        self.element_loads = []
        self.elem_load_offsets = []
        self.elem_load_pool = []


@fieldwise_init
struct PredictorTruss(ImplicitlyCopyable):
    var valid: Bool
    var response: SIMD[DType.float64, 4]
    var force: SIMD[DType.float64, 4]


struct AssemblyScratch(Movable):
    var dof_map6: List[Int]
    var dof_map12: List[Int]
    var u_elem6: List[Float64]
    var predictor_trusses: List[PredictorTruss]
    var predictor_truss_matrices: List[Float64]

    def __init__(out self):
        self.dof_map6 = []
        self.dof_map12 = []
        self.u_elem6 = []
        self.predictor_trusses = []
        self.predictor_truss_matrices = []
