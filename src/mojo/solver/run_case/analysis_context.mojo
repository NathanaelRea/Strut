from solver.assembly.stiffness_internal_damping import commit_zero_length_damping
from solver.run_case.commit_limit_curves import commit_limit_surfaces
from std.collections import List
from std.os import abort

from materials import (
    UniMaterialState,
    uniaxial_commit,
    uniaxial_commit_all,
    uniaxial_revert_is_identity,
    uniaxial_revert_restores_step,
    uniaxial_revert_trial,
)
from sections import (
    fiber_section2d_commit_runtime_all,
    fiber_section2d_revert_trial_runtime_all,
    fiber_section3d_commit_runtime_all,
    fiber_section3d_revert_trial_runtime_all,
)
from sections.shell_rebar_bank import ShellRebarStepBase
from solver.run_case.helpers import (
    _copy_nonlinear_vector,
    _sync_force_beam_column2d_committed_basic_states,
)
from solver.huge_pages import reserve_huge
from solver.simd_contiguous import copy_float64_contiguous

from solver.assembly.context import (
    ActiveElementLoadState,
    AssemblyModel,
    AssemblyState,
)
from solver.assembly.frame3d_scratch import Frame3dAssemblyScratch
from solver.run_case.analysis.penalty import PenaltyMPRows
from solver.run_case.analysis.transient_state import TransientState
from solver.run_case.input_types import DampingInput, MassInput, RecorderInput
from solver.time_series import TimeSeriesInput, eval_time_series_input


# Model data kept across analysis stages.
struct AnalysisModel(Movable):
    var assembly: AssemblyModel
    var elem_free_offsets: List[Int]
    var elem_free_pool: List[Int]
    var total_dofs: Int
    var constrained: List[Bool]
    var prescribed_dofs: List[Int]
    var prescribed_values: List[Float64]
    var has_transformation_mpc: Bool
    var penalty_mp_rows: PenaltyMPRows
    var free: List[Int]
    var free_index: List[Int]
    var mpc_row_offsets: List[Int]
    var mpc_dof_pool: List[Int]
    var mpc_coeff_pool: List[Float64]
    var mpc_slave_dof: List[Bool]
    var M_total: List[Float64]
    var M_rayleigh_total: List[Float64]
    var nodal_masses: List[MassInput]
    var time_series: List[TimeSeriesInput]
    var time_series_values: List[Float64]
    var time_series_times: List[Float64]
    var dampings: List[DampingInput]
    var recorder_nodes_pool: List[Int]
    var recorder_elements_pool: List[Int]
    var recorder_dofs_pool: List[Int]
    var recorder_modes_pool: List[Int]
    var recorder_sections_pool: List[Int]
    var recorders: List[RecorderInput]

    def set_nodal_mass(mut self, tag: Int, values: List[Float64]) -> Bool:
        ref ids = self.assembly.id_to_index
        if not (0 <= tag < len(ids)) or ids[tag] < 0:
            return False
        var node = ids[tag]
        if len(values) > self.assembly.typed_nodes[node].ndf:
            return False
        var updated: List[MassInput] = []
        var delta = values.copy()
        delta.resize(self.assembly.typed_nodes[node].ndf, 0.0)
        for mass in self.nodal_masses:
            if mass.node == tag:
                delta[mass.dof - 1] -= mass.value
            else:
                updated.append(mass)
        for i in range(len(delta)):
            var dof = self.assembly.node_response_dof(node, i + 1)
            self.M_total[dof] += delta[i]
            self.M_rayleigh_total[dof] += delta[i]
            if i < len(values) and values[i] != 0.0:
                updated.append(MassInput(tag, i + 1, values[i]))
        self.nodal_masses = updated^
        return True

    def __init__(out self):
        self.assembly = AssemblyModel()
        self.elem_free_offsets = []
        self.elem_free_pool = []
        self.total_dofs = 0
        self.constrained = []
        self.prescribed_dofs = []
        self.prescribed_values = []
        self.has_transformation_mpc = False
        self.penalty_mp_rows = PenaltyMPRows()
        self.free = []
        self.free_index = []
        self.mpc_row_offsets = []
        self.mpc_dof_pool = []
        self.mpc_coeff_pool = []
        self.mpc_slave_dof = []
        self.M_total = []
        self.M_rayleigh_total = []
        self.nodal_masses = []
        self.time_series = []
        self.time_series_values = []
        self.time_series_times = []
        self.dampings = []
        self.recorder_nodes_pool = []
        self.recorder_elements_pool = []
        self.recorder_dofs_pool = []
        self.recorder_modes_pool = []
        self.recorder_sections_pool = []
        self.recorders = []


struct UniaxialStepBase(Movable):
    """The uniaxial states as they were at the start of a step.

    Restoring used to copy every state back. Most states can be restored by
    reverting them instead (`uniaxial_revert_restores_step`), as long as their
    trial fields equal their committed fields when the step starts. Only the
    other states are copied: materials whose revert keeps trial fields, wrappers,
    element-owned histories, actuator channels, and any state whose trial
    fields have moved since its last commit.
    """

    # Whether each state can be restored by reverting, decided on the first save.
    var revert_restores: List[Bool]
    # The states copied at the last save, in increasing state order.
    var ids: List[Int]
    var states: List[UniMaterialState]
    var count: Int

    def __init__(out self):
        self.revert_restores = []
        self.ids = []
        self.states = []
        self.count = 0

    def _classify(mut self, states: List[UniMaterialState], actuator_ids: List[Int]):
        self.revert_restores.resize(len(states), False)
        for i in range(len(states)):
            self.revert_restores[i] = uniaxial_revert_restores_step(states[i])
        # The actuator channel writes the control strain outside the material.
        for state_id in actuator_ids:
            if 0 <= state_id < len(states):
                self.revert_restores[state_id] = False
        # Models of wrapped or history-keeping materials still copy most states.
        var copied = 0
        for restores in self.revert_restores:
            if not restores:
                copied += 1
        reserve_huge(self.states, copied)
        self.ids.reserve(copied)

    def save(mut self, states: List[UniMaterialState], actuator_ids: List[Int]):
        if len(self.revert_restores) != len(states):
            self._classify(states, actuator_ids)
            self.ids.clear()
            self.states.clear()
        var count = 0
        for i in range(len(states)):
            if self.revert_restores[i] and uniaxial_revert_is_identity(states[i]):
                continue
            if count < len(self.ids):
                if self.ids[count] == i:
                    self.states[count].copy_from(states[i])
                else:
                    self.ids[count] = i
                    self.states[count] = states[i].copy()
            else:
                self.ids.append(i)
                self.states.append(states[i].copy())
            count += 1
        self.count = count

    def restore(self, mut states: List[UniMaterialState]):
        if len(self.revert_restores) != len(states):
            abort("uniaxial step base restored without a matching save")
        var next = 0
        for i in range(len(states)):
            if next < self.count and self.ids[next] == i:
                states[i].copy_from(self.states[next])
                next += 1
            else:
                uniaxial_revert_trial(states[i])


# Reusable buffers owned by the current analysis stage.
struct AnalysisStepBase(Movable):
    var u: List[Float64]
    var force_basic_q: List[Float64]
    var uniaxial: UniaxialStepBase
    var rebars: ShellRebarStepBase

    def __init__(out self):
        self.u = []
        self.force_basic_q = []
        self.uniaxial = UniaxialStepBase()
        self.rebars = ShellRebarStepBase()


@always_inline
def _uniaxial_revert_trial_active_states(
    mut uniaxial_states: List[UniMaterialState], elem_uniaxial_state_ids: List[Int]
):
    for i in range(len(elem_uniaxial_state_ids)):
        var state_id = elem_uniaxial_state_ids[i]
        if state_id < 0:
            continue
        if state_id >= len(uniaxial_states):
            abort("active uniaxial state id out of range")
        ref state = uniaxial_states[state_id]
        uniaxial_revert_trial(state)


@always_inline
def _uniaxial_commit_active_states(
    mut uniaxial_states: List[UniMaterialState], elem_uniaxial_state_ids: List[Int]
):
    for i in range(len(elem_uniaxial_state_ids)):
        var state_id = elem_uniaxial_state_ids[i]
        if state_id < 0:
            continue
        if state_id >= len(uniaxial_states):
            abort("active uniaxial state id out of range")
        ref state = uniaxial_states[state_id]
        uniaxial_commit(state)


# Mutable state kept across analysis stages.
struct AnalysisDomain(Movable):
    var assembly: AssemblyState
    var u: List[Float64]
    var transient_state: TransientState
    var frame3d_scratch: Frame3dAssemblyScratch

    def __init__(out self):
        self.assembly = AssemblyState()
        self.u = []
        self.transient_state = TransientState(0, 0)
        self.frame3d_scratch = Frame3dAssemblyScratch()

    @always_inline
    def save_step_base(self, mut base: AnalysisStepBase):
        self.save_step_displacement(base)
        self.save_element_step_base(base)

    @always_inline
    def save_step_displacement(self, mut base: AnalysisStepBase):
        _copy_nonlinear_vector(base.u, self.u)

    @always_inline
    def save_element_step_base(self, mut base: AnalysisStepBase):
        _copy_nonlinear_vector(base.force_basic_q, self.assembly.force_basic_q)
        var actuator_ids: List[Int] = []
        for i in range(len(self.assembly.actuators)):
            actuator_ids.append(self.assembly.actuators[i].state_index)
        base.uniaxial.save(self.assembly.uniaxial_states, actuator_ids)
        self.assembly.shell_cache.shell.rebars.save_step(base.rebars)

    @always_inline
    def restore_step_base(mut self, base: AnalysisStepBase):
        _copy_nonlinear_vector(self.u, base.u)
        self.restore_element_step_base(base)

    @always_inline
    def restore_step_base_in_place(mut self, base: AnalysisStepBase, total_dofs: Int):
        # The retry/continuation paths copied into a full-sized vector without resizing.
        for i in range(total_dofs):
            self.u[i] = base.u[i]
        self.restore_element_step_base(base)

    @always_inline
    def restore_element_step_base(mut self, base: AnalysisStepBase):
        _copy_nonlinear_vector(self.assembly.force_basic_q, base.force_basic_q)
        base.uniaxial.restore(self.assembly.uniaxial_states)
        self.assembly.shell_cache.shell.rebars.restore_step(base.rebars)

    # Transient prediction already keeps a reduced displacement vector, even without retries.
    @always_inline
    def save_reduced_step_displacement(
        self, mut base: AnalysisStepBase, reduced: List[Float64], count: Int
    ):
        copy_float64_contiguous(base.u, reduced, count)

    @always_inline
    def restore_reduced_step_displacement(
        self, base: AnalysisStepBase, mut reduced: List[Float64], count: Int
    ):
        copy_float64_contiguous(reduced, base.u, count)

    @always_inline
    def revert_initial_tangent[
        load_control: Bool = False, displacement_control: Bool = False
    ](mut self, active_ids: List[Int]):
        # OpenSees has no scheme-specific domain revert here. Preserve the existing
        # Strut cleanup: displacement control omits surface state and reverts the
        # transformation after 2D fibers. Transient omits both. Likely drift.
        comptime if load_control:
            self.revert_to_committed(active_ids)
        else:
            _uniaxial_revert_trial_active_states(self.assembly.uniaxial_states, active_ids)
            self.assembly.shell_cache.shell.rebars.revert()
            fiber_section2d_revert_trial_runtime_all(self.assembly.fiber_section_defs)
            comptime if displacement_control:
                self.frame3d_scratch.revert_corotational()
            self.assembly.gpu_fibers.revert()
            fiber_section3d_revert_trial_runtime_all(self.assembly.fiber_section3d_defs)

    @always_inline
    def revert_to_committed(mut self, active_ids: List[Int]):
        _uniaxial_revert_trial_active_states(self.assembly.uniaxial_states, active_ids)
        self.assembly.shell_cache.shell.rebars.revert()
        self.revert_element_trials()

    @always_inline
    def revert_element_trials(mut self):
        # Retry paths restore the uniaxial step base separately when required.
        self.revert_surface_and_transformation()
        self.revert_fibers()

    @always_inline
    def revert_surface_and_transformation(mut self):
        # Transient retries scatter and enforce constraints before restoring the
        # saved element buffers and reverting fibers.
        self.assembly.shell_cache.revert_trial()
        self.frame3d_scratch.revert_corotational()

    @always_inline
    def revert_fibers(mut self):
        fiber_section2d_revert_trial_runtime_all(self.assembly.fiber_section_defs)
        self.assembly.gpu_fibers.revert()
        fiber_section3d_revert_trial_runtime_all(self.assembly.fiber_section3d_defs)

    @always_inline
    def sync_committed_2d_beam_displacements(
        mut self, model: AssemblyModel, mut local_displacement: List[Float64]
    ):
        # This synchronization follows the profiled commit and needs only the
        # driver's temporary local displacement buffer.
        _sync_force_beam_column2d_committed_basic_states(
            model.typed_nodes,
            model.typed_elements,
            model.ndf,
            self.u,
            model.force_basic_offsets,
            model.force_basic_counts,
            self.assembly.force_basic_q,
            local_displacement,
        )

    @always_inline
    def commit_static(mut self, model: AnalysisModel, loads: ActiveElementLoadState) raises:
        commit_limit_surfaces(
            self.assembly.shell_cache, model.assembly, loads, self.u, self.assembly.uniaxial_states
        )
        commit_zero_length_damping(
            model,
            self.assembly.uniaxial_states,
            self.assembly.frequency_damping,
            0.0,
            0.0,
            static_step=True,
        )
        self._commit_materials_and_contacts(model.assembly.elem_uniaxial_state_ids)
        self.assembly.shell_cache.commit()
        self._commit_transformation_and_fibers()

    @always_inline
    def commit_linear_transient(mut self, model: AnalysisModel, time: Float64, dt: Float64) raises:
        # The linear fast path excludes contact and stateful beam transformations.
        # Explicit linear analyses bypass that filter, so the same omissions there
        # are likely drift. Preserve the all-slot uniaxial commit in both paths.
        commit_zero_length_damping(
            model, self.assembly.uniaxial_states, self.assembly.frequency_damping, time, dt
        )
        uniaxial_commit_all(self.assembly.uniaxial_states)
        self.assembly.shell_cache.shell.rebars.commit()
        self.assembly.shell_cache.commit()
        self._commit_fibers()

    @always_inline
    def commit_transient(
        mut self, model: AnalysisModel, loads: ActiveElementLoadState, time: Float64, dt: Float64
    ) raises:
        commit_limit_surfaces(
            self.assembly.shell_cache, model.assembly, loads, self.u, self.assembly.uniaxial_states
        )
        commit_zero_length_damping(
            model, self.assembly.uniaxial_states, self.assembly.frequency_damping, time, dt
        )
        self._commit_materials_and_contacts(model.assembly.elem_uniaxial_state_ids)
        ref surface = self.assembly.shell_cache
        for i in range(len(surface.pml_elements)):
            ref entry = surface.pml_elements[i]
            entry.commit_step(
                self.u, model.assembly.elem_dof_pool, model.assembly.elem_dof_offsets[entry.element]
            )
        surface.commit(time, self.transient_state.velocity)
        # Domain::commit zeros getDT after element commit and before recorders
        # read the retained ASD damping force.
        self.set_asd_t3_damping_step(
            time,
            0.0,
            model.time_series,
            model.time_series_values,
            model.time_series_times,
            retain_force=True,
        )
        self._commit_transformation_and_fibers()

    @always_inline
    def _commit_materials_and_contacts(mut self, active_ids: List[Int]) raises:
        _uniaxial_commit_active_states(self.assembly.uniaxial_states, active_ids)
        self.assembly.shell_cache.shell.rebars.commit()
        for i in range(len(self.assembly.clients)):
            self.assembly.clients[i].command(5)
        self.assembly.shell_cache.commit_zero_length_contacts(self.u)

    @always_inline
    def _commit_transformation_and_fibers(mut self):
        self.frame3d_scratch.commit_corotational()
        self._commit_fibers()

    @always_inline
    def _commit_fibers(mut self):
        fiber_section2d_commit_runtime_all(self.assembly.fiber_section_defs)
        self.assembly.gpu_fibers.commit(self.assembly.fiber_section3d_defs)
        fiber_section3d_commit_runtime_all(self.assembly.fiber_section3d_defs)

    @always_inline
    def set_asd_t3_damping_step(
        mut self,
        time: Float64,
        dt: Float64,
        time_series: List[TimeSeriesInput],
        time_series_values: List[Float64],
        time_series_times: List[Float64],
        retain_force: Bool = False,
    ) raises:
        ref surface = self.assembly.shell_cache
        if not surface.shell.has_damped_asd_t3:
            return
        for i in range(len(surface.shell.asd_triangles)):
            ref state = surface.shell.asd_triangles[i]
            if len(state.damping) == 0:
                continue
            ref damping = state.damping[0]
            var factor = 1.0
            if dt > 0.0 and damping.factor_series >= 0:
                factor = eval_time_series_input(
                    time_series[damping.factor_series], time, time_series_values, time_series_times
                )
            damping.set_step(dt, time, factor, retain_force)
