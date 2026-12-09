from solver.run_case.recorder_sink import RecorderSink
from .beam_geometry import beam_local_values, beam_spatial_deformation
from .node_reaction import nodal_reaction_sample, resisting_reaction
from elements.sfi_mvlem_3d import (
    sfi_mvlem_3d_inertia_correction,
    sfi_mvlem_3d_recorded_force,
    sfi_mvlem_3d_response,
)
from elements.mvlem_3d import WALL3D_DOFS
from materials import UniMaterialState
from solver.assembly.shell_cache import ShellAssemblyCache
from solver.assembly.stiffness_internal_shared import _elem_dof_map, _gather_element_u
from std.collections import List
from std.math import inf, isnan
from std.os import abort
from std.pathlib import Path

from elements import ForceBeamColumn2dScratch
from solver.assembly.context import ActiveElementLoadState, AssemblyState
from solver.assembly.frame3d_scratch import Frame3dAssemblyScratch
from solver.dof import node_dof_index, require_dof_in_range
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.analysis.transient_state import TransientState
from solver.run_case.input_types import ElementInput, RayleighInput, RecorderInput
from .element_dynamic_force import dynamic_element_force
from solver.run_case.helpers import (
    _append_output,
    _format_values_line,
    _has_recorder_type,
)
from .element_dynamic_force import (
    feap_truss_damping_response,
    zero_length_contact_values,
    zero_length_rayleigh_response,
)
from .output import RecorderOutput, RecorderTarget, _append_recorder_row, recorder_filename
from .responses import (
    _drift_value,
    _element_basic_force_for_recorder,
    zero_length_metadata_response,
    zero_length_section_values,
    two_node_link_kinematic_values,
    truss_section_values,
    _elastic_beam2d_basic_force_for_recorder,
    _element_deformation_for_recorder,
    _element_force_global_for_recorder,
    _element_local_force_for_recorder,
    _force_beam_column2d_end_forces_from_basic_state,
    _force_beam_column2d_section_response_from_basic_state,
    _refresh_sfi_reactions,
    _section_response_for_recorder,
    _solid_response_for_recorder,
)
from solver.run_case.recorder_text import append_selected_recorder_row
from solver.time_series import eval_time_series_input, find_time_series_input
from tag_types import AnalysisAlgorithmTag, ElementTypeTag, RecorderTypeTag


def records_each_algorithm_update(algorithm: Int) -> Bool:
    return algorithm in [
        AnalysisAlgorithmTag.Newton,
        AnalysisAlgorithmTag.ModifiedNewton,
        AnalysisAlgorithmTag.ModifiedNewtonInitial,
        AnalysisAlgorithmTag.ModifiedNewtonHall,
        AnalysisAlgorithmTag.ModifiedNewtonSecant,
        AnalysisAlgorithmTag.KrylovNewton,
        AnalysisAlgorithmTag.NewtonLineSearch,
    ]


# These modes preserve the historical driver choices for motion, cadence,
# element response state, DOF selection, and output publication.
struct RecorderMode:
    comptime LoadControl = 0
    comptime DisplacementControl = 1
    comptime TransientLinear = 2
    comptime TransientNonlinear = 3
    comptime StaticFinal = 4


struct RecorderSampler[mode: Int](Movable):
    comptime transient = Self.mode == RecorderMode.TransientLinear or Self.mode == RecorderMode.TransientNonlinear
    comptime indexed = Self.mode == RecorderMode.TransientNonlinear
    comptime static_nonlinear = Self.mode == RecorderMode.LoadControl or Self.mode == RecorderMode.DisplacementControl
    comptime committed_basic_state = Self.static_nonlinear or Self.indexed
    var plan: TransientRecorderPlan
    var elem_force_cached: List[Bool]
    var elem_force_values: List[List[Float64]]
    var output: RecorderOutput[Self.indexed, Self.mode == RecorderMode.StaticFinal]
    var node_values: List[Float64]
    var reaction_nodal_mass: List[Float64]
    var rayleigh: RayleighInput

    def __init__(
        out self,
        model: AnalysisModel,
        recorders: List[RecorderInput],
        state: TransientState,
        rayleigh: RayleighInput = RayleighInput(),
    ):
        self.rayleigh = rayleigh
        comptime if Self.transient:
            self.plan = TransientRecorderPlan(recorders, state)
        else:
            self.plan = TransientRecorderPlan()
        self.elem_force_cached = []
        self.elem_force_values = []
        self.output = RecorderOutput[Self.indexed, Self.mode == RecorderMode.StaticFinal]()
        self.node_values = []
        self.reaction_nodal_mass = []
        comptime if Self.transient:
            if _has_recorder_type(recorders, RecorderTypeTag.ElementForce) or _has_recorder_type(
                recorders, RecorderTypeTag.EnvelopeElementForce
            ):
                var elem_count = len(model.assembly.typed_elements)
                self.elem_force_cached.resize(elem_count, False)
                self.elem_force_values.resize(elem_count, List[Float64]())

    # Keep the transient cadence check in the driver's step loop so a skipped
    # sample does not incur the call setup for element responses.
    @always_inline
    def sample(
        mut self,
        model: AnalysisModel,
        mut assembly: AssemblyState,
        u: List[Float64],
        mut transient_state: TransientState,
        mut frame3d: Frame3dAssemblyScratch,
        active_element_load_state: ActiveElementLoadState,
        recorders: List[RecorderInput],
        t: Float64,
        mut files: List[String],
        mut buffers: List[String],
        mut F_int_reaction: List[Float64],
        F_ext_step: List[Float64],
        mut reaction_sample: List[Float64],
        capture_reactions: Bool,
        out_dir: Optional[Path] = None,
        refresh_updated_reactions: Bool = False,
        node_displacement: List[Float64] = [],
        keep_element_displacement: Bool = False,
        F_int: List[Float64] = [],
        F_int_probe: List[Float64] = [],
        use_solver_internal_for_reaction: Bool = False,
        use_probe_for_reaction: Bool = False,
        recorder_forces_current: Bool = False,
        bilin_trial_elements: List[Bool] = [],
        cached_beam_slots: List[Int] = [],
        cached_beam_forces: List[Array[Float64, 6]] = [],
        wall_damping: SIMD[DType.float64, 4] = SIMD[DType.float64, 4](0.0),
        algorithm_iteration: Bool = False,
        trial_velocity: List[Float64] = [],
        trial_acceleration: List[Float64] = [],
        rayleigh: RayleighInput = RayleighInput(),
    ) raises:
        var count = len(recorders)
        comptime if Self.transient:
            if not algorithm_iteration and not self.plan.begin_step(t):
                return
            count = len(self.plan.indices)
            for i in range(len(self.elem_force_cached)):
                self.elem_force_cached[i] = False

        self.output.index_existing_outputs(files)
        ref recorder_nodes_pool = model.recorder_nodes_pool
        ref recorder_elements_pool = model.recorder_elements_pool
        ref recorder_dofs_pool = model.recorder_dofs_pool
        ref recorder_sections_pool = model.recorder_sections_pool
        ref typed_nodes = model.assembly.typed_nodes
        ref typed_elements = model.assembly.typed_elements
        ref id_to_index = model.assembly.id_to_index
        ref typed_sections_by_id = model.assembly.typed_sections_by_id
        ref elem_dof_offsets = model.assembly.elem_dof_offsets
        ref elem_dof_pool = model.assembly.elem_dof_pool
        ref uniaxial_defs = model.assembly.uniaxial_defs
        ref uniaxial_state_defs = model.assembly.uniaxial_state_defs
        ref uniaxial_states = assembly.uniaxial_states
        ref elem_uniaxial_offsets = model.assembly.elem_uniaxial_offsets
        ref elem_uniaxial_counts = model.assembly.elem_uniaxial_counts
        ref elem_uniaxial_state_ids = model.assembly.elem_uniaxial_state_ids
        ref force_basic_offsets = model.assembly.force_basic_offsets
        ref force_basic_counts = model.assembly.force_basic_counts
        ref force_basic_q = assembly.force_basic_q
        ref fiber_section_defs = assembly.fiber_section_defs
        ref fiber_section_cells = model.assembly.fiber_section_cells
        ref fiber_section_index_by_id = model.assembly.fiber_section_index_by_id
        ref fiber_section3d_defs = assembly.fiber_section3d_defs
        ref fiber_section3d_cells = model.assembly.fiber_section3d_cells
        ref fiber_section3d_index_by_id = model.assembly.fiber_section3d_index_by_id
        ref layered_shell_section_defs = model.assembly.layered_shell_section_defs
        ref shell_cache = assembly.shell_cache
        ref time_series = model.time_series
        ref time_series_values = model.time_series_values
        ref time_series_times = model.time_series_times
        var ndf = model.assembly.ndf
        ref v = (
            Pointer(to=trial_velocity) if len(trial_velocity) else Pointer(
                to=transient_state.velocity
            ).as_imm()
        )[]
        ref a = (
            Pointer(to=trial_acceleration) if len(trial_acceleration) else Pointer(
                to=transient_state.acceleration
            ).as_imm()
        )[]
        # Static responders have always received an empty velocity vector.
        var no_velocity = List[Float64]()
        ref element_velocity = (
            Pointer(to=v) if Self.transient else Pointer(to=no_velocity).as_imm()
        )[]
        var sfi_reactions_updated = False
        var use_solver_internal = use_solver_internal_for_reaction
        var sampled_reaction_flag = -2
        var nodal_reactions: List[Float64] = []
        ref displacement = (
            Pointer(to=node_displacement) if keep_element_displacement else Pointer(to=u)
        )[]

        var active_sink: Optional[Pointer[RecorderSink, MutUntrackedOrigin]] = None
        for slot in range(count):
            var r = slot
            comptime if Self.transient:
                r = self.plan.indices[slot]
            ref rec = recorders[r]
            if rec.algorithm_iteration != algorithm_iteration:
                continue
            comptime if Self.transient:
                if algorithm_iteration:
                    if not _should_sample_cadence(transient_state, rec.delta_t, r, t):
                        continue
                elif not self.plan.should_sample(transient_state, rec.delta_t, r, t):
                    continue
            elif Self.static_nonlinear:
                if not _should_sample_cadence(transient_state, rec.delta_t, r, t):
                    continue
            if rec.sink:
                var sink = rec.sink.value()
                if not active_sink or sink != active_sink.value():
                    if active_sink:
                        active_sink.value()[].commit()
                    active_sink = sink
                    sink[].begin()
                    if sink[].include_time:
                        sink[].field(t)
            if rec.query_time and not rec.sink:
                self.output.append_named(files, buffers, rec.output + "_time.out", [t])
            if rec.type_tag == RecorderTypeTag.SessionTime:
                if not rec.sink:
                    self.output.append_named(files, buffers, rec.output, [t])
                continue
            comptime if Self.mode != RecorderMode.StaticFinal:
                if rec.type_tag == RecorderTypeTag.ElementMaterialStressStrain:
                    _append_material_recorder_rows(
                        files,
                        buffers,
                        rec,
                        recorder_elements_pool,
                        model.assembly.elem_id_to_index,
                        elem_uniaxial_offsets,
                        elem_uniaxial_counts,
                        elem_uniaxial_state_ids,
                        uniaxial_states,
                    )
                    continue
            if (
                rec.type_tag == RecorderTypeTag.NodeDisplacement
                or rec.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement
                or rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration
                or (
                    (Self.transient or Self.mode == RecorderMode.LoadControl)
                    and (
                        rec.type_tag == RecorderTypeTag.NodeVelocity
                        or rec.type_tag == RecorderTypeTag.NodeAcceleration
                    )
                )
            ):
                var envelope = (
                    rec.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement
                    or rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration
                )
                var acceleration = (
                    rec.type_tag == RecorderTypeTag.NodeAcceleration
                    or rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration
                )
                var series_term = 0.0
                comptime if Self.mode == RecorderMode.LoadControl:
                    if rec.time_series_tag >= 0:
                        series_term = _recorder_series(model, rec, t)
                for nidx in range(rec.node_count):
                    var dof_index_base = self.output.node_dof_index_base(model, rec, r, nidx)
                    self.node_values.resize(rec.dof_count, 0.0)
                    for j in range(rec.dof_count):
                        var dof_index = self.output.node_dof(model, rec, dof_index_base, j)
                        var value: Float64
                        comptime if Self.mode == RecorderMode.LoadControl:
                            value = series_term
                            if (
                                rec.type_tag == RecorderTypeTag.NodeDisplacement
                                or rec.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement
                            ):
                                value += displacement[dof_index]
                        elif Self.transient:
                            value = displacement[dof_index]
                            if rec.type_tag == RecorderTypeTag.NodeVelocity:
                                value = v[dof_index]
                            if acceleration:
                                value = a[dof_index]
                                if rec.time_series_tag >= 0:
                                    comptime if Self.indexed:
                                        value += eval_time_series_input(
                                            time_series[
                                                self.output.recorder_node_time_series_index[r]
                                            ],
                                            t,
                                            time_series_values,
                                            time_series_times,
                                        )
                                    else:
                                        value += _recorder_series(model, rec, t)
                        else:
                            value = displacement[dof_index]
                            if acceleration:
                                value = 0.0
                                comptime if Self.mode == RecorderMode.StaticFinal:
                                    if rec.time_series_tag >= 0:
                                        value += _recorder_series(model, rec, 0.0)
                        if rec.type_tag == RecorderTypeTag.NodeVelocity or acceleration:
                            value = assembly.remote_node_kinematics(dof_index, acceleration, value)
                        self.node_values[j] = value
                    # The row buffer is reused across recorders.
                    self.output.emit[RecorderTarget.Node](
                        model,
                        rec,
                        r,
                        nidx,
                        0,
                        files,
                        buffers,
                        out_dir,
                        self.node_values,
                        envelope=envelope,
                    )
            elif (
                rec.type_tag == RecorderTypeTag.QuadStress
                or rec.type_tag == RecorderTypeTag.QuadStrain
                or rec.type_tag == RecorderTypeTag.QuadState
                or rec.type_tag == RecorderTypeTag.SfiWallResponse
                or rec.type_tag == RecorderTypeTag.ContinuumResponse
                or rec.type_tag == RecorderTypeTag.ASDResponse
            ):
                for eidx in range(rec.element_count):
                    var elem_index = self.output.element_index(model, rec, r, eidx)
                    var values: List[Float64] = []
                    if rec.continuum_response == "recorderTime":
                        if not rec.sink:
                            values.append(t)
                    elif rec.continuum_response.startswith("beamDynamic "):
                        values.resize(typed_elements[elem_index].dof_count, 0.0)
                        dynamic_element_force(
                            model,
                            assembly,
                            elem_index,
                            values,
                            u,
                            v,
                            v,
                            a,
                            rayleigh,
                            [],
                            t,
                            beam_response=rec.continuum_response,
                        )
                    elif rec.continuum_response != "empty":
                        values = _solid_response_for_recorder(
                            elem_index,
                            typed_elements[elem_index],
                            rec,
                            elem_dof_offsets[elem_index],
                            elem_dof_pool,
                            u,
                            shell_cache,
                            typed_nodes,
                            typed_sections_by_id,
                            layered_shell_section_defs,
                            uniaxial_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_state_ids,
                            a,
                            v,
                            model.assembly.ndm,
                        )
                    self.output.emit[RecorderTarget.Element](
                        model,
                        rec,
                        r,
                        eidx,
                        0,
                        files,
                        buffers,
                        out_dir,
                        values,
                    )
            elif (
                rec.type_tag == RecorderTypeTag.ContactSecondaryForce
                or rec.type_tag == RecorderTypeTag.ContactFrictionForce
                or rec.type_tag == RecorderTypeTag.ContactScalarForce
                or rec.type_tag == RecorderTypeTag.ContactPrimaryForce
            ):
                for eidx in range(rec.element_count):
                    var e = self.output.element_index(model, rec, r, eidx)
                    if typed_elements[e].type_tag != ElementTypeTag.BeamContact2D:
                        abort("contact force recorder requires BeamContact2D")
                    ref contact = shell_cache.contacts[shell_cache.contact_index[e]]
                    var values: List[Float64]
                    if rec.type_tag == RecorderTypeTag.ContactSecondaryForce:
                        values = contact.secondary_force()
                    elif rec.type_tag == RecorderTypeTag.ContactFrictionForce:
                        values = contact.friction_force()
                    elif rec.type_tag == RecorderTypeTag.ContactScalarForce:
                        values = contact.contact_force()
                    else:
                        values = contact.primary_force()
                    self.output.emit[RecorderTarget.Element](
                        model,
                        rec,
                        r,
                        eidx,
                        0,
                        files,
                        buffers,
                        out_dir,
                        values,
                    )
            # Ordinary and envelope global force recorders share one cache.
            # The ordinary recorder alone can bypass it with current PDelta
            # forces or populate it from the accepted Bilin trial.
            elif (
                rec.type_tag == RecorderTypeTag.ElementForce
                or rec.type_tag == RecorderTypeTag.EnvelopeElementForce
            ):
                var envelope = rec.type_tag == RecorderTypeTag.EnvelopeElementForce
                for eidx in range(rec.element_count):
                    var elem_index = self.output.element_index(model, rec, r, eidx)
                    var beam_dynamic = rec.local_element_response == "beamDynamic total"
                    comptime if Self.indexed:
                        if (
                            not beam_dynamic
                            and not envelope
                            and recorder_forces_current
                            and len(cached_beam_slots) > 0
                        ):
                            var beam_slot = cached_beam_slots[elem_index]
                            if beam_slot >= 0:
                                ref force = cached_beam_forces[beam_slot]
                                var values = Span(unsafe_ptr=force.unsafe_ptr(), length=6)
                                if rec.sink:
                                    rec.sink.value()[].fields(
                                        values,
                                        recorder_dofs_pool,
                                        rec.dof_offset,
                                        rec.dof_count,
                                        rec.sink_stride,
                                    )
                                else:
                                    append_selected_recorder_row(
                                        buffers[
                                            self.output.output_index[RecorderTarget.Element](
                                                rec, r, eidx, 0
                                            )
                                        ],
                                        values,
                                        recorder_dofs_pool,
                                        rec.dof_offset,
                                        rec.dof_count,
                                    )
                                continue
                    comptime if Self.transient:
                        if not beam_dynamic and self.elem_force_cached[elem_index]:
                            self.output.emit[RecorderTarget.Element, select_dofs=True](
                                model,
                                rec,
                                r,
                                eidx,
                                0,
                                files,
                                buffers,
                                out_dir,
                                self.elem_force_values[elem_index],
                                envelope=envelope,
                            )
                            continue
                    var response_index = model.assembly.response_source(elem_index)
                    var values: List[Float64]
                    ref elem = typed_elements[response_index]
                    if (
                        Self.indexed
                        and elem.type_tag == ElementTypeTag.SFIMVLEM3D
                        and not sfi_reactions_updated
                    ):
                        values = sfi_wall_record_transient_force(
                            response_index,
                            elem,
                            u,
                            v,
                            a,
                            elem_uniaxial_offsets[response_index],
                            elem_uniaxial_state_ids,
                            uniaxial_states,
                            wall_damping,
                            shell_cache.shell,
                        )
                    elif (
                        Self.committed_basic_state
                        and elem.type_tag == ElementTypeTag.ForceBeamColumn2d
                        and (
                            typed_sections_by_id[elem.section].type == "FiberSection2d"
                            or typed_sections_by_id[elem.section].hinge_radau.is_defined()
                        )
                    ):
                        values = _force_beam_column2d_end_forces_from_basic_state(
                            response_index,
                            elem,
                            typed_nodes,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                        )
                    else:
                        values = _element_force_global_for_recorder(
                            response_index,
                            elem,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            typed_nodes,
                            typed_sections_by_id,
                            fiber_section_defs,
                            fiber_section_cells,
                            fiber_section_index_by_id,
                            fiber_section3d_defs,
                            fiber_section3d_cells,
                            fiber_section3d_index_by_id,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            shell_cache,
                            layered_shell_section_defs,
                            frame3d,
                            velocity=element_velocity,
                            use_bilin_trial=Self.mode == RecorderMode.TransientNonlinear
                            and not envelope
                            and recorder_forces_current
                            and len(bilin_trial_elements) > 0
                            and bilin_trial_elements[response_index],
                        )
                    if elem.type in ["elasticForceBeamColumnWarping", "forceBeamColumnWarping"]:
                        # The source initializes the recorder response with ten columns.
                        values.resize(10, 0.0)
                    if beam_dynamic:
                        dynamic_element_force(
                            model,
                            assembly,
                            elem_index,
                            values,
                            u,
                            v,
                            v,
                            a,
                            rayleigh,
                            [],
                            t,
                            beam_response=rec.local_element_response,
                        )
                    self.output.emit[RecorderTarget.Element, select_dofs=True](
                        model,
                        rec,
                        r,
                        eidx,
                        0,
                        files,
                        buffers,
                        out_dir,
                        values,
                        envelope,
                    )
                    comptime if Self.transient:
                        if not beam_dynamic:
                            self.elem_force_values[elem_index] = values^
                            self.elem_force_cached[elem_index] = True
            elif (
                rec.type_tag == RecorderTypeTag.ElementLocalForce
                or rec.type_tag == RecorderTypeTag.EnvelopeElementLocalForce
            ):
                var envelope = rec.type_tag == RecorderTypeTag.EnvelopeElementLocalForce
                for eidx in range(rec.element_count):
                    var elem_index = self.output.element_index(model, rec, r, eidx)
                    ref elem = typed_elements[elem_index]
                    var values: List[Float64]
                    var source = model.assembly.response_source(elem_index)
                    if rec.local_element_response.startswith("twoNodeLink "):
                        values = two_node_link_kinematic_values(
                            model.assembly,
                            assembly,
                            elem_index,
                            u,
                            element_velocity,
                            rec.local_element_response,
                        )
                    elif rec.local_element_response.startswith("zeroLengthSection "):
                        values = zero_length_section_values(
                            model.assembly,
                            assembly,
                            elem_index,
                            String(rec.local_element_response[byte=18:]),
                            u,
                        )
                    elif rec.local_element_response.startswith("truss section "):
                        values = truss_section_values(
                            model.assembly,
                            assembly,
                            elem_index,
                            String(rec.local_element_response[byte=14:]),
                            u,
                            element_velocity,
                        )
                    elif elem.type in [
                        "zeroLengthContact2D",
                        "zeroLengthContact3D",
                        "zeroLengthContactNTS2D",
                        "zeroLengthInterface2D",
                        "zeroLengthImpact3D",
                    ] and rec.local_element_response.startswith("contact "):
                        values = zero_length_contact_values(
                            model,
                            assembly,
                            elem_index,
                            u,
                            element_velocity,
                            self.rayleigh,
                            rec.local_element_response,
                        )
                    elif rec.local_element_response in ["fTruss damping", "fTruss inertia"]:
                        values = feap_truss_damping_response(
                            model,
                            elem_index,
                            element_velocity,
                            self.rayleigh,
                            rec.local_element_response == "fTruss inertia",
                        )
                    elif rec.local_element_response == "zeroLength rayleigh":
                        values = zero_length_rayleigh_response(
                            model, assembly, elem_index, u, element_velocity, self.rayleigh
                        )
                    elif rec.local_element_response.startswith("zeroLength metadata "):
                        values = zero_length_metadata_response(
                            elem,
                            typed_nodes,
                            model.assembly.material_tags,
                            String(rec.local_element_response[byte=20:]),
                        )
                    elif rec.local_element_response.startswith("remote "):
                        values = assembly.remote_response(
                            elem_index, elem, String(rec.local_element_response[byte=7:]), u
                        )
                    elif source != elem_index:
                        values = _element_force_global_for_recorder(
                            source,
                            typed_elements[source],
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            typed_nodes,
                            typed_sections_by_id,
                            fiber_section_defs,
                            fiber_section_cells,
                            fiber_section_index_by_id,
                            fiber_section3d_defs,
                            fiber_section3d_cells,
                            fiber_section3d_index_by_id,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            shell_cache,
                            layered_shell_section_defs,
                            frame3d,
                            velocity=element_velocity,
                        )
                    elif (
                        Self.static_nonlinear
                        and elem.type_tag == ElementTypeTag.ForceBeamColumn2d
                        and typed_sections_by_id[elem.section].type == "FiberSection2d"
                        and rec.local_element_response
                        not in [
                            "beamLocal tangentDrift",
                            "beamLocal plasticDeformation",
                            "beamLocal basicStiffness",
                            "beamLocal energy",
                        ]
                    ):
                        values = _force_beam_column2d_end_forces_from_basic_state(
                            elem_index,
                            elem,
                            typed_nodes,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            1.0,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            local_coordinates=True,
                        )
                    else:
                        values = _element_local_force_for_recorder(
                            elem_index,
                            elem,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                            typed_nodes,
                            typed_sections_by_id,
                            fiber_section_defs,
                            fiber_section_cells,
                            fiber_section_index_by_id,
                            fiber_section3d_defs,
                            fiber_section3d_cells,
                            fiber_section3d_index_by_id,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            force_basic_offsets,
                            force_basic_counts,
                            force_basic_q,
                            frame3d,
                            shell_cache,
                            rec.local_element_response,
                            velocity=element_velocity,
                        )
                    if rec.local_element_response.startswith(
                        "beamLocal "
                    ) and rec.local_element_response not in [
                        "beamLocal tangentDrift",
                        "beamLocal plasticDeformation",
                        "beamLocal basicStiffness",
                        "beamLocal energy",
                    ]:
                        values = beam_local_values(
                            values, elem, typed_nodes, rec.local_element_response
                        )
                    self.output.emit[
                        RecorderTarget.Element, select_dofs=True, select_envelope_dofs=False
                    ](
                        model,
                        rec,
                        r,
                        eidx,
                        0,
                        files,
                        buffers,
                        out_dir,
                        values,
                        envelope,
                    )
            elif rec.type_tag == RecorderTypeTag.ElementBasicForce:
                for eidx in range(rec.element_count):
                    var elem_index = self.output.element_index(model, rec, r, eidx)
                    ref elem = typed_elements[elem_index]
                    var values: List[Float64]
                    if (
                        elem.type_tag == ElementTypeTag.ElasticBeamColumn2d
                        and not typed_sections_by_id[elem.section].timoshenko
                    ):
                        values = _elastic_beam2d_basic_force_for_recorder(
                            elem_index,
                            elem,
                            typed_nodes,
                            typed_sections_by_id,
                            ndf,
                            u,
                            active_element_load_state.element_loads,
                            active_element_load_state.elem_load_offsets,
                            active_element_load_state.elem_load_pool,
                        )
                    else:
                        values = _element_basic_force_for_recorder(
                            elem_index,
                            elem,
                            ndf,
                            u,
                            typed_nodes,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_counts,
                            elem_uniaxial_state_ids,
                            rec.material_stress,
                            velocity=element_velocity,
                            material_response=rec.material_response,
                            material_index=rec.integration_point,
                            pipe_loads=active_element_load_state.element_loads,
                            pipe_offsets=active_element_load_state.elem_load_offsets,
                            pipe_pool=active_element_load_state.elem_load_pool,
                        )
                    self.output.emit[RecorderTarget.Element, select_dofs=True](
                        model,
                        rec,
                        r,
                        eidx,
                        0,
                        files,
                        buffers,
                        out_dir,
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.ElementDeformation:
                for eidx in range(rec.element_count):
                    var elem_index = self.output.element_index(model, rec, r, eidx)
                    ref elem = typed_elements[elem_index]
                    var values: List[Float64]
                    if rec.local_element_response == "beamSpatialDeformation":
                        values = beam_spatial_deformation(
                            elem_index, elem, typed_nodes, u, frame3d.main
                        )
                    elif (
                        Self.mode == RecorderMode.TransientNonlinear
                        and recorder_forces_current
                        and len(bilin_trial_elements) > 0
                        and bilin_trial_elements[elem_index]
                    ):
                        var offset = elem_uniaxial_offsets[elem_index]
                        values = List[Float64](capacity=elem.dir_count)
                        for m in range(elem.dir_count):
                            values.append(
                                uniaxial_states[elem_uniaxial_state_ids[offset + m]].eps_t
                            )
                    else:
                        values = _element_deformation_for_recorder(
                            elem_index,
                            elem,
                            ndf,
                            u,
                            typed_nodes,
                            uniaxial_defs,
                            uniaxial_state_defs,
                            uniaxial_states,
                            elem_uniaxial_offsets,
                            elem_uniaxial_state_ids,
                        )
                    self.output.emit[RecorderTarget.Element, select_dofs=True](
                        model,
                        rec,
                        r,
                        eidx,
                        0,
                        files,
                        buffers,
                        out_dir,
                        values,
                    )
            elif rec.type_tag == RecorderTypeTag.NodeReaction:
                # SFI force depends on whether a preceding reaction recorder
                # refreshed the wall response in this sample.
                comptime if Self.static_nonlinear or Self.mode == RecorderMode.TransientNonlinear:
                    if not sfi_reactions_updated and len(shell_cache.sfi_wall_indices) > 0:
                        var updated = refresh_updated_reactions
                        comptime if Self.indexed:
                            updated = not use_solver_internal
                            if use_solver_internal:
                                F_int_reaction = F_int.copy()
                                use_solver_internal = False
                        _refresh_sfi_reactions(
                            shell_cache.sfi_wall_indices,
                            typed_elements,
                            elem_uniaxial_offsets,
                            elem_uniaxial_state_ids,
                            uniaxial_states,
                            F_int_reaction,
                            updated,
                        )
                        comptime if Self.indexed:
                            if len(self.elem_force_cached) > 0:
                                for e in shell_cache.sfi_wall_indices:
                                    self.elem_force_cached[e] = False
                        sfi_reactions_updated = True
                ref internal_forces = (
                    Pointer(to=F_int) if use_solver_internal else (
                        Pointer(to=F_int_probe) if use_probe_for_reaction else Pointer(
                            to=F_int_reaction
                        ).as_imm()
                    )
                )[]
                var selected_only = (
                    not capture_reactions
                    and rec.node_reaction_flag == 0
                    and len(assembly.auto_constraint_weights) == 0
                    and len(rayleigh.node_alpha_m) == 0
                )
                var add_nodal_damping = selected_only and rayleigh.alpha_m != 0.0
                if add_nodal_damping and len(self.reaction_nodal_mass) == 0:
                    self.reaction_nodal_mass.resize(model.total_dofs, 0.0)
                    for mass in model.nodal_masses:
                        var node = id_to_index[mass.node]
                        var dof = model.assembly.node_response_dof(node, mass.dof)
                        self.reaction_nodal_mass[dof] += mass.value
                if not selected_only and sampled_reaction_flag != rec.node_reaction_flag:
                    # nodalRayleighForces reads damping directly and leaves the
                    # domain reaction from earlier recorders in place.
                    if (
                        capture_reactions
                        and sampled_reaction_flag >= 0
                        and rec.node_reaction_flag < 0
                    ):
                        swap(reaction_sample, nodal_reactions)
                    nodal_reactions = nodal_reaction_sample(
                        model,
                        assembly,
                        u,
                        v,
                        a,
                        internal_forces,
                        F_ext_step,
                        rayleigh,
                        rec.node_reaction_flag,
                    )
                    sampled_reaction_flag = rec.node_reaction_flag
                for nidx in range(rec.node_count):
                    var dof_index_base = self.output.node_dof_index_base(model, rec, r, nidx)
                    self.node_values.resize(rec.dof_count, 0.0)
                    for j in range(rec.dof_count):
                        var dof_index = self.output.node_dof(model, rec, dof_index_base, j)
                        self.node_values[j] = resisting_reaction(
                            model, assembly, u, internal_forces, F_ext_step, dof_index
                        ) if selected_only else nodal_reactions[dof_index]
                        if add_nodal_damping:
                            self.node_values[j] += self.reaction_nodal_mass[dof_index] * (
                                rayleigh.alpha_m * v[dof_index]
                            )
                    self.output.emit[RecorderTarget.Node](
                        model, rec, r, nidx, 0, files, buffers, out_dir, self.node_values
                    )
            elif rec.type_tag == RecorderTypeTag.Drift:
                comptime if Self.indexed:
                    var value = (
                        displacement[self.output.recorder_drift_j_dof_index[r]]
                        - displacement[self.output.recorder_drift_i_dof_index[r]]
                    ) / self.output.recorder_drift_denominator[r]
                    if rec.sink:
                        rec.sink.value()[].field(value)
                    else:
                        _append_recorder_row(
                            buffers, self.output.recorder_drift_file_index[r], value
                        )
                else:
                    var value = _drift_value(rec, typed_nodes, id_to_index, ndf, u)
                    self.output.emit[RecorderTarget.Drift](
                        model, rec, r, 0, 0, files, buffers, out_dir, [value]
                    )
            elif (
                rec.type_tag == RecorderTypeTag.SectionForce
                or rec.type_tag == RecorderTypeTag.SectionDeformation
                or rec.type_tag == RecorderTypeTag.SectionFiberStressStrain
            ):
                var want_defo = rec.type_tag == RecorderTypeTag.SectionDeformation
                for eidx in range(rec.element_count):
                    var elem_index = self.output.element_index(model, rec, r, eidx)
                    ref elem = typed_elements[elem_index]
                    for sidx in range(rec.section_count):
                        var sec_no = recorder_sections_pool[rec.section_offset + sidx]
                        var point_displacements = rec.continuum_response.startswith(
                            "sectionDisplacements"
                        )
                        var committed_planar_basic = (
                            Self.committed_basic_state
                            and rec.type_tag != RecorderTypeTag.SectionFiberStressStrain
                            and elem.type_tag == ElementTypeTag.ForceBeamColumn2d
                            and (
                                typed_sections_by_id[elem.section].type == "FiberSection2d"
                                or typed_sections_by_id[elem.section].hinge_radau.is_defined()
                            )
                        )
                        var values: List[Float64]
                        if committed_planar_basic and not point_displacements:
                            values = _force_beam_column2d_section_response_from_basic_state(
                                elem_index,
                                elem,
                                sec_no,
                                active_element_load_state.element_loads,
                                active_element_load_state.elem_load_offsets,
                                active_element_load_state.elem_load_pool,
                                1.0,
                                typed_nodes,
                                typed_sections_by_id,
                                fiber_section_defs,
                                fiber_section_index_by_id,
                                elem_uniaxial_offsets,
                                force_basic_offsets,
                                force_basic_counts,
                                force_basic_q,
                                want_defo,
                            )
                        else:
                            values = _section_response_for_recorder(
                                elem_index,
                                elem,
                                sec_no,
                                ndf,
                                u,
                                active_element_load_state.element_loads,
                                active_element_load_state.elem_load_offsets,
                                active_element_load_state.elem_load_pool,
                                1.0,
                                typed_nodes,
                                typed_sections_by_id,
                                fiber_section_defs,
                                fiber_section_cells,
                                fiber_section_index_by_id,
                                fiber_section3d_defs,
                                fiber_section3d_cells,
                                fiber_section3d_index_by_id,
                                uniaxial_defs,
                                uniaxial_states,
                                elem_uniaxial_offsets,
                                elem_uniaxial_counts,
                                elem_uniaxial_state_ids,
                                force_basic_offsets,
                                force_basic_counts,
                                force_basic_q,
                                want_defo,
                                shell_cache.coupled_sections,
                                rec.fiber_material,
                                rec.fiber_y,
                                rec.fiber_z,
                                fiber_response=rec.continuum_response if rec.type_tag
                                == RecorderTypeTag.SectionFiberStressStrain
                                or point_displacements else String(""),
                                fiber_material_by_tag=model.assembly.fiber_response_material_by_tag,
                                committed_planar_basic=committed_planar_basic,
                            )
                        self.output.emit[RecorderTarget.Section](
                            model,
                            rec,
                            r,
                            eidx,
                            sidx,
                            files,
                            buffers,
                            out_dir,
                            values,
                        )
            elif rec.type_tag != RecorderTypeTag.ModalEigen:
                abort("unsupported recorder type")
        if capture_reactions and sampled_reaction_flag >= 0:
            swap(reaction_sample, nodal_reactions)
        if active_sink:
            active_sink.value()[].commit()


def _append_material_recorder_rows(
    mut filenames: List[String],
    mut buffers: List[String],
    recorder: RecorderInput,
    recorder_elements: List[Int],
    elem_id_to_index: List[Int],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    uniaxial_states: List[UniMaterialState],
) raises:
    var point = recorder.integration_point
    for i in range(recorder.element_count):
        var tag = recorder_elements[recorder.element_offset + i]
        var elem = elem_id_to_index[tag]
        if point > elem_uniaxial_counts[elem]:
            continue
        var offset = elem_uniaxial_offsets[elem] + point - 1
        ref state = uniaxial_states[elem_uniaxial_state_ids[offset]]
        if recorder.sink:
            recorder.sink.value()[].field(state.sig_c)
            recorder.sink.value()[].field(state.eps_c)
            continue
        _append_recorder_row(
            filenames,
            buffers,
            recorder_filename[RecorderTarget.Element](recorder.output, tag),
            [state.sig_c, state.eps_c],
        )


struct TransientRecorderPlan(Movable):
    var indices: List[Int]
    var max_delta_t: Float64
    var next_sample_time: Float64

    def __init__(out self):
        self.indices = []
        self.max_delta_t = 0.0
        self.next_sample_time = inf[DType.float64]()

    def __init__(out self, recorders: List[RecorderInput], state: TransientState):
        self.indices = []
        self.max_delta_t = 0.0
        self.next_sample_time = inf[DType.float64]()
        var all_have_cadence = True
        for i in range(len(recorders)):
            ref recorder = recorders[i]
            if state.stage < recorder.start_stage or state.stage >= recorder.end_stage:
                continue
            self.indices.append(i)
            all_have_cadence = all_have_cadence and recorder.delta_t > 0.0
            self.max_delta_t = max(self.max_delta_t, recorder.delta_t)
            self.include_next_sample(state.next_sample_times[i])
        if not all_have_cadence:
            self.max_delta_t = 0.0

    def include_next_sample(mut self, sample_time: Float64):
        # A NaN never fails the per-recorder cadence comparison.
        self.next_sample_time = min(
            self.next_sample_time, -inf[DType.float64]() if isnan(sample_time) else sample_time
        )

    def begin_step(mut self, time: Float64) -> Bool:
        if self.max_delta_t > 0.0:
            # The earliest deadline and largest tolerance give a conservative
            # bound in exactly the same arithmetic as the per-recorder check.
            if time - self.next_sample_time < -self.max_delta_t * 1.0e-5:
                return False
            self.next_sample_time = inf[DType.float64]()
        return True

    def should_sample(
        mut self, mut state: TransientState, delta_t: Float64, index: Int, time: Float64
    ) -> Bool:
        var sample = _should_sample_cadence(state, delta_t, index, time)
        if self.max_delta_t > 0.0:
            self.include_next_sample(state.next_sample_times[index])
        return sample


def _recorder_series(model: AnalysisModel, rec: RecorderInput, time: Float64) raises -> Float64:
    var index = find_time_series_input(model.time_series, rec.time_series_tag)
    if index < 0:
        abort("recorder time series not found")
    return eval_time_series_input(
        model.time_series[index], time, model.time_series_values, model.time_series_times
    )


def sample_explicit_displacement(
    model: AnalysisModel,
    u: List[Float64],
    mut state: TransientState,
    recorders: List[RecorderInput],
    indices: List[Int],
    time: Float64,
    mut files: List[String],
    mut buffers: List[String],
) raises:
    var active_sink: Optional[Pointer[RecorderSink, MutUntrackedOrigin]] = None
    var previous_index = -1
    for index in indices:
        if index < 0 or index >= len(recorders):
            abort("explicit recorder index out of range")
        ref recorder = recorders[index]
        if recorder.type_tag != RecorderTypeTag.NodeDisplacement:
            abort("explicit recorder sample requires a node displacement recorder")
        if not should_sample_transient(state, recorder, index, time):
            continue
        # A new explicit record command restarts the ascending index sequence.
        if active_sink and (
            not recorder.sink
            or recorder.sink.value() != active_sink.value()
            or index <= previous_index
        ):
            active_sink.value()[].commit()
            active_sink = None
        if recorder.sink and not active_sink:
            active_sink = recorder.sink
            var sink = active_sink.value()
            sink[].begin()
            if sink[].include_time:
                sink[].field(time)
        previous_index = index
        for node_slot in range(recorder.node_count):
            var node_id = model.recorder_nodes_pool[recorder.node_offset + node_slot]
            var values: List[Float64] = []
            for dof_slot in range(recorder.dof_count):
                var dof = model.recorder_dofs_pool[recorder.dof_offset + dof_slot]
                values.append(
                    u[node_dof_index(model.assembly.id_to_index[node_id], dof, model.assembly.ndf)]
                )
            if active_sink:
                for value in values:
                    active_sink.value()[].field(value)
            else:
                _append_output(
                    files,
                    buffers,
                    recorder_filename[RecorderTarget.Node](recorder.output, node_id),
                    _format_values_line(values),
                )
    if active_sink:
        active_sink.value()[].commit()


def sfi_wall_record_transient_force(
    e: Int,
    elem: ElementInput,
    displacement: List[Float64],
    velocity: List[Float64],
    acceleration: List[Float64],
    offset: Int,
    state_ids: List[Int],
    mut states: List[UniMaterialState],
    damping: SIMD[DType.float64, 4],
    cache: ShellAssemblyCache,
) raises -> List[Float64]:
    """Read the forces from the last inertia-inclusive equilibrium evaluation."""
    var dofs = _elem_dof_map(elem)
    var u = _gather_element_u(dofs, displacement)
    var v = _gather_element_u(dofs, velocity)
    var a = _gather_element_u(dofs, acceleration)
    ref geometry = elem.wall3d[0]
    var force = sfi_mvlem_3d_recorded_force(
        geometry,
        elem.wall,
        u,
        offset,
        state_ids,
        states,
        elem.dof_count,
    )
    var count = elem.dof_count
    if geometry.density != 0.0:
        var metric = geometry.mass_metric()
        var correction = sfi_mvlem_3d_inertia_correction(geometry, count)
        for i in range(len(force)):
            force[i] *= 2.0
            for j in range(WALL3D_DOFS):
                force[i] += correction[i * count + j] * a[j]
        for n in range(4):
            for i in range(3):
                for j in range(3):
                    force[6 * n + i] += (
                        geometry.node_mass
                        * metric[3 * i + j]
                        * (a[6 * n + j] + damping[0] * v[6 * n + j])
                    )
    for term in range(3):
        var coefficient = damping[1] if term == 0 else damping[2]
        if term == 2:
            coefficient = damping[3]
        if coefficient == 0.0:
            continue
        var tangent: List[Float64]
        if term == 2:
            tangent = cache.wall_committed_tangents[e].copy()
        else:
            var response = sfi_mvlem_3d_response(
                geometry,
                elem.wall,
                u,
                offset,
                state_ids,
                states,
                term == 1,
                True,
                False,
                update_materials=False,
                converged_tangent=True,
            )
            tangent = response.tangent.copy()
        for i in range(len(force)):
            for j in range(count):
                force[i] += coefficient * tangent[i * count + j] * v[j]
    return force^


def should_sample_transient(
    mut state: TransientState, recorder: RecorderInput, index: Int, time: Float64
) -> Bool:
    if state.stage < recorder.start_stage or state.stage >= recorder.end_stage:
        return False
    return _should_sample_cadence(state, recorder.delta_t, index, time)


def _should_sample_cadence(
    mut state: TransientState, delta_t: Float64, index: Int, time: Float64
) -> Bool:
    if delta_t <= 0.0:
        return True
    if time - state.next_sample_times[index] < -delta_t * 1.0e-5:
        return False
    state.next_sample_times[index] = time + delta_t
    return True
