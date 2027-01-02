from solver.run_case.recorder.element_dynamic_force import (
    feap_truss_damping_response,
    zero_length_contact_values,
    zero_length_rayleigh_response,
)
from materials.uniaxial import uni_mat_initial_tangent
from solver.assembly.context import lagrange_constraint_force, auto_constraint_force
from solver.assembly.stiffness_internal_damping import zero_length_frequency_damping_response
from solver.run_case.input_types import ElementParameterUpdate
from elements.pipe_kernel import PipeElementData
from solver.run_case.nonlinear_convergence import ConvergenceHistory
from solver.run_case.recorder.beam_displacement import (
    beam_has_point_displacement,
    displacement_stations,
    beam_curvature_displacement,
)
from solver.run_case.recorder.element_dynamic_force import (
    dynamic_element_force,
    dynamic_force_supported,
)
from sections.fiber2d import fiber_section2d_set_trial_from_offset, planar_fiber_section_tangent
from sections.fiber3d import fiber_section3d_set_trial_from_offset, spatial_fiber_section_tangent
from sections.nd_fiber import SectionMatrix
from solver.run_case.recorder.beam_geometry import (
    beam_geometry_values,
    beam_local_values,
    beam_spatial_deformation,
)
from solver.run_case.recorder.beam_matrices import (
    beam_length,
    beam_section_index,
    beam_section_at_location,
    elastic_section_tangent,
    stored_force_beam_stiffness,
    integrate_beam_tangents,
    pack_beam_matrix,
    planar_aggregator_basic_stiffness,
    section_matrix_values,
    uniform_elastic_beam_matrix,
)
from tag_types import AnalysisAlgorithmTag, ConstraintHandlerTag
from solver.run_case.linear_solver_backend import LinearSolverBackend
from materials.uniaxial.hysteretic_sm import hysteretic_sm_response_name
from elements.tfp_kernel import tfp_response
from elements.fp_ptv_state import fp_ptv_response
from elements.masonry_panel import masonry_material_response
from elements.py_macro2d import py_macro_axis
from solver.assembly.stiffness_internal_links import updated_lagrangian_beam_force
from elements.quad4 import QuadMatrix, QuadVector
from elements.tpb1d import tpb1d_response
from solver.run_case.recorder.output import _merge_envelope_rows
from solver.assembly.context import AssemblyState
from solver.run_case.analysis.solid_sensitivity import elastic_element_displacement_sensitivity
from solver.run_case.analysis.beam_sensitivity import elastic_planar_section_deformation
from elements import ForceBeamColumn2dScratch
from solver.run_case.analysis.min_unbal_disp_norm import MinUnbalDispNormState
from solver.assembly.frame3d_scratch import Frame3dAssemblyScratch
from json_native import JsonDocument, parse_json_native
from solver.assembly import (
    assemble_global_stiffness_typed_soa,
    assemble_internal_forces_typed_soa,
)
from solver.run_case.helpers import _collapse_matrix_by_mpc, _collapse_vector_by_mpc
from solver.run_case.recorder.responses import (
    _element_basic_force_for_recorder,
    compact_zero_length_force,
    inertia_truss_values,
    zero_length_metadata_response,
    zero_length_section_values,
    two_node_link_kinematic_values,
    truss_section_values,
    _elastic_beam2d_basic_force_for_recorder,
    _force_beam_column2d_element_force_global,
    force_beam_column2d_uses_elastic_matrix,
    component_record,
    n4_biaxial_material_response,
    _element_deformation_for_recorder,
    _element_force_global_for_recorder,
    _element_local_force_for_recorder,
    _section_response_for_recorder,
)
from solver.run_case.input_types import (
    CaseInput,
    StageInput,
    RayleighInput,
    parse_case_input_native_from_source,
    parse_stage_input_from_native,
    _json_get_bool,
    _json_get_float,
    _json_get_int,
    _json_get_string,
)
from solver.run_case.analysis_context import AnalysisModel
from solver.run_case.analysis.penalty import PenaltyEqualDof
from solver.run_case.analysis.transient_sparse import TransientSparseMatrices
from solver.run_case.analysis.modal_output import modal_factor_data
from solver.run_case.load_state import StageLoads, uniform_excitation_acceleration
from solver.sparse_pattern import SparsePattern
from solver.time_series import TimeSeriesInput, eval_time_series_input
from tag_types import ElementTypeTag, PatternTypeTag, GeomTransfTag
from std.pathlib import Path
from std.math import sqrt
from std.os import getenv
from strut_io import (
    CaseSourceInfo,
    make_output_dir,
    output_file_path,
)
from std.ffi import c_int, c_ssize_t, external_call
from std.sys._libc import close, dup, fclose, fdopen, FILE_ptr


comptime SessionBorrow[T: AnyType] = Pointer[T, ImmUntrackedOrigin]


struct SessionQuery(Movable):
    var operation: String
    var tag: Int
    var element_response: String
    var material_stress: Bool
    var section: Int
    var dynamic_rayleigh: Optional[RayleighInput]
    var dynamic_node_states: Optional[Dict[Int, List[Float64]]]

    def __init__(
        out self,
        var operation: String,
        tag: Int,
        var element_response: String,
        material_stress: Bool,
        section: Int,
    ):
        self.operation = operation^
        self.tag = tag
        self.element_response = element_response^
        self.material_stress = material_stress
        self.section = section
        self.dynamic_rayleigh = None
        self.dynamic_node_states = None


@fieldwise_init
struct RecorderSeed(Copyable, Movable):
    var times: Dict[String, Float64]

    def __init__(out self):
        self.times = {}


struct SessionCommand(Movable):
    var query: SessionQuery
    var truss_parameter_updates: List[ElementParameterUpdate]
    var nodal_mass: List[Float64]
    var node_states: Dict[Int, List[Float64]]
    var pipe_updates: Dict[Int, PipeElementData]
    var node_coordinates: Dict[Int, SIMD[DType.float64, 4]]
    var stage: Optional[StageInput]
    var recorder_seed: Optional[RecorderSeed]
    var recorders: Optional[CaseInput]
    var observation_tags: List[Int]
    var time: Optional[Float64]
    var steps: Int
    var resume: Bool
    var resume_integrator: Bool
    var refresh_static_reference: Bool
    var reset_algorithm_stats: Bool
    var reset_system: Bool
    var penalty_equal_dof: Optional[PenaltyEqualDof]

    @inline(.never)
    def __deinit__(deinit self):
        # Share field cleanup across command decoding and dispatch.
        pass

    def __init__(out self, var operation: String):
        self.query = SessionQuery(operation^, -1, "", False, 1)
        self.truss_parameter_updates = []
        self.nodal_mass = []
        self.node_states = {}
        self.pipe_updates = {}
        self.node_coordinates = {}
        self.stage = None
        self.recorder_seed = None
        self.recorders = None
        self.observation_tags = []
        self.time = None
        self.steps = 1
        self.resume = True
        self.resume_integrator = False
        self.refresh_static_reference = False
        self.reset_algorithm_stats = False
        self.reset_system = False
        self.penalty_equal_dof = None


struct SessionModes(Movable):
    var eigenvalues: List[Float64]
    var mode_shapes: List[List[Float64]]

    def __init__(out self):
        self.eigenvalues = []
        self.mode_shapes = []


struct SessionResponse(Movable):
    var error: String
    var status: Int
    var steps: Int
    var increment: Float64
    var iterations: Int
    var values: List[Float64]
    var node_dofs: Int
    var time: Optional[Float64]
    var recorder_seed: Optional[RecorderSeed]
    var reactions: Optional[Dict[Int, List[Float64]]]

    def __init__(
        out self,
        var error: String = "",
        status: Int = 0,
        steps: Int = 0,
        increment: Float64 = 0.0,
        iterations: Int = 0,
        var values: List[Float64] = [],
        node_dofs: Int = 0,
        var time: Optional[Float64] = None,
        var recorder_seed: Optional[RecorderSeed] = None,
        var reactions: Optional[Dict[Int, List[Float64]]] = None,
    ):
        self.error = error^
        self.status = status
        self.steps = steps
        self.increment = increment
        self.iterations = iterations
        self.values = values^
        self.node_dofs = node_dofs
        self.time = time^
        self.recorder_seed = recorder_seed^
        self.reactions = reactions^


comptime SessionContext = Pointer[UInt8, MutUntrackedOrigin]
comptime SessionReceive = def(SessionContext) thin raises -> SessionCommand
comptime SessionSend = def(SessionContext, var SessionResponse) thin raises


struct ParkedDriver(Movable):
    # The committed driver state a live session's caller reads while the driver
    # waits in `continue_steps`. The driver publishes it before its reply wakes
    # the caller and withdraws it before it handles a command that changes the
    # state, so the caller only reads it while the driver is idle.
    var progress: Pointer[SessionProgress, MutUntrackedOrigin]
    var time: Float64
    var pattern_scale: Float64
    var u: SessionBorrow[List[Float64]]
    var v: SessionBorrow[List[Float64]]
    var a: SessionBorrow[List[Float64]]
    var assembly_state: Pointer[AssemblyState, MutUntrackedOrigin]
    var frame3d: Pointer[Frame3dAssemblyScratch, MutUntrackedOrigin]
    var element_displacement: SessionBorrow[List[Float64]]

    def __init__(
        out self,
        mut progress: SessionProgress,
        time: Float64,
        pattern_scale: Float64,
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
        mut assembly_state: AssemblyState,
        mut frame3d: Frame3dAssemblyScratch,
        element_displacement: List[Float64],
    ):
        self.progress = Pointer(to=progress).unsafe_origin_cast[MutUntrackedOrigin]()
        self.time = time
        self.pattern_scale = pattern_scale
        self.u = Pointer(to=u).unsafe_origin_cast[ImmUntrackedOrigin]()
        self.v = Pointer(to=v).unsafe_origin_cast[ImmUntrackedOrigin]()
        self.a = Pointer(to=a).unsafe_origin_cast[ImmUntrackedOrigin]()
        self.assembly_state = Pointer(to=assembly_state).unsafe_origin_cast[MutUntrackedOrigin]()
        self.frame3d = Pointer(to=frame3d).unsafe_origin_cast[MutUntrackedOrigin]()
        self.element_displacement = Pointer(to=element_displacement).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()


comptime ParkedDriverRef = Pointer[ParkedDriver, MutUntrackedOrigin]
comptime SessionPark = def(SessionContext, Optional[ParkedDriverRef]) thin


def parked_query_supported(request: SessionQuery) -> Bool:
    # Queries that only read committed driver state.
    ref operation = request.operation
    return (
        operation == "node"
        or operation == "time"
        or operation == "testIter"
        or operation == "testNorm"
        or operation == "numIter"
        or operation == "numFact"
        or (
            operation == "element"
            and request.element_response
            in [
                "rock forceratioN",
                "rock forceratioT",
                "rock forceratioNmax",
                "rock forceratioTmax",
            ]
        )
    )


def _parked_node_index(parked: ParkedDriverRef, tag: Int, count: Int) -> Int:
    # The node's assembly index when the "node" query's response holds its
    # first `count` components in each field, or -1 when it does not.
    ref assembly = parked[].progress[].model[].assembly
    ref remap = assembly.id_to_index
    if tag < 0 or tag >= len(remap) or remap[tag] < 0:
        return -1
    var index = remap[tag]
    var width = 9 if index in assembly.joint3d_auxiliary else assembly.ndf
    return index if count <= width else -1


def _parked_node_component(
    parked: ParkedDriverRef, index: Int, field: Int, component: Int
) -> Float64:
    # The value the "node" query reports for `component` (from 1) of `field`
    # (0 displacement, 1 velocity, 2 acceleration).
    ref driver = parked[]
    var dof = driver.progress[].model[].assembly.node_response_dof(index, component)
    if field == 0:
        return driver.u[][dof]
    if field == 1:
        return driver.assembly_state[].remote_node_kinematics(dof, False, driver.v[][dof])
    return driver.assembly_state[].remote_node_kinematics(dof, True, driver.a[][dof])


def parked_node_scalar(
    parked: ParkedDriverRef, tag: Int, field: Int, dof: Int, mut value: Float64
) -> Bool:
    # One component of the "node" query without building its response. False
    # leaves the query to `answer_parked_query`, which reports any error.
    var index = _parked_node_index(parked, tag, dof)
    if index < 0 or dof < 1:
        return False
    value = _parked_node_component(parked, index, field, dof)
    return True


def parked_node_vector(
    parked: ParkedDriverRef, tag: Int, field: Int, count: Int, mut values: List[Float64]
) -> Bool:
    # The first `count` components of one "node" query field, as above.
    var index = _parked_node_index(parked, tag, count)
    if index < 0:
        return False
    values.clear()
    values.reserve(count)
    for component in range(1, count + 1):
        values.append(_parked_node_component(parked, index, field, component))
    return True


def answer_parked_query(
    parked: ParkedDriverRef, request: SessionQuery
) raises -> Optional[SessionResponse]:
    ref driver = parked[]
    if request.operation == "element":
        ref assembly = driver.progress[].model[].assembly
        ref indices = assembly.elem_id_to_index
        var tag = request.tag
        if tag < 0 or tag >= len(indices):
            return None
        var index = indices[tag]
        # Only the RockingBC ratio responses are eligible. Leave other
        # element queries and unknown tags to the worker.
        if index < 0 or not assembly.typed_elements[index].rocking_bc:
            return None
    return driver.progress[].query(
        request,
        driver.time,
        driver.pattern_scale,
        driver.u[],
        driver.v[],
        driver.a[],
        driver.assembly_state[],
        driver.frame3d[],
        driver.element_displacement[],
    )


@fieldwise_init
struct SessionCallbacks(Copyable, Movable):
    var context: SessionContext
    var receive: SessionReceive
    var send: SessionSend
    var park: SessionPark


struct SessionProtocol(Movable):
    var input: FILE_ptr
    var line: Optional[Pointer[UInt8, MutUntrackedOrigin]]
    var line_capacity: Int

    def __init__(out self, enabled: Bool) raises:
        self.input = None
        self.line = None
        self.line_capacity = 0
        if enabled:
            var mode = String("r")
            var fd = dup(0)
            if fd < 0:
                raise Error("cannot duplicate solver session stdin")
            self.input = fdopen(fd, mode.as_c_string_span())
            if not self.input:
                _ = close(fd)
                raise Error("cannot open solver session stdin")

    def __deinit__(deinit self):
        if self.input:
            _ = fclose(self.input)
        if self.line:
            # getline allocates through libc, so use libc's free.
            external_call["free", NoneType](self.line.unsafe_value())

    def _receive(mut self) -> Int:
        return external_call["getline", Int](
            Pointer(to=self.line), Pointer(to=self.line_capacity), self.input
        )

    def _line_text(self, size: Int) -> String:
        if size <= 0:
            return ""
        return String(
            StringSpan(unsafe_from_utf8=Span(unsafe_ptr=self.line.unsafe_value(), length=size))
        )

    def read_line(mut self) -> String:
        var size = self._receive()
        return self._line_text(size)

    def read_driver_command(mut self) -> Tuple[Bool, String]:
        var size = self._receive()
        if (
            size == 2
            and self.line.unsafe_value()[unsafe_offset=0] == UInt8(ord("r"))
            and self.line.unsafe_value()[unsafe_offset=1] == UInt8(ord("\n"))
        ):
            return (True, "")
        return (False, self._line_text(size))

    def decode(self, line: String) raises -> JsonDocument:
        if line == "":
            return parse_json_native('{"op":"close"}')
        return parse_json_native(line)

    def decode_command(
        self, line: String, source: CaseSourceInfo, time: Float64
    ) raises -> SessionCommand:
        var doc = self.decode(line)
        var root = doc.root_index
        var op = _json_get_string(doc, root, "op", "")
        var command = SessionCommand(op.copy())
        if op == "node":
            command.query.tag = _json_get_int(doc, root, "node", -1)
        elif op == "element":
            command.query.tag = _json_get_int(doc, root, "element", -1)
            command.query.element_response = _json_get_string(doc, root, "kind", "")
            command.query.material_stress = _json_get_bool(doc, root, "material_stress", False)
            command.query.section = _json_get_int(doc, root, "section", 1)
        if op == "repeat" or op == "loadConst":
            if doc.object_find(root, "time") >= 0:
                command.time = _json_get_float(doc, root, "time", time)
        if op == "repeat":
            command.steps = _json_get_int(doc, root, "steps", 1)
            command.resume = _json_get_bool(doc, root, "resume", True)
        if op == "analyze" or op == "eigen":
            var stage_index = doc.object_find(root, "stage")
            if stage_index >= 0:
                if doc.object_find(root, "recorders") >= 0:
                    command.recorders = parse_case_input_native_from_source(doc, source)
                command.stage = parse_stage_input_from_native(doc, stage_index, source)
                if op == "analyze":
                    command.reset_algorithm_stats = _json_get_bool(
                        doc, root, "reset_algorithm_stats", False
                    )
                    command.reset_system = _json_get_bool(doc, root, "reset_system", False)
                    command.resume_integrator = _json_get_bool(
                        doc, root, "resume_integrator", False
                    )
                    command.refresh_static_reference = _json_get_bool(
                        doc, root, "refresh_static_reference", False
                    )
        if op == "repeat" or command.stage:
            var nodes = doc.object_find(root, "nodes_to_observe")
            if nodes >= 0:
                for i in range(doc.node_len(nodes)):
                    command.observation_tags.append(Int(doc.node_number(doc.array_item(nodes, i))))
        return command^

    def reply(self, json: String) raises:
        var line = json + "\n"
        var bytes = line.as_bytes()
        self.write_reply(bytes.unsafe_ptr().unsafe_bitcast[UInt8](), len(bytes))

    def reply_binary(self, words: List[Float64]) raises:
        self.write_reply(words.unsafe_ptr().unsafe_bitcast[UInt8](), len(words) * 8)

    def write_reply(self, data: Pointer[UInt8, _], size: Int) raises:
        var offset = 0
        while offset < size:
            var written = Int(
                external_call["write", c_ssize_t](
                    c_int(1), data.unsafe_offset(offset), size - offset
                )
            )
            if written <= 0:
                raise Error("cannot write solver session reply")
            offset += written


struct SessionProgress(Movable):
    var enabled: Bool
    var recording_only: Bool
    var track_energy: Bool
    var protocol: SessionProtocol
    var callbacks: Optional[SessionCallbacks]
    var pending: Optional[SessionCommand]
    var source: CaseSourceInfo
    var modes: SessionModes
    var observed_nodes: List[Int]
    var binary_reply: Bool
    var reply_words: List[Float64]
    var test_history: ConvergenceHistory
    var analysis_trace_path: String
    var trace_has_test: Bool
    var algorithm_tag: Int
    var algorithm_iterations: Int
    var algorithm_factorizations: Int
    # ModifiedNewton keeps this latch even if OpenSees replaces the SOE.
    var modified_newton_tangent_formed: Bool
    var modified_newton_backend: Optional[LinearSolverBackend]
    # Each analyze builds a new backend. Its BandGeneral elimination starts
    # pivoted when the last one exchanged rows, as within one analyze. Either
    # start gives the same factors (`_try_factorize_band_general_pivoted`).
    var band_general_expect_pivot: Bool
    var algorithm_accelerated: Bool
    var algorithm_counts_iterations: Bool
    var transient_soe: Optional[SessionBorrow[TransientSparseMatrices]]
    var transient_soe_mass_scale: Float64
    var transient_soe_damping_scale: Float64
    var assembled_soe_pattern: SparsePattern
    var assembled_soe_values: List[Float64]
    var assembled_soe_rhs: List[Float64]
    var last_soe_solution: List[Float64]
    var planar_fiber_history: Dict[Int, Dict[Int, List[SIMD[DType.float64, 2]]]]
    var planar_fiber_displacements: Dict[Int, List[Float64]]
    var planar_fiber_load_factors: Dict[Int, Float64]
    var reset_planar_fiber_load_factors: Bool
    var equation_numbers: List[Int]
    var equation_count: Int
    var equation_constraints: Int
    var applied_rayleigh: RayleighInput
    var reaction_sample: List[Float64]
    var requested_steps: Int
    var command_start_step: Int
    var replied: Bool
    var has_driver_time: Bool
    var failed: Bool
    var failure_status: Int
    var steps: Int
    var time: Float64
    var increment: Float64
    var iterations: Int
    var displacement_increment: Optional[Float64]
    var displacement_iterations: Int
    var displacement_reference: List[Float64]
    var path_increment: Float64
    var min_unbal_state: Optional[MinUnbalDispNormState]
    var eq_path_step: List[Float64]
    var eq_path_predictor: List[Float64]
    var path_reference: List[Float64]

    # The staged dispatcher binds these borrows only for the duration of a
    # command. These fields are dereferenced only once bound. Model fields the drivers mutate are supplied by the caller.
    var model: SessionBorrow[AnalysisModel]
    var loads: SessionBorrow[StageLoads[ImmUntrackedOrigin]]
    var recorder_output_path: String

    def __init__(out self, enabled: Bool) raises:
        self.enabled = enabled
        self.recording_only = False
        self.track_energy = True
        self.protocol = SessionProtocol(enabled)
        self.callbacks = None
        self.pending = None
        self.source = CaseSourceInfo("", "")
        self.modes = SessionModes()
        self.observed_nodes = []
        self.binary_reply = False
        self.reply_words = []
        self.test_history = ConvergenceHistory()
        self.analysis_trace_path = getenv("STRUT_ANALYSIS_TRACE")
        self.trace_has_test = False
        self.algorithm_tag = AnalysisAlgorithmTag.Unknown
        self.algorithm_iterations = 0
        self.algorithm_factorizations = 0
        self.modified_newton_tangent_formed = False
        self.modified_newton_backend = None
        self.band_general_expect_pivot = False
        self.algorithm_accelerated = False
        self.algorithm_counts_iterations = False
        self.transient_soe = None
        self.transient_soe_mass_scale = 0.0
        self.transient_soe_damping_scale = 0.0
        self.assembled_soe_pattern = SparsePattern()
        self.assembled_soe_values = []
        self.assembled_soe_rhs = []
        self.last_soe_solution = []
        self.planar_fiber_history = {}
        self.planar_fiber_displacements = {}
        self.planar_fiber_load_factors = {}
        self.reset_planar_fiber_load_factors = True
        self.equation_numbers = []
        self.equation_count = -1
        self.equation_constraints = ConstraintHandlerTag.Plain
        self.applied_rayleigh = RayleighInput()
        self.reaction_sample = []
        self.requested_steps = 0
        self.command_start_step = 0
        self.replied = False
        self.has_driver_time = False
        self.failed = False
        self.failure_status = 0
        self.steps = 0
        self.time = 0.0
        self.increment = 0.0
        self.iterations = 0
        self.displacement_increment = None
        self.displacement_iterations = 0
        self.displacement_reference = []
        self.path_increment = 0.0
        self.min_unbal_state = None
        self.eq_path_step = []
        self.eq_path_predictor = []
        self.path_reference = []
        self.model = SessionBorrow[AnalysisModel].unsafe_dangling()
        self.loads = SessionBorrow[StageLoads[ImmUntrackedOrigin]].unsafe_dangling()
        self.recorder_output_path = ""

    def bind_transient_soe(
        mut self, mats: TransientSparseMatrices, mass_scale: Float64, damping_scale: Float64
    ):
        self.transient_soe = Pointer(to=mats).unsafe_origin_cast[ImmUntrackedOrigin]()
        self.transient_soe_mass_scale = mass_scale
        self.transient_soe_damping_scale = damping_scale

    def record_soe_solution(mut self, solution: List[Float64], count: Int):
        if self.enabled:
            self.last_soe_solution.resize(count, 0.0)
            for i in range(count):
                self.last_soe_solution[i] = solution[i]

    def number_equations(mut self, numbers: List[Int], count: Int, constraints: Int):
        if self.enabled:
            self.equation_numbers = numbers.copy()
            self.equation_count = count
            self.equation_constraints = constraints

    def restore_modified_newton_backend(mut self, mut backend: LinearSolverBackend):
        if self.modified_newton_backend:
            var previous = self.modified_newton_backend.take()
            if (
                previous.system_tag == backend.system_tag
                and previous.free_count == backend.free_count
            ):
                swap(backend, previous)

    def reset_algorithm_stats(mut self):
        self.algorithm_tag = AnalysisAlgorithmTag.Unknown
        self.algorithm_iterations = 0
        self.algorithm_factorizations = 0
        self.algorithm_accelerated = False
        self.algorithm_counts_iterations = False

    def begin_algorithm_step(mut self, tag: Int):
        if not self.enabled:
            return
        if tag != self.algorithm_tag:
            self.reset_algorithm_stats()
            self.algorithm_tag = tag
            self.algorithm_accelerated = tag in [
                AnalysisAlgorithmTag.KrylovNewton,
                AnalysisAlgorithmTag.PeriodicNewton,
                AnalysisAlgorithmTag.RaphsonNewton,
                AnalysisAlgorithmTag.SecantNewton,
            ]
            self.algorithm_counts_iterations = self.algorithm_accelerated or tag in [
                AnalysisAlgorithmTag.Newton,
                AnalysisAlgorithmTag.NewtonHallM,
                AnalysisAlgorithmTag.ModifiedNewton,
                AnalysisAlgorithmTag.ModifiedNewtonInitial,
                AnalysisAlgorithmTag.ModifiedNewtonHall,
                AnalysisAlgorithmTag.ModifiedNewtonSecant,
            ]
        if not self.algorithm_accelerated:
            self.algorithm_iterations = 0

    def note_algorithm_tangent(mut self, formed: Bool):
        if self.algorithm_accelerated and formed:
            self.algorithm_factorizations += 1

    def note_algorithm_update(mut self):
        if self.algorithm_counts_iterations:
            self.algorithm_iterations += 1

    def begin_test(
        mut self, tag: Int, limit: Int, track: Bool = False
    ) -> Optional[Pointer[ConvergenceHistory, MutUntrackedOrigin]]:
        if not self.enabled and not track:
            return None
        self.test_history.reset(tag, limit)
        self.trace_has_test = True
        return Pointer(to=self.test_history).unsafe_origin_cast[MutUntrackedOrigin]()

    @always_inline
    def trace_committed_step(mut self, step: Int, time: Float64, loads: StageLoads[_]):
        if self.analysis_trace_path != "" and self.enabled and not self.recording_only:
            self.write_committed_step(step, time, loads)

    def write_committed_step(mut self, step: Int, time: Float64, loads: StageLoads[_]):
        var iterations = self.test_history.iterations if self.trace_has_test else 0
        self.trace_has_test = False
        try:
            var row = (
                String(step - self.command_start_step)
                + "\t"
                + String(time)
                + "\t"
                + String(iterations)
                + "\t"
            )
            if iterations > 0:
                for i in range(len(self.test_history.norms)):
                    if i > 0:
                        row += ","
                    row += String(self.test_history.norms[i])
            row += "\t"
            ref model = loads.model[]
            for i in range(len(loads.excitations)):
                if i > 0:
                    row += ","
                ref excitation = loads.excitations[i]
                var accel = uniform_excitation_acceleration(
                    excitation,
                    time,
                    model.time_series,
                    model.time_series_values,
                    model.time_series_times,
                )
                row += String(excitation.direction) + ":" + String(accel)
            with open(self.analysis_trace_path, "a") as trace:
                trace.write(row + "\n")
        except:
            # A diagnostic destination must not change the analysis result.
            self.analysis_trace_path = ""

    def reset_static_integrator(mut self):
        self.displacement_increment = None
        self.displacement_iterations = 0
        self.displacement_reference.clear()
        self.reset_planar_fiber_load_factors = True
        self.path_increment = 0.0
        self.min_unbal_state = None
        self.eq_path_step.clear()
        self.eq_path_predictor.clear()
        self.path_reference.clear()

    def bind_loads(mut self, loads: StageLoads[ImmUntrackedOrigin]):
        # The owner lives in run_case_input across all queries and driver repeats.
        self.loads = Pointer(to=loads).unsafe_origin_cast[ImmUntrackedOrigin]()

    def read(mut self, time: Float64) raises -> SessionCommand:
        if self.pending:
            var command: Optional[SessionCommand] = None
            swap(command, self.pending)
            return command.take()
        if not self.callbacks:
            return self.protocol.decode_command(self.protocol.read_line(), self.source, time)
        return self.receive()

    def receive(self) raises -> SessionCommand:
        ref callbacks = self.callbacks.unsafe_value()
        return callbacks.receive(callbacks.context)

    def take_reactions(mut self) raises -> Optional[Dict[Int, List[Float64]]]:
        if not len(self.reaction_sample):
            return None
        var reactions = Dict[Int, List[Float64]]()
        ref assembly = self.model[].assembly
        for i in range(len(assembly.typed_nodes)):
            ref node = assembly.typed_nodes[i]
            var values = List[Float64](capacity=node.ndf)
            for dof in range(1, node.ndf + 1):
                values.append(self.reaction_sample[assembly.node_response_dof(i, dof)])
            reactions[node.id] = values^
        self.reaction_sample.clear()
        return reactions^

    def reply_recording(mut self, var seed: Optional[RecorderSeed] = None) raises:
        if self.callbacks:
            var reactions = self.take_reactions()
            ref callbacks = self.callbacks.unsafe_value()
            callbacks.send(
                callbacks.context, SessionResponse(recorder_seed=seed^, reactions=reactions^)
            )
        else:
            self.acknowledge()

    def acknowledge(self, opened: Bool = False, var error: String = "") raises:
        if self.callbacks:
            ref callbacks = self.callbacks.unsafe_value()
            callbacks.send(callbacks.context, SessionResponse(error=error^))
        elif error != "":
            self.protocol.reply('{"error":"' + error + '"}')
        elif opened:
            self.protocol.reply('{"status":0,"compact_repeat":true}')
        else:
            self.protocol.reply('{"status":0}')

    def begin_command(mut self, steps: Int, start_step: Int, binary_reply: Bool):
        self.assembled_soe_values.clear()
        self.assembled_soe_rhs.clear()
        self.requested_steps = steps
        self.command_start_step = start_step
        self.trace_has_test = False
        self.replied = False
        self.has_driver_time = False
        self.failed = False
        self.binary_reply = binary_reply

    def begin(mut self, tags: List[Int], steps: Int, start_step: Int = 0):
        self.begin_command(steps, start_step, False)
        self.observed_nodes.clear()
        ref ids = self.model[].assembly.id_to_index
        for tag in tags:
            var node = -1
            if tag >= 0 and tag < len(ids):
                node = ids[tag]
            self.observed_nodes.append(node)

    def fail(
        mut self,
        steps: Int,
        time: Float64,
        increment: Float64 = 0.0,
        iterations: Int = 0,
        status: Int = -3,
    ):
        self.failed = True
        self.failure_status = status
        self.has_driver_time = True
        self.steps = steps - self.command_start_step
        self.time = time
        self.increment = increment
        self.iterations = iterations

    def result_response(mut self, time: Float64) raises -> SessionResponse:
        var reactions = self.take_reactions()
        return SessionResponse(
            status=self.failure_status if self.failed else 0,
            reactions=reactions^,
            steps=self.steps if self.failed else self.requested_steps,
            time=self.time if self.failed else time,
            increment=self.increment if self.failed else 0.0,
            iterations=self.iterations if self.failed else 0,
        )

    def reply_result(
        mut self,
        time: Float64,
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
    ) raises:
        if self.callbacks:
            var response = self.result_response(time)
            ref callbacks = self.callbacks.unsafe_value()
            callbacks.send(callbacks.context, response^)
            return
        var ndf = self.model[].assembly.ndf
        if self.binary_reply:
            self.reply_words.resize(2 + len(self.observed_nodes) * 3 * ndf, 0.0)
            self.reply_words[0] = Float64(self.failure_status) if self.failed else 0.0
            self.reply_words[1] = time
            for i in range(len(self.observed_nodes)):
                var node = self.observed_nodes[i]
                if node < 0:
                    raise Error("compact repeat requires valid observed nodes")
                var source = node * ndf
                var target = 2 + i * 3 * ndf
                for j in range(ndf):
                    self.reply_words[target + j] = u[source + j]
                    self.reply_words[target + ndf + j] = v[source + j]
                    self.reply_words[target + 2 * ndf + j] = a[source + j]
            self.protocol.reply_binary(self.reply_words)
            return

        var observations = ""
        if len(self.observed_nodes) > 0:
            observations = ',"nodes":['
            for i in range(len(self.observed_nodes)):
                if i > 0:
                    observations += ","
                var node = self.observed_nodes[i]
                if node < 0:
                    observations += "null"
                else:
                    append_session_node(observations, node, ndf, u, v, a)
            observations += "]"
        self.protocol.reply(self.result(self.requested_steps, time, observations))

    def write_recorder_files(mut self, filenames: List[String], buffers: List[String]) raises:
        make_output_dir(self.recorder_output_path)
        var directory = Path(self.recorder_output_path)
        for i in range(len(filenames)):
            output_file_path(directory, filenames[i]).write_text(buffers[i])

    def continue_steps(
        mut self,
        completed_steps: Int,
        time: Float64,
        pattern_scale: Float64,
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
        mut assembly_state: AssemblyState,
        mut frame3d: Frame3dAssemblyScratch,
        recorder_files: List[String],
        recorder_buffers: List[String],
        envelope_files: List[String],
        envelope_min: List[List[Float64]],
        envelope_max: List[List[Float64]],
        envelope_abs: List[List[Float64]],
        can_continue: Bool = True,
        element_displacement: List[Float64] = [],
    ) raises -> Int:
        if not self.callbacks:
            self.reply_result(time, u, v, a)
            self.replied = True
            self.has_driver_time = True
            self.time = time
            while True:
                var compact, line = self.protocol.read_driver_command()
                if compact:
                    if not can_continue:
                        raise Error("compact repeat requires an active solver driver")
                    self.begin_command(1, completed_steps, True)
                    return 1
                var steps = self.serve_waiting_command(
                    self.protocol.decode_command(line, self.source, time),
                    completed_steps,
                    time,
                    pattern_scale,
                    u,
                    v,
                    a,
                    assembly_state,
                    frame3d,
                    recorder_files,
                    recorder_buffers,
                    envelope_files,
                    envelope_min,
                    envelope_max,
                    envelope_abs,
                    can_continue,
                    element_displacement,
                )
                if steps >= 0:
                    return steps
        var response = self.result_response(time)
        self.replied = True
        self.has_driver_time = True
        self.time = time
        # The caller may answer read-only queries from this state on its own
        # thread while the driver waits (see `ParkedDriver`). Publish it before
        # the reply wakes the caller, so a query sent right after `analyze`
        # always finds it, and withdraw it before returning to change the state.
        var parked = ParkedDriver(
            self,
            time,
            pattern_scale,
            u,
            v,
            a,
            assembly_state,
            frame3d,
            element_displacement,
        )
        var callbacks = self.callbacks.unsafe_value().copy()
        callbacks.park(
            callbacks.context, Pointer(to=parked).unsafe_origin_cast[MutUntrackedOrigin]()
        )
        try:
            callbacks.send(callbacks.context, response^)
            while True:
                var steps = self.serve_waiting_command(
                    callbacks.receive(callbacks.context),
                    completed_steps,
                    time,
                    pattern_scale,
                    u,
                    v,
                    a,
                    assembly_state,
                    frame3d,
                    recorder_files,
                    recorder_buffers,
                    envelope_files,
                    envelope_min,
                    envelope_max,
                    envelope_abs,
                    can_continue,
                    element_displacement,
                )
                if steps >= 0:
                    return steps
        finally:
            # Runs on every return and error, before the driver changes the state.
            callbacks.park(callbacks.context, None)
            # Keep the parked state alive until the caller can no longer read it.
            _ = parked^

    def serve_waiting_command(
        mut self,
        var command: SessionCommand,
        completed_steps: Int,
        time: Float64,
        pattern_scale: Float64,
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
        mut assembly_state: AssemblyState,
        mut frame3d: Frame3dAssemblyScratch,
        recorder_files: List[String],
        recorder_buffers: List[String],
        envelope_files: List[String],
        envelope_min: List[List[Float64]],
        envelope_max: List[List[Float64]],
        envelope_abs: List[List[Float64]],
        can_continue: Bool,
        element_displacement: List[Float64],
    ) raises -> Int:
        # Handles one command for a driver waiting in `continue_steps`. Returns
        # the steps to resume with, 0 to leave the command to the dispatcher, or
        # -1 to keep waiting.
        var op = command.query.operation
        if op == "flush_recorders":
            self.write_recorder_files(recorder_files, recorder_buffers)
            var directory = Path(self.recorder_output_path)
            for i in range(len(envelope_files)):
                var previous = String()
                for j in range(len(recorder_files)):
                    if recorder_files[j] == envelope_files[i]:
                        previous = recorder_buffers[j]
                        break
                output_file_path(directory, envelope_files[i]).write_text(
                    _merge_envelope_rows(
                        previous, envelope_min[i], envelope_max[i], envelope_abs[i]
                    )
                )
            self.acknowledge()
            return -1
        if (
            can_continue
            and op == "repeat"
            and command.time.or_else(time) == time
            and command.resume
        ):
            var steps = command.steps
            if steps > 0:
                if command.reset_algorithm_stats:
                    self.reset_algorithm_stats()
                self.begin(command.observation_tags, steps, completed_steps)
                return steps
        if self.answer_query(
            command.query,
            time,
            pattern_scale,
            u,
            v,
            a,
            assembly_state,
            frame3d,
            element_displacement,
        ):
            return -1
        self.pending = command^
        return 0

    def answer_query(
        self,
        request: SessionQuery,
        replay_time: Float64,
        committed_pattern_scale: Float64,
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
        mut assembly_state: AssemblyState,
        mut frame3d: Frame3dAssemblyScratch,
        element_displacement: List[Float64] = [],
    ) raises -> Bool:
        # Worker-side queries may assemble elements using the same result
        # buffers. A plain repeat resumes the driver without calling here.
        frame3d.predictor_displacement.clear()
        var response = self.query(
            request,
            replay_time,
            committed_pattern_scale,
            u,
            v,
            a,
            assembly_state,
            frame3d,
            element_displacement,
        )
        if not response:
            return False
        if self.callbacks:
            ref callbacks = self.callbacks.unsafe_value()
            callbacks.send(callbacks.context, response.take())
            return True
        ref result = response.unsafe_value()
        if result.error != "":
            self.protocol.reply('{"error":"' + result.error + '"}')
        elif result.time:
            self.protocol.reply('{"time":' + String(result.time.unsafe_value()) + "}")
        else:
            var reply = '{"values":'
            if result.node_dofs > 0:
                reply += "["
                for field in range(3):
                    if field > 0:
                        reply += ","
                    append_session_values(
                        reply, result.values, field * result.node_dofs, result.node_dofs
                    )
                reply += "]"
            else:
                append_session_values(reply, result.values, 0, len(result.values))
            self.protocol.reply(reply + "}")
        return True

    def query(
        self,
        request: SessionQuery,
        replay_time: Float64,
        committed_pattern_scale: Float64,
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
        mut assembly_state: AssemblyState,
        mut frame3d: Frame3dAssemblyScratch,
        element_displacement: List[Float64] = [],
    ) raises -> Optional[SessionResponse]:
        ref uniaxial_states = assembly_state.uniaxial_states
        ref force_basic_q = assembly_state.force_basic_q
        ref fiber_section_defs = assembly_state.fiber_section_defs
        ref fiber_section3d_defs = assembly_state.fiber_section3d_defs
        ref shell_cache = assembly_state.shell_cache
        var op = request.operation
        if op == "time":
            return SessionResponse(time=replay_time)
        ref model = self.model[]
        if op == "systemSize":
            return SessionResponse(values=[Float64(max(0, self.equation_count))])
        if op == "numIter":
            return SessionResponse(values=[Float64(self.algorithm_iterations)])
        if op == "numFact":
            return SessionResponse(values=[Float64(self.algorithm_factorizations)])
        if op == "testIter":
            return SessionResponse(values=[Float64(self.test_history.iterations)])
        if op == "testNorm":
            return SessionResponse(values=self.test_history.norms.copy())
        if op in ["nodeDOFs", "findNodeWithID"]:
            var find = op == "findNodeWithID"
            if self.equation_count < 0:
                if find:
                    return SessionResponse()
                return SessionResponse(error="nodeDOFs DOF group null")
            var nodes: List[Int] = []
            if find:
                for node in range(len(model.assembly.typed_nodes)):
                    nodes.append(node)
            else:
                var tag = request.tag
                ref remap = model.assembly.id_to_index
                if tag < 0 or tag >= len(remap) or remap[tag] < 0:
                    return SessionResponse(error="unknown node")
                nodes.append(remap[tag])
            var result: List[Float64] = []
            for node in nodes:
                var equations: List[Float64] = []
                var retained: List[Int] = []
                var ndf = model.assembly.typed_nodes[node].ndf
                var transformed = self.equation_constraints == ConstraintHandlerTag.Transformation
                for i in range(ndf):
                    var dof = model.assembly.node_response_dof(node, i + 1)
                    var equation = self.equation_numbers[dof]
                    if equation < 0 and model.mpc_slave_dof[dof]:
                        var start = model.mpc_row_offsets[dof]
                        var stop = model.mpc_row_offsets[dof + 1]
                        if transformed:
                            for j in range(start, stop):
                                var master = model.mpc_dof_pool[j]
                                if master not in retained:
                                    retained.append(master)
                            continue
                        if start < stop:
                            equation = self.equation_numbers[model.mpc_dof_pool[start]]
                    equations.append(Float64(equation))
                for dof in retained:
                    equations.append(Float64(self.equation_numbers[dof]))
                equations.resize(ndf, -1.0)
                if not find:
                    return SessionResponse(values=equations^)
                if Float64(request.tag) in equations:
                    result.append(Float64(model.assembly.typed_nodes[node].id))
            return SessionResponse(values=result^)
        if op == "sensPlanarFiberLambda":
            return SessionResponse(values=[self.planar_fiber_load_factors.get(request.tag, 0.0)])
        if op == "sensPlanarFiberNodeDisp":
            var node_index = model.assembly.id_to_index[request.tag]
            var dof = node_index * model.assembly.ndf + request.section - 1
            var parameter = Int(request.element_response)
            if parameter not in self.planar_fiber_displacements:
                return SessionResponse()
            return SessionResponse(values=[self.planar_fiber_displacements[parameter][dof]])
        if op == "sensNodeDisp":
            var node_index = model.assembly.id_to_index[request.tag]
            var dof = node_index * model.assembly.ndf + request.section - 1
            var values = elastic_element_displacement_sensitivity(
                model, assembly_state, u, request.element_response
            )
            return SessionResponse(values=[values[dof]])
        if op == "sensSectionForce":
            var index = model.assembly.elem_id_to_index[request.tag]
            ref element = model.assembly.typed_elements[index]
            ref section = model.assembly.typed_sections_by_id[element.section]
            var (strain, curvature) = elastic_planar_section_deformation(
                model, index, request.section, u
            )
            var axial = 0.0
            var moment = 0.0
            for target in request.element_response.split("\n"):
                if target.byte_length() == 0:
                    continue
                var fields = target.split(" ")
                if Int(fields[0]) != request.tag:
                    continue
                if fields[1] == "beam.E":
                    axial += section.A * strain
                    moment += section.I * curvature
                elif fields[1] == "beam.A":
                    axial += section.E * strain
                elif fields[1] == "beam.I":
                    moment += section.E * curvature
            if request.material_stress:
                var derivative = elastic_element_displacement_sensitivity(
                    model, assembly_state, u, request.element_response
                )
                var (strain_derivative, curvature_derivative) = elastic_planar_section_deformation(
                    model, index, request.section, derivative
                )
                axial += section.E * section.A * strain_derivative
                moment += section.E * section.I * curvature_derivative
            return SessionResponse(values=[axial, moment])
        if op == "modalProperties":
            return SessionResponse(
                values=modal_factor_data(
                    model,
                    assembly_state,
                    request.tag,
                    self.modes.eigenvalues,
                    self.modes.mode_shapes,
                    request.material_stress,
                )
            )
        if op == "nodeEigenvector":
            var tag = request.tag
            if (
                tag < 0
                or tag >= len(model.assembly.id_to_index)
                or model.assembly.id_to_index[tag] < 0
            ):
                return SessionResponse(error="unknown node")
            if request.section < 1 or request.section > len(self.modes.mode_shapes):
                return SessionResponse(error="unknown eigenmode")
            ref mode = self.modes.mode_shapes[request.section - 1]
            var start = model.assembly.id_to_index[tag] * model.assembly.ndf
            var values: List[Float64] = []
            for i in range(model.assembly.ndf):
                values.append(mode[start + i])
            return SessionResponse(values=values^)
        if op == "node":
            var node = request.tag
            if (
                node < 0
                or node >= len(model.assembly.id_to_index)
                or model.assembly.id_to_index[node] < 0
            ):
                return SessionResponse(error="unknown node")
            var index = model.assembly.id_to_index[node]
            var width = 9 if index in model.assembly.joint3d_auxiliary else model.assembly.ndf
            var values: List[Float64] = []
            for component in range(width):
                values.append(u[model.assembly.node_response_dof(index, component + 1)])
            for component in range(width):
                var dof = model.assembly.node_response_dof(index, component + 1)
                values.append(assembly_state.remote_node_kinematics(dof, False, v[dof]))
            for component in range(width):
                var dof = model.assembly.node_response_dof(index, component + 1)
                values.append(assembly_state.remote_node_kinematics(dof, True, a[dof]))
            return SessionResponse(values=values^, node_dofs=width)
        if op == "element":
            var tag = request.tag
            if (
                tag < 0
                or tag >= len(model.assembly.elem_id_to_index)
                or model.assembly.elem_id_to_index[tag] < 0
            ):
                return SessionResponse(error="unknown element")
            var elem_index = model.assembly.elem_id_to_index[tag]
            var kind = request.element_response
            if kind in ["element_force", "element_local_force", "element_loaded_local_force"]:
                var source = model.assembly.response_source(elem_index)
                if source != elem_index:
                    elem_index = source
                    kind = "element_force"
            ref elem = model.assembly.typed_elements[elem_index]
            if kind.startswith("fiber_section_location "):
                var coordinate = atof(StringSpan(kind[byte=23:]))
                var point = beam_section_at_location(
                    elem,
                    model.assembly.typed_sections_by_id[elem.section],
                    beam_length(elem, model.assembly.typed_nodes),
                    coordinate,
                )
                return SessionResponse(values=[Float64(point)])
            if kind.startswith("inertia truss "):
                return SessionResponse(
                    values=inertia_truss_values(
                        elem,
                        model.assembly.typed_nodes,
                        model.assembly.elem_dof_offsets[elem_index],
                        model.assembly.elem_dof_pool,
                        a,
                        String(kind[byte=14:]),
                    )
                )
            if kind.startswith("zeroLengthND "):
                return SessionResponse(
                    values=shell_cache.continuum.record_response(
                        elem_index,
                        kind,
                        request.section,
                        "",
                        u,
                    )
                )
            if kind.startswith("twoNodeLink "):
                return SessionResponse(
                    values=two_node_link_kinematic_values(
                        model.assembly,
                        assembly_state,
                        elem_index,
                        u,
                        v,
                        kind,
                    )
                )
            if kind.startswith("zeroLengthSection "):
                return SessionResponse(
                    values=zero_length_section_values(
                        model.assembly,
                        assembly_state,
                        elem_index,
                        String(kind[byte=18:]),
                        u,
                    )
                )
            if kind.startswith("truss section "):
                return SessionResponse(
                    values=truss_section_values(
                        model.assembly,
                        assembly_state,
                        elem_index,
                        String(kind[byte=14:]),
                        u,
                        v,
                    )
                )
            if elem.type in [
                "zeroLengthContact2D",
                "zeroLengthContact3D",
                "zeroLengthContactNTS2D",
                "zeroLengthInterface2D",
                "zeroLengthImpact3D",
            ] and kind.startswith("contact "):
                return SessionResponse(
                    values=zero_length_contact_values(
                        model, assembly_state, elem_index, u, v, self.applied_rayleigh, kind
                    )
                )
            if elem.type == "zeroLengthContactASDimplex" and kind.startswith("ASD contact "):
                var response = String(kind[byte=12:])
                var values = shell_cache.asd_contact_response(elem_index, response)
                # The element query returns the dimension-sized vector; the recorder
                # retains the three slots allocated by setResponse.
                if response == "localForceImplex" and model.assembly.ndm == 2:
                    values.resize(2, 0.0)
                return SessionResponse(values=values^)
            if kind in ["fTruss damping", "fTruss inertia"]:
                return SessionResponse(
                    values=feap_truss_damping_response(
                        model, elem_index, v, self.applied_rayleigh, kind == "fTruss inertia"
                    )
                )
            if kind == "zeroLength rayleigh":
                return SessionResponse(
                    values=zero_length_rayleigh_response(
                        model, assembly_state, elem_index, u, v, self.applied_rayleigh
                    )
                )
            if kind.startswith("zeroLength metadata "):
                return SessionResponse(
                    values=zero_length_metadata_response(
                        elem,
                        model.assembly.typed_nodes,
                        model.assembly.material_tags,
                        String(kind[byte=20:]),
                    )
                )
            if kind in ["zeroLength basic damping", "zeroLength global damping"]:
                return SessionResponse(
                    values=zero_length_frequency_damping_response(
                        model, assembly_state, elem_index, kind == "zeroLength basic damping"
                    )
                )
            if kind.startswith("beamGeometry "):
                return SessionResponse(
                    values=beam_geometry_values(
                        elem,
                        model.assembly.typed_nodes,
                        model.assembly.typed_sections_by_id,
                        u,
                        kind,
                    )
                )
            if kind == "beamSpatialDeformation":
                return SessionResponse(
                    values=beam_spatial_deformation(
                        elem_index, elem, model.assembly.typed_nodes, u, frame3d.main
                    )
                )
            if kind.startswith("beamLocal ") and kind not in [
                "beamLocal tangentDrift",
                "beamLocal plasticDeformation",
                "beamLocal basicStiffness",
                "beamLocal energy",
            ]:
                var local = self.query(
                    SessionQuery("element", tag, "element_loaded_local_force", False, 0),
                    replay_time,
                    committed_pattern_scale,
                    u,
                    v,
                    a,
                    assembly_state,
                    frame3d,
                )
                if local:
                    return SessionResponse(
                        values=beam_local_values(
                            local.value().values, elem, model.assembly.typed_nodes, kind
                        )
                    )
                return SessionResponse()
            if kind.startswith("beamDynamic "):
                var values = List[Float64](length=elem.dof_count, fill=0.0)
                if kind == "beamDynamic total":
                    var force = self.query(
                        SessionQuery("element", tag, "element_force", False, 0),
                        replay_time,
                        committed_pattern_scale,
                        u,
                        v,
                        a,
                        assembly_state,
                        frame3d,
                    )
                    if force:
                        values = force.value().values.copy()
                dynamic_element_force(
                    model,
                    assembly_state,
                    elem_index,
                    values,
                    u,
                    v,
                    v,
                    a,
                    self.applied_rayleigh,
                    [],
                    replay_time,
                    beam_response=kind,
                )
                return SessionResponse(values=values^)
            var dynamic_force = kind == "element_dynamic_force"
            if dynamic_force and not dynamic_force_supported(elem, model):
                return SessionResponse(error="eleDynamicalForce unsupported for " + elem.type)
            if kind.startswith("cbdi_point ") or kind in [
                "section_point_global",
                "section_point_local",
            ]:
                if elem.section < 0 or elem.section >= len(model.assembly.typed_sections_by_id):
                    return SessionResponse()
                ref section = model.assembly.typed_sections_by_id[elem.section]
                var arbitrary = kind.startswith("cbdi_point ")
                if not beam_has_point_displacement(elem, section, arbitrary):
                    return SessionResponse()
                var poi = request.section - 1
                if not arbitrary and (poi < 0 or poi >= elem.num_int_pts):
                    return SessionResponse(error="sectionDisplacement section index out of range")
                var xi = atof(StringSpan(kind[byte=11:])) if arbitrary else 0.0
                if arbitrary and not (0.0 <= xi <= 1.0):
                    return SessionResponse(
                        error="cbdiDisplacement position must be between zero and one"
                    )
                if elem.geom_tag == GeomTransfTag.Corotational:
                    return SessionResponse(values=[0.0, 0.0, 0.0])
                ref first_node = model.assembly.typed_nodes[elem.node_index_1]
                ref last_node = model.assembly.typed_nodes[elem.node_index_2]
                var length = sqrt(
                    (last_node.x - first_node.x) ** 2
                    + (last_node.y - first_node.y) ** 2
                    + (last_node.z - first_node.z) ** 2
                )
                var stations = displacement_stations(elem, section, length)
                if not arbitrary:
                    xi = stations[poi]
                var spatial = elem.type_tag == ElementTypeTag.ForceBeamColumn3d
                var ndm = 3 if spatial else 2
                var node_i: List[Float64] = []
                var node_j: List[Float64] = []
                for i in range(ndm):
                    node_i.append(u[model.assembly.node_response_dof(elem.node_index_1, i + 1)])
                    node_j.append(u[model.assembly.node_response_dof(elem.node_index_2, i + 1)])
                var curvature_z: List[Float64] = []
                var curvature_y: List[Float64] = []
                var y_index = 2
                if (
                    spatial
                    and not section.nd_fiber
                    and section.base_section < 0
                    and (section.shear_rigidity_y != 0.0 or section.shear_rigidity_z != 0.0)
                ):
                    y_index = 3
                for i in range(len(stations)):
                    var response = self.query(
                        SessionQuery("element", tag, "section_curvature_deformation", False, i + 1),
                        replay_time,
                        committed_pattern_scale,
                        u,
                        v,
                        a,
                        assembly_state,
                        frame3d,
                    )
                    if not response:
                        return SessionResponse(error="section curvature missing")
                    ref deformation = response.value().values
                    if len(deformation) < 2 or (spatial and len(deformation) <= y_index):
                        return SessionResponse(error="section curvature missing")
                    curvature_z.append(deformation[1])
                    curvature_y.append(deformation[y_index] if spatial else 0.0)
                return SessionResponse(
                    values=beam_curvature_displacement(
                        elem,
                        first_node,
                        last_node,
                        node_i,
                        node_j,
                        stations,
                        curvature_z,
                        curvature_y,
                        xi,
                        kind == "section_point_local" and not elem.cbdi.enabled(),
                    )
                )
            if kind.startswith("remote "):
                return SessionResponse(
                    values=assembly_state.remote_response(
                        elem_index, elem, String(kind[byte=7:]), u
                    )
                )
            var material_stress = request.material_stress
            if kind == "frame_basic_stiffness" and elem.type in ["truss", "zeroLength"]:
                var offset = model.assembly.elem_uniaxial_offsets[elem_index]
                var count = model.assembly.elem_uniaxial_counts[elem_index]
                var stiffness = List[Float64](length=count * count, fill=0.0)
                for i in range(count):
                    var state_id = model.assembly.elem_uniaxial_state_ids[offset + i]
                    stiffness[i * (count + 1)] = uniaxial_states[state_id].tangent_c
                if elem.type == "truss" and count == 1:
                    stiffness[0] *= elem.area / beam_length(elem, model.assembly.typed_nodes)
                return SessionResponse(values=stiffness^)
            if kind in [
                "frame_basic_stiffness",
                "section_stiffness",
                "section_flexibility",
                "section_codes",
            ]:
                if elem.section < 0 or elem.section >= len(model.assembly.typed_sections_by_id):
                    return SessionResponse()
                ref sec = model.assembly.typed_sections_by_id[elem.section]
                var section_codes = beam_section_index(elem, sec, request.section)
                var offset = model.assembly.elem_uniaxial_offsets[elem_index]
                if kind == "section_codes":
                    var codes: List[Float64] = []
                    for code in section_codes:
                        codes.append(Float64(code))
                    return SessionResponse(values=codes^)
                var point = request.section - 1
                if kind == "frame_basic_stiffness":
                    var length = beam_length(elem, model.assembly.typed_nodes)
                    if sec.type in ["ElasticSection2d", "ElasticSection3d"]:
                        return SessionResponse(
                            values=uniform_elastic_beam_matrix(elem, sec, length)
                        )
                    if sec.type == "FiberSection2d" and sec.nd_fiber:
                        ref definition = fiber_section_defs[
                            model.assembly.fiber_section_index_by_id[elem.section]
                        ].nd_section.value()
                        if len(definition.resultant_materials):
                            return SessionResponse(
                                values=planar_aggregator_basic_stiffness(
                                    elem, definition, offset, length
                                )
                            )
                    if len(section_codes) == 0 or sec.nd_fiber or sec.cbdi.enabled():
                        return SessionResponse()
                    var stored = stored_force_beam_stiffness(
                        elem,
                        sec,
                        length,
                        model.assembly.force_basic_offsets[elem_index],
                        model.assembly.force_basic_counts[elem_index],
                        force_basic_q,
                    )
                    if len(stored):
                        return SessionResponse(values=stored^)
                    if elem.type not in [
                        "forceBeamColumn2d",
                        "forceBeamColumn3d",
                        "dispBeamColumn2d",
                        "dispBeamColumn3d",
                    ]:
                        return SessionResponse()
                    var points: List[SectionMatrix] = []
                    for ip in range(elem.num_int_pts):
                        var result = self.query(
                            SessionQuery("element", tag, "section_stiffness", False, ip + 1),
                            replay_time,
                            committed_pattern_scale,
                            u,
                            v,
                            a,
                            assembly_state,
                            frame3d,
                        )
                        var order = len(section_codes)
                        if not result or len(result.value().values) != order * order:
                            return SessionResponse()
                        points.append(pack_beam_matrix(result.value().values, order))
                    return SessionResponse(
                        values=integrate_beam_tangents(
                            elem,
                            section_codes,
                            points,
                            length,
                            sec.type == "FiberSection3d",
                            elem.type in ["forceBeamColumn2d", "forceBeamColumn3d"],
                        )
                    )
                if len(section_codes) == 0:
                    return SessionResponse()
                var tangent = SectionMatrix(fill=0.0)
                if sec.type in ["ElasticSection2d", "ElasticSection3d"]:
                    tangent = elastic_section_tangent(sec, section_codes)
                elif sec.nd_fiber:
                    if sec.type == "FiberSection2d":
                        ref section = fiber_section_defs[
                            model.assembly.fiber_section_index_by_id[elem.section]
                        ].nd_section.value()
                        tangent = section.responses[
                            offset // section.stride() + point
                        ].tangent.copy()
                    else:
                        ref section = fiber_section3d_defs[
                            model.assembly.fiber_section3d_index_by_id[elem.section]
                        ].nd_section.value()
                        tangent = section.responses[
                            offset // section.stride() + point
                        ].tangent.copy()
                else:
                    var result = self.query(
                        SessionQuery("element", tag, "section_deformation", False, request.section),
                        replay_time,
                        committed_pattern_scale,
                        u,
                        v,
                        a,
                        assembly_state,
                        frame3d,
                    )
                    if not result or len(result.value().values) < 2:
                        return SessionResponse()
                    ref deformation = result.value().values
                    if sec.type == "FiberSection2d":
                        ref section = fiber_section_defs[
                            model.assembly.fiber_section_index_by_id[elem.section]
                        ]
                        var point_offset = offset + point * section.fiber_count
                        var entry = planar_fiber_section_tangent(
                            section,
                            model.assembly.fiber_section_cells,
                            point_offset,
                            deformation,
                            model.assembly.uniaxial_defs,
                        ) if elem.type_tag == ElementTypeTag.ForceBeamColumn2d else (
                            fiber_section2d_set_trial_from_offset(
                                section,
                                uniaxial_states,
                                point_offset,
                                section.fiber_count,
                                deformation[0],
                                deformation[1],
                            )
                        )
                        tangent[0] = entry.k11
                        tangent[1] = entry.k12
                        tangent[6] = entry.k12
                        tangent[7] = entry.k22
                    elif len(deformation) == 4:
                        ref section = fiber_section3d_defs[
                            model.assembly.fiber_section3d_index_by_id[elem.section]
                        ]
                        if elem.type_tag == ElementTypeTag.ForceBeamColumn3d:
                            var instance = (
                                offset - section.runtime_state_offset_base
                            ) // section.fiber_count + point
                            tangent = spatial_fiber_section_tangent(
                                section,
                                model.assembly.fiber_section3d_cells,
                                model.assembly.uniaxial_defs,
                                instance,
                                deformation,
                                sec.G * sec.J,
                            )
                        else:
                            var entry = fiber_section3d_set_trial_from_offset(
                                section,
                                uniaxial_states,
                                offset + point * section.fiber_count,
                                section.fiber_count,
                                deformation[0],
                                deformation[2],
                                deformation[1],
                            )
                            tangent[0] = entry.k11
                            tangent[1] = entry.k13
                            tangent[2] = entry.k12
                            tangent[6] = entry.k13
                            tangent[7] = entry.k33
                            tangent[8] = entry.k23
                            tangent[12] = entry.k12
                            tangent[13] = entry.k23
                            tangent[14] = entry.k22
                            tangent[21] = sec.G * sec.J
                    else:
                        return SessionResponse()
                return SessionResponse(
                    values=section_matrix_values(
                        tangent,
                        len(section_codes),
                        kind == "section_flexibility",
                    )
                )
            if kind == "element_basic_force" and elem.type == "elasticBeamColumn2d":
                var active_loads = self.loads[].elements_at(replay_time, committed_pattern_scale)
                return SessionResponse(
                    values=_elastic_beam2d_basic_force_for_recorder(
                        elem_index,
                        elem,
                        model.assembly.typed_nodes,
                        model.assembly.typed_sections_by_id,
                        model.assembly.ndf,
                        u,
                        active_loads.element_loads,
                        active_loads.elem_load_offsets,
                        active_loads.elem_load_pool,
                    )
                )
            if kind == "element_basic_force" and elem.type == "dispBeamColumn2d":
                var response = self.query(
                    SessionQuery("element", tag, "element_local_force", False, 0),
                    replay_time,
                    committed_pattern_scale,
                    u,
                    v,
                    a,
                    assembly_state,
                    frame3d,
                )
                if response and len(response.value().values) == 6:
                    ref local = response.value().values
                    return SessionResponse(values=[local[3], local[2], local[5]])
                return SessionResponse()
            if kind == "frame_basic_force" or (
                kind == "element_basic_force"
                and elem.type == "forceBeamColumn2d"
                and not elem.axial_equilibrium
            ):
                ref sec = model.assembly.typed_sections_by_id[elem.section]
                if sec.type == "ElasticSection2d":
                    var active_loads = self.loads[].elements_at(
                        replay_time, committed_pattern_scale
                    )
                    if force_beam_column2d_uses_elastic_matrix(
                        elem_index, elem, sec, active_loads.elem_load_offsets
                    ):
                        var local = _force_beam_column2d_element_force_global(
                            elem_index,
                            elem,
                            model.assembly.typed_nodes,
                            model.assembly.typed_sections_by_id,
                            model.assembly.ndf,
                            u,
                            model.assembly.force_basic_offsets,
                            model.assembly.force_basic_counts,
                            force_basic_q,
                            active_loads.element_loads,
                            active_loads.elem_load_offsets,
                            active_loads.elem_load_pool,
                            1.0,
                            local_elastic_force=True,
                        )
                        return SessionResponse(values=[local[3], local[2], local[5]])
                var offset = model.assembly.force_basic_offsets[elem_index]
                var values: List[Float64] = []
                for i in range(3):
                    values.append(assembly_state.force_basic_q[offset + i])
                return SessionResponse(values=values^)
            var sec_no = request.section
            if elem.rocking and kind == "rocking deformation":
                return SessionResponse(
                    values=shell_cache.continuum.record_response(
                        elem_index, "basicDeformation", 0, "", u
                    )
                )
            if elem.rocking_bc and kind.startswith("rock "):
                return SessionResponse(
                    values=shell_cache.continuum.record_response(
                        elem_index,
                        String(kind[byte=5:]),
                        0,
                        "",
                        u,
                    )
                )
            if elem.beam_gt and kind.startswith("beamGT "):
                return SessionResponse(
                    values=shell_cache.continuum.record_response(
                        elem_index,
                        String(kind[byte=7:]),
                        0,
                        "",
                        u,
                    )
                )
            if elem.wheel_rail and kind.startswith("wheel "):
                return SessionResponse(
                    values=shell_cache.continuum.record_response(
                        elem_index,
                        String(kind[byte=6:]),
                        0,
                        "",
                        u,
                    )
                )
            if elem.type == "Inno3DPnPJoint" and kind.startswith("inno "):
                var response = String(kind[byte=5:])
                var material = ""
                if response.startswith("spring "):
                    material = String(response[byte=7:])
                    response = "spring"
                return SessionResponse(
                    values=shell_cache.continuum.record_response(
                        elem_index,
                        response,
                        sec_no,
                        material,
                        u,
                    )
                )
            if elem.type == "Joint3D":
                var response = "global" if kind == "element_force" else String(kind[byte=8:])
                return SessionResponse(
                    values=shell_cache.continuum.record_response(elem_index, response, 0, "", u)
                )
            if elem.tfp and kind.startswith("tfp "):
                var offset = model.assembly.elem_uniaxial_offsets[elem_index]
                var id = model.assembly.elem_uniaxial_state_ids[offset]
                return SessionResponse(
                    values=tfp_response(
                        uniaxial_states[id].bearing_history[0].tfp[0], kind == "tfp vp"
                    )
                )

            if elem.triple_pendulum.sliding and kind.startswith("tfpx "):
                var id = model.assembly.elem_uniaxial_state_ids[
                    model.assembly.elem_uniaxial_offsets[elem_index]
                ]
                return SessionResponse(
                    values=uniaxial_states[id]
                    .bearing_history[0]
                    .triple[0]
                    .thermal[0]
                    .response(String(kind[byte=5:]))
                )
            if elem.fp_ptv and kind.startswith("ptv "):
                var id = model.assembly.elem_uniaxial_state_ids[
                    model.assembly.elem_uniaxial_offsets[elem_index]
                ]
                return SessionResponse(
                    values=fp_ptv_response(
                        uniaxial_states[id].bearing_history[0].ptv[0], String(kind[byte=4:])
                    )
                )

            if elem.type_tag == ElementTypeTag.QuadBeamEmbedContact and (
                kind == "element_force" or kind.startswith("quad_beam_embed ")
            ):
                ref contact = shell_cache.quad_beam_contacts[
                    shell_cache.quad_beam_contact_index[elem_index]
                ]
                return SessionResponse(
                    values=contact.response(
                        String(kind[byte=16:]) if kind.startswith("quad_beam_embed ") else "global"
                    )
                )

            if elem.gnl_beam and kind == "element_force":
                var id = model.assembly.elem_uniaxial_state_ids[
                    model.assembly.elem_uniaxial_offsets[elem_index]
                ]
                return SessionResponse(
                    values=updated_lagrangian_beam_force(
                        elem,
                        model.assembly.typed_nodes,
                        u,
                        uniaxial_states[id],
                    )
                )
            if elem.masonry_panel and kind.startswith("masonry material "):
                if sec_no < 1 or sec_no > 6:
                    return SessionResponse()
                var offset = model.assembly.elem_uniaxial_offsets[elem_index]
                var state_id = model.assembly.elem_uniaxial_state_ids[offset + sec_no - 1]
                return SessionResponse(
                    values=masonry_material_response(
                        String(kind[byte=17:]), uniaxial_states[state_id]
                    )
                )
            if elem.masonry_panel and (kind.startswith("masonry ") or kind == "element_force"):
                var response = String(kind[byte=8:]) if kind.startswith("masonry ") else "global"
                return SessionResponse(
                    values=elem.masonry_panel.value().record(
                        response,
                        model.assembly.elem_uniaxial_offsets[elem_index],
                        model.assembly.elem_uniaxial_state_ids,
                        uniaxial_states,
                    )
                )
            if elem.lehigh_joint and (kind.startswith("lehigh ") or kind == "element_force"):
                var response = String(kind[byte=7:]) if kind.startswith(
                    "lehigh "
                ) else "globalForces"
                return SessionResponse(
                    values=elem.lehigh_joint.value().record(
                        response,
                        model.assembly.elem_uniaxial_offsets[elem_index],
                        model.assembly.elem_uniaxial_state_ids,
                        uniaxial_states,
                    )
                )
            if elem.component_stiffness and kind in [
                "hingeDefoAndForce",
                "hingeTangent",
                "basicStiffness",
            ]:
                return SessionResponse(
                    values=component_record(
                        elem_index,
                        elem,
                        model.assembly.typed_nodes,
                        u,
                        uniaxial_states,
                        model.assembly.elem_uniaxial_offsets[elem_index],
                        model.assembly.elem_uniaxial_state_ids,
                        kind,
                    )
                )
            if elem.py_macro and kind == "element_force":
                ref first = model.assembly.typed_nodes[elem.node_index_1]
                ref second = model.assembly.typed_nodes[elem.node_index_2]
                var axis = py_macro_axis(second.x - first.x, second.y - first.y)
                var id = model.assembly.elem_uniaxial_state_ids[
                    model.assembly.elem_uniaxial_offsets[elem_index]
                ]
                var force = axis * uniaxial_states[id].py_macro[0].trial.force
                return SessionResponse(values=[force[0], force[1], force[2], force[3]])
            if elem.type == "TPB1D" and kind.startswith("tpb_material "):
                var id = model.assembly.elem_uniaxial_state_ids[
                    model.assembly.elem_uniaxial_offsets[elem_index]
                ]
                return SessionResponse(
                    values=tpb1d_response(
                        String(kind.split(" ")[1]),
                        sec_no - 1,
                        model.assembly.uniaxial_defs[model.assembly.uniaxial_state_defs[id]],
                        uniaxial_states[id],
                    )
                )
            if elem.type in ["fourNodeQuad", "tri6n"] and kind in [
                "quad stress",
                "quad strain",
                "quad stressAtNodes",
            ]:
                return SessionResponse(
                    values=shell_cache.record_quad_field(
                        elem_index,
                        kind != "quad strain",
                        kind == "quad stressAtNodes",
                        model.assembly.elem_dof_offsets[elem_index],
                        model.assembly.elem_dof_pool,
                        u,
                        elem.type == "tri6n",
                    )
                )
            if elem.type == "SSPquadUP" and kind == "ssp_quad_up_field":
                return SessionResponse(
                    values=shell_cache.record_quad(
                        elem_index,
                        0,
                        material_stress,
                        sec_no,
                        model.assembly.elem_dof_offsets[elem_index],
                        model.assembly.elem_dof_pool,
                        u,
                    )
                )
            if elem.type in ["quadWithSensitivity", "bbarBrickWithSensitivity"]:
                var quad = elem.type == "quadWithSensitivity"
                var values: List[Float64] = []
                if quad and kind in ["sensitivity_solid stiff", "sensitivity_solid stiffness"]:
                    if shell_cache.continuum.contains(elem_index):
                        var idx = shell_cache.continuum.index_by_element[elem_index]
                        return SessionResponse(
                            values=shell_cache.continuum.entries[idx].element.stiffness.copy()
                        )
                    var local = QuadVector(fill=0.0)
                    var offset = model.assembly.elem_dof_offsets[elem_index]
                    for i in range(8):
                        local[i] = u[model.assembly.elem_dof_pool[offset + i]]
                    var force = QuadVector(fill=0.0)
                    var stiffness = QuadMatrix(fill=0.0)
                    shell_cache.quads[shell_cache.quad_index[elem_index]].evaluate(
                        shell_cache.pimy_definitions,
                        shell_cache.pdmy_definitions,
                        local,
                        True,
                        force,
                        stiffness,
                    )
                    for i in range(64):
                        values.append(stiffness[i])
                    return SessionResponse(values=values^)
                if kind == "sensitivity_solid stresses":
                    for p in range(4 if quad else 8):
                        var point = shell_cache.record_quad(
                            elem_index,
                            p,
                            True,
                            2 if quad else 6,
                            model.assembly.elem_dof_offsets[elem_index],
                            model.assembly.elem_dof_pool,
                            u,
                        )
                        for i in range(2 if quad else 6):
                            values.append(point[i])
                    return SessionResponse(values=values^)
                if kind in [
                    "sensitivity_solid_material stress",
                    "sensitivity_solid_material strain",
                ]:
                    if sec_no >= 1 and sec_no <= (4 if quad else 8):
                        values = shell_cache.record_quad(
                            elem_index,
                            sec_no - 1,
                            kind.endswith("stress"),
                            3 if quad else 6,
                            model.assembly.elem_dof_offsets[elem_index],
                            model.assembly.elem_dof_pool,
                            u,
                        )
                    return SessionResponse(values=values^)
                if kind.startswith("sensitivity_solid"):
                    return SessionResponse()
            if elem.type == "N4BiaxialTruss" and kind == "n4_scalar":
                return SessionResponse(values=[0.0])
            if elem.type == "N4BiaxialTruss" and kind.startswith("n4_material "):
                if sec_no != 1:
                    return SessionResponse()
                return SessionResponse(
                    values=n4_biaxial_material_response(
                        String(kind.split(" ")[1]),
                        model.assembly.elem_uniaxial_offsets[elem_index],
                        model.assembly.elem_uniaxial_state_ids,
                        model.assembly.uniaxial_state_defs,
                        model.assembly.uniaxial_defs,
                        uniaxial_states,
                    )
                )
            if kind in [
                "material_stress",
                "material_strain",
                "material_stress_strain",
                "material_stress_strain_tangent",
                "material_plastic_strain",
                "material_tangent",
                "demand",
                "ratchetCount",
                "damage",
                "failure",
                "vgm",
                "mvc",
                "stiffness",
                "unloading",
                "plastic",
                "beta",
            ] or hysteretic_sm_response_name(kind):
                if sec_no <= 0 or sec_no > model.assembly.elem_uniaxial_counts[elem_index]:
                    return SessionResponse()
                var offset = model.assembly.elem_uniaxial_offsets[elem_index] + sec_no - 1
                var state_id = model.assembly.elem_uniaxial_state_ids[offset]
                ref state = uniaxial_states[state_id]
                if hysteretic_sm_response_name(kind):
                    if not len(state.hysteretic_sm):
                        return SessionResponse()
                    ref definition = model.assembly.uniaxial_defs[
                        model.assembly.uniaxial_state_defs[state_id]
                    ]
                    return SessionResponse(
                        values=state.hysteretic_sm[0].response(
                            kind,
                            state.eps_c,
                            state.sig_c,
                            state.tangent_t,
                            definition.p1,
                            definition.parameters.value()[],
                        )
                    )
                if kind in ["damage", "stiffness", "unloading", "plastic"] and len(
                    state.snap_bilinear
                ):
                    return SessionResponse(values=state.snap_bilinear[0].response(kind))
                if kind in ["stiffness", "unloading", "plastic"]:
                    return SessionResponse()
                if kind == "beta":
                    if len(state.concrete_beta) > 0:
                        return SessionResponse(values=[state.concrete_beta[0].beta])
                    return SessionResponse()
                if kind in ["damage", "failure", "vgm", "mvc"] and len(state.ductile_fracture):
                    return SessionResponse(values=state.ductile_fracture[0].response(kind))
                if kind in ["vgm", "mvc"]:
                    return SessionResponse()
                if kind in ["damage", "failure"]:
                    if len(state.steel_fracture_di) > 0:
                        ref material = model.assembly.uniaxial_defs[
                            model.assembly.uniaxial_state_defs[state_id]
                        ]
                        return SessionResponse(
                            values=[
                                state.steel_fracture_di[0].response(
                                    kind, material.parameters.value()[][3]
                                )
                            ]
                        )
                    return SessionResponse()
                if kind in ["demand", "ratchetCount"]:
                    if len(state.gng) > 0:
                        return SessionResponse(values=[state.gng[0].response(kind)])
                    return SessionResponse()
                if kind == "material_stress_strain_tangent":
                    return SessionResponse(values=[state.sig_c, state.eps_c, state.tangent_c])
                if kind == "material_plastic_strain":
                    ref material = model.assembly.uniaxial_defs[
                        model.assembly.uniaxial_state_defs[state_id]
                    ]
                    return SessionResponse(
                        values=[
                            state.eps_c - state.sig_c / uni_mat_initial_tangent(material),
                        ]
                    )
                if kind == "material_stress_strain":
                    return SessionResponse(values=[state.sig_c, state.eps_c])
                if kind == "material_stress":
                    return SessionResponse(values=[state.sig_c])
                if kind == "material_strain":
                    return SessionResponse(values=[state.eps_c])
                return SessionResponse(values=[state.tangent_c])
            var curvature_only = kind == "section_curvature_deformation"
            var section_displacements = kind.startswith("sectionDisplacements")
            var want_defo = kind == "section_deformation" or curvature_only or section_displacements
            var active_loads = self.loads[].elements_at(replay_time, committed_pattern_scale)
            var values: List[Float64]
            if dynamic_force and elem.type_tag == ElementTypeTag.Truss:
                values = []
            elif kind == "element_force" or dynamic_force:
                var force_velocity: List[Float64] = (
                    v.copy() if dynamic_force or elem.type == "twoNodeLink" else []
                )
                values = _element_force_global_for_recorder(
                    elem_index,
                    elem,
                    model.assembly.ndf,
                    element_displacement if len(element_displacement) else u,
                    active_loads.element_loads,
                    active_loads.elem_load_offsets,
                    active_loads.elem_load_pool,
                    1.0,
                    model.assembly.typed_nodes,
                    model.assembly.typed_sections_by_id,
                    fiber_section_defs,
                    model.assembly.fiber_section_cells,
                    model.assembly.fiber_section_index_by_id,
                    fiber_section3d_defs,
                    model.assembly.fiber_section3d_cells,
                    model.assembly.fiber_section3d_index_by_id,
                    model.assembly.uniaxial_defs,
                    model.assembly.uniaxial_state_defs,
                    uniaxial_states,
                    model.assembly.elem_uniaxial_offsets,
                    model.assembly.elem_uniaxial_counts,
                    model.assembly.elem_uniaxial_state_ids,
                    model.assembly.force_basic_offsets,
                    model.assembly.force_basic_counts,
                    force_basic_q,
                    shell_cache,
                    model.assembly.layered_shell_section_defs,
                    frame3d,
                    velocity=force_velocity,
                )
            elif elem.gradient_beam:
                values = shell_cache.continuum.record_response(elem_index, kind, sec_no, "", u)
            elif elem.type in [
                "elasticForceBeamColumnWarping",
                "forceBeamColumnWarping",
                "elasticBeamColumnWarping",
                "dispBeamColumnWarping",
            ]:
                values = shell_cache.continuum.record_response(elem_index, kind, sec_no, "", u)
            elif elem.end_contact or elem.kikuchi:
                values = shell_cache.continuum.record_response(elem_index, kind, 0, "", u)
            elif (
                (
                    elem.type in ["timoshenkoBeamColumn2d", "dispBeamColumnNL2d"]
                    and kind
                    in [
                        "basicForce",
                        "basicForces",
                        "basicStiffness",
                        "plasticRotation",
                        "plasticDeformation",
                        "integrationPoints",
                        "integrationWeights",
                    ]
                )
                or (elem.axial_equilibrium and kind == "element_basic_force")
                or elem.spring_count > 0
                or (elem.vertical_gate and kind in ["vg basicStiffness", "vg defoANDforce"])
                or ((elem.yamamoto_hdr or elem.fp_ptv) and kind == "localDisplacement")
                or (elem.bouc_wen_mod and kind in ["localDisplacement", "z"])
                or elem.type
                in ["twoNodeLinkSection", "BeamContact2Dp", "BeamContact3D", "BeamContact3Dp"]
                or kind
                in [
                    "element_local_force",
                    "element_loaded_local_force",
                    "beamLocal tangentDrift",
                    "beamLocal plasticDeformation",
                    "beamLocal basicStiffness",
                    "beamLocal energy",
                ]
            ):
                values = _element_local_force_for_recorder(
                    elem_index,
                    elem,
                    model.assembly.ndf,
                    u,
                    active_loads.element_loads,
                    active_loads.elem_load_offsets,
                    active_loads.elem_load_pool,
                    model.assembly.typed_nodes,
                    model.assembly.typed_sections_by_id,
                    fiber_section_defs,
                    model.assembly.fiber_section_cells,
                    model.assembly.fiber_section_index_by_id,
                    fiber_section3d_defs,
                    model.assembly.fiber_section3d_cells,
                    model.assembly.fiber_section3d_index_by_id,
                    model.assembly.uniaxial_defs,
                    model.assembly.uniaxial_state_defs,
                    uniaxial_states,
                    model.assembly.elem_uniaxial_offsets,
                    model.assembly.elem_uniaxial_counts,
                    model.assembly.elem_uniaxial_state_ids,
                    model.assembly.force_basic_offsets,
                    model.assembly.force_basic_counts,
                    force_basic_q,
                    frame3d,
                    shell_cache,
                    response=(
                        (
                            String(kind[byte=3:]) if kind.startswith("vg ") else kind
                        ) if elem.vertical_gate else kind if kind
                        in [
                            "beamLocal tangentDrift",
                            "beamLocal plasticDeformation",
                            "beamLocal basicStiffness",
                            "beamLocal energy",
                        ]
                        or elem.axial_equilibrium
                        or elem.spring_count > 0
                        or elem.yamamoto_hdr
                        or elem.type in ["timoshenkoBeamColumn2d", "dispBeamColumnNL2d"]
                        or elem.type
                        in [
                            "twoNodeLinkSection",
                            "BeamContact2Dp",
                            "BeamContact3D",
                            "BeamContact3Dp",
                        ] else ("loadedLocalForce" if kind == "element_loaded_local_force" else "")
                    ),
                    velocity=v.copy() if elem.type == "twoNodeLink" else [],
                )
            elif (
                kind == "element_basic_force"
                or kind.startswith("truss ")
                or kind.startswith("link material ")
            ):
                values = _element_basic_force_for_recorder(
                    elem_index,
                    elem,
                    model.assembly.ndf,
                    u,
                    model.assembly.typed_nodes,
                    model.assembly.uniaxial_defs,
                    model.assembly.uniaxial_state_defs,
                    uniaxial_states,
                    model.assembly.elem_uniaxial_offsets,
                    model.assembly.elem_uniaxial_counts,
                    model.assembly.elem_uniaxial_state_ids,
                    material_stress,
                    material_response=kind if kind.startswith("truss ")
                    or kind.startswith("link material ") else "",
                    velocity=v.copy() if elem.type == "twoNodeLink" else [],
                    material_index=sec_no,
                    pipe_loads=active_loads.element_loads,
                    pipe_offsets=active_loads.elem_load_offsets,
                    pipe_pool=active_loads.elem_load_pool,
                )
            elif kind == "element_deformation":
                values = _element_deformation_for_recorder(
                    elem_index,
                    elem,
                    model.assembly.ndf,
                    u,
                    model.assembly.typed_nodes,
                    model.assembly.uniaxial_defs,
                    model.assembly.uniaxial_state_defs,
                    uniaxial_states,
                    model.assembly.elem_uniaxial_offsets,
                    model.assembly.elem_uniaxial_state_ids,
                )
            elif (
                kind == "section_force"
                or want_defo
                or kind.startswith("section_fiber ")
                or kind.startswith("section_fiber_index ")
                or kind.startswith("fiber_section ")
            ):
                var fiber_response = kind.copy() if section_displacements else String("")
                var fiber_y = 0.0
                var fiber_z = 0.0
                var fiber_material = -1
                if kind.startswith("fiber_section "):
                    fiber_response = "section " + String(kind[byte=14:])
                    if elem.section < 0 or model.assembly.typed_sections_by_id[
                        elem.section
                    ].type not in ["FiberSection2d", "FiberSection3d"]:
                        if fiber_response in ["section stiffness", "section flexibility"]:
                            return self.query(
                                SessionQuery(
                                    "element",
                                    tag,
                                    "section_" + String(kind[byte=14:]),
                                    False,
                                    sec_no,
                                ),
                                replay_time,
                                committed_pattern_scale,
                                u,
                                v,
                                a,
                                assembly_state,
                                frame3d,
                            )
                        return SessionResponse()
                if kind.startswith("section_fiber_index "):
                    fiber_response = "index " + String(kind[byte=20:])
                if kind.startswith("section_fiber "):
                    var words = kind.split(" ")
                    fiber_response = String(words[1])
                    fiber_y = atof(StringSpan(words[2]))
                    if len(words) == 5:
                        fiber_z = atof(StringSpan(words[4]))
                    var raw = Int(atof(StringSpan(words[3])))
                    if raw != -1:
                        ref mapping = model.assembly.fiber_response_material_by_tag
                        if raw < 0 or raw >= len(mapping) or mapping[raw] < 0:
                            return SessionResponse()
                        fiber_material = mapping[raw]
                values = _section_response_for_recorder(
                    elem_index,
                    elem,
                    0 if section_displacements else sec_no,
                    model.assembly.ndf,
                    u,
                    active_loads.element_loads,
                    active_loads.elem_load_offsets,
                    active_loads.elem_load_pool,
                    1.0,
                    model.assembly.typed_nodes,
                    model.assembly.typed_sections_by_id,
                    fiber_section_defs,
                    model.assembly.fiber_section_cells,
                    model.assembly.fiber_section_index_by_id,
                    fiber_section3d_defs,
                    model.assembly.fiber_section3d_cells,
                    model.assembly.fiber_section3d_index_by_id,
                    model.assembly.uniaxial_defs,
                    uniaxial_states,
                    model.assembly.elem_uniaxial_offsets,
                    model.assembly.elem_uniaxial_counts,
                    model.assembly.elem_uniaxial_state_ids,
                    model.assembly.force_basic_offsets,
                    model.assembly.force_basic_counts,
                    force_basic_q,
                    want_defo,
                    shell_cache.coupled_sections,
                    fiber_material=fiber_material,
                    fiber_y=fiber_y,
                    fiber_z=fiber_z,
                    curvature_interpolation=curvature_only,
                    fiber_response=fiber_response,
                    fiber_material_by_tag=model.assembly.fiber_response_material_by_tag,
                )
            else:
                return SessionResponse(error="unknown element response")
            if dynamic_force:
                var edited_velocity: List[Float64] = []
                var edited_acceleration: List[Float64] = []
                if request.dynamic_node_states:
                    edited_velocity = v.copy()
                    edited_acceleration = a.copy()
                    ref edits = request.dynamic_node_states.value()
                    for node_tag in edits.keys():
                        var node = model.assembly.id_to_index[node_tag]
                        ref components = edits[node_tag]
                        var width = len(components) // 3
                        for i in range(width):
                            var dof = model.assembly.node_response_dof(node, i + 1)
                            edited_velocity[dof] = components[width + i]
                            edited_acceleration[dof] = components[2 * width + i]
                dynamic_element_force(
                    model,
                    assembly_state,
                    elem_index,
                    values,
                    u,
                    v,
                    edited_velocity if len(edited_velocity) else v,
                    edited_acceleration if len(edited_acceleration) else a,
                    request.dynamic_rayleigh.or_else(self.applied_rayleigh),
                    self.loads[].excitations,
                    replay_time,
                )
            if kind == "element_force" or dynamic_force:
                compact_zero_length_force(elem, model.assembly.typed_nodes, values)
            return SessionResponse(values=values^)
        if op == "printX":
            return SessionResponse(values=self.last_soe_solution.copy())
        var transient_soe = (op == "printA" or op == "printB") and request.tag == 1
        if transient_soe and op == "printB" and len(self.assembled_soe_rhs) > 0:
            return SessionResponse(values=self.assembled_soe_rhs.copy())
        if transient_soe and not self.transient_soe and len(self.assembled_soe_values) == 0:
            return SessionResponse(error="unsupported " + op + " for this transient analysis")
        if op in ["reactions", "nodeReaction", "printA", "printB"]:
            var active_loads = self.loads[].elements_at(replay_time, committed_pattern_scale)
            if op == "printA":
                if len(self.assembled_soe_values) > 0:
                    ref pattern = self.assembled_soe_pattern
                    var matrix: List[Float64] = []
                    matrix.resize(pattern.n * pattern.n, 0.0)
                    for row in range(pattern.n):
                        for slot in range(pattern.row_start[row], pattern.row_start[row + 1]):
                            var col = pattern.col_index[slot]
                            var index = (
                                col * pattern.n
                                + row if request.material_stress else row * pattern.n
                                + col
                            )
                            matrix[index] = self.assembled_soe_values[slot]
                    return SessionResponse(values=matrix^)
                var tangent = assemble_global_stiffness_typed_soa(
                    model.assembly,
                    assembly_state,
                    model.assembly.frame2d_elem_indices,
                    model.assembly.quad_elem_indices,
                    u,
                    active_loads,
                    1.0,
                )
                if model.has_transformation_mpc:
                    tangent = _collapse_matrix_by_mpc(
                        tangent, model.mpc_row_offsets, model.mpc_dof_pool, model.mpc_coeff_pool
                    )
                if transient_soe:
                    ref mats = self.transient_soe.value()[]
                    for row in range(mats.pattern.n):
                        var dof_row = model.free[row]
                        for slot in range(
                            mats.pattern.row_start[row], mats.pattern.row_start[row + 1]
                        ):
                            var dof_col = model.free[mats.pattern.col_index[slot]]
                            tangent[dof_row][dof_col] += self.transient_soe_mass_scale * mats.mass[
                                slot
                            ] + self.transient_soe_damping_scale * mats.damping_value(slot)
                var values: List[Float64] = []
                for outer in model.free:
                    for inner in model.free:
                        # Tcl iterates rows; OpenSeesPy copies the column-major Matrix storage.
                        values.append(
                            tangent[inner][outer] if request.material_stress else tangent[outer][
                                inner
                            ]
                        )
                return SessionResponse(values=values^)
            var external: List[Float64] = []
            external.resize(model.total_dofs, 0.0)
            self.loads[].plain_nodal_at(replay_time, committed_pattern_scale, external)
            if self.loads[].has_uniform_excitation():
                self.loads[].add_excitation_at(
                    replay_time,
                    model.M_total,
                    model.assembly.ndf,
                    False,  # Reactions use original nodes. printB reduces the residual below.
                    model.mpc_row_offsets,
                    model.mpc_dof_pool,
                    model.mpc_coeff_pool,
                    external,
                    shell_cache,
                    frame_excitation_scale=1.0,
                )
            var force_beam_column2d_scratch = ForceBeamColumn2dScratch()
            var force_beam_column3d_scratch = Frame3dAssemblyScratch()
            var forces = assemble_internal_forces_typed_soa(
                model.assembly,
                assembly_state,
                active_loads,
                model.assembly.frame2d_elem_indices,
                model.assembly.quad_elem_indices,
                1.0,
                u,
                force_beam_column2d_scratch,
                force_beam_column3d_scratch,
            )
            for i in range(len(forces)):
                forces[i] -= external[i]
            if op == "printB":
                if model.has_transformation_mpc:
                    forces = _collapse_vector_by_mpc(
                        forces, model.mpc_row_offsets, model.mpc_dof_pool, model.mpc_coeff_pool
                    )
                var residual: List[Float64] = []
                for dof in model.free:
                    residual.append(-forces[dof])
                if transient_soe:
                    ref mats = self.transient_soe.value()[]
                    for row in range(mats.pattern.n):
                        for slot in range(
                            mats.pattern.row_start[row], mats.pattern.row_start[row + 1]
                        ):
                            var dof = model.free[mats.pattern.col_index[slot]]
                            residual[row] -= mats.mass[slot] * a[dof]
                            residual[row] -= mats.damping_value(slot) * v[dof]
                return SessionResponse(values=residual^)
            if len(assembly_state.auto_constraint_weights):
                for dof in range(len(forces)):
                    forces[dof] -= auto_constraint_force(
                        model.assembly, assembly_state.auto_constraint_weights, dof, u
                    )
            for dof in model.assembly.lagrange_reaction_terms.keys():
                forces[dof] -= lagrange_constraint_force(
                    model.assembly, dof, u, assembly_state.lagrange_sp, assembly_state.lagrange_mp
                )
            if op == "nodeReaction":
                var tag = request.tag
                if (
                    tag < 0
                    or tag >= len(model.assembly.id_to_index)
                    or model.assembly.id_to_index[tag] < 0
                ):
                    return SessionResponse(error="unknown node")
                var start = model.assembly.id_to_index[tag] * model.assembly.ndf
                var values: List[Float64] = []
                for i in range(model.assembly.ndf):
                    values.append(forces[start + i])
                return SessionResponse(values=values^)
            return SessionResponse(values=forces^)
        return None

    def reply_eigen(self, values: List[Float64]) raises:
        ref callbacks = self.callbacks.unsafe_value()
        callbacks.send(callbacks.context, SessionResponse(values=values.copy()))

    def result(self, steps: Int, time: Float64, extra: String) -> String:
        if self.failed:
            return (
                '{"status":'
                + String(self.failure_status)
                + ',"steps":'
                + String(self.steps)
                + ',"time":'
                + String(self.time)
                + ',"increment":'
                + String(self.increment)
                + ',"iterations":'
                + String(self.iterations)
                + extra
                + "}"
            )
        return '{"status":0,"steps":' + String(steps) + ',"time":' + String(time) + extra + "}"


def append_session_values(mut json: String, values: List[Float64], start: Int, count: Int):
    json += "["
    for i in range(count):
        if i > 0:
            json += ","
        json += String(values[start + i])
    json += "]"


def append_session_node(
    mut json: String,
    node: Int,
    ndf: Int,
    u: List[Float64],
    v: List[Float64],
    a: List[Float64],
):
    json += "["
    append_session_values(json, u, node * ndf, ndf)
    json += ","
    append_session_values(json, v, node * ndf, ndf)
    json += ","
    append_session_values(json, a, node * ndf, ndf)
    json += "]"
