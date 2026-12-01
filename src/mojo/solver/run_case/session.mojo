from solver.run_case.analysis.min_unbal_disp_norm import MinUnbalDispNormState
from solver.assembly.frame3d_scratch import Frame3dAssemblyScratch
from json_native import JsonDocument, parse_json_native
from sections import FiberSection2dDef, FiberSection3dDef
from materials import UniMaterialState
from solver.assembly import assemble_internal_forces_typed_soa
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.run_case.helpers import (
    _element_basic_force_for_recorder,
    _element_deformation_for_recorder,
    _element_force_global_for_recorder,
    _element_local_force_for_recorder,
    _section_response_for_recorder,
    _merge_envelope_rows,
)
from solver.run_case.input_types import (
    CaseInput,
    StageInput,
    parse_case_input_native_from_source,
    parse_stage_input_from_native,
    ElementLoadInput,
    UniformExcitationInput,
    _json_get_bool,
    _json_get_float,
    _json_get_int,
    _json_get_string,
)
from solver.run_case.loader import RunCaseState
from solver.run_case.load_state import (
    add_uniform_excitation_load,
    build_active_element_load_state,
    build_active_nodal_load,
)
from solver.time_series import TimeSeriesInput, eval_time_series_input
from tag_types import PatternTypeTag
from std.pathlib import Path
from strut_io import CaseSourceInfo, make_output_dir, output_file_path
from std.ffi import c_int, c_ssize_t, external_call
from std.sys._libc import close, dup, fclose, fdopen, FILE_ptr


comptime SessionBorrow[T: AnyType] = Pointer[T, ImmUntrackedOrigin]


@fieldwise_init
struct SessionQuery(Movable):
    var operation: String
    var tag: Int
    var element_response: String
    var material_stress: Bool
    var section: Int


struct SessionCommand(Movable):
    var query: SessionQuery
    var stage: Optional[StageInput]
    var recorders: Optional[CaseInput]
    var observation_tags: List[Int]
    var time: Optional[Float64]
    var steps: Int
    var resume: Bool
    var resume_integrator: Bool
    var refresh_static_reference: Bool

    def __init__(out self, var operation: String):
        self.query = SessionQuery(operation^, -1, "", False, 1)
        self.stage = None
        self.recorders = None
        self.observation_tags = []
        self.time = None
        self.steps = 1
        self.resume = True
        self.resume_integrator = False
        self.refresh_static_reference = False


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
    ):
        self.error = error^
        self.status = status
        self.steps = steps
        self.increment = increment
        self.iterations = iterations
        self.values = values^
        self.node_dofs = node_dofs
        self.time = time^


comptime SessionContext = Pointer[UInt8, MutUntrackedOrigin]
comptime SessionReceive = def(SessionContext) thin raises -> SessionCommand
comptime SessionSend = def(SessionContext, var SessionResponse) thin raises


@fieldwise_init
struct SessionCallbacks(Copyable, Movable):
    var context: SessionContext
    var receive: SessionReceive
    var send: SessionSend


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
    var protocol: SessionProtocol
    var callbacks: Optional[SessionCallbacks]
    var pending: Optional[SessionCommand]
    var source: CaseSourceInfo
    var modes: SessionModes
    var observed_nodes: List[Int]
    var binary_reply: Bool
    var reply_words: List[Float64]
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
    var model: SessionBorrow[RunCaseState]
    var const_F: SessionBorrow[List[Float64]]
    var pattern_F: SessionBorrow[List[Float64]]
    var const_element_loads: SessionBorrow[List[ElementLoadInput]]
    var pattern_element_loads: SessionBorrow[List[ElementLoadInput]]
    var uniform_excitations: SessionBorrow[List[UniformExcitationInput]]
    var pattern_type_tag: Int
    var recorder_output_path: String

    def __init__(out self, enabled: Bool) raises:
        self.enabled = enabled
        self.protocol = SessionProtocol(enabled)
        self.callbacks = None
        self.pending = None
        self.source = CaseSourceInfo("", "")
        self.modes = SessionModes()
        self.observed_nodes = []
        self.binary_reply = False
        self.reply_words = []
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
        self.model = SessionBorrow[RunCaseState].unsafe_dangling()
        self.const_F = SessionBorrow[List[Float64]].unsafe_dangling()
        self.pattern_F = SessionBorrow[List[Float64]].unsafe_dangling()
        self.const_element_loads = SessionBorrow[List[ElementLoadInput]].unsafe_dangling()
        self.pattern_element_loads = SessionBorrow[List[ElementLoadInput]].unsafe_dangling()
        self.uniform_excitations = SessionBorrow[List[UniformExcitationInput]].unsafe_dangling()
        self.pattern_type_tag = PatternTypeTag.Plain
        self.recorder_output_path = ""

    def reset_static_integrator(mut self):
        self.displacement_increment = None
        self.displacement_iterations = 0
        self.displacement_reference.clear()
        self.path_increment = 0.0
        self.min_unbal_state = None
        self.eq_path_step.clear()
        self.eq_path_predictor.clear()
        self.path_reference.clear()

    def bind_loads(
        mut self,
        const_F: List[Float64],
        pattern_F: List[Float64],
        const_element_loads: List[ElementLoadInput],
        pattern_element_loads: List[ElementLoadInput],
        uniform_excitations: List[UniformExcitationInput],
        pattern_type_tag: Int,
    ):
        self.const_F = Pointer(to=const_F).unsafe_origin_cast[ImmUntrackedOrigin]()
        self.pattern_F = Pointer(to=pattern_F).unsafe_origin_cast[ImmUntrackedOrigin]()
        self.const_element_loads = Pointer(to=const_element_loads).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        self.pattern_element_loads = Pointer(to=pattern_element_loads).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        self.uniform_excitations = Pointer(to=uniform_excitations).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        self.pattern_type_tag = pattern_type_tag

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
        self.requested_steps = steps
        self.command_start_step = start_step
        self.replied = False
        self.has_driver_time = False
        self.failed = False
        self.binary_reply = binary_reply

    def begin(mut self, tags: List[Int], steps: Int, start_step: Int = 0):
        self.begin_command(steps, start_step, False)
        self.observed_nodes.clear()
        ref ids = self.model[].id_to_index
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

    def reply_result(
        mut self,
        time: Float64,
        u: List[Float64],
        v: List[Float64],
        a: List[Float64],
    ) raises:
        if self.callbacks:
            ref callbacks = self.callbacks.unsafe_value()
            callbacks.send(
                callbacks.context,
                SessionResponse(
                    status=self.failure_status if self.failed else 0,
                    steps=self.steps if self.failed else self.requested_steps,
                    time=self.time if self.failed else time,
                    increment=self.increment if self.failed else 0.0,
                    iterations=self.iterations if self.failed else 0,
                ),
            )
            return
        var ndf = self.model[].ndf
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

    def write_recorder_files(self, filenames: List[String], buffers: List[String]) raises:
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
        mut uniaxial_states: List[UniMaterialState],
        mut force_basic_q: List[Float64],
        mut fiber_section_defs: List[FiberSection2dDef],
        mut fiber_section3d_defs: List[FiberSection3dDef],
        mut shell_cache: SurfaceAssemblyCache,
        mut frame3d: Frame3dAssemblyScratch,
        recorder_files: List[String],
        recorder_buffers: List[String],
        envelope_files: List[String],
        envelope_min: List[List[Float64]],
        envelope_max: List[List[Float64]],
        envelope_abs: List[List[Float64]],
        can_continue: Bool = True,
    ) raises -> Int:
        self.reply_result(time, u, v, a)
        self.replied = True
        self.has_driver_time = True
        self.time = time
        while True:
            var command: SessionCommand
            if self.callbacks:
                command = self.receive()
            else:
                var compact, line = self.protocol.read_driver_command()
                if compact:
                    if not can_continue:
                        raise Error("compact repeat requires an active solver driver")
                    self.begin_command(1, completed_steps, True)
                    return 1
                command = self.protocol.decode_command(line, self.source, time)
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
                continue
            if (
                can_continue
                and op == "repeat"
                and command.time.or_else(time) == time
                and command.resume
            ):
                var steps = command.steps
                if steps > 0:
                    self.begin(command.observation_tags, steps, completed_steps)
                    return steps
            if self.answer_query(
                command.query,
                time,
                pattern_scale,
                u,
                v,
                a,
                uniaxial_states,
                force_basic_q,
                fiber_section_defs,
                fiber_section3d_defs,
                shell_cache,
                frame3d,
            ):
                continue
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
        mut uniaxial_states: List[UniMaterialState],
        mut force_basic_q: List[Float64],
        mut fiber_section_defs: List[FiberSection2dDef],
        mut fiber_section3d_defs: List[FiberSection3dDef],
        mut shell_cache: SurfaceAssemblyCache,
        mut frame3d: Frame3dAssemblyScratch,
    ) raises -> Bool:
        var response = self.query(
            request,
            replay_time,
            committed_pattern_scale,
            u,
            v,
            a,
            uniaxial_states,
            force_basic_q,
            fiber_section_defs,
            fiber_section3d_defs,
            shell_cache,
            frame3d,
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
        mut uniaxial_states: List[UniMaterialState],
        mut force_basic_q: List[Float64],
        mut fiber_section_defs: List[FiberSection2dDef],
        mut fiber_section3d_defs: List[FiberSection3dDef],
        mut shell_cache: SurfaceAssemblyCache,
        mut frame3d: Frame3dAssemblyScratch,
    ) raises -> Optional[SessionResponse]:
        var op = request.operation
        if op == "time":
            return SessionResponse(time=replay_time)
        ref model = self.model[]
        if op == "nodeEigenvector":
            var tag = request.tag
            if tag < 0 or tag >= len(model.id_to_index) or model.id_to_index[tag] < 0:
                return SessionResponse(error="unknown node")
            if request.section < 1 or request.section > len(self.modes.mode_shapes):
                return SessionResponse(error="unknown eigenmode")
            ref mode = self.modes.mode_shapes[request.section - 1]
            var start = model.id_to_index[tag] * model.ndf
            var values: List[Float64] = []
            for i in range(model.ndf):
                values.append(mode[start + i])
            return SessionResponse(values=values^)
        if op == "node":
            var node = request.tag
            if node < 0 or node >= len(model.id_to_index) or model.id_to_index[node] < 0:
                return SessionResponse(error="unknown node")
            var start = model.id_to_index[node] * model.ndf
            var values: List[Float64] = []
            for component in range(model.ndf):
                values.append(u[start + component])
            for component in range(model.ndf):
                values.append(v[start + component])
            for component in range(model.ndf):
                values.append(a[start + component])
            return SessionResponse(values=values^, node_dofs=model.ndf)
        if op == "element":
            var tag = request.tag
            if tag < 0 or tag >= len(model.elem_id_to_index) or model.elem_id_to_index[tag] < 0:
                return SessionResponse(error="unknown element")
            var elem_index = model.elem_id_to_index[tag]
            ref elem = model.typed_elements[elem_index]
            var kind = request.element_response
            var material_stress = request.material_stress
            var sec_no = request.section
            if kind in [
                "material_stress",
                "material_strain",
                "material_stress_strain",
                "material_tangent",
            ]:
                if sec_no <= 0 or sec_no > model.elem_uniaxial_counts[elem_index]:
                    return SessionResponse()
                var offset = model.elem_uniaxial_offsets[elem_index] + sec_no - 1
                ref state = uniaxial_states[model.elem_uniaxial_state_ids[offset]]
                if kind == "material_stress_strain":
                    return SessionResponse(values=[state.sig_c, state.eps_c])
                if kind == "material_stress":
                    return SessionResponse(values=[state.sig_c])
                if kind == "material_strain":
                    return SessionResponse(values=[state.eps_c])
                return SessionResponse(values=[state.tangent_c])
            var want_defo = kind == "section_deformation"
            var active_loads = build_active_element_load_state(
                self.const_element_loads[],
                self.pattern_element_loads[],
                committed_pattern_scale,
                model.typed_elements,
                model.elem_id_to_index,
                model.ndm,
                model.ndf,
            )
            var values: List[Float64]
            if kind == "element_force":
                values = _element_force_global_for_recorder(
                    elem_index,
                    elem,
                    model.ndf,
                    u,
                    active_loads.element_loads,
                    active_loads.elem_load_offsets,
                    active_loads.elem_load_pool,
                    1.0,
                    model.typed_nodes,
                    model.typed_sections_by_id,
                    fiber_section_defs,
                    model.fiber_section_cells,
                    model.fiber_section_index_by_id,
                    fiber_section3d_defs,
                    model.fiber_section3d_cells,
                    model.fiber_section3d_index_by_id,
                    model.uniaxial_defs,
                    model.uniaxial_state_defs,
                    uniaxial_states,
                    model.elem_uniaxial_offsets,
                    model.elem_uniaxial_counts,
                    model.elem_uniaxial_state_ids,
                    model.force_basic_offsets,
                    model.force_basic_counts,
                    force_basic_q,
                    shell_cache,
                    model.layered_shell_section_defs,
                    frame3d,
                )
            elif kind in ["element_local_force", "element_loaded_local_force"]:
                values = _element_local_force_for_recorder(
                    elem_index,
                    elem,
                    model.ndf,
                    u,
                    active_loads.element_loads,
                    active_loads.elem_load_offsets,
                    active_loads.elem_load_pool,
                    model.typed_nodes,
                    model.typed_sections_by_id,
                    fiber_section_defs,
                    model.fiber_section_cells,
                    model.fiber_section_index_by_id,
                    fiber_section3d_defs,
                    model.fiber_section3d_cells,
                    model.fiber_section3d_index_by_id,
                    model.uniaxial_defs,
                    model.uniaxial_state_defs,
                    uniaxial_states,
                    model.elem_uniaxial_offsets,
                    model.elem_uniaxial_counts,
                    model.elem_uniaxial_state_ids,
                    model.force_basic_offsets,
                    model.force_basic_counts,
                    force_basic_q,
                    frame3d,
                    shell_cache,
                    response="loadedLocalForce" if kind == "element_loaded_local_force" else "",
                )
            elif kind == "element_basic_force":
                values = _element_basic_force_for_recorder(
                    elem_index,
                    elem,
                    model.ndf,
                    u,
                    model.typed_nodes,
                    model.uniaxial_defs,
                    model.uniaxial_state_defs,
                    uniaxial_states,
                    model.elem_uniaxial_offsets,
                    model.elem_uniaxial_counts,
                    model.elem_uniaxial_state_ids,
                    material_stress,
                )
            elif kind == "element_deformation":
                values = _element_deformation_for_recorder(
                    elem_index,
                    elem,
                    model.ndf,
                    u,
                    model.typed_nodes,
                    model.uniaxial_defs,
                    model.uniaxial_state_defs,
                    uniaxial_states,
                    model.elem_uniaxial_offsets,
                    model.elem_uniaxial_state_ids,
                )
            elif kind == "section_force" or want_defo:
                values = _section_response_for_recorder(
                    elem_index,
                    elem,
                    sec_no,
                    model.ndf,
                    u,
                    active_loads.element_loads,
                    active_loads.elem_load_offsets,
                    active_loads.elem_load_pool,
                    1.0,
                    model.typed_nodes,
                    model.typed_sections_by_id,
                    fiber_section_defs,
                    model.fiber_section_cells,
                    model.fiber_section_index_by_id,
                    fiber_section3d_defs,
                    model.fiber_section3d_cells,
                    model.fiber_section3d_index_by_id,
                    model.uniaxial_defs,
                    uniaxial_states,
                    model.elem_uniaxial_offsets,
                    model.elem_uniaxial_counts,
                    model.elem_uniaxial_state_ids,
                    model.force_basic_offsets,
                    model.force_basic_counts,
                    force_basic_q,
                    want_defo,
                    shell_cache.coupled_sections,
                )
            else:
                return SessionResponse(error="unknown element response")
            return SessionResponse(values=values^)
        if op == "reactions" or op == "nodeReaction":
            var active_loads = build_active_element_load_state(
                self.const_element_loads[],
                self.pattern_element_loads[],
                committed_pattern_scale,
                model.typed_elements,
                model.elem_id_to_index,
                model.ndm,
                model.ndf,
            )
            var external = build_active_nodal_load(
                self.const_F[], self.pattern_F[], committed_pattern_scale
            )
            if self.pattern_type_tag == PatternTypeTag.UniformExcitation:
                add_uniform_excitation_load(
                    self.uniform_excitations[],
                    replay_time,
                    model.time_series,
                    model.time_series_values,
                    model.time_series_times,
                    model.M_total,
                    model.ndf,
                    model.has_transformation_mpc,
                    model.mpc_row_offsets,
                    model.mpc_dof_pool,
                    model.mpc_coeff_pool,
                    external,
                    shell_cache.frame_masses,
                    frame_excitation_scale=1.0,
                )
            var forces = assemble_internal_forces_typed_soa(
                model.typed_nodes,
                model.typed_elements,
                model.node_x,
                model.node_y,
                model.node_z,
                model.elem_dof_offsets,
                model.elem_dof_pool,
                model.elem_node_offsets,
                model.elem_node_pool,
                model.elem_primary_material_ids,
                model.elem_type_tags,
                model.elem_geom_tags,
                model.elem_section_ids,
                model.elem_integration_tags,
                model.elem_num_int_pts,
                model.elem_area,
                model.elem_thickness,
                model.frame2d_elem_indices,
                model.frame3d_elem_indices,
                model.truss_elem_indices,
                model.zero_length_elem_indices,
                model.two_node_link_elem_indices,
                model.zero_length_section_elem_indices,
                model.quad_elem_indices,
                model.shell_elem_indices,
                active_loads.element_loads,
                active_loads.elem_load_offsets,
                active_loads.elem_load_pool,
                1.0,
                model.typed_sections_by_id,
                model.typed_materials_by_id,
                model.id_to_index,
                model.node_count,
                model.ndf,
                model.ndm,
                u,
                model.uniaxial_defs,
                model.uniaxial_state_defs,
                uniaxial_states,
                model.elem_uniaxial_offsets,
                model.elem_uniaxial_counts,
                model.elem_uniaxial_state_ids,
                model.force_basic_offsets,
                model.force_basic_counts,
                force_basic_q,
                fiber_section_defs,
                model.fiber_section_cells,
                model.fiber_section_index_by_id,
                fiber_section3d_defs,
                model.fiber_section3d_cells,
                model.fiber_section3d_index_by_id,
                model.layered_shell_section_defs,
                shell_cache,
            )
            for i in range(len(forces)):
                forces[i] -= external[i]
            if op == "nodeReaction":
                var tag = request.tag
                if tag < 0 or tag >= len(model.id_to_index) or model.id_to_index[tag] < 0:
                    return SessionResponse(error="unknown node")
                var start = model.id_to_index[tag] * model.ndf
                var values: List[Float64] = []
                for i in range(model.ndf):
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


def transient_pattern_scale(
    pattern_type_tag: Int,
    ts_index: Int,
    time: Float64,
    time_series: List[TimeSeriesInput],
    time_series_values: List[Float64],
    time_series_times: List[Float64],
) raises -> Float64:
    if pattern_type_tag != PatternTypeTag.Plain:
        return 0.0
    if ts_index < 0:
        return 1.0
    return eval_time_series_input(
        time_series[ts_index], time, time_series_values, time_series_times
    )
