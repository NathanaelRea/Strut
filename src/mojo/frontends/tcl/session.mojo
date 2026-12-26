from solver.run_case.recorder_sink import RecorderSink, copy_recorder_rows
from frontends.opensees.command_table import (
    CommandId,
    CommandSpec,
    QUERY_LOG_SLOTS,
    command_spec,
    query_log_name,
)
from frontends.opensees.reply import Reply
from tag_types import AnalysisAlgorithmTag, IntegratorTypeTag
from frontends.opensees.commands.stochastic_process import definition_commands
from frontends.opensees.commands.domain_queries import domain_query
from frontends.opensees.commands.parameters import is_plain_parameter
from frontends.opensees.commands.log_file import configure_log, write_diagnostic
from .files import (
    FILE_PATH_HELPERS,
    LOG_PUTS,
    set_file_context,
)
from std.ffi import external_call
from std.memory.alloc import unsafe_alloc
from std.os import getenv
from std.os.path import dirname, realpath
from std.pathlib import Path
from solver.run_case.input_types import RecorderInput
from strut_io import CaseSourceInfo, make_output_dir
from tag_types import RecorderTypeTag
from frontends.opensees.args import expect, require
from frontends.opensees.session import OpenSeesSession
from .arguments import (
    Raw,
    Words,
    Command,
    TclArgs,
    create_interpreter,
    request_tcl_exit,
    eval,
    integer,
    number,
    register,
    result,
    result_string,
    tcl_string,
    word,
)
from .recorder_metadata import json_string, RecorderSource
from .fiber_body import handle_fiber_body_command
from frontends.opensees.commands.process_timer import tcl_timer_command
from .runtime import TclRuntime, is_serial_command
from .reliability import TclReliability
from .host import TclHost
from .model_print import print_tcl_model
from frontends.opensees.commands.interface_points import generate_interface_points
from frontends.opensees.commands.model_print import ModelMetadata
from .reply import (
    FIXED,
    FIXED_35_20,
    NumberText,
    set_default_units,
    render_load_data,
    render_reply,
    render_query_reply,
    time_result_format,
    render_tester_result,
    value_list,
)


struct _RecorderGroup(Movable):
    var sink: Optional[Pointer[RecorderSink, MutUntrackedOrigin]]
    var sink_path: String
    var tag: Int
    var name: String
    var algorithm_iteration: Bool
    var category: String
    var include_time: Bool
    var xml: Bool
    var lower_force: Bool
    var close_on_write: Bool
    var active: Bool

    def __init__(out self, tag: Int, var name: String, include_time: Bool):
        self.sink = None
        self.sink_path = ""
        self.tag = tag
        self.name = name^
        self.algorithm_iteration = False
        self.category = ""
        self.include_time = include_time
        self.xml = False
        self.lower_force = False
        self.close_on_write = False
        self.active = True

    def __deinit__(deinit self):
        if self.sink:
            var sink = self.sink.value()
            sink.unsafe_deinit_pointee()
            sink.unsafe_free()


def check_recorder_path(name: String) raises:
    require(name != "", "interactive recorder without -file")
    var relative = String(name[byte=1:]) if name.startswith("/") else name.copy()
    for component in relative.split("/"):
        var part = String(component)
        require(part != "" and part != "." and part != "..", "interactive recorder filename")
    for byte in name.as_bytes():
        expect(byte != 0, "NUL in interactive recorder filename")


comptime MODAL_TIME_RECORDER = "__tcl_modal_recording"


def node_eigen_response_index(words: Words, count: Int) -> Int:
    if count >= 3 and word(words, 1) == "Node":
        if word(words, count - 1).startswith("eigen"):
            return count - 1
        if count >= 4 and word(words, count - 2) == "eigen":
            return count - 2
    return -1


struct _ModalRecorder(Movable):
    var tag: Int
    var active: Bool
    var precision: Int
    var name: String
    var nodes: List[Int]
    var dofs: List[Int]
    var mode: Int
    var include_time: Bool
    var text: String

    def __init__(
        out self,
        var name: String,
        var nodes: List[Int],
        var dofs: List[Int],
        mode: Int,
        include_time: Bool,
        tag: Int,
        precision: Int,
    ):
        self.tag = tag
        self.active = True
        self.precision = precision
        self.name = name^
        self.nodes = nodes^
        self.dofs = dofs^
        self.mode = mode
        self.include_time = include_time
        self.text = ""


struct _TclSessionScript:
    var runtime: TclRuntime
    var session: OpenSeesSession
    var next_recorder_output: Int
    var unsupported: String
    var exit_code: Optional[Int]
    var reliability: TclReliability
    var domain_replay: Bool
    var output: String
    var scratch: String
    var domain: Int
    var recorder_groups: List[_RecorderGroup]
    var modal_recorders: List[_ModalRecorder]
    var modal_time_recording: Bool
    # Live query replies by `CommandSpec.log_slot`, and the slots in the order
    # they were first written, which orders `.direct_tcl_recorders.json`.
    var query_logs: List[String]
    var query_log_order: List[Int]
    var metadata: List[String]
    var model_metadata: ModelMetadata
    var registrations: List[Raw]

    def __init__(
        out self,
        var source: CaseSourceInfo,
        var output: String,
        replay_mode: String,
        compute_only: Bool,
        var scratch: String,
        backend: String,
        track_energy: Bool = True,
    ):
        self.output = output^
        self.scratch = scratch^
        self.domain = 1
        self.recorder_groups = []
        self.modal_recorders = []
        self.modal_time_recording = False
        self.query_logs = List[String](length=QUERY_LOG_SLOTS, fill=String())
        self.query_log_order = []
        self.metadata = []
        self.model_metadata = ModelMetadata()
        self.registrations = []
        self.session = OpenSeesSession(
            source^,
            self.scratch + "/1",
            replay_mode != "",
            compute_only,
            scoped_patterns=True,
            backend=backend,
            track_energy=track_energy,
        )
        self.domain_replay = replay_mode == "domains"
        self.next_recorder_output = 0
        self.unsupported = ""
        self.exit_code = None
        self.runtime = TclRuntime()
        self.reliability = TclReliability()

    def track_modal(mut self, interp: Raw, words: Words, n: Int) raises -> Bool:
        var response_index = node_eigen_response_index(words, n)
        if response_index < 0:
            return False
        var response = word(words, response_index)
        var mode = 0
        if response_index == n - 2:
            mode = integer(interp, words, n - 1)
        elif response != "eigen":
            var parts = response.split(" ")
            require(len(parts) == 2, "Node eigen recorder mode")
            mode = Int(parts[1])
        var name = String()
        var nodes: List[Int] = []
        var dofs: List[Int] = []
        var include_time = False
        var precision = 6
        var i = 2
        while i < response_index:
            var option = word(words, i)
            i += 1
            if option == "-file":
                require(i < response_index, "Node eigen recorder filename")
                name = word(words, i)
                i += 1
            elif option == "-xml":
                require(False, "Tcl -xml Node eigen recorder")
            elif option == "-precision":
                require(i < response_index, "Node eigen recorder precision")
                precision = integer(interp, words, i)
                i += 1
            elif option == "-time" or option == "-load":
                include_time = True
            elif option == "-nodeRange":
                require(i + 1 < response_index, "Node eigen recorder range")
                var first = integer(interp, words, i)
                var last = integer(interp, words, i + 1)
                for tag in range(min(first, last), max(first, last) + 1):
                    nodes.append(tag)
                i += 2
            elif option == "-node" or option == "-nodes" or option == "-dof":
                while i < response_index and not word(words, i).startswith("-"):
                    var id = integer(interp, words, i)
                    if option == "-dof":
                        dofs.append(id)
                    else:
                        nodes.append(id)
                    i += 1
            else:
                require(False, "Node eigen recorder option " + option)
        check_recorder_path(name)
        expect(mode >= 0, "Node eigen recorder mode must be nonnegative")
        if len(nodes) == 0:
            for tag in self.session.builder.nodes.keys():
                nodes.append(tag)
            sort(nodes)
        if not self.session.compute_only:
            for i in range(len(self.modal_recorders) - 1, -1, -1):
                if self.modal_recorders[i].name == name and not self.modal_recorders[i].active:
                    _ = self.modal_recorders.pop(i)
            var path = self.modal_recorder_path(name)
            if not self.session.live:
                make_output_dir(dirname(path))
            Path(path).write_text("")
            self.modal_recorders.append(
                _ModalRecorder(
                    name^, nodes^, dofs^, mode, include_time, self.session.recorder_tag, precision
                )
            )
            if include_time and not self.modal_time_recording:
                var clock = RecorderInput()
                clock.type_tag = RecorderTypeTag.NodeDisplacement
                clock.output = MODAL_TIME_RECORDER
                clock.query_time = True
                self.session.builder.input.recorders.append(clock^)
                self.session.recorder_changed = True
                self.modal_time_recording = True
        return True

    def modal_recorder_path(self, name: String) -> String:
        if self.session.live or name.startswith("/"):
            return name.copy()
        return self.output + "/" + name

    def has_active_modal_recorders(self) -> Bool:
        for i in range(len(self.modal_recorders)):
            ref recorder = self.modal_recorders[i]
            if recorder.active:
                return True
        return False

    def sample_modes(mut self, interp: Raw, count: Int, explicit: Bool = False) raises:
        if self.session.modal_count == 0 or count <= 0 or not self.has_active_modal_recorders():
            return
        var times: List[Float64] = []
        if self.modal_time_recording and not explicit:
            self.session.solver.flush_recorders()
            var path = self.session.output + "/" + MODAL_TIME_RECORDER + "_time.out"
            var contents = Path(path).read_text()
            for value in contents.split():
                times.append(Float64(value))
            expect(len(times) >= count, "missing modal recorder sample times")
        for i in range(len(self.modal_recorders)):
            ref recorder = self.modal_recorders[i]
            if not recorder.active:
                continue
            var first = recorder.mode if recorder.mode > 0 else 1
            var last = recorder.mode if recorder.mode > 0 else self.session.modal_count
            require(last <= self.session.modal_count, "Node eigen recorder missing mode")
            var normalized = String()
            var physical: List[String] = []
            var fmt = "%." + String(max(0, recorder.precision)) + "g"
            for mode in range(first, last + 1):
                var row: List[Float64] = []
                for tag in recorder.nodes:
                    if tag in self.session.builder.nodes:
                        var values = self.session.solver.node_eigenvector(tag, mode)
                        for dof in recorder.dofs:
                            expect(1 <= dof <= len(values), "Node eigen recorder DOF out of range")
                            row.append(values[dof - 1])
                normalized += value_list(interp, row, 0, len(row), "%.17g") + "\n"
                physical.append(value_list(interp, row, 0, len(row), fmt))
            with open(self.modal_recorder_path(recorder.name), "a") as output:
                for step in range(count):
                    recorder.text += normalized
                    var prefix = String()
                    if recorder.include_time:
                        var time = self.session.time if explicit else times[
                            len(times) - count + step
                        ]
                        prefix = value_list(interp, [time], 0, 1, fmt) + " "
                    for row in physical:
                        output.write(prefix + row + "\n")

    def track_recorder(mut self, args: TclArgs, start: Int) raises:
        var source = RecorderSource(args)
        if source.xml:
            source.build_xml_header(
                args, self.session.builder.input, self.session.builder.nodes, start
            )
        if self.session.compute_only or start == len(self.session.builder.input.recorders):
            return
        var stop = len(self.session.builder.input.recorders)
        for i in range(start, stop):
            var recorder = self.session.builder.input.recorders[i]
            if recorder.continuum_response.startswith("rockingDistribution "):
                stop = i
                break
        self.attach_recorder_group(
            args, source, start, stop, source.precision if source.xml else 17
        )
        for i in range(stop, len(self.session.builder.input.recorders)):
            var sidecar = source
            sidecar.path = self.session.builder.input.recorders[i].output
            sidecar.include_time = False
            self.attach_recorder_group(args, sidecar, i, i + 1, 6)

    def attach_recorder_group(
        mut self,
        args: TclArgs,
        source: RecorderSource,
        start: Int,
        stop: Int,
        precision: Int,
    ) raises:
        check_recorder_path(source.path)
        var replaced_group = -1
        for i in range(len(self.recorder_groups)):
            if self.recorder_groups[i].name == source.path:
                require(not self.recorder_groups[i].active, "reused interactive recorder filename")
                replaced_group = i
                break
        var group = _RecorderGroup(
            self.session.recorder_tag - 1, source.path.copy(), source.include_time
        )
        group.close_on_write = source.close_on_write
        group.xml = source.xml
        for i in range(start, stop):
            ref rec = self.session.builder.input.recorders[i]
            var stem = "__tcl_recorder_" + String(self.next_recorder_output)
            self.next_recorder_output += 1
            rec.output = stem
            if i == start:
                group.algorithm_iteration = rec.algorithm_iteration
            if rec.type_tag in [
                RecorderTypeTag.NodeDisplacement,
                RecorderTypeTag.NodeReaction,
                RecorderTypeTag.NodeVelocity,
                RecorderTypeTag.NodeAcceleration,
                RecorderTypeTag.EnvelopeNodeDisplacement,
                RecorderTypeTag.EnvelopeNodeAcceleration,
            ]:
                if rec.type_tag == RecorderTypeTag.NodeDisplacement:
                    group.category = "node_displacement"
                elif rec.type_tag == RecorderTypeTag.NodeVelocity:
                    group.category = "node_velocity"
                elif rec.type_tag == RecorderTypeTag.NodeAcceleration:
                    group.category = "node_acceleration"
                elif rec.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement:
                    group.category = "envelope_node_displacement"
                elif rec.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration:
                    group.category = "envelope_node_acceleration"
                else:
                    group.category = (
                        "envelope_node_reaction" if source.envelope else "node_reaction"
                    )
            elif rec.type_tag == RecorderTypeTag.Drift:
                group.category = "drift"
            elif rec.type_tag == RecorderTypeTag.SessionTime:
                group.category = "recorder_time"
            else:
                require(
                    rec.element_count == 1, "interactive recorder " + args.token(args.count() - 1)
                )
                var tag = self.session.builder.input.recorder_elements_pool[rec.element_offset]
                var section_response = rec.type_tag in [
                    RecorderTypeTag.SectionForce,
                    RecorderTypeTag.SectionDeformation,
                    RecorderTypeTag.SectionFiberStressStrain,
                ]
                if section_response:
                    require(rec.section_count == 1, "interactive multi-section recorder")
                    if rec.type_tag == RecorderTypeTag.SectionForce:
                        group.category = "section_force"
                    elif rec.type_tag == RecorderTypeTag.SectionDeformation:
                        group.category = "section_deformation"
                    else:
                        group.category = "section_fiber_stress_strain"
                elif rec.type_tag == RecorderTypeTag.ElementBasicForce:
                    group.category = "element_basic_force"
                elif rec.type_tag == RecorderTypeTag.ElementLocalForce:
                    group.category = "element_local_force"
                elif rec.type_tag == RecorderTypeTag.ElementDeformation:
                    group.category = "element_deformation"
                elif rec.type_tag == RecorderTypeTag.EnvelopeElementForce:
                    group.category = "envelope_element_force"
                elif rec.type_tag == RecorderTypeTag.EnvelopeElementLocalForce:
                    group.category = "envelope_element_local_force"
                elif rec.type_tag == RecorderTypeTag.ContinuumResponse:
                    if rec.continuum_response == "recorderTime":
                        group.category = "recorder_time"
                    elif rec.continuum_response == "section force":
                        group.category = "section_force"
                    elif rec.continuum_response == "section deformation":
                        group.category = "section_deformation"
                    elif rec.continuum_response == "basicForce":
                        group.category = "element_basic_force"
                    elif rec.continuum_response == "basicDeformation":
                        group.category = "element_deformation"
                    else:
                        group.category = "raw_table"
                elif rec.type_tag == RecorderTypeTag.QuadStress:
                    group.category = "quad_stress"
                elif rec.type_tag == RecorderTypeTag.QuadStrain:
                    group.category = "quad_strain"
                elif rec.type_tag == RecorderTypeTag.QuadState:
                    group.category = "quad_state"
                elif rec.type_tag == RecorderTypeTag.SfiWallResponse:
                    group.category = "sfi_wall_response"
                elif rec.type_tag == RecorderTypeTag.ElementForce:
                    group.category = "element_force"
                    group.lower_force = self.session.builder.dimension == 1
                    if group.lower_force:
                        for element in self.session.builder.input.elements:
                            if element.id == tag and element.type == "twoNodeLinkSection":
                                group.lower_force = False
                                break
                else:
                    require(False, "interactive recorder " + args.token(args.count() - 1))
        if group.name.startswith("/"):
            group.sink_path = group.name
        elif not self.session.live or not group.include_time or group.xml:
            group.sink_path = (
                self.output + "/" + self.recorder_relative(group.name, self.session.live)
            )
        else:
            # The script reads the time column. The replay artifact omits it.
            group.sink_path = self.session.output + "/__streams/" + String(group.tag)
        make_output_dir(dirname(group.sink_path))
        var stream = RecorderSink(
            group.sink_path,
            precision,
            True,
            group.include_time,
            source.envelope,
            xml_header=source.header,
            close_on_write=group.close_on_write,
        )
        var sink = unsafe_alloc[RecorderSink](1)
        sink.unsafe_write(stream^)
        group.sink = sink
        for i in range(start, stop):
            ref rec = self.session.builder.input.recorders[i]
            rec.sink = sink
            rec.sink_stride = 2 if group.lower_force else 1
            rec.query_time = False
        if replaced_group >= 0:
            _ = self.recorder_groups.pop(replaced_group)
        self.recorder_groups.append(group^)

    def release_unused_recorder_groups(mut self):
        """Frees the groups whose sink no recorder input points to any more."""
        for index in range(len(self.recorder_groups) - 1, -1, -1):
            ref group = self.recorder_groups[index]
            var used = False
            if group.sink:
                for rec in self.session.builder.input.recorders:
                    if rec.sink and rec.sink.value() == group.sink.value():
                        used = True
                        break
            if not used:
                _ = self.recorder_groups.pop(index)

    def recorder_value(mut self, args: TclArgs) raises -> Float64:
        expect(args.count() >= 3, "recorderValue expects recorder tag and column")
        var tag = args.integer(1)
        var column = args.integer(2) - 1
        var offset = args.integer(3) if args.count() >= 4 else 0
        expect(column >= 0, "recorderValue columns start at one")
        for index in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[index]
            if group.tag != tag:
                continue
            require(not group.algorithm_iteration, "recorderValue algorithm recorder")
            var sink = group.sink.value()
            if sink[].envelope:
                expect(0 <= offset <= 2, "recorderValue envelope row offset")
                ref row = sink[].envelope_rows[2 - offset]
                if column >= len(row):
                    return 0.0
                if args.count() >= 5 and args.token(4) == "-reset":
                    sink[].envelope_reset = True
                return row[column]
            ref latest = sink[].latest
            return latest[column] if column < len(latest) else 0.0
        raise Error("unknown recorder tag")

    def raw_recorder_text(self, interp: Raw, group: _RecorderGroup, destination: String) raises:
        var sink = group.sink.value()
        if sink[].envelope and group.include_time:
            var text = String()
            for row in sink[].envelope_rows:
                if not len(row):
                    continue
                var responses: List[Float64] = []
                for column in range(1, len(row), 2):
                    responses.append(row[column])
                text += value_list(interp, responses, 0, len(responses), "%.17g") + "\n"
            Path(destination).write_text(text)
            return
        copy_recorder_rows(group.sink_path, destination, group.include_time)

    def script_path(self, name: String) -> String:
        if name == "" or name.startswith("/") or name.startswith("~"):
            return name.copy()
        return self.session.source.case_dir + "/" + name

    def readable_path(mut self, name: String) raises -> String:
        for i in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[i]
            if group.name != name:
                continue
            group.sink.value()[].flush()
            return group.sink_path.copy()
        for i in range(len(self.modal_recorders)):
            ref recorder = self.modal_recorders[i]
            if recorder.name == name:
                return self.modal_recorder_path(name)
        return self.script_path(name)

    def recorder_relative(self, name: String, domain_output: Bool) -> String:
        var relative = "__strut_absolute" + name if name.startswith("/") else name.copy()
        if domain_output:
            relative = "__strut_domains/" + String(self.domain) + "/" + relative
        return relative^

    def publish_recorder(self, name: String, text: String, domain_output: Bool) raises -> String:
        var relative = self.recorder_relative(name, domain_output)
        var destination = self.output + "/" + relative
        make_output_dir(dirname(destination))
        Path(destination).write_text(text)
        return relative^

    def finish_domain(mut self, interp: Raw) raises:
        self.session.close_domain()
        for group_index in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[group_index]
            group.sink.value()[].close()
            if not self.session.live or (group.xml and not Path(group.sink_path).exists()):
                continue
            var relative = self.recorder_relative(group.name, self.session.live)
            var destination = self.output + "/" + relative
            if destination != group.sink_path:
                make_output_dir(dirname(destination))
                if group.xml:
                    Path(destination).write_text(Path(group.sink_path).read_text())
                elif group.category == "recorder_time":
                    copy_recorder_rows(group.sink_path, destination, False)
                else:
                    self.raw_recorder_text(interp, group, destination)
            if self.session.live:
                self.metadata.append(
                    json_string(relative)
                    + ': {"category": '
                    + json_string(group.category)
                    + ', "include_time": '
                    + ("true" if group.include_time else "false")
                    + (', "xml": true' if group.xml else "")
                    + "}"
                )
        if self.session.live:
            for i in range(len(self.modal_recorders)):
                ref recorder = self.modal_recorders[i]
                var relative = self.publish_recorder(recorder.name, recorder.text, True)
                self.metadata.append(
                    json_string(relative)
                    + ': {"category": "modal_eigen", "include_time": '
                    + ("true" if recorder.include_time else "false")
                    + "}"
                )
        self.modal_recorders.clear()
        self.modal_time_recording = False
        self.recorder_groups.clear()
        self.domain += 1
        self.session.output = self.scratch + "/" + String(self.domain)

    def finish_output(mut self) raises:
        if not self.session.live:
            return
        make_output_dir(self.output)
        for slot in self.query_log_order:
            var path = "__strut_query_" + query_log_name(slot) + ".out"
            Path(self.output + "/" + path).write_text(self.query_logs[slot])
            self.metadata.append('"' + path + '": {"category": "raw_table"}')
        var index = "{\n"
        for i in range(len(self.metadata)):
            if i > 0:
                index += ",\n"
            index += self.metadata[i]
        Path(self.output + "/.direct_tcl_recorders.json").write_text(index + "\n}\n")

    def analyze(mut self, interp: Raw, args: TclArgs, log_slot: Int) raises:
        ref builder = self.session.builder
        if (
            builder.analysis_state.integrator
            and builder.analysis_state.integrator.value().integrator_tag
            == IntegratorTypeTag.DisplacementControl
        ):
            for element in builder.input.elements:
                if element.type == "ElastomericX" or element.type == "LeadRubberX":
                    raise Error("unsupported live DisplacementControl for element " + element.type)
        var modal = self.has_active_modal_recorders()
        if modal:
            self.session.ensure_mode_shapes()
        var status = String(self.session.dispatch_analyze(args))
        for i in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[i]
            if group.sink:
                group.sink.value()[].flush()
        if modal:
            self.sample_modes(interp, self.session.last_steps)
        result(interp, status.copy())
        if self.domain_replay:
            require(status == "0", "failed analysis during domains replay")
            return
        if self.session.live:
            self.note_query_log(log_slot)
            self.query_logs[log_slot] += status
            self.query_logs[log_slot] += "\n"

    def note_query_log(mut self, slot: Int):
        # Call before writing to `query_logs[slot]`: the logs are written to
        # the output in the order they were first used.
        if self.query_logs[slot].byte_length() == 0:
            self.query_log_order.append(slot)

    def log_result(mut self, interp: Raw, slot: Int):
        self.note_query_log(slot)
        var text = external_call["Tcl_GetString", Raw](
            external_call["Tcl_GetObjResult", Raw](interp)
        )
        self.query_logs[slot] += StringSlice(
            unsafe_from_utf8=Span(unsafe_ptr=text, length=external_call["strlen", Int](text))
        )
        self.query_logs[slot] += "\n"

    def fail(mut self, interp: Raw, command: String, error: Error) -> Int32:
        var message = command + ": " + String(error)
        if String(error).startswith("unsupported ") and self.unsupported == "":
            self.unsupported = message
        result(interp, message)
        return 1


@fieldwise_init
struct _RegisteredCommand(Movable):
    var state: Raw
    # The command's OpenSees name and table row, resolved when it is registered.
    var name: String
    var spec: CommandSpec
    var callback: Command


def _command_name(registered: String) -> String:
    # The OpenSees command a registered Tcl command runs.
    if registered == "strut_begin_pattern":
        return "pattern"
    if registered == "strut_session_time_series":
        return "timeSeries"
    if registered.startswith("::"):
        return String(registered[byte=2:])
    return registered.copy()


def _release_command(context: Raw):
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    registration.unsafe_deinit_pointee()
    registration.unsafe_free()


def _update_random_parameter(mut state: TclReliability, parameter: Int, value: Float64) raises:
    for variable in state.random_parameters.keys():
        if state.random_parameters[variable] == parameter:
            state.variables[variable].value = value


def _builder_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    var spec = registration[].spec
    try:
        state[].session.prepare_command(spec)
        var args = TclArgs(interp, words, Int(count))
        if state[].reliability.enabled:
            # Sampling issues these queries for every point. They only read the
            # builder's parameter tables. Keep Tcl dispatch so command traces
            # and user-defined wrappers still observe each call.
            if command == "getParamValue" or command == "getParamTags":
                var reply = domain_query(state[].session.builder, command, args, False)
                render_query_reply(interp, spec, reply)
                return 0
            if command == "updateParameter" and not state[].session.opened and count == 3:
                var parameter = args.integer(1)
                if is_plain_parameter(state[].session.builder, parameter):
                    var value = args.number(2)
                    state[].session.builder.analysis_state.parameter_values[parameter] = value
                    state[].session.settings_changed = True
                    _update_random_parameter(state[].reliability, parameter, value)
                    result(interp, "")
                    return 0
        if command in ["analysis", "algorithm"]:
            # Match staged Tcl when a hash follows the analysis or algorithm type.
            for i in range(2, args.count()):
                if args.token(i).startswith("#"):
                    args.size = i
                    break
        if command == "strut_log_puts":
            var message = args.word(1)
            if args.integer(2) == 1:
                message += "\n"
            write_diagnostic(message)
            result(interp, "")
            return 0
        if command == "sensitivityIntegrator":
            result(interp, "")
            return 0
        if command == "setMaxOpenFiles":
            if args.count() < 2:
                raise Error("setMaxOpenFiles expects a file limit")
            _ = args.integer(1)
            write_diagnostic("setMaxOpenFiles FAILED: - command not available on this machine\n")
            result(interp, "")
            return 0
        if command == "logFile":
            if not configure_log(args):
                return 1
            return eval(interp, LOG_PUTS)
        if command in ["start", "stop", "setPrecision"]:
            if not tcl_timer_command(command, args):
                return 1
            result(interp, "")
            return 0
        if command == "strut_end_pattern":
            state[].session.end_pattern()
            return 0
        if is_serial_command(command):
            var response = state[].runtime.apply(command)
            render_reply(interp, response)
            return 0
        if command == "defaultUnits":
            set_default_units(interp, args)
            state[].model_metadata.set_units(args)
            return 0
        if command in ["print", "printModel"]:
            print_tcl_model(state[].session, state[].model_metadata, args)
            result(interp, "")
            return 0
        if command == "generateInterfacePoints":
            state[].session.check_builder_command(command, args)
            var tag = generate_interface_points(state[].session.builder, args)
            var message = String()
            if tag:
                message = String(tag.value())
                while message.byte_length() < 10:
                    message = " " + message
            result(interp, message)
            return 0
        var previous_mode = state[].session.commands.tester_mode()
        if command == "wipe":
            state[].finish_domain(interp)
            state[].next_recorder_output = 0
        if command in ["patch", "layer", "fiber", "Hfiber"]:
            state[].session.check_builder_command(command, args)
            handle_fiber_body_command(args, command)
            return 0
        if command == "parameter" and args.count() >= 3 and args.token(2) == "randomVariable":
            expect(state[].reliability.enabled, "random-variable parameter requires reliability")
            expect(args.count() >= 4, "random-variable parameter requires a variable tag")
            var parameter = args.integer(1)
            var variable = args.integer(3)
            expect(variable in state[].reliability.variables, "unknown random variable")
            var status: Int32
            if args.count() == 4:
                status = eval(
                    interp,
                    "parameter "
                    + String(parameter)
                    + " "
                    + String(state[].reliability.variables[variable].value),
                )
            else:
                var binding: List[Raw] = [words[unsafe_offset=0], words[unsafe_offset=1]]
                for i in range(4, args.count()):
                    binding.append(words[unsafe_offset=i])
                status = external_call["Tcl_EvalObjv", Int32](
                    interp, len(binding), binding.unsafe_ptr(), Int32(0)
                )
            if status == 0:
                state[].reliability.random_parameters[variable] = parameter
            return status
        if command == "recorderValue":
            var value = state[].recorder_value(args)
            render_reply(interp, Reply(value), "%35.8f", "", round_trip_width=35)
            return 0
        var algorithm_recorder = command == "algorithmRecorder"
        if algorithm_recorder:
            if not state[].session.query_algorithm_configured:
                result(interp, "")
                return 0
            if args.count() >= 2 and args.token(1) == "increments":
                result(interp, "-1")
                return 1
            require(
                state[].session.builder.analysis_state.linear_algorithm
                or state[].session.builder.analysis_state.algorithm.algorithm_tag
                in [
                    AnalysisAlgorithmTag.Newton,
                    AnalysisAlgorithmTag.ModifiedNewton,
                    AnalysisAlgorithmTag.ModifiedNewtonInitial,
                    AnalysisAlgorithmTag.ModifiedNewtonHall,
                    AnalysisAlgorithmTag.ModifiedNewtonSecant,
                    AnalysisAlgorithmTag.KrylovNewton,
                    AnalysisAlgorithmTag.NewtonLineSearch,
                    AnalysisAlgorithmTag.BFGS,
                    AnalysisAlgorithmTag.BFGSInitial,
                    AnalysisAlgorithmTag.BFGSSecant,
                    AnalysisAlgorithmTag.Broyden,
                ],
                "algorithmRecorder algorithm",
            )
            require(
                args.count() >= 2
                and args.token(1) in ["Node", "Element", "EnvelopeNode", "EnvelopeElement"],
                "algorithmRecorder type",
            )
            command = "recorder"
            spec = command_spec(command)
        var recorder_start = len(state[].session.builder.input.recorders)
        var recorder_tag = state[].session.recorder_tag
        var recorder_changed = state[].session.recorder_changed
        var settings_changed = state[].session.settings_changed
        if command == "recorder":
            state[].session.check_builder_command(command, args)
            if state[].track_modal(interp, words, Int(count)):
                result(interp, String(state[].session.next_recorder_tag()))
                return 0
        var reply = state[].session.dispatch_command(spec, command, args, TclHost(args))
        if command == "randomNumberGenerator":
            state[].reliability.random_generator_configured = True
        if command == "wipe":
            state[].session.reliability_enabled = state[].reliability.enabled
        if command == "updateParameter" and state[].reliability.enabled:
            _update_random_parameter(state[].reliability, args.integer(1), args.number(2))
        if command == "model":
            if not state[].runtime.model_declared:
                _register(
                    interp,
                    registration[].state,
                    registration[].callback,
                    ["IGA", "generateInterfacePoints"],
                )
            state[].runtime.declare_model(interp)
        if command == "IGA":
            # Tcl preserves the result of the factory's speculative numeric parse.
            return 0
        var current_mode = state[].session.commands.tester_mode()
        if previous_mode != current_mode:
            for name in state[].session.commands.commands_for_tester(previous_mode):
                _ = eval(interp, "rename " + name + " {}")
            var commands = state[].session.commands.commands_for_tester(current_mode)
            _register(interp, registration[].state, _tester_callback, commands)
        if command == "recorder":
            if algorithm_recorder:
                for i in range(recorder_start, len(state[].session.builder.input.recorders)):
                    state[].session.builder.input.recorders[i].algorithm_iteration = True
            try:
                state[].track_recorder(args, recorder_start)
            except error:
                while len(state[].session.builder.input.recorders) > recorder_start:
                    _ = state[].session.builder.input.recorders.pop()
                state[].session.recorder_tag = recorder_tag
                state[].session.recorder_changed = recorder_changed
                state[].session.settings_changed = settings_changed
                raise error
        if command in ["getNodeLoadData", "getEleLoadData"]:
            render_load_data(interp, reply)
        elif command == "nodeBounds" and len(state[].session.builder.nodes) == 0:
            render_reply(interp, reply, "%g")
        else:
            render_query_reply(interp, spec, reply)
        return 0
    except error:
        return state[].fail(interp, command, error)


def _tester_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    ref command = registration[].name
    try:
        var args = TclArgs(interp, words, Int(count))
        var reply = state[].session.dispatch_command(
            registration[].spec, command, args, TclHost(args)
        )
        render_tester_result(interp, reply)
        return 0
    except error:
        return state[].fail(interp, command, error)


def _session_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    ref command = registration[].name
    var spec = registration[].spec
    var id = spec.id
    try:
        state[].session.prepare_command(spec)
        var args = TclArgs(interp, words, Int(count))
        # analyze, getTime and single-value node queries run in every step of
        # a live loop, so they skip the generic dispatch and reply rendering.
        if id == CommandId.Analyze:
            state[].analyze(interp, args, spec.log_slot)
            return 0
        if id == CommandId.GetTime and count == 1:
            var time = state[].session.reported_transient_time.or_else(state[].session.time)
            var text = NumberText(FIXED, time)
            text.set_result(interp)
            if state[].session.live:
                state[].note_query_log(spec.log_slot)
                text.append_line(state[].query_logs[spec.log_slot])
            return 0
        if id == CommandId.NodeDisp or id == CommandId.NodeVel or id == CommandId.NodeAccel:
            var field = 0 if id == CommandId.NodeDisp else (1 if id == CommandId.NodeVel else 2)
            var value = 0.0
            if state[].session.try_node_value(field, args, value):
                var text = NumberText(FIXED_35_20, value, round_trip_width=35)
                text.set_result(interp)
                if state[].session.live:
                    state[].note_query_log(spec.log_slot)
                    text.append_line(state[].query_logs[spec.log_slot])
                return 0
        if id == CommandId.Exit or id == CommandId.Quit:
            state[].exit_code = request_tcl_exit(args)
            return 1
        var time_format = String()
        if id == CommandId.GetTime:
            time_format = time_result_format(args)
            args.size = 1
        if id == CommandId.Reliability or id == CommandId.WipeReliability:
            var enabled = id == CommandId.Reliability
            state[].reliability.update(interp, enabled)
            state[].session.reliability_enabled = enabled
            state[].reliability.session = None
            if enabled:
                state[].reliability.session = Pointer(to=state[].session).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
            for command_name in definition_commands():
                if enabled:
                    _register(interp, registration[].state, _builder_callback, [command_name])
                else:
                    var name = command_name.copy()
                    _ = external_call["Tcl_DeleteCommand", Int32](
                        interp, name.as_c_string_span().ptr()
                    )
            if not enabled:
                state[].session.builder.stochastic.clear_definitions()
            result(interp, "")
            return 0
        if id == CommandId.NodeDOFs and not state[].session.query_numbered:
            result(interp, "")
            return -1
        if (
            id == CommandId.TestIter or id == CommandId.TestNorm or id == CommandId.TestNorms
        ) and not (
            state[].session.builder.analysis_state.has_test
            or (
                (
                    state[].session.builder.analysis_state.static_analysis
                    or state[].session.builder.analysis_state.transient_analysis
                )
                and not state[].session.builder.analysis_state.linear_algorithm
            )
        ):
            result(interp, "")
            return 1
        if id == CommandId.FindNodeWithID:
            var reply = state[].session.dispatch_command(spec, command, args, TclHost(args))
            render_reply(interp, reply)
            if len(reply.value[List[Int]]):
                result(interp, result_string(interp) + " ")
            return 0
        if id == CommandId.TestNorm or id == CommandId.TestNorms or id == CommandId.NodeDOFs:
            var reply = state[].session.dispatch_command(spec, command, args, TclHost(args))
            if id == CommandId.NodeDOFs:
                render_reply(interp, reply)
                result(interp, result_string(interp) + " ")
            else:
                render_query_reply(interp, spec, reply)
            return 0
        if id == CommandId.Initialize or id == CommandId.Record:
            var has_modal_recorder = state[].has_active_modal_recorders()
            _ = state[].session.dispatch_command(spec, command, args, TclHost(args))
            if id == CommandId.Initialize:
                state[].session.record_current(False)
            if has_modal_recorder:
                state[].session.ensure_mode_shapes()
            state[].sample_modes(interp, 1, explicit=True)
            result(interp, "")
            return 0
        if id == CommandId.Remove:
            if args.count() >= 2 and args.token(1) == "cutset":
                expect(state[].reliability.enabled, "remove cutset requires reliability")
                state[].reliability.cutsets.remove(args)
                result(interp, "")
                return 0
            if args.count() >= 2 and args.token(1) == "recorder":
                expect(args.count() >= 3, "remove recorder expects a tag")
                var tag = args.integer(2)
                for i in range(len(state[].modal_recorders)):
                    ref recorder = state[].modal_recorders[i]
                    if recorder.tag == tag:
                        if not recorder.active:
                            return -1
                        recorder.active = False
                        result(interp, "")
                        return 0
            if args.count() == 2 and args.token(1) == "recorders":
                for i in range(len(state[].modal_recorders)):
                    state[].modal_recorders[i].active = False
                state[].modal_time_recording = False
        var reply = state[].session.dispatch_command(spec, command, args, TclHost(args))
        if id == CommandId.Remove and args.token(1) == "recorders":
            for i in range(len(state[].recorder_groups)):
                ref group = state[].recorder_groups[i]
                group.sink.value()[].close()
                group.active = False
        if id == CommandId.GetTime:
            render_reply(interp, reply, time_format)
        else:
            render_query_reply(interp, spec, reply)
        if id == CommandId.Remove and not state[].session.opened:
            # Each group owns the sink its recorder inputs point to. Free a
            # group only once the builder has dropped those inputs; other
            # removals keep recording, as in OpenSees.
            if args.token(1) == "recorders":
                state[].release_unused_recorder_groups()
        if state[].session.live and spec.log_slot >= 0:
            state[].log_result(interp, spec.log_slot)
        return 0
    except error:
        return state[].fail(interp, command, error)


def _file_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    try:
        if command == "strut_session_file_base":
            result(interp, state[].session.source.case_dir)
            return 0
        expect(count == 2, "expected a path")
        var name = word(words, 1)
        if command == "strut_session_read_path":
            result(interp, state[].readable_path(name))
        else:
            if command == "strut_session_write_path":
                for index in range(len(state[].recorder_groups)):
                    require(
                        state[].recorder_groups[index].name != name,
                        "open for writing over a recorder",
                    )
            result(interp, state[].script_path(name))
        return 0
    except error:
        return state[].fail(interp, "open", error)


def _unsupported_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    if command in ["unknown", "::unknown"] and count > 1:
        result(interp, 'invalid command name "' + word(words, 1) + '"')
        return 1
    if command == "strut_unsupported_session":
        return state[].fail(interp, word(words, 1), Error("unsupported session form"))
    if command == "strut_unsupported_file":
        return state[].fail(interp, "file", Error("unsupported subcommand " + word(words, 1)))
    return state[].fail(interp, command, Error("unsupported command"))


def _register(interp: Raw, context: Raw, callback: Command, names: List[String]):
    for name in names:
        var command = _command_name(name)
        var spec = command_spec(command)
        var registration = unsafe_alloc[_RegisteredCommand](1)
        registration.unsafe_write(_RegisteredCommand(context, command^, spec, callback))
        var raw = registration.unsafe_bitcast[UInt8]()
        context.unsafe_bitcast[_TclSessionScript]()[].registrations.append(raw)
        register(interp, name, callback, raw)


def _remove_session_file(path: Raw, _stat: Raw, _kind: Int32, _entry: Raw) -> Int32:
    return external_call["remove", Int32](path)


def run_tcl_session_script(
    input_path: String,
    output_path: String,
    replay_mode: String,
    compute_only: Bool = False,
    backend: String = "",
) raises -> Int:
    var temp_dir = getenv("TMPDIR")
    if temp_dir == "":
        temp_dir = "/tmp"
    var template = temp_dir + "/strut-native-session-XXXXXX"
    var pattern = template.as_c_string_span()
    var created = external_call["mkdtemp", Raw](pattern.ptr())
    if Int(created) == 0:
        raise Error("could not create a temporary Tcl session directory")
    var scratch = tcl_string(created)
    try:
        return _run_tcl_session_script(
            input_path, output_path, replay_mode, compute_only, scratch, backend
        )
    finally:
        var remove_file: def(Raw, Raw, Int32, Raw) thin -> Int32 = _remove_session_file
        # FTW_DEPTH removes children first. FTW_PHYS prevents following symlinks.
        var directory = scratch.as_c_string_span()
        _ = external_call["nftw", Int32](directory.ptr(), remove_file, Int32(16), Int32(9))


def _script_may_query_energy(path: String) -> Bool:
    """Return False only when a standalone Tcl file cannot possibly request fiber/beam energy."""
    try:
        var text = Path(path).read_text().lower()
        return (
            "energy" in text
            or "eleresponse" in text
            or "eval" in text
            or "source" in text
            or "uplevel" in text
        )
    except:
        return True


def _run_tcl_session_script(
    input_path: String,
    output_path: String,
    replay_mode: String,
    compute_only: Bool,
    scratch: String,
    backend: String,
) raises -> Int:
    var script = realpath(input_path)
    var track_energy = _script_may_query_energy(script)
    var state = _TclSessionScript(
        CaseSourceInfo(script.copy(), dirname(script)),
        output_path.copy(),
        replay_mode.copy(),
        compute_only,
        scratch.copy(),
        backend,
        track_energy,
    )
    var interp = create_interpreter()
    var context = Raw(unsafe_from_address=Int(Pointer(to=state)))
    try:
        set_file_context(interp, script)
        var setup = """
            proc pset {args} {
                if {[llength $args] ni {1 2}} {
                    return -code error {wrong # args: should be "pset varName ?newValue?"}
                }
                tailcall set {*}$args
            }
            proc oldputs {args} {
                if {[llength [info commands ::strut_before_log_puts]]} {
                    tailcall ::strut_before_log_puts {*}$args
                }
                tailcall puts {*}$args
            }
            proc strut_session_series_path {path} {
                if {[::strut_session_file pathtype $path] eq "relative"} {
                    set resolved [::strut_session_file normalize [strut_session_file_path $path]]
                    if {[dict exists $::strut_session::writtenFiles $resolved]
                        && [::strut_session_file isfile $resolved]} {
                        return $resolved
                    }
                }
                return $path
            }
            proc strut_session_series_args {args} {
                foreach flag {-filePath -fileTime} {
                    set i [lsearch -exact $args $flag]
                    if {$i >= 0 && $i + 1 < [llength $args]} {
                        incr i
                        lset args $i [strut_session_series_path [lindex $args $i]]
                    }
                }
                return $args
            }
            proc timeSeries {kind args} {
                if {$kind in {Path Series}} {
                    set args [strut_session_series_args {*}$args]
                }
                return [strut_session_time_series $kind {*}$args]
            }
            proc strut_session_pattern {kind args} {
                if {$kind eq "UniformExcitation"} {
                    set i [lsearch -exact $args -accel]
                    if {$i >= 0 && $i + 1 < [llength $args]} {
                        incr i
                        set spec [lindex $args $i]
                        if {[lindex $spec 0] eq "Path"} {
                            lset args $i [strut_session_series_args {*}$spec]
                        }
                    }
                }
                if {$kind in {MultipleSupport MultiSupport MultipleSupportExcitation}} {
                    if {[llength $args] != 2} {
                        return -code error "pattern $kind expects tag body"
                    }
                    lassign $args tag body
                    strut_begin_pattern $kind $tag
                    try {
                        return [uplevel 1 $body]
                    } finally {
                        strut_end_pattern
                    }
                }
                if {$kind ne "Plain"} {
                    return [strut_begin_pattern $kind {*}$args]
                }
                if {[llength $args] < 3} {
                    return -code error "pattern Plain expects tag, series, and body"
                }
                lassign $args tag series option factor
                set body [lindex $args end]
                if {[lindex $series 0] eq "Path"} {
                    set series [strut_session_series_args {*}$series]
                }
                if {[llength $args] == 5 && $option in {-fact -factor}} {
                    strut_begin_pattern $kind $tag $series $option $factor
                } else {
                    strut_begin_pattern $kind $tag $series
                }
                try {
                    uplevel 1 $body
                } finally {
                    strut_end_pattern
                }
            }
            interp alias {} pattern {} strut_session_pattern
            rename file ::strut_session_file
            interp alias {} ::strut_file {} ::strut_session_file
            proc file {subcommand args} {
                if {$subcommand eq "delete"} {
                    return [::strut_io::delete [strut_session_file_base] {*}$args]
                }
                if {$subcommand eq "mkdir"} {
                    foreach name $args {
                        set target [::strut_session_file normalize [strut_session_file_path $name]]
                        ::strut_session_file mkdir $target
                    }
                    return {}
                }
                if {$subcommand eq "exists" && [llength $args] == 1} {
                    return [::strut_session_file exists [strut_session_read_path {*}$args]]
                }
                if {$subcommand ni {dirname tail join extension rootname normalize split pathtype}} {
                    return [strut_unsupported_file $subcommand]
                }
                tailcall ::strut_session_file $subcommand {*}$args
            }
            rename open ::strut_io_open
            rename read ::strut_io_read
            rename close ::strut_io_close
            rename gets ::strut_session_gets
            namespace eval ::strut_session {
                variable readPaths {}
                variable writtenFiles {}
            }
            proc open {path {mode r}} {
                if {[string match |* $path]} {
                    return [strut_unsupported_session "open pipeline"]
                }
                if {$mode eq "r"} {
                    set resolved [strut_session_read_path $path]
                    if {![::strut_session_file isfile $resolved]} {
                        return [strut_unsupported_session "open missing file $path"]
                    }
                } elseif {$mode in {w w+ a a+}} {
                    set resolved [::strut_session_file normalize [strut_session_write_path $path]]
                    ::strut_session_file mkdir [::strut_session_file dirname $resolved]
                } else {
                    return [strut_unsupported_session "open mode $mode"]
                }
                set chan [::strut_io_open $resolved $mode]
                if {$mode ne "r"} {
                    dict set ::strut_session::writtenFiles $resolved 1
                }
                dict set ::strut_session::readPaths $chan $path
                return $chan
            }
            proc read {args} {
                set index [expr {[lindex $args 0] eq "-nonewline"}]
                set chan [lindex $args $index]
                if {![dict exists $::strut_session::readPaths $chan]} {
                    return [strut_unsupported_session "read channel $chan"]
                }
                strut_session_read_path [dict get $::strut_session::readPaths $chan]
                tailcall ::strut_io_read {*}$args
            }
            proc gets {chan args} {
                if {![dict exists $::strut_session::readPaths $chan]} {
                    return [strut_unsupported_session "gets channel $chan"]
                }
                strut_session_read_path [dict get $::strut_session::readPaths $chan]
                tailcall ::strut_session_gets $chan {*}$args
            }
            proc close {chan} {
                if {![dict exists $::strut_session::readPaths $chan]} {
                    return [strut_unsupported_session "close channel $chan"]
                }
                ::strut_io_close $chan
                dict unset ::strut_session::readPaths $chan
                return {}
            }
            rename source ::strut_source
            proc source {path} {
                set resolved $path
                if {[file pathtype $path] eq "relative"} {
                    set resolved [strut_session_series_path $path]
                    if {$resolved eq $path && [info script] ne ""} {
                        set resolved [file join [file dirname [info script]] $path]
                    }
                }
                if {![::strut_session_file isfile $resolved]} {
                    return [strut_unsupported_session "source missing file $path"]
                }
                tailcall ::strut_io::source_script $resolved
            }
        """
        if eval(interp, setup + FILE_PATH_HELPERS) != 0:
            raise Error(result_string(interp))
        _register(
            interp,
            context,
            _unsupported_callback,
            [
                "unknown",
                "exec",
                "interp",
                "loadTk",
                "socket",
                "strut_unsupported_file",
                "strut_unsupported_session",
            ],
        )
        _register(
            interp,
            context,
            _file_callback,
            [
                "strut_session_file_path",
                "strut_session_file_base",
                "strut_session_read_path",
                "strut_session_write_path",
            ],
        )
        _register(
            interp,
            context,
            _builder_callback,
            [
                "model",
                "wipe",
                "getNDM",
                "getNDF",
                "print",
                "printModel",
                "build",
                "version",
                "start",
                "stop",
                "setMaxOpenFiles",
                "sensitivityIntegrator",
                "setPrecision",
                "logFile",
                "strut_log_puts",
                "barrier",
                "partition",
                "send",
                "recv",
                "getPID",
                "getNP",
            ],
        )
        _register(interp, context, _builder_callback, ["node"])
        _register(interp, context, _builder_callback, ["mass"])
        _register(
            interp,
            context,
            _builder_callback,
            [
                "fix",
                "fixX",
                "fixY",
                "fixZ",
                "equalDOF",
                "equalDOF_Mixed",
                "rigidLink",
                "rigidDiaphragm",
            ],
        )
        _register(interp, context, _builder_callback, ["geomTransf"])
        _register(
            interp,
            context,
            _builder_callback,
            [
                "uniaxialMaterial",
                "hystereticBackbone",
                "limitCurve",
                "unloadingRule",
                "stiffnessDegradation",
                "strengthDegradation",
            ],
        )
        _register(interp, context, _builder_callback, ["nDMaterial"])
        _register(
            interp,
            context,
            _builder_callback,
            ["plasticMaterial", "ysEvolutionModel", "yieldSurface_BC", "cyclicModel"],
        )
        _register(interp, context, _builder_callback, ["updateMaterialStage", "updateMaterials"])
        _register(
            interp, context, _builder_callback, ["section", "patch", "layer", "fiber", "Hfiber"]
        )
        _register(interp, context, _builder_callback, ["frictionModel"])
        _register(
            interp,
            context,
            _builder_callback,
            ["element", "beamIntegration", "block2D", "block3D", "damageModel"],
        )
        _register(
            interp,
            context,
            _builder_callback,
            [
                "damping",
                "rayleigh",
                "region",
                "setElementRayleighDampingFactors",
                "setElementRayleighFactors",
            ],
        )
        _register(
            interp,
            context,
            _builder_callback,
            [
                "getNodeTags",
                "nodeBounds",
                "getEleClassTags",
                "eleType",
                "getEleTags",
                "getNumElements",
                "stripXML",
                "ShallowFoundationGen",
                "PySimple1Gen",
                "TzSimple1Gen",
                "convertBinaryToText",
                "convertTextToBinary",
                "printGID",
                "defaultUnits",
                "database",
                "save",
                "restore",
                "nodeCoord",
                "setNodeCoord",
                "nodeMass",
                "eleNodes",
                "getLoadFactor",
                "getNodeLoadTags",
                "getNodeLoadData",
                "getEleLoadTags",
                "getEleLoadClassTags",
                "getEleLoadData",
                "getParamTags",
                "getParamValue",
                "getCrdTransfTags",
                "sectionTag",
                "sectionWeight",
                "sectionLocation",
                "getFixedNodes",
                "getFixedDOFs",
                "getConstrainedNodes",
                "getConstrainedDOFs",
                "getRetainedNodes",
                "getRetainedDOFs",
            ],
        )
        _register(
            interp,
            context,
            _builder_callback,
            [
                "strut_session_time_series",
                "strut_begin_pattern",
                "strut_end_pattern",
                "groundMotion",
                "imposedMotion",
                "imposedSupportMotion",
            ],
        )
        _register(interp, context, _builder_callback, ["load", "eleLoad", "sp"])
        _register(
            interp,
            context,
            _builder_callback,
            ["parameter", "addToParameter", "updateParameter"],
        )
        _register(
            interp, context, _builder_callback, ["recorder", "algorithmRecorder", "recorderValue"]
        )
        _register(
            interp,
            context,
            _builder_callback,
            [
                "analysis",
                "constraints",
                "algorithm",
                "integrator",
                "test",
                "system",
                "numberer",
                "wipeAnalysis",
                "modalDamping",
                "modalDampingQ",
            ],
        )
        _register(
            interp,
            context,
            _session_callback,
            [
                "analyze",
                "eigen",
                "numIter",
                "numFact",
                "solveCPU",
                "accelCPU",
                "totalCPU",
                "printA",
                "printB",
                "systemSize",
                "nodeDOFs",
                "findNodeWithID",
                "testIter",
                "testNorm",
                "testNorms",
                "modalProperties",
                "sdfResponse",
                "responseSpectrumAnalysis",
                "nodeEigenvector",
                "exit",
                "quit",
                "setParameter",
                "reset",
                "initialize",
                "record",
                "nodeDisp",
                "nodeVel",
                "nodePressure",
                "nodeResponse",
                "nodeUnbalance",
                "nodeAccel",
                "setNodeDisp",
                "setNodeVel",
                "setNodeAccel",
                "nodeReaction",
                "reliability",
                "wipeReliability",
                "InitialStateAnalysis",
                "sensitivityAlgorithm",
                "computeGradients",
                "sensNodeDisp",
                "sensNodeVel",
                "sensNodeAccel",
                "sensNodePressure",
                "sensLambda",
                "sensSectionForce",
                "reactions",
                "domainChange",
                "updateElementDomain",
                "getTime",
                "prp",
                "vup",
                "vpn",
                "vrp",
                "projection",
                "plane",
                "port",
                "fill",
                "viewWindow",
                "display",
                "viewPort",
                "setTime",
                "setCreep",
                "loadConst",
                "eleForce",
                "eleResponse",
                "eleDynamicalForce",
                "basicForce",
                "basicDeformation",
                "localForce",
                "sectionForce",
                "sectionDeformation",
                "sectionDisplacement",
                "basicStiffness",
                "sectionStiffness",
                "sectionFlexibility",
                "remove",
            ],
        )
        var code = eval(interp, "::strut_io::source_script $::strut_io_entry")
        if state.unsupported != "":
            raise Error("unsupported: " + state.unsupported)
        if code != 0 and not state.exit_code:
            raise Error(result_string(interp))
        if state.exit_code:
            # TCL_CANCEL_UNWIND still prevents evaluation on the script interpreter.
            # Recorder formatting needs Tcl's format command after the solver has stopped.
            var formatting_interp = create_interpreter()
            try:
                state.finish_domain(formatting_interp)
            finally:
                external_call["Tcl_DeleteInterp", NoneType](formatting_interp)
        else:
            state.finish_domain(interp)
        state.finish_output()
        return state.exit_code.or_else(0)
    finally:
        external_call["Tcl_DeleteInterp", NoneType](interp)
        for registration in state.registrations:
            _release_command(registration)
