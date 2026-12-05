from frontends.opensees.reply import Reply
from tag_types import AnalysisAlgorithmTag, IntegratorTypeTag
from frontends.opensees.commands.stochastic_process import definition_commands
from frontends.opensees.commands.log_file import configure_log, write_diagnostic
from .files import (
    TclFileJournal,
    FILE_JOURNAL,
    LOG_PUTS,
    enable_file_journal,
    finish_tcl_journal,
    read_file_journal,
    save_tcl_file,
)
from std.ffi import external_call
from std.memory.alloc import unsafe_alloc
from std.os import getenv
from std.os.path import dirname, realpath
from std.pathlib import Path
from solver.run_case.input_types import RecorderInput
from solver.run_case.recorder.output import RecorderTarget, recorder_filename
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
from .recorder_metadata import json_string
from .fiber_body import handle_fiber_body_command
from frontends.opensees.commands.process_timer import tcl_timer_command
from .recorder_envelope import envelope_rows as reduce_envelope_rows
from .runtime import TclRuntime, is_serial_command
from .reliability import TclReliability
from .host import TclHost
from .model_print import print_tcl_model
from frontends.opensees.commands.interface_points import generate_interface_points
from frontends.opensees.commands.model_print import ModelMetadata
from .reply import (
    set_default_units,
    render_load_data,
    render_reply,
    render_tester_result,
    value_list,
)


struct _RecorderGroup(Movable):
    var tag: Int
    var name: String
    var time_file: String
    var algorithm_iteration: Bool
    var category: String
    var include_time: Bool
    var files: List[String]
    var lower_force: Bool
    var start_step: Int
    var envelope_start: Int
    var envelope_reset: Optional[Int]
    var last_explicit_time: Float64
    var explicit: List[Tuple[Int, Float64, String]]

    def __init__(out self, tag: Int, var name: String, include_time: Bool, start_step: Int):
        self.tag = tag
        self.name = name^
        self.time_file = ""
        self.algorithm_iteration = False
        self.category = ""
        self.include_time = include_time
        self.files = []
        self.lower_force = False
        self.start_step = start_step
        self.envelope_start = 0
        self.envelope_reset = None
        self.last_explicit_time = 0.0
        self.explicit = []


def check_recorder_path(name: String) raises:
    require(name != "", "interactive recorder without -file")
    var relative = String(name[byte=1:]) if name.startswith("/") else name.copy()
    for component in relative.split("/"):
        var part = String(component)
        require(part != "" and part != "." and part != "..", "interactive recorder filename")
    for byte in name.as_bytes():
        expect(byte != 0, "NUL in interactive recorder filename")


comptime MODAL_TIME_RECORDER = "__tcl_modal_recording"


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
    var converted_file: Bool
    var reliability: TclReliability
    var analyzed: Bool
    var committed_steps: Int
    var domain_replay: Bool
    var output: String
    var scratch: String
    var domain: Int
    var recorder_groups: List[_RecorderGroup]
    var modal_recorders: List[_ModalRecorder]
    var modal_time_recording: Bool
    var queries: Dict[String, String]
    var metadata: List[String]
    var model_metadata: ModelMetadata
    var registrations: List[Raw]
    var written_paths: List[String]
    var journal_files: Bool

    def __init__(
        out self,
        var source: CaseSourceInfo,
        var output: String,
        replay_mode: String,
        compute_only: Bool,
        var scratch: String,
        journal_files: Bool,
    ):
        self.output = output^
        self.scratch = scratch^
        self.domain = 1
        self.recorder_groups = []
        self.modal_recorders = []
        self.modal_time_recording = False
        self.queries = {}
        self.metadata = []
        self.model_metadata = ModelMetadata()
        self.registrations = []
        self.written_paths = []
        self.journal_files = journal_files
        self.session = OpenSeesSession(
            source^, self.scratch + "/1", replay_mode != "", compute_only, scoped_patterns=True
        )
        self.domain_replay = replay_mode == "domains"
        self.next_recorder_output = 0
        self.unsupported = ""
        self.exit_code = None
        self.converted_file = False
        self.runtime = TclRuntime()
        self.reliability = TclReliability()
        self.analyzed = False
        self.committed_steps = 0

    def track_modal(mut self, interp: Raw, words: Words, n: Int) raises -> Bool:
        if n < 3 or word(words, 1) != "Node":
            return False
        var response = word(words, n - 1)
        var response_index = n - 1
        var mode = 0
        if not response.startswith("eigen"):
            if n < 4 or word(words, n - 2) != "eigen":
                return False
            response_index = n - 2
            mode = integer(interp, words, n - 1)
        elif response != "eigen":
            var parts = response.split(" ")
            require(len(parts) == 2, "Node eigen recorder mode")
            mode = Int(parts[1])
        require(self.session.live, "Node eigen recorder outside replay mode")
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
                for tag in range(first, last + 1):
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
            Path(name).write_text("")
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
            with open(recorder.name, "a") as output:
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

    def track_recorder(mut self, words: Words, count: Int, start: Int) raises:
        if self.session.compute_only or start == len(self.session.builder.input.recorders):
            return
        var name = String()
        var include_time = False
        var series = -1
        for i in range(2, count - 1):
            var flag = word(words, i)
            if flag in ["-file", "-xml"]:
                name = word(words, i + 1)
            elif flag in ["-time", "-load"]:
                include_time = True
            elif flag == "-timeSeries":
                series = Int(word(words, i + 1))
        check_recorder_path(name)
        for i in range(len(self.recorder_groups)):
            require(self.recorder_groups[i].name != name, "reused interactive recorder filename")
        var group = _RecorderGroup(
            self.session.recorder_tag - 1, name^, include_time, self.committed_steps
        )
        for i in range(start, len(self.session.builder.input.recorders)):
            ref rec = self.session.builder.input.recorders[i]
            if self.session.live and series >= 0:
                rec.time_series_tag = series
            var stem = "__tcl_recorder_" + String(self.next_recorder_output)
            self.next_recorder_output += 1
            rec.output = stem
            rec.raw_envelope = rec.type_tag in [
                RecorderTypeTag.EnvelopeNodeDisplacement,
                RecorderTypeTag.EnvelopeNodeAcceleration,
                RecorderTypeTag.EnvelopeElementForce,
                RecorderTypeTag.EnvelopeElementLocalForce,
            ]
            if i == start:
                group.algorithm_iteration = rec.algorithm_iteration
                if include_time:
                    rec.query_time = True
                    group.time_file = stem + "_time.out"
            if rec.type_tag in [
                RecorderTypeTag.NodeDisplacement,
                RecorderTypeTag.NodeReaction,
                RecorderTypeTag.NodeVelocity,
                RecorderTypeTag.NodeAcceleration,
                RecorderTypeTag.EnvelopeNodeDisplacement,
                RecorderTypeTag.EnvelopeNodeAcceleration,
            ]:
                var tag = self.session.builder.input.recorder_nodes_pool[rec.node_offset]
                group.files.append(recorder_filename[RecorderTarget.Node](stem, tag))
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
                    group.category = "node_reaction"
            elif rec.type_tag == RecorderTypeTag.Drift:
                group.files.append(
                    recorder_filename[RecorderTarget.Drift](stem, rec.i_node, rec.j_node)
                )
                group.category = "drift"
            else:
                require(rec.element_count == 1, "interactive recorder " + word(words, count - 1))
                var tag = self.session.builder.input.recorder_elements_pool[rec.element_offset]
                var section_response = rec.type_tag in [
                    RecorderTypeTag.SectionForce,
                    RecorderTypeTag.SectionDeformation,
                    RecorderTypeTag.SectionFiberStressStrain,
                ]
                var section = 0
                if section_response:
                    require(rec.section_count == 1, "interactive multi-section recorder")
                    section = self.session.builder.input.recorder_sections_pool[rec.section_offset]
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
                elif rec.type_tag == RecorderTypeTag.ElementForce:
                    group.category = "element_force"
                    group.lower_force = self.session.builder.dimension == 1
                    if group.lower_force:
                        for element in self.session.builder.input.elements:
                            if element.id == tag and element.type == "twoNodeLinkSection":
                                group.lower_force = False
                                break
                else:
                    require(False, "interactive recorder " + word(words, count - 1))
                group.files.append(
                    recorder_filename[RecorderTarget.Section](
                        stem, tag, section
                    ) if section_response else recorder_filename[RecorderTarget.Element](stem, tag)
                )
        self.recorder_groups.append(group^)

    def record_static(mut self, interp: Raw) raises:
        for index in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[index]
            if group.algorithm_iteration:
                continue
            var row: List[Float64] = []
            var active = False
            for rec in self.session.builder.input.recorders:
                if rec.output == MODAL_TIME_RECORDER:
                    continue
                var file = String()
                if rec.type_tag == RecorderTypeTag.NodeDisplacement:
                    var tag = self.session.builder.input.recorder_nodes_pool[rec.node_offset]
                    file = recorder_filename[RecorderTarget.Node](rec.output, tag)
                elif rec.type_tag == RecorderTypeTag.ElementForce:
                    var tag = self.session.builder.input.recorder_elements_pool[rec.element_offset]
                    file = recorder_filename[RecorderTarget.Element](rec.output, tag)
                else:
                    require(False, "explicit static record response")
                if file not in group.files:
                    continue
                active = True
                require(rec.delta_t == 0.0, "explicit static record with -dT")
                if rec.type_tag == RecorderTypeTag.NodeDisplacement:
                    var tag = self.session.builder.input.recorder_nodes_pool[rec.node_offset]
                    var values: List[Float64] = []
                    if self.session.opened:
                        var response = self.session.solver.node_state(tag)
                        swap(values, response.values)
                    else:
                        values.resize(self.session.builder.nodes[tag].ndf, 0.0)
                    for i in range(rec.dof_count):
                        var dof = self.session.builder.input.recorder_dofs_pool[rec.dof_offset + i]
                        row.append(values[dof - 1])
                else:
                    var tag = self.session.builder.input.recorder_elements_pool[rec.element_offset]
                    var values: List[Float64] = []
                    if self.session.opened:
                        values = self.session.solver.element_response(tag, "element_force")
                        for i in range(len(values)):
                            if not group.lower_force or i % 2 == 0:
                                row.append(values[i])
                    else:
                        values.resize(2 * self.session.builder.dofs, 0.0)
                        for value in values:
                            row.append(value)
            if active:
                group.last_explicit_time = self.session.time
                group.explicit.append(
                    (
                        self.committed_steps - group.start_step,
                        self.session.time,
                        value_list(interp, row, 0, len(row), "%.17g") + "\n",
                    )
                )

    def recorder_value(mut self, interp: Raw, args: TclArgs) raises -> Float64:
        expect(args.count() >= 3, "recorderValue expects recorder tag and column")
        var tag = args.integer(1)
        var column = args.integer(2) - 1
        var offset = args.integer(3) if args.count() >= 4 else 0
        expect(column >= 0, "recorderValue columns start at one")
        if self.session.opened:
            self.session.solver.flush_recorders()
        for index in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[index]
            if group.tag != tag:
                continue
            require(not group.algorithm_iteration, "recorderValue algorithm recorder")
            var envelope = group.category.startswith("envelope_")
            if envelope:
                expect(0 <= offset <= 2, "recorderValue envelope row offset")
                var text = self.raw_recorder_text(interp, group)
                var rows = self.envelope_rows(group, text)
                if len(rows[0]) <= column:
                    return 0.0
                if args.count() >= 5 and args.token(4) == "-reset":
                    # The reference keeps the old values until a new sample arrives.
                    var sample_count = len(text.strip().split("\n"))
                    if group.envelope_reset and group.envelope_reset.value() < sample_count:
                        group.envelope_start = group.envelope_reset.value()
                    group.envelope_reset = sample_count
                return rows[2 - offset][column]
            var text = self.raw_recorder_text(interp, group)
            if text.strip() == "":
                return 0.0
            if group.include_time:
                if column == 0:
                    var path = Path(self.session.output + "/" + group.time_file)
                    var sample_time = 0.0
                    var samples = 0
                    if path.exists():
                        var times = path.read_text().split()
                        samples = len(times)
                        if samples > 0:
                            sample_time = Float64(times[samples - 1])
                    if len(group.explicit) > 0:
                        var (index, _, _) = group.explicit[len(group.explicit) - 1].copy()
                        if index >= samples:
                            return group.last_explicit_time
                    return sample_time
                column -= 1
            var lines = text.strip().split("\n")
            var row = lines[len(lines) - 1].split()
            return Float64(row[column]) if column < len(row) else 0.0
        raise Error("unknown recorder tag")

    def envelope_rows(self, group: _RecorderGroup, text: String) raises -> List[List[Float64]]:
        var times = String()
        if group.include_time and text.strip().byte_length() > 0:
            times = Path(self.session.output + "/" + group.time_file).read_text()
        return reduce_envelope_rows(
            text, times, group.include_time, group.envelope_start, group.envelope_reset
        )

    def recorder_text(
        self, interp: Raw, group: _RecorderGroup, include_time: Bool = False
    ) raises -> String:
        if not group.category.startswith("envelope_"):
            return self.raw_recorder_text(interp, group, include_time and group.include_time)
        var raw = self.raw_recorder_text(interp, group)
        var output = String()
        for row in self.envelope_rows(group, raw):
            if len(row) > 0:
                if group.include_time and not include_time:
                    var responses: List[Float64] = []
                    for column in range(1, len(row), 2):
                        responses.append(row[column])
                    output += value_list(interp, responses, 0, len(responses), "%.17g") + "\n"
                else:
                    output += value_list(interp, row, 0, len(row), "%.17g") + "\n"
        return output^

    def raw_recorder_text(
        self, interp: Raw, group: _RecorderGroup, include_time: Bool = False
    ) raises -> String:
        var columns: List[List[String]] = []
        for name in group.files:
            var file = Path(self.session.output + "/" + name)
            var lines: List[String] = []
            if file.exists():
                var contents = file.read_text()
                for line_slice in contents.split("\n"):
                    if line_slice.byte_length() != 0:
                        lines.append(String(line_slice))
            columns.append(lines^)
        var times: List[Float64] = []
        if include_time and len(columns[0]):
            var contents = Path(self.session.output + "/" + group.time_file).read_text()
            for token in contents.split():
                times.append(Float64(token))
            expect(len(times) == len(columns[0]), "inconsistent recorder sample times")
        var buffer = String()
        var explicit = 0
        for j in range(len(columns[0]) + 1):
            while explicit < len(group.explicit) and group.explicit[explicit][0] == j:
                if include_time:
                    buffer += String(group.explicit[explicit][1]) + " "
                buffer += group.explicit[explicit][2]
                explicit += 1
            if j == len(columns[0]):
                break
            var row: List[Float64] = []
            if include_time:
                row.append(times[j])
            for i in range(len(columns)):
                expect(len(columns[i]) == len(columns[0]), "inconsistent recorder histories")
                var step = 2 if group.lower_force else 1
                var column = 0
                for part in columns[i][j].split(" "):
                    if part.byte_length() != 0:
                        if column % step == 0:
                            row.append(Float64(part))
                        column += 1
            var fmt = (
                "%.15g" if not self.session.live
                and group.category.startswith("envelope_node_") else "%.17g"
            )
            buffer += value_list(interp, row, 0, len(row), fmt) + "\n"
        return buffer^

    def scratch_path(self, name: String) raises -> String:
        require(name != "" and not name.startswith("/") and not name.startswith("|"), "open path")
        for component in name.split("/"):
            require(String(component) != "..", "open path outside the script directory")
        return self.scratch + "/io/" + name

    def writable_path(mut self, name: String, mode: String) raises -> String:
        var path = self.scratch_path(name)
        for i in range(len(self.recorder_groups)):
            require(self.recorder_groups[i].name != name, "open for writing over a recorder")
        make_output_dir(dirname(path))
        if mode != "w" and not Path(path).exists():
            var original = Path(self.session.source.case_dir + "/" + name)
            if original.exists():
                Path(path).write_text(original.read_text())
        if name not in self.written_paths:
            self.written_paths.append(name.copy())
        return path

    def readable_path(mut self, interp: Raw, name: String) raises -> String:
        for i in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[i]
            if group.name != name:
                continue
            if self.session.opened:
                self.session.solver.flush_recorders()
            var path = self.session.output + "/published/" + name
            make_output_dir(dirname(path))
            Path(path).write_text(self.recorder_text(interp, group, include_time=True))
            return path
        for i in range(len(self.modal_recorders)):
            ref recorder = self.modal_recorders[i]
            if recorder.name == name:
                return name.copy()
        var scratch = self.scratch_path(name)
        if Path(scratch).exists():
            return scratch
        return self.session.source.case_dir + "/" + name

    def publish_recorder(
        self, interp: Raw, name: String, text: String, domain_output: Bool
    ) raises -> String:
        var relative = name.copy()
        if name.startswith("/"):
            relative = "__strut_absolute" + name
        if domain_output:
            relative = "__strut_domains/" + String(self.domain) + "/" + relative
        var destination = self.output + "/" + relative
        if self.journal_files:
            save_tcl_file(interp, destination, create_parent=True)
        make_output_dir(dirname(destination))
        Path(destination).write_text(text)
        return relative^

    def finish_domain(mut self, interp: Raw) raises:
        self.session.close_domain()
        for group_index in range(len(self.recorder_groups)):
            ref group = self.recorder_groups[group_index]
            var buffer = self.recorder_text(interp, group)
            if group.name.startswith("/"):
                if self.journal_files:
                    save_tcl_file(interp, group.name)
                Path(group.name).write_text(
                    self.recorder_text(
                        interp, group, include_time=True
                    ) if group.include_time else buffer
                )
            var relative = self.publish_recorder(interp, group.name, buffer, self.session.live)
            if self.session.live:
                self.metadata.append(
                    json_string(relative)
                    + ': {"category": '
                    + json_string(group.category)
                    + ', "include_time": '
                    + ("true" if group.include_time else "false")
                    + "}"
                )
        for i in range(len(self.modal_recorders)):
            ref recorder = self.modal_recorders[i]
            var relative = self.publish_recorder(interp, recorder.name, recorder.text, True)
            self.metadata.append(
                json_string(relative)
                + ': {"category": "modal_eigen", "include_time": '
                + ("true" if recorder.include_time else "false")
                + "}"
            )
        self.modal_recorders.clear()
        self.modal_time_recording = False
        self.recorder_groups.clear()
        self.committed_steps = 0
        self.domain += 1
        self.session.output = self.scratch + "/" + String(self.domain)

    def finish_output(mut self) raises:
        if not self.session.live:
            for name in self.written_paths:
                if name.endswith(".out") and Path(self.scratch_path(name)).exists():
                    var destination = self.output + "/" + name
                    make_output_dir(dirname(destination))
                    Path(destination).write_text(Path(self.scratch_path(name)).read_text())
            return
        make_output_dir(self.output)
        for name in self.queries.keys():
            var path = "__strut_query_" + name + ".out"
            Path(self.output + "/" + path).write_text(self.queries[name])
            self.metadata.append('"' + path + '": {"category": "raw_table"}')
        var index = "{\n"
        for i in range(len(self.metadata)):
            if i > 0:
                index += ",\n"
            index += self.metadata[i]
        Path(self.output + "/.direct_tcl_recorders.json").write_text(index + "\n}\n")

    def fail(mut self, interp: Raw, command: String, error: Error) -> Int32:
        var message = command + ": " + String(error)
        if String(error).startswith("unsupported ") and self.unsupported == "":
            self.unsupported = message
        result(interp, message)
        return 1


@fieldwise_init
struct _RegisteredCommand(Movable):
    var state: Raw
    var name: String
    var callback: Command


def _release_command(context: Raw):
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    registration.unsafe_deinit_pointee()
    registration.unsafe_free()


def _builder_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    if command == "strut_begin_pattern":
        command = "pattern"
    elif command == "strut_session_time_series":
        command = "timeSeries"
    elif command.startswith("::"):
        var unqualified = String(command[byte=2:])
        command = unqualified^
    try:
        var args = TclArgs(interp, words, Int(count))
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
            if state[].journal_files and args.count() > 1:
                save_tcl_file(interp, args.word(1))
            if not configure_log(args):
                return 1
            state[].converted_file = True
            return eval(interp, LOG_PUTS)
        if command in ["start", "stop", "setPrecision"]:
            if not tcl_timer_command(command, args):
                return 1
            state[].converted_file = True
            result(interp, "")
            return 0
        if command == "strut_end_pattern":
            state[].session.end_pattern()
            return 0
        if is_serial_command(command):
            var response = state[].runtime.apply(command)
            state[].converted_file = True
            render_reply(interp, response)
            return 0
        if command == "defaultUnits":
            set_default_units(interp, args)
            state[].model_metadata.set_units(args)
            state[].converted_file = True
            return 0
        if command in ["print", "printModel"]:
            print_tcl_model(state[].session, state[].model_metadata, args)
            state[].converted_file = True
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
            expect(
                count == 1 or (count == 2 and word(words, 1).lower() == "all"),
                "expected wipe ?all?",
            )
            state[].finish_domain(interp)
            state[].next_recorder_output = 0
        if command in ["patch", "layer", "fiber", "Hfiber"]:
            state[].session.check_builder_command(command, args)
            handle_fiber_body_command(args, command)
            return 0
        if command == "parameter" and args.count() >= 3 and args.token(2) == "randomVariable":
            expect(state[].reliability.enabled, "random-variable parameter requires reliability")
            require(args.count() == 4, "random-variable parameter object binding")
            var parameter = args.integer(1)
            var variable = args.integer(3)
            expect(variable in state[].reliability.variables, "unknown random variable")
            var binding = (
                "parameter "
                + String(parameter)
                + " "
                + String(state[].reliability.variables[variable].value)
            )
            var status = eval(interp, binding)
            if status == 0:
                state[].reliability.random_parameters[variable] = parameter
            return status
        if command == "recorderValue":
            var value = state[].recorder_value(interp, args)
            render_reply(interp, Reply(value), "%35.8f", "")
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
        var recorder_start = len(state[].session.builder.input.recorders)
        if command == "recorder":
            state[].session.check_builder_command(command, args)
            if state[].track_modal(interp, words, Int(count)):
                result(interp, String(state[].session.next_recorder_tag()))
                return 0
        var reply = state[].session.dispatch(command, args, TclHost(args))
        if command == "randomNumberGenerator":
            state[].reliability.random_generator_configured = True
        if command == "wipe":
            state[].session.reliability_enabled = state[].reliability.enabled
        if command == "updateParameter" and state[].reliability.enabled:
            var parameter = args.integer(1)
            for variable in state[].reliability.random_parameters.keys():
                if state[].reliability.random_parameters[variable] == parameter:
                    state[].reliability.variables[variable].value = args.number(2)
        if command in [
            "convertBinaryToText",
            "convertTextToBinary",
            "stripXML",
            "ShallowFoundationGen",
            "PySimple1Gen",
            "TzSimple1Gen",
            "printGID",
        ]:
            state[].converted_file = True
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
            state[].track_recorder(words, Int(count), recorder_start)
        if command in ["getParamValue", "nodeCoord", "nodeMass", "getLoadFactor"]:
            render_reply(interp, reply, "%35.20f", "")
            return 0
        if command in ["sectionLocation", "sectionWeight"]:
            if reply.value.isa[List[Float64]]():
                render_load_data(interp, reply)
            else:
                render_reply(interp, reply)
            return 0
        if command in ["getNodeLoadData", "getEleLoadData"]:
            render_load_data(interp, reply)
            return 0
        render_reply(
            interp,
            reply,
            "%g" if command == "nodeBounds" and len(state[].session.builder.nodes) == 0 else "",
        )
        return 0
    except error:
        return state[].fail(interp, command, error)


def _tester_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    try:
        var args = TclArgs(interp, words, Int(count))
        var reply = state[].session.dispatch(command, args, TclHost(args))
        state[].analyzed = True
        render_tester_result(interp, reply)
        return 0
    except error:
        return state[].fail(interp, command, error)


def _session_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    if command.startswith("::"):
        var unqualified = String(command[byte=2:])
        command = unqualified^
    try:
        var args = TclArgs(interp, words, Int(count))
        if command in ["exit", "quit"]:
            state[].exit_code = request_tcl_exit(args)
            return 1
        var format_spec = String()
        if command == "getTime":
            require(count <= 2, "getTime argument count")
            format_spec = "%f" if count == 1 else word(words, 1)
            require(format_spec in ["%f", "%g", "%.17g", "%.15g"], "getTime format " + format_spec)
            args.size = 1
        elif command in ["nodeDisp", "nodeVel", "nodeAccel", "eleForce", "eleResponse"]:
            format_spec = "%.17g" if state[].session.live else "%.15g"
        elif command == "nodeReaction":
            format_spec = "%.17g"
        elif command == "nodePressure":
            format_spec = "%35.20f"
        elif command in ["sensNodeVel", "sensNodeAccel", "sensNodePressure", "sensLambda"]:
            format_spec = "%35.20f"
        elif command in ["solveCPU", "accelCPU", "totalCPU"]:
            format_spec = "%f"
        if command in ["reliability", "wipeReliability"]:
            state[].converted_file = True
            var enabled = command == "reliability"
            state[].reliability.update(interp, enabled)
            state[].session.reliability_enabled = enabled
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
        if command == "nodeDOFs" and not state[].session.query_numbered:
            result(interp, "")
            return -1
        if command in ["testIter", "testNorm", "testNorms"] and not (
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
        if command == "findNodeWithID":
            var reply = state[].session.dispatch(command, args, TclHost(args))
            render_reply(interp, reply)
            if len(reply.value[List[Int]]):
                result(interp, result_string(interp) + " ")
            return 0
        if command in ["testNorm", "testNorms", "nodeDOFs"]:
            var reply = state[].session.dispatch(command, args, TclHost(args))
            if command == "nodeDOFs":
                render_reply(interp, reply)
                result(interp, result_string(interp) + " ")
            else:
                render_reply(interp, reply, "%35.20e", "")
            return 0
        if command == "initialize" or command == "record":
            _ = state[].session.dispatch(command, args, TclHost(args))
            state[].record_static(interp)
            if state[].has_active_modal_recorders():
                state[].session.ensure_mode_shapes()
            state[].sample_modes(interp, 1, explicit=True)
            result(interp, "")
            return 0
        if command == "nodeEigenvector":
            var reply = state[].session.dispatch(command, args, TclHost(args))
            render_reply(interp, reply, "%35.20f", "")
            return 0
        if command == "remove":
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
        if command == "analyze":
            ref builder = state[].session.builder
            if (
                builder.analysis_state.integrator
                and builder.analysis_state.integrator.value().integrator_tag
                == IntegratorTypeTag.DisplacementControl
            ):
                for element in builder.input.elements:
                    require(
                        element.type not in ["ElastomericX", "LeadRubberX"],
                        "live DisplacementControl for element " + element.type,
                    )
            if state[].has_active_modal_recorders():
                state[].session.ensure_mode_shapes()
        var reply = state[].session.dispatch(command, args, TclHost(args))
        render_reply(interp, reply, format_spec)
        if command == "reset":
            for i in range(len(state[].recorder_groups)):
                ref group = state[].recorder_groups[i]
                if group.category.startswith("envelope_"):
                    group.envelope_start = 0
                    group.envelope_reset = None
        if command in ["eigen", "modalProperties", "responseSpectrumAnalysis"]:
            state[].analyzed = True
        if command == "analyze":
            state[].analyzed = True
            state[].committed_steps += state[].session.last_steps
            var status = result_string(interp)
            state[].sample_modes(interp, state[].session.last_steps)
            result(interp, status)
            if state[].domain_replay:
                require(result_string(interp) == "0", "failed analysis during domains replay")
                return 0
        if (
            command == "remove"
            and args.token(1) not in ["mp", "MPconstraint"]
            and not state[].session.opened
        ):
            state[].recorder_groups.clear()
        if state[].session.live and command in [
            "analyze",
            "nodeDisp",
            "nodeVel",
            "nodePressure",
            "nodeAccel",
            "nodeReaction",
            "eleResponse",
            "eleForce",
            "getTime",
            "eigen",
        ]:
            var row = result_string(interp) + "\n"
            if command in state[].queries:
                state[].queries[command] += row
            else:
                state[].queries[command] = row^
        return 0
    except error:
        return state[].fail(interp, command, error)


def _file_callback(context: Raw, interp: Raw, count: Int32, words: Words) -> Int32:
    var registration = context.unsafe_bitcast[_RegisteredCommand]()
    var state = registration[].state.unsafe_bitcast[_TclSessionScript]()
    var command = registration[].name.copy()
    try:
        if command == "strut_session_write_path":
            expect(count == 3, "open expects a path and mode")
            result(interp, state[].writable_path(word(words, 1), word(words, 2)))
            return 0
        expect(count == 2, "expected a path")
        var name = word(words, 1)
        if command == "strut_session_delete_path":
            var target = state[].scratch_path(name)
            var original = Path(state[].session.source.case_dir + "/" + name)
            require(not original.exists(), "file delete of a source fixture")
            result(interp, target)
            return 0
        if command == "strut_session_series_path":
            # An unchanged path still uses the shared time-series resolver's
            # source-relative and parent-directory lookup.
            if name.startswith("/"):
                result(interp, name)
            else:
                var scratch = state[].scratch_path(name)
                if not Path(scratch).exists():
                    result(interp, name)
                else:
                    var text = Path(scratch).read_text()
                    var parts = text.split("*** End Data ***")
                    if len(parts) > 1:
                        var numeric = scratch + ".strut-values"
                        Path(numeric).write_text(String(parts[0]))
                        result(interp, numeric)
                    else:
                        result(interp, scratch)
            return 0
        if command == "strut_session_mkdir":
            require(name != "" and not name.startswith("/"), "file mkdir path")
            for component in name.split("/"):
                var part = String(component)
                require(part != "..", "file mkdir outside the output directory")
            make_output_dir(state[].scratch_path(name))
            result(interp, "")
        else:
            result(interp, state[].readable_path(interp, name))
        return 0
    except error:
        return state[].fail(interp, "file" if command == "strut_session_mkdir" else "open", error)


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
        var registration = unsafe_alloc[_RegisteredCommand](1)
        registration.unsafe_write(_RegisteredCommand(context, name.copy(), callback))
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
    journal_files: Bool = False,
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
            input_path, output_path, replay_mode, compute_only, scratch, journal_files
        )
    finally:
        var remove_file: def(Raw, Raw, Int32, Raw) thin -> Int32 = _remove_session_file
        # FTW_DEPTH removes children first. FTW_PHYS prevents following symlinks.
        var directory = scratch.as_c_string_span()
        _ = external_call["nftw", Int32](directory.ptr(), remove_file, Int32(16), Int32(9))


def _run_tcl_session_script(
    input_path: String,
    output_path: String,
    replay_mode: String,
    compute_only: Bool,
    scratch: String,
    journal_files: Bool,
) raises -> Int:
    var script = realpath(input_path)
    var state = _TclSessionScript(
        CaseSourceInfo(script.copy(), dirname(script)),
        output_path.copy(),
        replay_mode.copy(),
        compute_only,
        scratch.copy(),
        journal_files,
    )
    var interp = create_interpreter()
    var context = Raw(unsafe_from_address=Int(Pointer(to=state)))
    try:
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
            proc file {subcommand args} {
                if {$subcommand eq "delete"} {
                    set force [expr {[lindex $args 0] eq "-force"}]
                    foreach name [lrange $args $force end] {
                        set target [strut_session_delete_path $name]
                        ::strut_session_file delete {*}[lrange {-force} 0 [expr {$force-1}]] $target
                    }
                    return {}
                }
                if {$subcommand eq "mkdir" && [llength $args] == 1} {
                    return [strut_session_mkdir {*}$args]
                }
                if {$subcommand eq "exists" && [llength $args] == 1} {
                    return [::strut_session_file exists [strut_session_read_path {*}$args]]
                }
                if {$subcommand ni {dirname tail join extension rootname normalize split pathtype}} {
                    return [strut_unsupported_file $subcommand]
                }
                tailcall ::strut_session_file $subcommand {*}$args
            }
            rename open ::strut_session_open
            rename read ::strut_session_read
            rename close ::strut_session_close
            rename gets ::strut_session_gets
            namespace eval ::strut_session {variable readPaths {}}
            proc open {path {mode r}} {
                if {$mode eq "r"} {
                    set resolved [strut_session_read_path $path]
                    if {![::strut_session_file isfile $resolved]} {
                        return [strut_unsupported_session "open missing file $path"]
                    }
                } elseif {$mode in {w a a+}} {
                    set resolved [strut_session_write_path $path $mode]
                } else {
                    return [strut_unsupported_session "open mode $mode"]
                }
                set chan [::strut_session_open $resolved $mode]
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
                tailcall ::strut_session_read {*}$args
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
                ::strut_session_close $chan
                dict unset ::strut_session::readPaths $chan
                return {}
            }
            rename source ::strut_session_source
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
                uplevel 1 [list ::strut_session_source -encoding utf-8 $resolved]
            }
        """
        if eval(interp, setup) != 0:
            raise Error(result_string(interp))
        if journal_files:
            expect(
                eval(
                    interp, "interp alias {} ::strut_file {} ::strut_session_file\n" + FILE_JOURNAL
                )
                == 0
                and enable_file_journal(interp) == 0,
                result_string(interp),
            )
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
                "strut_session_mkdir",
                "strut_session_read_path",
                "strut_session_write_path",
                "strut_session_series_path",
                "strut_session_delete_path",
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
        var path = script.as_c_string_span()
        var code = external_call["Tcl_EvalFile", Int32](interp, path.ptr())
        if state.unsupported != "":
            raise Error("unsupported: " + state.unsupported)
        if code != 0 and not state.exit_code:
            raise Error(result_string(interp))
        if (
            not state.exit_code
            and not state.analyzed
            and not state.converted_file
            and not state.runtime.model_declared
        ):
            raise Error("unsupported: no interactive analysis was run")
        if state.exit_code:
            # TCL_CANCEL_UNWIND still prevents evaluation on the script interpreter.
            # Recorder formatting needs Tcl's format command after the solver has stopped.
            state.journal_files = False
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
        var journal = read_file_journal(interp) if journal_files else TclFileJournal()
        external_call["Tcl_DeleteInterp", NoneType](interp)
        for registration in state.registrations:
            _release_command(registration)
        if journal_files:
            finish_tcl_journal(journal, state.unsupported != "")
