from std.ffi import external_call
from std.os.path import realpath
from std.pathlib import Path

from frontends.opensees.args import expect, require
from frontends.opensees.value_args import ValueArgs
from solver.run_case.input_types import CaseInput, RecorderInput
from tag_types import RecorderTypeTag


struct FileRecorder(Copyable, Movable):
    var path: String
    var files: List[String]
    var precision: Int
    var time_file: String
    var lower_force: Bool
    var delta_t: Float64

    def __init__(out self, args: ValueArgs, dimension: Int) raises:
        self.path = ""
        self.files = []
        self.precision = 6
        self.time_file = ""
        self.lower_force = dimension == 1 and args.word(1) in ["Element", "EnvelopeElement"]
        self.delta_t = 0.0
        for i in range(2, args.count() - 1):
            var flag = args.token(i)
            if flag == "-file":
                var file = args.word(i + 1)
                expect(file != "", "recorder filename is empty")
                self.path = file if file.startswith("/") else String(Path(realpath(".")) / file)
            elif flag == "-precision":
                self.precision = args.integer(i + 1)
            elif flag == "-xml":
                raise Error("unsupported in strut: XML recorder output")
        expect(self.path != "", "recorder requires -file")
        expect(1 <= self.precision <= 64, "recorder precision out of range")

    def track(mut self, mut input: CaseInput, args: ValueArgs, first: Int, tag: Int) raises:
        var include_time = False
        var no_elastic_beam_deformations = args.token(args.count() - 1) == "deformations"
        for i in range(2, args.count() - 1):
            include_time = include_time or args.token(i) in ["-time", "-load"]
        for i in range(first, len(input.recorders)):
            ref recorder = input.recorders[i]
            var stem = "recorder_" + String(tag) + "_" + String(i - first)
            recorder.output = stem
            self.lower_force = self.lower_force and recorder.type_tag in [
                RecorderTypeTag.ElementForce,
                RecorderTypeTag.ElementLocalForce,
                RecorderTypeTag.EnvelopeElementForce,
                RecorderTypeTag.EnvelopeElementLocalForce,
            ]
            self.delta_t = recorder.delta_t
            if recorder.node_count > 0:
                var node = input.recorder_nodes_pool[recorder.node_offset]
                self.files.append(stem + "_node" + String(node) + ".out")
            elif recorder.type_tag == RecorderTypeTag.Drift:
                self.files.append(
                    stem + "_i" + String(recorder.i_node) + "_j" + String(recorder.j_node) + ".out"
                )
            else:
                var element = input.recorder_elements_pool[recorder.element_offset]
                if (
                    no_elastic_beam_deformations
                    and recorder.type_tag == RecorderTypeTag.ElementDeformation
                ):
                    var skip = False
                    for item in input.elements:
                        if item.id == element:
                            # ElasticBeam2d::setResponse spells this alias "deformatons".
                            skip = item.type == "elasticBeamColumn2d"
                            break
                    if skip:
                        continue
                var name = stem + "_ele" + String(element)
                if recorder.section_count > 0:
                    name += "_sec" + String(input.recorder_sections_pool[recorder.section_offset])
                self.files.append(name + ".out")
        if include_time and len(input.recorders) > first:
            self.time_file = "recorder_" + String(tag) + "_time.out"
            var time_recorder = RecorderInput()
            time_recorder.type_tag = RecorderTypeTag.SessionTime
            time_recorder.output = self.time_file
            time_recorder.delta_t = self.delta_t
            input.recorders.append(time_recorder^)

    def publish(self, scratch: String) raises:
        if scratch == "" or (not len(self.files) and self.time_file == ""):
            return
        var data: List[List[String]] = []
        if self.time_file != "":
            data.append(read_rows(scratch, self.time_file))
        for file in self.files:
            data.append(read_rows(scratch, file))
        for i in range(1, len(data)):
            expect(len(data[0]) == len(data[i]), "inconsistent recorder histories")
        var text = String()
        var format = "%." + String(self.precision) + "g"
        for row in range(len(data[0])):
            var first = True
            for i in range(len(data)):
                var step = 2 if self.lower_force and (i > 0 or self.time_file == "") else 1
                var column = 0
                for field in data[i][row].split(" "):
                    if field.byte_length() == 0:
                        continue
                    if column % step == 0:
                        if not first:
                            text += " "
                        first = False
                        append_value(text, Float64(field), format)
                    column += 1
            text += "\n"
        Path(self.path).write_text(text)


def append_value(mut text: String, value: Float64, mut format: String) raises:
    var buffer = Array[Byte, 96](uninitialized=True)
    var count = external_call["strfromd", Int32](
        buffer.unsafe_ptr(), UInt(len(buffer)), format.as_c_string_span().ptr(), value
    )
    expect(0 <= Int(count) < len(buffer), "could not format recorder value")
    text += StringSlice(unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=Int(count)))


def read_rows(directory: String, name: String) raises -> List[String]:
    var path = Path(directory) / name
    var rows: List[String] = []
    if path.is_file():
        var text = path.read_text()
        for line in text.split("\n"):
            if line.byte_length() != 0:
                rows.append(String(line))
    return rows^
