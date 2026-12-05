from std.ffi import external_call
from std.os import SEEK_SET
from std.os.path import realpath
from std.pathlib import Path

from frontends.opensees.args import expect, require
from frontends.opensees.value_args import ValueArgs
from solver.run_case.input_types import CaseInput, ElementInput, NodeInput, RecorderInput
from strut_io import RecorderFileStamp, recorder_file_stamp
from tag_types import RecorderTypeTag


struct FileRecorder(Copyable, Movable):
    var path: String
    var files: List[String]
    var precision: Int
    var time_file: String
    var lower_force: Bool
    var envelope: Bool
    var delta_t: Float64
    var xml: Bool
    var xml_opened: Bool
    var xml_metadata: String
    var positions: List[RecorderFileStamp]
    var output_stamp: RecorderFileStamp

    def __init__(out self, args: ValueArgs, dimension: Int) raises:
        self.path = ""
        self.files = []
        self.precision = 6
        self.time_file = ""
        self.lower_force = dimension == 1 and args.word(1) in ["Element", "EnvelopeElement"]
        self.envelope = args.word(1) in ["EnvelopeNode", "EnvelopeElement"]
        self.delta_t = 0.0
        self.xml = False
        self.xml_opened = False
        self.xml_metadata = ""
        self.positions = []
        self.output_stamp = RecorderFileStamp(-1, 0, 0, 0)
        for i in range(2, args.count() - 1):
            var flag = args.token(i)
            if flag in ["-file", "-xml"]:
                var file = args.word(i + 1)
                expect(file != "", "recorder filename is empty")
                self.path = file if file.startswith("/") else String(Path(realpath(".")) / file)
                self.xml = flag == "-xml"
            elif flag == "-precision":
                self.precision = args.integer(i + 1)
        expect(self.path != "", "recorder requires -file or -xml")
        if self.xml:
            require(args.word(1) in ["Node", "Element"], "XML recorder type " + args.word(1))
        expect(1 <= self.precision <= 64, "recorder precision out of range")

    def track(
        mut self,
        mut input: CaseInput,
        args: ValueArgs,
        first: Int,
        tag: Int,
        nodes: Dict[Int, NodeInput],
    ) raises:
        var include_time = False
        var no_elastic_beam_deformations = args.token(args.count() - 1) == "deformations"
        for i in range(2, args.count() - 1):
            include_time = include_time or args.token(i) in ["-time", "-load"]
        if self.xml:
            require(len(input.recorders) > first, "XML recorder without supported responses")
            if include_time:
                self.xml_metadata = (
                    "    <TimeOutput>\n        <ResponseType>time</ResponseType>\n   "
                    " </TimeOutput>\n"
                )
        for i in range(first, len(input.recorders)):
            ref recorder = input.recorders[i]
            var stem = "recorder_" + String(tag) + "_" + String(i - first)
            recorder.output = stem
            if recorder.type_tag == RecorderTypeTag.SessionTime:
                self.time_file = stem + ".out"
                recorder.output = self.time_file
                self.delta_t = recorder.delta_t
                continue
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
                if self.xml:
                    expect(node in nodes, "XML node recorder requires an existing node")
                    self.xml_metadata += _node_metadata(
                        nodes[node], recorder, input.recorder_dofs_pool, self.precision
                    )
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
                        require(not self.xml, "XML elastic beam deformation spelling")
                        continue
                if self.xml:
                    for item in input.elements:
                        if item.id == element:
                            self.xml_metadata += _element_metadata(item, recorder, nodes)
                            break
                var name = stem + "_ele" + String(element)
                if recorder.section_count > 0:
                    name += "_sec" + String(input.recorder_sections_pool[recorder.section_offset])
                self.files.append(name + ".out")
        if include_time and len(input.recorders) > first and self.time_file == "":
            self.time_file = "recorder_" + String(tag) + "_time.out"
            var time_recorder = RecorderInput()
            time_recorder.type_tag = RecorderTypeTag.SessionTime
            time_recorder.output = self.time_file
            time_recorder.delta_t = self.delta_t
            input.recorders.append(time_recorder^)

    def publish(mut self, scratch: String, finalize: Bool = False) raises:
        if scratch == "" or (not len(self.files) and self.time_file == ""):
            return

        var directory = Path(scratch)
        var paths: List[Path] = []
        if self.time_file != "":
            paths.append(directory / self.time_file)
        for file in self.files:
            paths.append(directory / file)
        var positions: List[RecorderFileStamp] = []
        for path in paths:
            positions.append(recorder_file_stamp(path))

        var output = Path(self.path)
        # Envelope rows are snapshots, and XML is written as one document at
        # close. For a replaced source or destination, rebuild all columns.
        var rewrite = self.envelope or (self.xml and finalize) or not len(self.positions)
        if not self.xml and not rewrite:
            rewrite = not recorder_file_stamp(output).unchanged(self.output_stamp)
        if not rewrite:
            for i in range(len(paths)):
                ref previous = self.positions[i]
                ref current = positions[i]
                if previous.size >= 0 and (
                    not current.same_file(previous)
                    or current.size < previous.size
                    or (current.size == previous.size and not current.unchanged(previous))
                ):
                    rewrite = True
                    break

        var data: List[List[String]] = []
        for i in range(len(paths)):
            var offset = 0 if rewrite else max(0, self.positions[i].size)
            data.append(read_rows(paths[i], positions[i], offset))
        for i in range(1, len(data)):
            expect(len(data[0]) == len(data[i]), "inconsistent recorder histories")

        var text = String()
        if self.xml:
            if len(data[0]) == 0 and not self.xml_opened:
                self.positions = positions^
                return
            if not finalize:
                if not self.xml_opened:
                    # OpenSees buffers XML until the recorder stream is closed.
                    output.write_text("")
                    self.xml_opened = True
                self.positions = positions^
                return
            text = (
                '<?xml version="1.0" encoding="UTF-8"?>\n <OpenSees\n  xmlns:xsi ='
                ' "http://www.w3.org/2001/XMLSchema-instance"\n  xsi:noNamespaceSchemaLocation ='
                ' "http://OpenSees.berkeley.edu/xml-schema/xmlns/OpenSees.xsd">\n'
            )
            text += self.xml_metadata + "    <Data>\n"
        var format = "%." + String(self.precision) + "g"
        for row in range(len(data[0])):
            if self.xml:
                text += "        "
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
            text += " \n" if self.xml else "\n"
        if self.xml:
            text += "        </Data>\n</OpenSees>\n"
        if rewrite or text != "":
            with open(output, "w" if rewrite else "a") as stream:
                stream.write_all(text.as_bytes())
            self.output_stamp = recorder_file_stamp(output)
        self.positions = positions^


def _escaped_xml(value: String) -> String:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _response_type(label: String) -> String:
    return "        <ResponseType>" + _escaped_xml(label) + "</ResponseType>\n"


def _node_metadata(
    node: NodeInput,
    recorder: RecorderInput,
    dofs: List[Int],
    precision: Int,
) raises -> String:
    var prefix: String
    if recorder.type_tag == RecorderTypeTag.NodeDisplacement:
        prefix = "D"
    elif recorder.type_tag == RecorderTypeTag.NodeVelocity:
        prefix = "V"
    elif recorder.type_tag == RecorderTypeTag.NodeAcceleration:
        prefix = "A"
    else:
        require(recorder.type_tag == RecorderTypeTag.NodeReaction, "XML node recorder response")
        prefix = "R"
    var text = String('    <NodeOutput nodeTag="', node.id, '"')
    var coordinates = [node.x, node.y, node.z]
    var format = "%." + String(precision) + "g"
    for i in range(3):
        text += String(" coord", i + 1, '="')
        append_value(text, coordinates[i] if i < node.coordinate_count else 0.0, format)
        text += '"'
    text += ">\n"
    for i in range(recorder.dof_count):
        text += _response_type(prefix + String(dofs[recorder.dof_offset + i]))
    return text + "    </NodeOutput>\n"


def _element_metadata(
    element: ElementInput,
    recorder: RecorderInput,
    nodes: Dict[Int, NodeInput],
) raises -> String:
    require(
        recorder.section_count == 0 and recorder.dof_count == 0, "XML element recorder selection"
    )
    var element_class: String
    var labels: List[String] = []
    if element.type in ["truss", "corotTruss"]:
        element_class = "Truss"
        if recorder.type_tag == RecorderTypeTag.ElementForce:
            var dofs = nodes[element.node_1].ndf
            require(dofs <= 3, "XML truss global force with more than three node DOFs")
            for end in range(1, 3):
                for dof in range(1, dofs + 1):
                    labels.append(String("P", end, "_", dof))
        elif recorder.type_tag == RecorderTypeTag.ElementBasicForce:
            labels = ["N"]
        elif recorder.type_tag == RecorderTypeTag.ElementDeformation:
            labels = ["U"]
        else:
            require(False, "XML truss recorder response")
    elif element.type == "elasticBeamColumn2d":
        element_class = "ElasticBeam2d"
        if recorder.type_tag == RecorderTypeTag.ElementForce:
            labels = ["Px_1", "Py_1", "Mz_1", "Px_2", "Py_2", "Mz_2"]
        elif recorder.type_tag == RecorderTypeTag.ElementLocalForce:
            labels = ["N_1", "V_1", "M_1", "N_2", "V_2", "M_2"]
        elif recorder.type_tag == RecorderTypeTag.ElementBasicForce:
            labels = ["N", "M_1", "M_2"]
        elif recorder.type_tag == RecorderTypeTag.ElementDeformation:
            labels = ["eps", "theta1", "theta2"]
        else:
            require(False, "XML elastic beam recorder response")
    else:
        require(False, "XML recorder metadata for " + element.type)
        return ""
    var text = String(
        '    <ElementOutput eleType="',
        _escaped_xml(element_class),
        '" eleTag="',
        element.id,
        '" node1="',
        element.node_1,
        '" node2="',
        element.node_2,
        '">\n',
    )
    for label in labels:
        text += _response_type(label)
    return text + "    </ElementOutput>\n"


def append_value(mut text: String, value: Float64, mut format: String) raises:
    var buffer = Array[Byte, 96](uninitialized=True)
    var count = external_call["strfromd", Int32](
        buffer.unsafe_ptr(), UInt(len(buffer)), format.as_c_string_span().ptr(), value
    )
    expect(0 <= Int(count) < len(buffer), "could not format recorder value")
    text += StringSlice(unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=Int(count)))


def read_rows(path: Path, mut position: RecorderFileStamp, offset: Int) raises -> List[String]:
    var rows: List[String] = []
    if position.size <= offset:
        return rows^
    with open(path, "r") as stream:
        # Match the libc binding used by Tcl output capture in test builds.
        if (
            offset != 0
            and external_call["lseek", Int](Int32(stream.handle), offset, Int32(SEEK_SET)) < 0
        ):
            raise Error("could not seek in recorder scratch file: " + String(path))
        var text = stream.read(position.size - offset)
        # The solver flush writes whole rows synchronously. Leave any
        # incomplete suffix unread if a scratch file was interrupted.
        var complete = text.rfind("\n") + 1
        position.size = offset + complete
        for line in StringSlice(unsafe_from_utf8=text.as_bytes()[:complete]).split("\n"):
            if line.byte_length():
                rows.append(String(line))
    return rows^
