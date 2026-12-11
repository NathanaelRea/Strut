from std.memory.alloc import unsafe_alloc
from solver.run_case.recorder_sink import RecorderSink, append_recorder_field as append_value
from std.os.path import realpath
from std.pathlib import Path

from frontends.opensees.args import expect, require
from frontends.opensees.value_args import ValueArgs
from solver.run_case.input_types import CaseInput, ElementInput, NodeInput, RecorderInput
from tag_types import RecorderTypeTag


struct FileRecorder(Movable):
    var sink: Optional[Pointer[RecorderSink, MutUntrackedOrigin]]
    var distribution_sinks: List[Pointer[RecorderSink, MutUntrackedOrigin]]
    var tag: Int
    var path: String
    var precision: Int
    var lower_force: Bool
    var envelope: Bool
    var xml: Bool
    var xml_metadata: String
    var close_on_write: Bool

    def __init__(out self, args: ValueArgs, dimension: Int) raises:
        self.sink = None
        self.distribution_sinks = []
        self.tag = -1
        self.path = ""
        self.precision = 6
        self.lower_force = dimension == 1 and args.word(1) in ["Element", "EnvelopeElement"]
        self.envelope = args.word(1) in ["EnvelopeNode", "EnvelopeElement"]
        self.xml = False
        self.xml_metadata = ""
        self.close_on_write = False
        for i in range(2, args.count() - 1):
            var flag = args.token(i)
            if flag in ["-file", "-xml"]:
                var file = args.word(i + 1)
                expect(file != "", "recorder filename is empty")
                self.path = file if file.startswith("/") else String(Path(realpath(".")) / file)
                self.xml = flag == "-xml"
            elif flag == "-precision":
                self.precision = args.integer(i + 1)
            elif flag == "-closeOnWrite":
                self.close_on_write = True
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
        self.tag = tag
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
        var skipped: List[Int] = []
        for i in range(first, len(input.recorders)):
            ref recorder = input.recorders[i]
            if recorder.continuum_response.startswith("rockingDistribution "):
                var path = recorder.output if recorder.output.startswith("/") else (
                    String(Path(realpath(".")) / recorder.output)
                )
                var stream = RecorderSink(path, 6, False, False)
                var sink = unsafe_alloc[RecorderSink](1)
                sink.unsafe_write(stream^)
                self.distribution_sinks.append(sink)
                recorder.sink = sink
                continue
            var stem = "recorder_" + String(tag) + "_" + String(i - first)
            recorder.output = stem
            if recorder.type_tag == RecorderTypeTag.SessionTime:
                skipped.append(i)
                include_time = True
                continue
            self.lower_force = self.lower_force and recorder.type_tag in [
                RecorderTypeTag.ElementForce,
                RecorderTypeTag.ElementLocalForce,
                RecorderTypeTag.EnvelopeElementForce,
                RecorderTypeTag.EnvelopeElementLocalForce,
            ]
            if recorder.node_count > 0:
                var node = input.recorder_nodes_pool[recorder.node_offset]
                if self.xml:
                    expect(node in nodes, "XML node recorder requires an existing node")
                    self.xml_metadata += _node_metadata(
                        nodes[node], recorder, input.recorder_dofs_pool, self.precision
                    )
            elif recorder.type_tag != RecorderTypeTag.Drift:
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
                        skipped.append(i)
                        continue
                if self.xml:
                    for item in input.elements:
                        if item.id == element:
                            self.xml_metadata += _element_metadata(item, recorder, nodes)
                            break
        var header = String()
        if self.xml:
            header = (
                '<?xml version="1.0" encoding="UTF-8"?>\n <OpenSees\n  xmlns:xsi ='
                ' "http://www.w3.org/2001/XMLSchema-instance"\n  xsi:noNamespaceSchemaLocation ='
                ' "http://OpenSees.berkeley.edu/xml-schema/xmlns/OpenSees.xsd">\n'
            )
            header += self.xml_metadata + "    <Data>\n"
        var stream = RecorderSink(
            self.path,
            self.precision,
            False,
            include_time,
            self.envelope,
            header^,
            self.close_on_write,
        )
        var sink = unsafe_alloc[RecorderSink](1)
        sink.unsafe_write(stream^)
        self.sink = sink
        for i in range(len(skipped) - 1, -1, -1):
            if include_time and len(input.recorders) == first + 1:
                input.recorders[skipped[i]].type_tag = RecorderTypeTag.SessionTime
            else:
                _ = input.recorders.pop(skipped[i])
        for i in range(first, len(input.recorders)):
            if input.recorders[i].sink:
                continue
            input.recorders[i].sink = sink
            input.recorders[i].sink_stride = 2 if self.lower_force else 1

    def __deinit__(deinit self):
        for sink in self.distribution_sinks:
            sink.unsafe_deinit_pointee()
            sink.unsafe_free()
        if self.sink:
            var sink = self.sink.value()
            sink.unsafe_deinit_pointee()
            sink.unsafe_free()

    def flush(mut self, finalize: Bool = False) raises:
        for sink in self.distribution_sinks:
            if finalize:
                sink[].close()
            else:
                sink[].flush()
        if self.sink:
            if finalize:
                self.sink.value()[].close()
            else:
                self.sink.value()[].flush()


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
