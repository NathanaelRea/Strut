from std.memory.alloc import unsafe_alloc
from solver.run_case.recorder_sink import RecorderSink
from std.os.path import realpath
from std.pathlib import Path

from frontends.opensees.args import expect, require
from frontends.opensees.value_args import ValueArgs
from solver.run_case.input_types import CaseInput, NodeInput
from frontends.opensees.recorder_xml import beam_and_truss_metadata, node_metadata, xml_header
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
                    self.xml_metadata += node_metadata(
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
                            self.xml_metadata += beam_and_truss_metadata(item, recorder, nodes)
                            break
        var header = String()
        if self.xml:
            header = xml_header(self.xml_metadata)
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
