from std.memory.alloc import unsafe_alloc
from std.os.path import dirname
from std.pathlib import Path
from solver.run_case.input_types import CaseInput, NodeInput
from frontends.opensees.args import require
from frontends.opensees.recorder_xml import (
    beam_and_truss_metadata,
    node_metadata,
    shell_q4_metadata,
    spatial_section_metadata,
    xml_header,
)
from solver.run_case.recorder_sink import RecorderSink, RecorderStageContext
from strut_io import make_output_dir, output_file_path
from tag_types import AnalysisTypeTag, RecorderTypeTag
from .arguments import TclArgs


struct RecorderSource(ImplicitlyCopyable, Movable):
    var path: String
    var include_time: Bool
    var envelope: Bool
    var close_on_write: Bool
    var xml: Bool
    var precision: Int
    var header: String

    def __init__(out self, args: TclArgs):
        self.path = ""
        self.include_time = False
        var family = args.token(1)
        self.envelope = family in ["EnvelopeNode", "EnvelopeElement"]
        self.close_on_write = False
        self.xml = False
        self.precision = 6
        self.header = ""
        var i = 2
        while i < args.count():
            var flag = args.token(i)
            if not flag.startswith("-") or flag == "-material":
                break
            i += 1
            if flag in ["-file", "-xml"]:
                self.path = args.token(i)
                self.xml = flag == "-xml"
                i += 1
            elif flag == "-time" or (flag == "-load" and family != "Drift"):
                self.include_time = True
            elif flag == "-closeOnWrite":
                self.close_on_write = True
            elif flag == "-precision":
                try:
                    self.precision = args.integer_token(i)
                except:
                    pass
                i += 1
            elif flag in ["-dT", "-timeSeries", "-perpDirn", "-region"]:
                i += 1
            elif flag in ["-nodeRange", "-eleRange"]:
                i += 2
            elif flag in ["-node", "-nodes", "-ele", "-dof", "-iNode", "-jNode"]:
                if i < args.count() and args.token(i) == "all":
                    i += 1
                else:
                    while i < args.count():
                        try:
                            _ = args.integer_token(i)
                        except:
                            break
                        i += 1

    def build_xml_header(
        mut self,
        args: TclArgs,
        input: CaseInput,
        nodes: Dict[Int, NodeInput],
        first: Int,
    ) raises:
        require(1 <= self.precision <= 64, "Tcl -xml recorder precision")
        require(first < len(input.recorders), "Tcl -xml recorder without supported responses")
        var metadata = String()
        if self.include_time:
            metadata = (
                "    <TimeOutput>\n        <ResponseType>time</ResponseType>\n    </TimeOutput>\n"
            )
        for i in range(first, len(input.recorders)):
            ref recorder = input.recorders[i]
            if recorder.node_count > 0:
                var tag = input.recorder_nodes_pool[recorder.node_offset]
                require(
                    tag in nodes
                    and args.token(args.count() - 1) in ["disp", "vel", "accel", "reaction"],
                    "Tcl -xml node recorder response",
                )
                require(recorder.dof_count > 0, "Tcl -xml node recorder requires DOFs")
                for j in range(recorder.dof_count):
                    var dof = input.recorder_dofs_pool[recorder.dof_offset + j]
                    require(1 <= dof <= nodes[tag].ndf, "Tcl -xml node recorder DOF")
                metadata += node_metadata(
                    nodes[tag], recorder, input.recorder_dofs_pool, self.precision
                )
                continue
            require(recorder.element_count == 1, "Tcl -xml recorder response")
            var tag = input.recorder_elements_pool[recorder.element_offset]
            var matched = False
            for element in input.elements:
                if element.id != tag:
                    continue
                if element.type == "forceBeamColumn3d" and recorder.section_count:
                    metadata += spatial_section_metadata(input, element, recorder, self.precision)
                elif element.type == "ASDShellQ4":
                    require(
                        args.token(args.count() - 1)
                        in ["force", "forces", "globalForce", "globalForces", "stress"],
                        "Tcl -xml ASDShellQ4 recorder response",
                    )
                    metadata += shell_q4_metadata(input, element, recorder, self.precision)
                else:
                    if element.type in ["truss", "corotTruss"]:
                        require(
                            args.token(args.count() - 1)
                            in [
                                "force",
                                "forces",
                                "globalForce",
                                "globalForces",
                                "axialForce",
                                "basicForce",
                                "basicForces",
                                "defo",
                                "deformation",
                                "deformations",
                                "basicDefo",
                                "basicDeformation",
                                "basicDeformations",
                            ]
                            and recorder.material_response == "",
                            "Tcl -xml truss recorder response",
                        )
                    else:
                        require(
                            element.type in ["elasticBeamColumn2d", "forceBeamColumn3d"],
                            "Tcl -xml recorder metadata for " + element.type,
                        )
                    metadata += beam_and_truss_metadata(element, recorder, nodes)
                matched = True
                break
            require(matched, "Tcl -xml recorder element")
        self.header = xml_header(metadata)


@fieldwise_init
struct _StagedRecorderFile(ImplicitlyCopyable, Movable):
    var sink: Pointer[RecorderSink, MutUntrackedOrigin]
    var start_stage: Int
    var end_stage: Int
    var xml: Bool


struct StagedRecorderFiles(Movable):
    var sinks: List[Optional[_StagedRecorderFile]]

    def __init__(out self):
        self.sinks = []

    def attach(
        mut self,
        mut input: CaseInput,
        output: String,
        sources: List[RecorderSource],
        tags: List[Int],
    ) raises:
        self.sinks.resize(len(sources), None)
        for i in range(len(input.recorders)):
            var tag = tags[i]
            ref source = sources[tag]
            if source.path == "":
                continue
            ref recorder = input.recorders[i]
            if recorder.continuum_response.startswith("rockingDistribution "):
                var path = String(output_file_path(Path(output), recorder.output))
                var stream = RecorderSink(path, 6, False, False, defer_open=True)
                var sink = unsafe_alloc[RecorderSink](1)
                sink.unsafe_write(stream^)
                self.sinks.append(
                    _StagedRecorderFile(sink, recorder.start_stage, recorder.end_stage, False)
                )
                recorder.sink = sink
                continue
            if not self.sinks[tag]:
                var path = String(output_file_path(Path(output), source.path))
                var stream = RecorderSink(
                    path,
                    source.precision if source.xml else 17,
                    False,
                    source.include_time,
                    source.envelope,
                    xml_header=source.header,
                    close_on_write=source.close_on_write,
                    defer_open=True,
                )
                var sink = unsafe_alloc[RecorderSink](1)
                sink.unsafe_write(stream^)
                self.sinks[tag] = _StagedRecorderFile(
                    sink, recorder.start_stage, recorder.end_stage, source.xml
                )
            input.recorders[i].sink = self.sinks[tag].value().sink

    def activate(mut self, stage: Int) raises:
        # Finalize each retired stream before a new stream can truncate its path.
        for entry in self.sinks:
            if entry and entry.value().end_stage == stage:
                entry.value().sink[].close()
        for entry in self.sinks:
            if entry and entry.value().start_stage == stage:
                var sink = entry.value().sink
                make_output_dir(dirname(sink[].path))
                if not entry.value().xml:
                    sink[].open_for_write()

    def close(mut self) raises:
        for entry in self.sinks:
            if entry:
                entry.value().sink[].close()

    def __deinit__(deinit self):
        for entry in self.sinks:
            if entry:
                var sink = entry.value().sink
                sink.unsafe_deinit_pointee()
                sink.unsafe_free()


def activate_staged_recorders(context: RecorderStageContext, stage: Int) raises:
    context.unsafe_bitcast[StagedRecorderFiles]()[].activate(stage)


def json_string(value: String) -> String:
    var out = String('"')
    var hex = "0123456789abcdef"
    var start = 0
    var bytes = value.as_bytes()
    for i in range(len(bytes)):
        var byte = bytes[i]
        if byte == 34 or byte == 92:
            out += String(value[byte=start:i]) + "\\" + String(value[byte = i : i + 1])
            start = i + 1
        elif byte < 32:
            var hi = Int(byte) // 16
            var lo = Int(byte) % 16
            out += String(value[byte=start:i]) + "\\u00"
            out += String(hex[byte = hi : hi + 1]) + String(hex[byte = lo : lo + 1])
            start = i + 1
    return out + String(value[byte=start:]) + '"'


def recorder_category(tag: Int) -> String:
    var names: List[String] = [
        "",
        "node_displacement",
        "element_force",
        "node_reaction",
        "drift",
        "envelope_element_force",
        "modal_eigen",
        "section_force",
        "section_deformation",
        "element_local_force",
        "element_basic_force",
        "element_deformation",
        "envelope_element_local_force",
        "envelope_node_displacement",
        "envelope_node_acceleration",
        "node_acceleration",
        "node_velocity",
        "quad_stress",
        "quad_strain",
        "quad_state",
        "contact_secondary_force",
        "contact_friction_force",
        "contact_scalar_force",
        "contact_primary_force",
        "sfi_wall_response",
        "continuum_response",
        "asd_response",
        "section_fiber_stress_strain",
        "recorder_time",
    ]
    return names[tag]


def json_ids(values: List[Int], start: Int, count: Int) -> String:
    var out = String("[")
    for i in range(count):
        if i > 0:
            out += ","
        out += String(values[start + i])
    return out + "]"


def write_recorder_metadata(
    path: String, input: CaseInput, sources: List[RecorderSource], tags: List[Int]
) raises:
    var transient = False
    var transient_steps = 0
    var dt = 0.0
    for stage in input.stages:
        if stage.analysis.type_tag in [
            AnalysisTypeTag.TransientLinear,
            AnalysisTypeTag.TransientNonlinear,
        ]:
            transient = True
            transient_steps += stage.analysis.steps
            dt = stage.analysis.dt
    var analysis = "transient_nonlinear" if transient else "static_linear"
    var out = '{"analysis":{"type":"' + analysis + '","steps":' + String(transient_steps)
    out += ',"dt":' + String(dt) + "}"
    out += ',"model":{"ndm":' + String(input.model.ndm) + ',"ndf":' + String(input.model.ndf) + "}"
    out += ',"nodes":' + geometry_nodes(input)
    out += ',"elements":[\n'
    for i in range(len(input.elements)):
        if i > 0:
            out += ",\n"
        ref element = input.elements[i]
        var nodes: List[Int] = [element.node_1, element.node_2, element.node_3, element.node_4]
        for j in range(4, element.node_count):
            nodes.append(
                element.solid_extra_nodes.value()[
                    j - 4
                ] if element.solid_extra_nodes else element.extra_nodes[j - 4]
            )
        out += '{"id":' + String(element.id) + ',"type":' + json_string(element.type)
        out += ',"nodes":' + json_ids(nodes, 0, element.node_count) + "}"
    out += '\n],"recorders":' + recorder_json(input, sources, tags, for_parity=True)
    Path(path).write_text(out + "}\n")


def geometry_nodes(input: CaseInput) -> String:
    var out = String("[\n")
    for i in range(len(input.nodes)):
        if i > 0:
            out += ",\n"
        ref node = input.nodes[i]
        out += '{"id":' + String(node.id) + ',"x":' + String(node.x) + ',"y":' + String(node.y)
        if node.has_z:
            out += ',"z":' + String(node.z)
        if node.temperature != 0.0:
            out += ',"temperature":' + String(node.temperature)
        if node.ndf != input.model.ndf:
            out += ',"ndf":' + String(node.ndf)
        out += ',"constraints":'
        var fixities: List[Int] = []
        for j in range(node.constraint_count):
            fixities.append(node.constraint_dof(j))
        out += json_ids(fixities, 0, len(fixities)) + "}"
    return out + "\n]"


def recorder_json(
    input: CaseInput, sources: List[RecorderSource], tags: List[Int], for_parity: Bool = False
) -> String:
    var out = String("[\n")
    var separator = String()
    for i in range(len(input.recorders)):
        ref recorder = input.recorders[i]
        if not for_parity and recorder.type_tag == RecorderTypeTag.SessionTime:
            continue
        out += separator
        separator = ",\n"
        ref source = sources[tags[i]]
        var category = recorder_category(recorder.type_tag)
        if for_parity and recorder.type_tag == RecorderTypeTag.NodeReaction and source.envelope:
            category = "envelope_node_reaction"
        if for_parity and recorder.continuum_response == "recorderTime":
            category = "recorder_time"
        out += '{"type":' + json_string(category)
        out += ',"output":' + json_string(recorder.output)
        out += ',"raw_path":' + json_string(source.path)
        if source.xml:
            out += ',"xml":true'
        if recorder.wall_response != "":
            out += ',"response":' + json_string(recorder.wall_response)
        if recorder.continuum_response != "":
            out += ',"response":' + json_string(recorder.continuum_response)
        if recorder.type_tag in [
            RecorderTypeTag.QuadState,
            RecorderTypeTag.QuadStrain,
            RecorderTypeTag.QuadStress,
        ]:
            out += ',"integration_point":' + String(recorder.integration_point + 1)
        if recorder.start_stage:
            out += ',"start_stage":' + String(recorder.start_stage)
        if recorder.end_stage != 2147483647:
            out += ',"end_stage":' + String(recorder.end_stage)
        if recorder.delta_t > 0.0:
            out += ',"dT":' + String(recorder.delta_t)
        out += ',"include_time":' + ("true" if source.include_time else "false")
        if recorder.node_count > 0:
            out += ',"nodes":' + json_ids(
                input.recorder_nodes_pool, recorder.node_offset, recorder.node_count
            )
        if recorder.element_count > 0:
            out += ',"elements":' + json_ids(
                input.recorder_elements_pool, recorder.element_offset, recorder.element_count
            )
        if recorder.dof_count > 0:
            out += ',"dofs":' + json_ids(
                input.recorder_dofs_pool, recorder.dof_offset, recorder.dof_count
            )
        if recorder.section_count > 0:
            out += ',"sections":' + json_ids(
                input.recorder_sections_pool, recorder.section_offset, recorder.section_count
            )
        if recorder.type_tag == RecorderTypeTag.Drift:
            out += ',"i_node":' + String(recorder.i_node) + ',"j_node":' + String(recorder.j_node)
            out += (
                ',"dof":'
                + String(recorder.drift_dof)
                + ',"perp_dirn":'
                + String(recorder.perp_dirn)
            )
        out += "}"
    return out + "\n]"
