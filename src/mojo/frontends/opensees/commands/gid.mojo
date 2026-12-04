"""GiD mesh output used by the pinned Tcl and Python printGID commands."""

from std.collections import Set
from std.ffi import external_call
from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, expect
from .domain_queries import element_nodes


def _coordinate(value: Float64) -> String:
    var buffer = Array[UInt8, 64](fill=0)
    var length = external_call["strfromd", Int32](
        buffer.unsafe_ptr(), UInt(len(buffer)), "%.6g".as_c_string_span(), value
    )
    return String(unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=Int(length)))


def print_gid[A: CommandArgs](builder: CaseBuilder, args: A, python: Bool) raises:
    expect(args.count() > 1, "printGID requires a file name")
    var path = args.word(1)
    var append = False
    var restrict_range = False
    var first = 0
    var last = 0
    var i = 2
    while i < args.count():
        var flag = args.word(i)
        if flag == "-append" and (python or i == 2):
            append = True
        elif flag == "-eleRange" and (python or i == 2 or (i == 3 and append)):
            if not python or i + 2 < args.count():
                expect(i + 2 < args.count(), "printGID -eleRange requires two tags")
                first = args.integer(i + 1)
                last = args.integer(i + 2)
                restrict_range = True
                i += 2
        i += 1

    var indices = Dict[Int, Int]()
    var tags: List[Int] = []
    var groups = Set[Int]()
    for index in range(len(builder.input.elements)):
        ref element = builder.input.elements[index]
        if element.id in builder.analysis_state.removed_elements:
            continue
        indices[element.id] = index
        tags.append(element.id)
        if element.node_count != 8 or element.type == "stdBrick":
            groups.add(element.node_count)
    sort(tags)
    var node_tags: List[Int] = []
    for tag in builder.nodes.keys():
        if tag not in builder.analysis_state.removed_nodes:
            node_tags.append(tag)
    sort(node_tags)
    var coordinates = String("Coordinates\n")
    for tag in node_tags:
        ref node = builder.nodes[tag]
        coordinates += String(
            tag,
            "\t\t",
            _coordinate(node.x),
            "\t",
            _coordinate(node.y),
            "\t",
            _coordinate(node.z),
            "\t\n",
        )
    coordinates += "End coordinates\n\nElements\n"
    with open(path, "a" if append else "w") as stream:
        for count in [2, 4, 3, 9, 8]:
            if count not in groups:
                continue
            var kind = "Linear"
            var color = "0 255 0"
            if count == 2:
                color = "0 0 255"
            elif count == 3:
                kind = "Triangle"
            elif count == 4:
                kind = "Quadrilateral"
            elif count == 8:
                kind = "Hexahedra"
                color = "255 0 0"
            stream.write(
                String(
                    'MESH "',
                    count,
                    'NMESH" dimension 3 ElemType ',
                    kind,
                    " Nnode ",
                    count,
                    "\n#color ",
                    color,
                    "\n\n",
                    coordinates,
                )
            )
            for tag in tags:
                ref element = builder.input.elements[indices[tag]]
                if element.node_count != count or (restrict_range and not first <= tag <= last):
                    continue
                var row = String(tag, "\t\t")
                for node in element_nodes(element):
                    row += String(node, "\t")
                stream.write(row + "\n")
            stream.write("End elements\n")
