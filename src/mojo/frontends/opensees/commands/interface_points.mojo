from std.collections import Set
from std.math import cos, isfinite, sin, sqrt
from elements.embedded_beam_interface import (
    Point,
    InterfaceMaterialPoint,
    interface_interpolation,
    interface_material_point,
    interface_relative_displacement,
    accumulate_interface,
    beam_axes,
    brick_weights,
    lagrange_stiffness,
    penalty_stiffness,
)
from engine_api.builder.elements import append_element, set_element_nodes
from engine_api.builder.nodes import add_node
from engine_api.case_builder import CaseBuilder
from solver.run_case.input_types import ElementInput
from tag_types import ElementTypeTag
from ..args import CommandArgs, expect
from .domain_queries import element_nodes


@fieldwise_init
struct Contact(Copyable, Movable):
    var beam: Array[Int, 2]
    var solid: List[Int]
    var weights: Array[Float64, 8]
    var rho: Float64
    var theta: Float64
    var length: Float64
    var area: Float64


def _coordinates(builder: CaseBuilder, nodes: List[Int]) raises -> List[Point]:
    var coordinates: List[Point] = []
    for tag in nodes:
        ref node = builder.nodes[tag]
        coordinates.append(Point(node.x, node.y, node.z, 0.0))
    return coordinates^


def _read_elements[
    A: CommandArgs
](args: A, mut tags: List[Int], start: Int, range_form: Bool) raises -> Int:
    if range_form:
        var first = args.integer(start)
        var last = args.integer(start + 1)
        for tag in range(first, last + 1):
            tags.append(tag)
        return start + 2
    var index = start
    while index < args.count():
        try:
            tags.append(args.integer(index))
        except:
            break
        index += 1
    expect(index > start, "generateInterfacePoints expected an element tag")
    return index


def generate_interface_points[
    A: CommandArgs
](mut builder: CaseBuilder, args: A) raises -> Optional[Int]:
    expect(builder.dimension == 3, "generateInterfacePoints requires a 3D model")
    var beams: List[Int] = []
    var solids: List[Int] = []
    var start_tag = Optional[Int]()
    var transform = Optional[Int]()
    var radius = 1.0
    var around = 20
    var along = 20
    var penalty = 1e12
    var mode = String()
    var material = 0
    var i = 1
    while i < args.count():
        var option = args.word(i)
        i += 1
        if option in ["-beamEle", "-beamEleRange"]:
            i = _read_elements(args, beams, i, option == "-beamEleRange")
        elif option in ["-solidEle", "-solidEleRange"]:
            i = _read_elements(args, solids, i, option == "-solidEleRange")
        elif option == "-crdTransf":
            transform = args.integer(i)
            i += 1
        elif option == "-startTag":
            start_tag = args.integer(i)
            i += 1
        elif option == "-radius":
            radius = args.number(i)
            i += 1
        elif option == "-nL":
            along = args.integer(i)
            i += 1
        elif option == "-nP":
            around = args.integer(i)
            i += 1
        elif option == "-penaltyParam":
            penalty = args.number(i)
            i += 1
        elif option == "-mat":
            material = args.integer(i)
            i += 1
        elif option == "-shape":
            expect(args.word(i) == "circle", "generateInterfacePoints supports a circular section")
            i += 1
        elif option in [
            "-gPenalty",
            "-ElastoPlastic",
            "-gLagrange",
            "-lagrange",
            "-embed",
            "-penalty",
            "-lPenalty",
            "-AL",
            "-gAL",
            "-contact",
            "-gContact",
        ]:
            mode = option^
        else:
            raise Error("unsupported generateInterfacePoints option " + option)
    expect(
        transform and transform.value() in builder.transforms, "unknown interface transformation"
    )
    expect(
        around > 0 and along > 0 and radius > 0 and isfinite(radius) and isfinite(penalty),
        "invalid interface point discretization",
    )
    ref transform_input = builder.transforms[transform.value()]
    expect(
        transform_input.orientation and abs(transform_input.offsets).reduce_add() == 0.0,
        "interface transformation requires a 3D orientation without offsets",
    )
    var (vx, vy, vz) = transform_input.orientation.value()
    var reference = Point(vx, vy, vz, 0.0)
    var elements = Dict[Int, Int]()
    var maximum = 0
    for j in range(len(builder.input.elements)):
        ref element = builder.input.elements[j]
        if element.id not in builder.analysis_state.removed_elements:
            elements[element.id] = j
            maximum = max(maximum, element.id)
    if not len(solids):
        for tag in elements.keys():
            ref element = builder.input.elements[elements[tag]]
            if element.type in ["stdBrick", "bbarBrick", "SSPbrick", "SSPbrickUP"]:
                solids.append(tag)
        sort(solids)
    var solid_nodes = List[List[Int]]()
    var solid_coordinates = List[List[Point]]()
    for tag in solids:
        expect(tag in elements, "unknown solid element for generateInterfacePoints")
        var nodes = element_nodes(builder.input.elements[elements[tag]])
        expect(len(nodes) == 8, "generateInterfacePoints requires eight-node solids")
        solid_coordinates.append(_coordinates(builder, nodes))
        solid_nodes.append(nodes^)
    var contacts: List[Contact] = []
    var unique_solid = Set[Int]()
    var unique_beam = Set[Int]()
    var penalty_axes = Array[Point, 3](fill=Point(0))
    for tag in beams:
        expect(tag in elements, "unknown beam element for generateInterfacePoints")
        ref element = builder.input.elements[elements[tag]]
        expect(
            element.type_tag
            in [
                ElementTypeTag.ElasticBeamColumn3d,
                ElementTypeTag.DispBeamColumn3d,
                ElementTypeTag.ForceBeamColumn3d,
            ],
            "generateInterfacePoints requires a 3D beam",
        )
        var nodes = element_nodes(element)
        var coordinates = _coordinates(builder, nodes)
        var delta = coordinates[1] - coordinates[0]
        var length = sqrt((delta * delta).reduce_add())
        var axes = beam_axes(delta, reference)
        var area = 2.0 * 3.14159265358979323846 * radius * length / Float64(around) / Float64(along)
        for layer in range(along):
            var station = (0.5 + Float64(layer)) / Float64(along)
            for sample in range(around):
                var theta = (0.5 + Float64(sample)) / Float64(around) * 2.0 * 3.14159265358979323846
                var point = (
                    coordinates[0]
                    + station * delta
                    + radius * (cos(theta) * axes[1] + sin(theta) * axes[2])
                )
                for brick in range(len(solid_nodes)):
                    var weights = brick_weights(solid_coordinates[brick], point)
                    if weights:
                        if not len(contacts):
                            penalty_axes = axes.copy()
                        contacts.append(
                            Contact(
                                [nodes[0], nodes[1]],
                                solid_nodes[brick].copy(),
                                weights.value().copy(),
                                2 * station - 1,
                                theta,
                                length,
                                area,
                            )
                        )
                        unique_beam.add(nodes[0])
                        unique_beam.add(nodes[1])
                        for node in solid_nodes[brick]:
                            unique_solid.add(node)
                        break
    if not len(contacts):
        return None
    var lagrange = mode in ["-gLagrange", "-lagrange"]
    var elastoplastic = mode == "-ElastoPlastic"
    if elastoplastic:
        expect(material in builder.materials_state.nd_tags, "unknown interface ND material")
    expect(
        lagrange or elastoplastic or mode == "-gPenalty",
        "unsupported generateInterfacePoints contact mode " + mode,
    )
    var beam_tags = List[Int]()
    var solid_tags = List[Int]()
    for tag in unique_beam:
        beam_tags.append(tag)
    for tag in unique_solid:
        solid_tags.append(tag)
    sort(beam_tags)
    sort(solid_tags)
    var row_by_node = Dict[Int, Int]()
    var column_by_node = Dict[Int, Int]()
    var total_dofs = 0
    for tag in solid_tags:
        var count = builder.nodes[tag].ndf
        expect(
            count in [3, 4] and count == builder.nodes[solid_tags[0]].ndf,
            "interface solid nodes must have a uniform width of three or four DOFs",
        )
        row_by_node[tag] = total_dofs
        total_dofs += count
    expect(
        not (lagrange or elastoplastic) or builder.nodes[solid_tags[0]].ndf == 3,
        "Lagrange and elastoplastic interfaces require three-DOF solid nodes",
    )
    var width = 6 * len(beam_tags)
    for j in range(len(beam_tags)):
        var tag = beam_tags[j]
        expect(
            tag not in row_by_node and builder.nodes[tag].ndf == 6,
            "interface beam nodes must have six DOFs",
        )
        row_by_node[tag] = total_dofs
        column_by_node[tag] = 6 * j
        total_dofs += 6
    if elastoplastic:
        var first = builder.nodes[beam_tags[0]]
        var second = builder.nodes[beam_tags[1]]
        penalty_axes = beam_axes(
            Point(second.x - first.x, second.y - first.y, second.z - first.z, 0.0),
            reference,
        )
    var factors = List[Float64](length=total_dofs * width, fill=0.0)
    for contact in contacts:
        var rows = Array[Int, 8](fill=0)
        for j in range(8):
            rows[j] = row_by_node[contact.solid[j]]
        var first = contact.beam[0]
        var last = contact.beam[1]
        accumulate_interface(
            factors,
            width,
            rows,
            [row_by_node[first], row_by_node[last]],
            [column_by_node[first], column_by_node[last]],
            contact.weights,
            interface_interpolation(
                penalty_axes, contact.rho, contact.theta, contact.length, radius
            ),
            contact.area,
        )
    var element = ElementInput()
    var tag = (start_tag.value() if start_tag else maximum + 1) + len(contacts)
    element.id = tag
    var beam_count = len(beam_tags)
    solid_tags.extend(beam_tags^)
    if lagrange:
        element.type = "EmbeddedBeamInterfaceL"
        element.interface_stiffness = lagrange_stiffness(factors, width)
        var highest_node = solid_tags[0]
        for node in builder.nodes.keys():
            highest_node = max(highest_node, node)
        for j in range(beam_count):
            var multiplier = highest_node + j + 1
            add_node(builder, multiplier, [0.0, 0.0, 0.0], 6)
            solid_tags.append(multiplier)
    elif elastoplastic:
        element.type = "EmbeddedEPBeamInterface"
        element.material = material
        var relative = interface_relative_displacement(factors, width)
        var points: List[InterfaceMaterialPoint] = []
        for contact in contacts:
            points.append(
                interface_material_point(
                    relative,
                    [column_by_node[contact.beam[0]], column_by_node[contact.beam[1]]],
                    interface_interpolation(
                        penalty_axes, contact.rho, contact.theta, contact.length, radius
                    ),
                    contact.area,
                    0.1 * radius,
                )
            )
        element.interface_material_points = points^
    else:
        element.type = "EmbeddedBeamInterfaceP"
        element.interface_stiffness = penalty_stiffness(factors, width, penalty)
    set_element_nodes(builder, element, solid_tags)
    append_element(builder, element^)
    return tag
