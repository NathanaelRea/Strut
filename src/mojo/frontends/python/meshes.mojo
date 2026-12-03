from .delaunay import alpha_triangles
from .spatial_delaunay import (
    Face,
    alpha_tetrahedra,
    cross3,
    face_key,
    radius_edge_ratio,
    six_volume,
)
from std.collections import Set
from std.math import floor, isfinite, sqrt

from engine_api.builder.nodes import add_node
from frontends.opensees.args import expect, require
from frontends.opensees.commands.elements import handle as define_element
from frontends.opensees.reply import Reply
from frontends.opensees.session import OpenSeesSession
from frontends.opensees.value_args import CommandValue, ValueArgs

comptime _Coordinates = SIMD[DType.float64, 4]


struct MeshMembership(Copyable, Movable):
    var nodes: List[Int]
    var elements: List[Int]
    var line: List[Int]
    var segments: List[Int]
    var facets: List[Int]
    var volume_mesh: Bool
    var group: Int
    var element_width: Int
    var element_arguments: List[CommandValue]

    def __init__(out self):
        self.nodes = []
        self.elements = []
        self.line = []
        self.segments = []
        self.facets = []
        self.volume_mesh = False
        self.group = 0
        self.element_width = 0
        self.element_arguments = []


def mesh_tags(meshes: Dict[Int, MeshMembership], command: String, args: ValueArgs) raises -> Reply:
    var nodes = command == "getNodeTags"
    var tags = Set[Int]()
    if args.count() >= 3 and args.token(1) == "-mesh" and (nodes or args.count() == 3):
        for i in range(2, args.count()):
            var tag = args.integer(i)
            expect(tag in meshes, "mesh " + String(tag) + " does not exist")
            ref mesh = meshes[tag]
            var ids = mesh.nodes.copy() if nodes else mesh.elements.copy()
            for id in ids:
                tags.add(id)
    var result: List[Int] = []
    for id in tags:
        result.append(id)
    sort(result)
    return Reply(result^)


def _node_coordinates(session: OpenSeesSession, tag: Int) raises -> _Coordinates:
    expect(
        tag in session.builder.nodes and tag not in session.builder.analysis_state.removed_nodes,
        "line mesh node " + String(tag) + " does not exist",
    )
    ref node = session.builder.nodes[tag]
    expect(node.coordinate_count == session.builder.dimension, "line mesh dimensions differ")
    var result = _Coordinates(node.x, node.y, node.z, 0.0)
    # The mesh generator uses current trial positions, including uncommitted edits.
    if node.ndf >= node.coordinate_count:
        if tag in session.trial_node_edits:
            for d in range(node.coordinate_count):
                result[d] += session.trial_node_edits[tag][d]
        elif tag in session.committed_node_edits:
            for d in range(node.coordinate_count):
                result[d] += session.committed_node_edits[tag][d]
    return result


def _line_mesh(
    mut session: OpenSeesSession,
    args: ValueArgs,
    start_node: Int,
    mut membership: MeshMembership,
) raises:
    var n = args.count()
    expect(n >= 8, "mesh line expects a tag, node count, node tags, ID, NDF and size")
    var count = args.integer(3)
    expect(1 <= count <= n - 7, "invalid line mesh node count")
    membership.group = args.integer(count + 4)
    var ndf = args.integer(count + 5)
    var size = args.number(count + 6)
    expect(ndf > 0 and size > 0.0 and isfinite(size), "invalid line mesh NDF or size")
    var kind = args.word(count + 7) if n > count + 7 else ""
    require(
        kind
        in [
            "",
            "elasticBeamColumn",
            "forceBeamColumn",
            "dispBeamColumn",
            "timoshenkoBeamColumn",
            "corotTruss",
        ],
        "mesh line element " + kind,
    )
    require(
        kind == "" or not len(session.builder.stale_element_coordinates),
        "new elements with unsynchronized node coordinates",
    )
    var points: List[_Coordinates] = []
    for i in range(count):
        var tag = args.integer(i + 4)
        membership.nodes.append(tag)
        points.append(_node_coordinates(session, tag))
    var next_node = start_node
    var connectivity: List[Int] = []
    var generated: List[_Coordinates] = []
    for i in range(count - 1):
        var delta = points[i + 1] - points[i]
        var divisions = floor(sqrt((delta * delta).reduce_add()) / size + 0.5)
        expect(divisions <= Float64(2147483648 - next_node), "line mesh node tag overflow")
        var steps = Int(divisions)
        if steps == 0:
            continue
        var first = membership.nodes[i]
        var step = delta / Float64(steps)
        var point = points[i]
        for _ in range(1, steps):
            point += step
            generated.append(point)
            membership.nodes.append(next_node)
            connectivity.extend([first, next_node])
            first = next_node
            next_node += 1
        connectivity.extend([first, membership.nodes[i + 1]])
    if count == 2:
        membership.line.append(membership.nodes[0])
        for i in range(len(generated)):
            membership.line.append(start_node + i)
        membership.line.append(membership.nodes[1])
    membership.segments = connectivity.copy()
    _add_mesh_nodes(session, start_node, ndf, generated)
    if kind != "":
        _add_mesh_elements(session, args, kind, count + 8, connectivity, 2, membership)


def _add_mesh_elements(
    mut session: OpenSeesSession,
    args: ValueArgs,
    kind: String,
    start: Int,
    connectivity: List[Int],
    width: Int,
    mut membership: MeshMembership,
) raises:
    membership.element_width = width
    membership.element_arguments = [CommandValue(kind.copy())]
    for i in range(start, args.count()):
        membership.element_arguments.append(args.values[i].copy())
    _create_mesh_elements(session, connectivity, membership)


def _create_mesh_elements(
    mut session: OpenSeesSession, connectivity: List[Int], mut membership: MeshMembership
) raises:
    var width = membership.element_width
    var highest_element: Optional[Int] = None
    for element in session.builder.input.elements:
        if element.id not in session.builder.analysis_state.removed_elements:
            highest_element = max(highest_element.or_else(element.id), element.id)
    var element_tag = highest_element.or_else(0)
    var count = len(connectivity) // width
    expect(count <= 2147483647 - element_tag, "mesh element tag overflow")
    # The connectivity already gives the batch size. Allocate it before
    # appending so large ElementInput buffers never grow during this mesh.
    ref elements = session.builder.input.elements
    var required = len(elements) + count
    if required > elements.capacity():
        elements.reserve(max(required, 2 * elements.capacity()))
    for offset in range(0, count * width, width):
        element_tag += 1
        var values: List[CommandValue] = [
            CommandValue("element"),
            membership.element_arguments[0].copy(),
            CommandValue(element_tag),
        ]
        for i in range(width):
            values.append(CommandValue(connectivity[offset + i]))
        for i in range(1, len(membership.element_arguments)):
            values.append(membership.element_arguments[i].copy())
        _ = define_element(session.builder, "element", ValueArgs(values^), True)
        membership.elements.append(element_tag)


def _add_mesh_nodes(
    mut session: OpenSeesSession, start: Int, ndf: Int, points: List[_Coordinates]
) raises:
    expect(len(points) <= 2147483648 - start, "mesh node tag overflow")
    for i in range(len(points)):
        var coordinates: List[Float64] = []
        for d in range(session.builder.dimension):
            coordinates.append(points[i][d])
        add_node(session.builder, start + i, coordinates, ndf)


def _edge(
    mut points: List[_Coordinates],
    first: _Coordinates,
    last: _Coordinates,
    axis: Int,
    size: Float64,
) raises:
    var q = first
    q[axis] += size
    expect(q[axis] > first[axis], "flume spacing is too small for its coordinates")
    while q[axis] < last[axis] - 0.5 * size:
        points.append(q)
        q[axis] += size


def _face(
    mut points: List[_Coordinates],
    first: _Coordinates,
    last: _Coordinates,
    axis: Int,
    cross: Int,
    size: Float64,
) raises:
    var q = first
    q[axis] += size
    expect(q[axis] > first[axis], "flume spacing is too small for its coordinates")
    while q[axis] < last[axis] - 0.5 * size:
        _edge(points, q, last, cross, size)
        q[axis] += size


def _flume_mesh(
    mut session: OpenSeesSession,
    args: ValueArgs,
    start_node: Int,
    mut membership: MeshMembership,
) raises:
    var dimension = session.builder.dimension
    expect(dimension in [2, 3], "mesh flume requires a planar or spatial domain")
    var size_index = 5 + 2 * dimension
    expect(args.count() > size_index, "mesh flume expects origin, dimensions and spacing")
    membership.group = args.integer(3)
    var ndf = args.integer(4)
    var size = args.number(size_index)
    expect(ndf > 0 and size > 0.0 and isfinite(size), "invalid flume mesh NDF or size")
    var top = args.token(size_index + 1) == "-top"
    var origin = _Coordinates(0.0)
    var widths = _Coordinates(0.0)
    for d in range(dimension):
        origin[d] = args.number(5 + d)
        widths[d] = args.number(5 + dimension + d)
        expect(
            widths[d] > 0.0 and isfinite(widths[d]) and isfinite(origin[d] + widths[d]),
            "invalid flume mesh dimension",
        )
    var corners: List[_Coordinates] = []
    for i in range(1 << dimension):
        var corner = origin
        for d in range(dimension):
            if i & (1 << d):
                corner[d] += widths[d]
        corners.append(corner)
    var points = corners.copy()
    var edges: List[Tuple[Int, Int, Int]] = []
    if dimension == 2:
        edges.append((0, 1, 0))
        if top:
            edges.append((2, 3, 0))
        edges.extend([(0, 2, 1), (1, 3, 1)])
    else:
        edges = [
            (0, 1, 0),
            (2, 3, 0),
            (0, 2, 1),
            (1, 3, 1),
            (4, 5, 0),
            (6, 7, 0),
            (4, 6, 1),
            (5, 7, 1),
            (0, 4, 2),
            (1, 5, 2),
            (2, 6, 2),
            (3, 7, 2),
        ]
    for first, last, axis in edges:
        _edge(points, corners[first], corners[last], axis, size)
    if dimension == 3:
        var faces: List[Tuple[Int, Int, Int, Int]] = [
            (0, 3, 0, 1),
            (0, 5, 0, 2),
            (1, 7, 1, 2),
            (2, 7, 0, 2),
            (0, 6, 1, 2),
        ]
        if top:
            faces.append((4, 7, 0, 1))
        for first, last, axis, cross in faces:
            _face(points, corners[first], corners[last], axis, cross, size)
    _add_mesh_nodes(session, start_node, ndf, points)
    for i in range(len(points)):
        membership.nodes.append(start_node + i)


def _quad_mesh(
    mut session: OpenSeesSession,
    meshes: Dict[Int, MeshMembership],
    args: ValueArgs,
    start_node: Int,
    mut membership: MeshMembership,
) raises:
    require(session.builder.dimension == 2, "mesh quad requires a planar domain")
    expect(args.count() >= 11 and args.integer(3) == 4, "mesh quad expects four boundary lines")
    membership.group = args.integer(8)
    var ndf = args.integer(9)
    var size = args.number(10)
    expect(ndf > 0 and size > 0.0 and isfinite(size), "invalid quad mesh NDF or size")
    var kind = args.word(11) if args.count() >= 12 else ""
    require(kind in ["", "tri31", "quad", "stdQuad"], "mesh quad element " + kind)
    require(
        kind == "" or not len(session.builder.stale_element_coordinates),
        "new elements with unsynchronized node coordinates",
    )
    var sides: List[List[Int]] = []
    var boundary = Set[Int]()
    for i in range(4, 8):
        var tag = args.integer(i)
        expect(
            tag in meshes and len(meshes[tag].line) >= 2,
            "mesh quad boundary is not a two-point line",
        )
        sides.append(meshes[tag].line.copy())
        for node in sides[len(sides) - 1]:
            boundary.add(node)
    var m = len(sides[0]) - 1
    var n = len(sides[1]) - 1
    expect(
        m + 1 == len(sides[2]) and n + 1 == len(sides[3]),
        "mesh quad opposite lines must have equal subdivision counts",
    )

    # Orient the sides in the supplied traversal order, with side 0 traversed
    # toward its common endpoint with side 1.
    if sides[0][0] in [sides[1][0], sides[1][n]]:
        _reverse_line(sides[0])
    for i in range(1, 4):
        var previous = sides[i - 1][len(sides[i - 1]) - 1]
        if sides[i][0] != previous:
            expect(sides[i][len(sides[i]) - 1] == previous, "disconnected quad mesh boundaries")
            _reverse_line(sides[i])
    expect(sides[3][n] == sides[0][0] and len(boundary) >= 4, "quad mesh boundaries do not close")
    for tag in boundary:
        membership.nodes.append(tag)

    var grid = List[Int](length=(m + 1) * (n + 1), fill=0)
    var generated: List[_Coordinates] = []
    var stride = n + 1
    expect((m - 1) * (n - 1) <= 2147483648 - start_node, "quad mesh node tag overflow")
    for i in range(m + 1):
        var top = _Coordinates(0.0)
        var bottom = _Coordinates(0.0)
        if 0 < i < m:
            top = _node_coordinates(session, sides[2][m - i])
            bottom = _node_coordinates(session, sides[0][i])
        for j in range(n + 1):
            var index = i * stride + j
            if i == 0:
                grid[index] = sides[3][n - j]
            elif i == m:
                grid[index] = sides[1][j]
            elif j == 0:
                grid[index] = sides[0][i]
            elif j == n:
                grid[index] = sides[2][m - i]
            else:
                var fraction = Float64(j) / Float64(n)
                var tag = start_node + len(generated)
                generated.append(fraction * top + (1.0 - fraction) * bottom)
                grid[index] = tag
                membership.nodes.append(tag)

    _add_mesh_nodes(session, start_node, ndf, generated)
    if kind == "":
        return
    var connectivity: List[Int] = []
    var triangles = kind == "tri31"
    for i in range(m):
        for j in range(n):
            var index = i * stride + j
            var a = grid[index]
            var b = grid[index + stride]
            var c = grid[index + stride + 1]
            var d = grid[index + 1]
            connectivity.extend([a, b, c])
            if triangles:
                connectivity.extend([a, c])
            connectivity.append(d)
    _add_mesh_elements(session, args, kind, 12, connectivity, 3 if triangles else 4, membership)


def _reverse_line(mut line: List[Int]):
    for i in range(len(line) // 2):
        var end = len(line) - 1 - i
        var tag = line[i]
        line[i] = line[end]
        line[end] = tag


def create_mesh(
    mut session: OpenSeesSession, mut meshes: Dict[Int, MeshMembership], start: Int, args: ValueArgs
) raises -> Reply:
    session.check_builder_command("mesh", args)
    expect(args.count() >= 3, "mesh expects a type and tag")
    var kind = args.word(1)
    require(kind in ["line", "flume", "tri", "quad", "tet"], "mesh " + kind)
    var tag = args.integer(2)
    expect(tag not in meshes, "mesh tag already exists")
    var last: Optional[Int] = None
    for node in session.builder.nodes.keys():
        if node not in session.builder.analysis_state.removed_nodes:
            last = max(last.or_else(node), node)
    var start_node = max(start, last.or_else(0) + 1)
    var membership = MeshMembership()
    if kind == "line":
        _line_mesh(session, args, start_node, membership)
    elif kind == "flume":
        _flume_mesh(session, args, start_node, membership)
    elif kind == "tri":
        _tri_mesh(session, meshes, args, start_node, membership)
    elif kind == "tet":
        _tet_mesh(session, meshes, args, start_node, membership)
    else:
        _quad_mesh(session, meshes, args, start_node, membership)
    meshes[tag] = membership^
    return Reply()


def _mesh_for_triangle(
    meshes: Dict[Int, MeshMembership],
    memberships: Dict[Int, List[Int]],
    a: Int,
    b: Int,
    c: Int,
) raises -> Optional[Int]:
    var shared: Optional[Int] = None
    for tag in memberships[a]:
        if tag not in memberships[b] or tag not in memberships[c]:
            continue
        ref candidate = meshes[tag]
        var replace = not shared
        if shared:
            ref existing = meshes[shared.value()]
            replace = (
                candidate.group
                < existing.group if existing.element_width
                > 0 else candidate.element_width
                > 0
                or candidate.group < existing.group
            )
        if replace:
            shared = tag
    if shared:
        return shared
    var lowest: Optional[Int] = None
    for node in [a, b, c]:
        for tag in memberships[node]:
            ref candidate = meshes[tag]
            if candidate.element_width > 0 and (
                not lowest or candidate.group < meshes[lowest.value()].group
            ):
                lowest = tag
    return lowest


def remesh(
    mut session: OpenSeesSession, mut meshes: Dict[Int, MeshMembership], start: Int, args: ValueArgs
) raises -> Reply:
    expect(args.count() > 1, "basic background mesh size has not been set")
    var alpha = args.number(1)
    var mesh_tags: List[Int] = []
    for tag in meshes.keys():
        if meshes[tag].group != 0:
            mesh_tags.append(tag)
    if len(mesh_tags) == 0 or session.builder.dimension not in [2, 3]:
        return Reply()
    session.check_builder_command("remesh", args)
    sort(mesh_tags)
    var memberships: Dict[Int, List[Int]] = {}
    for tag in mesh_tags:
        for node in meshes[tag].nodes:
            if node not in memberships:
                memberships[node] = []
            if tag not in memberships[node]:
                memberships[node].append(tag)
    var nodes: List[Int] = []
    for tag in memberships.keys():
        nodes.append(tag)
    sort(nodes)
    var points: List[_Coordinates] = []
    for node in nodes:
        var point = _node_coordinates(session, node)
        expect(
            session.builder.nodes[node].ndf >= session.builder.dimension,
            "remesh node requires translational DOFs",
        )
        points.append(point)
    var connectivity: Dict[Int, List[Int]] = {}
    if session.builder.dimension == 3:
        for cell in alpha_tetrahedra(points, alpha):
            var a = nodes[Int(cell[0])]
            var b = nodes[Int(cell[1])]
            var c = nodes[Int(cell[2])]
            var d = nodes[Int(cell[3])]
            var target = _mesh_for_tetrahedron(meshes, memberships, a, b, c, d)
            if target:
                var tag = target.value()
                if meshes[tag].group >= 0 or meshes[tag].element_width == 0:
                    continue
                if tag not in connectivity:
                    connectivity[tag] = []
                connectivity[tag].extend([a, b, c, d])
    else:
        for triangle in alpha_triangles(points, alpha):
            var a = nodes[Int(triangle[0])]
            var b = nodes[Int(triangle[1])]
            var c = nodes[Int(triangle[2])]
            var target = _mesh_for_triangle(meshes, memberships, a, b, c)
            if target:
                var tag = target.value()
                if meshes[tag].group >= 0 or meshes[tag].element_width == 0:
                    continue
                if tag not in connectivity:
                    connectivity[tag] = []
                connectivity[tag].extend([a, b, c])

    _add_mesh_pressure_nodes(session, nodes, start)

    for tag in mesh_tags:
        if tag not in connectivity:
            continue
        ref mesh = meshes[tag]
        for element in mesh.elements:
            for i in range(len(session.builder.input.elements) - 1, -1, -1):
                if session.builder.input.elements[i].id == element:
                    _ = session.builder.input.elements.pop(i)
                    break
            if element in session.builder.elements_state.element_tags:
                session.builder.elements_state.element_tags.remove(element)
        mesh.elements.clear()
        _create_mesh_elements(session, connectivity[tag], mesh)
    return Reply()


def _add_mesh_pressure_nodes(
    mut session: OpenSeesSession,
    nodes: List[Int],
    start: Int,
    use_deformed: Bool = False,
) raises:
    var next_node = max(1, start)
    for node in session.builder.nodes.keys():
        if node not in session.builder.analysis_state.removed_nodes:
            next_node = max(next_node, node + 1)
    for node in nodes:
        if node not in session.builder.elements_state.pressure_nodes:
            ref original = session.builder.nodes[node]
            var point = _Coordinates(original.x, original.y, original.z, 0.0)
            if use_deformed:
                point = _node_coordinates(session, node)
            var coordinates: List[Float64] = []
            for axis in range(session.builder.dimension):
                coordinates.append(point[axis])
            expect(next_node <= 2147483647, "pressure node tag overflow")
            add_node(session.builder, next_node, coordinates, 1)
            session.builder.elements_state.pressure_nodes[node] = next_node
            next_node += 1


def _tri_boundary(
    meshes: Dict[Int, MeshMembership], args: ValueArgs, count: Int
) raises -> List[Int]:
    var neighbors: Dict[Int, List[Int]] = {}
    for i in range(4, 4 + count):
        var tag = args.integer(i)
        expect(tag in meshes and len(meshes[tag].segments) > 0, "mesh tri boundary is not a line")
        ref segments = meshes[tag].segments
        for j in range(0, len(segments), 2):
            var a = segments[j]
            var b = segments[j + 1]
            expect(a != b, "mesh tri degenerate boundary segment")
            if a not in neighbors:
                neighbors[a] = []
            if b not in neighbors:
                neighbors[b] = []
            if b not in neighbors[a]:
                neighbors[a].append(b)
                neighbors[b].append(a)
    expect(len(neighbors) >= 3, "mesh tri requires at least three distinct boundary nodes")
    var first = 2147483647
    for node in neighbors.keys():
        expect(len(neighbors[node]) == 2, "mesh tri requires a closed boundary")
        first = min(first, node)
    var boundary: List[Int] = [first]
    var next = neighbors[first][0]
    while next != first:
        var previous = boundary[len(boundary) - 1]
        boundary.append(next)
        ref adjacent = neighbors[next]
        next = adjacent[1] if adjacent[0] == previous else adjacent[0]
    require(len(boundary) == len(neighbors), "mesh tri multiple boundary loops")
    return boundary^


def _within_polygon(
    point: _Coordinates, boundary: List[Int], points: Dict[Int, _Coordinates]
) raises -> Bool:
    var inside = False
    for i in range(len(boundary)):
        var a = points[boundary[i]]
        var b = points[boundary[(i + 1) % len(boundary)]]
        if (a[1] > point[1]) != (b[1] > point[1]):
            if point[0] < a[0] + (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1]):
                inside = not inside
    return inside


def _tri_mesh(
    mut session: OpenSeesSession,
    meshes: Dict[Int, MeshMembership],
    args: ValueArgs,
    start_node: Int,
    mut membership: MeshMembership,
) raises:
    require(session.builder.dimension in [2, 3], "mesh tri spatial dimension")
    expect(args.count() >= 8, "mesh tri expects a boundary, ID, NDF and size")
    var count = args.integer(3)
    expect(count > 0 and count <= args.count() - 7, "mesh tri boundary line count")
    membership.group = args.integer(4 + count)
    var ndf = args.integer(5 + count)
    var size = args.number(6 + count)
    expect(ndf > 0 and size > 0.0 and isfinite(size), "invalid mesh tri NDF or size")
    var kind_index = 7 + count
    var kind = args.word(kind_index) if args.count() > kind_index else ""
    require(kind in ["", "tri31", "PFEMElementBubble"], "mesh tri element " + kind)
    require(kind == "" or session.builder.dimension == 2, "mesh tri spatial surface element")
    require(
        kind == "" or not len(session.builder.stale_element_coordinates),
        "new elements with unsynchronized node coordinates",
    )

    var boundary = _tri_boundary(meshes, args, count)
    membership.nodes = boundary.copy()
    sort(membership.nodes)
    var points_by_tag: Dict[Int, _Coordinates] = {}
    var points: List[_Coordinates] = []
    for tag in membership.nodes:
        points.append(_node_coordinates(session, tag))
    if session.builder.dimension == 3:
        _project_spatial_boundary(points)
    for i in range(len(points)):
        points_by_tag[membership.nodes[i]] = points[i]
    var edges: Set[Tuple[Int, Int]] = Set[Tuple[Int, Int]]()
    var connectivity: List[Int] = []
    for triangle in alpha_triangles(points, -1.0):
        var a = membership.nodes[Int(triangle[0])]
        var b = membership.nodes[Int(triangle[1])]
        var c = membership.nodes[Int(triangle[2])]
        var pa = points_by_tag[a]
        var pb = points_by_tag[b]
        var pc = points_by_tag[c]
        if not _within_polygon((pa + pb + pc) / 3.0, boundary, points_by_tag):
            continue
        var ab = pb - pa
        var ac = pc - pa
        require(ab[0] * ac[1] - ab[1] * ac[0] <= size * size, "mesh tri area refinement")
        # Triangle's q switch can insert points to resolve angles below 20 degrees.
        var bc = pc - pb
        for pair in [(ab, ac), (-ab, bc), (-ac, -bc)]:
            var (u, v) = pair
            var dot = (u * v).reduce_add()
            var squared_lengths = (u * u).reduce_add() * (v * v).reduce_add()
            require(
                dot <= 0.0 or dot * dot <= 0.883022221559489 * squared_lengths,
                "mesh tri angle refinement",
            )
        edges.add((min(a, b), max(a, b)))
        edges.add((min(b, c), max(b, c)))
        edges.add((min(c, a), max(c, a)))
        connectivity.extend([a, b, c])
    for i in range(len(boundary)):
        var a = boundary[i]
        var b = boundary[(i + 1) % len(boundary)]
        require((min(a, b), max(a, b)) in edges, "mesh tri boundary segment recovery")
    membership.facets = connectivity.copy()
    if kind == "":
        return
    if kind == "PFEMElementBubble":
        _add_mesh_pressure_nodes(session, membership.nodes, start_node, use_deformed=True)
    _add_mesh_elements(session, args, kind, kind_index + 1, connectivity, 3, membership)


def _project_spatial_boundary(mut points: List[_Coordinates]) raises:
    var origin = points[0]
    var axis = points[1] - origin
    var length = sqrt((axis * axis).reduce_add())
    expect(length > 0.0, "mesh tri coincident spatial vertices")
    axis /= length
    var normal = _Coordinates(0.0)
    var normal_length = 0.0
    for i in range(2, len(points)):
        var candidate = cross3(axis, points[i] - origin)
        var magnitude = sqrt((candidate * candidate).reduce_add())
        if magnitude > normal_length:
            normal = candidate
            normal_length = magnitude
    expect(normal_length > 0.0, "mesh tri collinear spatial vertices")
    normal /= normal_length
    var perpendicular = cross3(normal, axis)
    for i in range(len(points)):
        var offset = points[i] - origin
        require(
            abs((offset * normal).reduce_add()) <= 1e-10 * max(length, normal_length),
            "mesh tri nonplanar boundary",
        )
        points[i] = _Coordinates(
            (offset * axis).reduce_add(), (offset * perpendicular).reduce_add(), 0.0, 0.0
        )


def _mesh_for_tetrahedron(
    meshes: Dict[Int, MeshMembership],
    memberships: Dict[Int, List[Int]],
    a: Int,
    b: Int,
    c: Int,
    d: Int,
) raises -> Optional[Int]:
    for tag in memberships[a]:
        if tag in memberships[b] and tag in memberships[c] and tag in memberships[d]:
            return tag
    var lowest: Optional[Int] = None
    var group = 0
    for node in [a, b, c, d]:
        for tag in memberships[node]:
            ref member = meshes[tag]
            if member.volume_mesh and member.group < group:
                lowest = tag
                group = member.group
    return lowest


def _tet_mesh(
    mut session: OpenSeesSession,
    meshes: Dict[Int, MeshMembership],
    args: ValueArgs,
    start_node: Int,
    mut membership: MeshMembership,
) raises:
    require(session.builder.dimension == 3, "mesh tet spatial domain")
    expect(args.count() >= 11, "mesh tet expects facets, ID, NDF and size")
    var count = args.integer(3)
    expect(4 <= count <= args.count() - 7, "mesh tet requires at least four facet meshes")
    membership.group = args.integer(4 + count)
    membership.volume_mesh = True
    var ndf = args.integer(5 + count)
    var size = args.number(6 + count)
    expect(ndf > 0 and size > 0.0 and isfinite(size), "invalid mesh tet NDF or size")
    var kind_index = 7 + count
    var kind = args.word(kind_index) if args.count() > kind_index else ""
    require(kind in ["", "FourNodeTetrahedron", "PFEMElementBubble"], "mesh tet element " + kind)
    require(
        kind == "" or not len(session.builder.stale_element_coordinates),
        "new elements with unsynchronized node coordinates",
    )

    var facets = Set[Face]()
    var node_tags = Set[Int]()
    for i in range(4, 4 + count):
        var tag = args.integer(i)
        require(tag in meshes and len(meshes[tag].facets) > 0, "mesh tet triangular facets")
        ref source = meshes[tag].facets
        for j in range(0, len(source), 3):
            var key = face_key(source[j], source[j + 1], source[j + 2])
            expect(key not in facets, "repeated mesh tet facet")
            facets.add(key)
            for local in range(3):
                node_tags.add(source[j + local])
    for node in node_tags:
        membership.nodes.append(node)
    sort(membership.nodes)
    var points: List[_Coordinates] = []
    for node in membership.nodes:
        points.append(_node_coordinates(session, node))
    var tetrahedra = alpha_tetrahedra(points, -1.0)
    require(len(tetrahedra) > 0, "mesh tet degenerate geometry")
    var actual_facets = Set[Face]()
    var connectivity: List[Int] = []
    for cell in tetrahedra:
        var a = Int(cell[0])
        var b = Int(cell[1])
        var c = Int(cell[2])
        var d = Int(cell[3])
        var volume = six_volume(points[a], points[b], points[c], points[d])
        require(volume <= size * size * size / 1.414, "mesh tet volume refinement")
        require(radius_edge_ratio(points, cell) <= 2.0, "mesh tet radius-edge refinement")
        for i in range(4):
            connectivity.append(membership.nodes[Int(cell[i])])
            var key = face_key(
                membership.nodes[Int(cell[(i + 1) % 4])],
                membership.nodes[Int(cell[(i + 2) % 4])],
                membership.nodes[Int(cell[(i + 3) % 4])],
            )
            if key in actual_facets:
                actual_facets.remove(key)
            else:
                actual_facets.add(key)
    require(len(actual_facets) == len(facets), "mesh tet boundary facet recovery")
    for facet in facets:
        require(facet in actual_facets, "mesh tet boundary facet recovery")
    if kind == "PFEMElementBubble":
        _add_mesh_pressure_nodes(session, membership.nodes, start_node, use_deformed=True)
    if kind != "":
        _add_mesh_elements(session, args, kind, kind_index + 1, connectivity, 4, membership)
