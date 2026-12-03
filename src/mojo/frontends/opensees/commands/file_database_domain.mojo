from .file_database_records import send_ids, receive_ids, send_vector, receive_vector
from std.ffi import _Global


def _initial_database_tag() -> Int:
    return 0


# FE_Datastore::lastDbTag is shared by all datastores in the process.
comptime _last_database_tag = _Global[
    StorageType=Int, name="StrutFileDatastoreLastTag", init_fn=_initial_database_tag
]


struct FileDatabaseTags:
    var first: Int
    var count: Int

    def __init__(out self):
        self.first = 0
        self.count = 0

    def reserve(mut self, count: Int) raises:
        if count != self.count:
            var last = _last_database_tag.get_or_create_ptr()
            self.first = last[]
            self.count = count
            last[] += count


@fieldwise_init
struct SavedNode(Copyable, Movable):
    var tag: Int
    var coordinates: List[Float64]
    var ndf: Int
    var displacement: List[Float64]
    var velocity: List[Float64]
    var acceleration: List[Float64]
    var mass: List[Float64]
    var load: List[Float64]


@fieldwise_init
struct SavedTruss(ImplicitlyCopyable, Movable):
    var tag: Int
    var corotational: Bool
    var i: Int
    var j: Int
    var dimension: Int
    var ndof: Int
    var area: Float64
    var rho: Float64
    var rayleigh: Bool
    var consistent_mass: Bool
    var initial_displacement: Bool
    var material: Int
    var modulus: Float64
    var compression_modulus: Float64
    var viscosity: Float64


@fieldwise_init
struct SavedSP(ImplicitlyCopyable, Movable):
    var node: Int
    var dof: Int


@fieldwise_init
struct SavedLoad(Copyable, Movable):
    var tag: Int
    var node: Int
    var values: List[Float64]


@fieldwise_init
struct SavedPattern(Copyable, Movable):
    var tag: Int
    var series_class: Int
    var series_factor: Float64
    var current_factor: Float64
    var scale_factor: Float64
    var frozen: Bool
    var loads: List[SavedLoad]


@fieldwise_init
struct SavedDomain(Movable):
    var time: Float64
    var nodes: List[SavedNode]
    var trusses: List[SavedTruss]
    var fixed: List[SavedSP]
    var patterns: List[SavedPattern]


def _require(condition: Bool, description: String) raises:
    if not condition:
        raise Error("unsupported FileDatastore " + description)


def _classes(prefix: String, tag: Int, commit: Int, count: Int) raises -> List[Int]:
    if count == 0:
        return []
    _require(0 < count <= 1000000, "object count")
    return receive_ids(prefix, tag, commit, count * 2)


def save_file_domain(
    prefix: String, commit: Int, domain: SavedDomain, mut tags: FileDatabaseTags
) raises:
    # OpenSees builds the topology tables before calling sendSelf on each object.
    var geo = (
        1 if len(domain.nodes)
        or len(domain.trusses)
        or len(domain.fixed)
        or len(domain.patterns) else 0
    )
    var count = 8 + 5 * len(domain.nodes) + 2 * len(domain.trusses) + len(domain.fixed)
    for pattern in domain.patterns:
        count += 5 + len(pattern.loads)
    tags.reserve(count)
    var base = tags.first
    var id = base + 8
    var node_ids = List[Int]()
    var truss_ids = List[Int]()
    var sp_ids = List[Int]()
    var pattern_ids = List[Int]()
    for _ in domain.nodes:
        id += 1
        node_ids.extend([1, id])
    for truss in domain.trusses:
        id += 1
        truss_ids.extend([14 if truss.corotational else 12, id])
    for _ in domain.fixed:
        id += 1
        sp_ids.extend([1, id])
    for _ in domain.patterns:
        id += 1
        pattern_ids.extend([1, id])
    send_ids(
        prefix,
        0,
        commit,
        [
            geo,
            len(domain.nodes),
            len(domain.trusses),
            len(domain.fixed),
            0,
            len(domain.patterns),
            base + 1,
            base + 2,
            base + 3,
            base + 5,
            base + 7,
            0,
            base + 8,
            0,
            base + 4,
            0,
            base + 6,
        ],
    )
    send_vector(prefix, 0, commit, [domain.time])
    if len(node_ids):
        send_ids(prefix, base + 1, geo, node_ids)
    if len(truss_ids):
        send_ids(prefix, base + 2, geo, truss_ids)
    if len(sp_ids):
        send_ids(prefix, base + 3, geo, sp_ids)
    if len(pattern_ids):
        send_ids(prefix, base + 7, geo, pattern_ids)
    for i in range(len(domain.nodes)):
        ref node = domain.nodes[i]
        var tag = node_ids[2 * i + 1]
        var width = node.ndf
        var no_disp = 0 if len(node.displacement) else 1
        var no_vel = 0 if len(node.velocity) else 1
        var no_accel = 0 if len(node.acceleration) else 1
        var no_mass = 0 if len(node.mass) else 1
        var no_load = 0 if len(node.load) else 1
        send_ids(
            prefix,
            tag,
            commit,
            [
                node.tag,
                width,
                no_disp,
                no_vel,
                no_accel,
                no_mass,
                no_load,
                len(node.coordinates),
                id + 1,
                id + 2,
                id + 3,
                id + 4,
                1,
                0,
            ],
        )
        send_vector(prefix, tag, commit, node.coordinates)
        if no_disp == 0:
            send_vector(prefix, id + 1, commit, node.displacement)
        if no_vel == 0:
            send_vector(prefix, id + 2, commit, node.velocity)
        if no_accel == 0:
            send_vector(prefix, id + 3, commit, node.acceleration)
        if no_mass == 0:
            send_vector(prefix, tag, commit, node.mass, "MATs")
        if no_load == 0:
            send_vector(prefix, id + 4, commit, node.load)
        id += 4
    for i in range(len(domain.trusses)):
        var truss = domain.trusses[i]
        var tag = truss_ids[2 * i + 1]
        id += 1
        var data: List[Float64] = [
            Float64(truss.tag),
            Float64(truss.dimension),
            Float64(truss.ndof),
            truss.area,
            1.0,
            Float64(id),
            truss.rho,
            1.0 if truss.rayleigh else 0.0,
            1.0 if truss.consistent_mass else 0.0,
        ]
        if not truss.corotational:
            data.extend([0.0, 0.0, 0.0, 1.0 if truss.initial_displacement else -1.0])
        send_vector(prefix, tag, commit, data)
        send_ids(prefix, tag, commit, [truss.i, truss.j])
        send_vector(
            prefix,
            id,
            commit,
            [
                Float64(truss.material),
                truss.modulus,
                truss.compression_modulus,
                truss.viscosity,
                0.0,
            ],
        )
    for i in range(len(domain.fixed)):
        var sp = domain.fixed[i]
        send_vector(
            prefix,
            sp_ids[2 * i + 1],
            commit,
            [
                Float64(i),
                Float64(sp.node),
                Float64(sp.dof - 1),
                0.0,
                1.0,
                0.0,
                -1.0,
                Float64(len(domain.fixed)),
                0.0,
                1.0,
                1.0,
            ],
        )
    for i in range(len(domain.patterns)):
        ref pattern = domain.patterns[i]
        var tag = pattern_ids[2 * i + 1]
        var topology = len(pattern.loads)
        var table = id + 1
        var series = id + 4
        send_ids(
            prefix,
            tag,
            commit,
            [
                topology,
                len(pattern.loads),
                0,
                0,
                table,
                id + 2,
                id + 3,
                0 if pattern.frozen else 1,
                pattern.series_class,
                series,
                pattern.tag,
            ],
        )
        send_vector(prefix, tag, commit, [pattern.current_factor, pattern.scale_factor])
        send_vector(prefix, series, commit, [pattern.series_factor])
        send_ids(prefix, tag, 0, [topology])
        id += 4
        var loads = List[Int]()
        for _ in pattern.loads:
            id += 1
            loads.extend([1, id])
        if len(loads):
            send_ids(prefix, table, topology, loads)
        for j in range(len(pattern.loads)):
            ref load = pattern.loads[j]
            var db_tag = loads[2 * j + 1]
            send_ids(
                prefix, db_tag, commit, [load.tag, load.node, len(load.values), 0, pattern.tag]
            )
            send_vector(prefix, db_tag, commit, load.values)
    send_ids(prefix, 0, 0, [_last_database_tag.get_or_create_ptr()[]])


def restore_file_domain(prefix: String, commit: Int) raises -> SavedDomain:
    try:
        return _restore_file_domain(prefix, commit)
    finally:
        try:
            var last = receive_ids(prefix, 0, 0, 1)[0]
            _last_database_tag.get_or_create_ptr()[] = last
        except:
            pass


def _restore_file_domain(prefix: String, commit: Int) raises -> SavedDomain:
    # The pinned reader looks in the 15-wide table even though its writer uses 17.
    var header = receive_ids(prefix, 0, commit, 15)
    var geo = header[0]
    _require(
        header[4] == 0 and header[11] == 0 and header[13] == 0,
        "constraints or parameters in checkpoint",
    )
    var time = receive_vector(prefix, 0, commit, 1)[0]
    var nodes = List[SavedNode]()
    var trusses = List[SavedTruss]()
    var fixed = List[SavedSP]()
    var patterns = List[SavedPattern]()
    var objects = _classes(prefix, header[6], geo, header[1])
    for i in range(0, len(objects), 2):
        _require(objects[i] == 1, "node class")
        var tag = objects[i + 1]
        var data = receive_ids(prefix, tag, commit, 14)
        var width = data[1]
        _require(1 <= data[7] <= 3 and 1 <= width <= 6 and data[12] == 1, "node dimensions")
        var coords = receive_vector(prefix, tag, commit, data[7])
        var displacement = (
            receive_vector(prefix, data[8], commit, width) if data[2] == 0 else List[Float64]()
        )
        var velocity = (
            receive_vector(prefix, data[9], commit, width) if data[3] == 0 else List[Float64]()
        )
        var acceleration = (
            receive_vector(prefix, data[10], commit, width) if data[4] == 0 else List[Float64]()
        )
        var mass = (
            receive_vector(prefix, tag, commit, width * width, "MATs") if data[5]
            == 0 else List[Float64]()
        )
        var load = (
            receive_vector(prefix, data[11], commit, width) if data[6] == 0 else List[Float64]()
        )
        nodes.append(
            SavedNode(
                data[0], coords^, width, displacement^, velocity^, acceleration^, mass^, load^
            )
        )
    objects = _classes(prefix, header[7], geo, header[2])
    for i in range(0, len(objects), 2):
        var corotational = objects[i] == 14
        _require(corotational or objects[i] == 12, "element class")
        var tag = objects[i + 1]
        var data = receive_vector(prefix, tag, commit, 9 if corotational else 13)
        _require(
            data[4] == 1.0
            and (corotational or (data[9] == 0.0 and data[10] == 0.0 and data[11] == 0.0)),
            "truss material or reference displacement",
        )
        var pair = receive_ids(prefix, tag, commit, 2)
        var elastic = receive_vector(prefix, Int(data[5]), commit, 5)
        trusses.append(
            SavedTruss(
                Int(data[0]),
                corotational,
                pair[0],
                pair[1],
                Int(data[1]),
                Int(data[2]),
                data[3],
                data[6],
                data[7] != 0.0,
                data[8] != 0.0,
                not corotational and data[12] > 0.0,
                Int(elastic[0]),
                elastic[1],
                elastic[2],
                elastic[3],
            )
        )
    objects = _classes(prefix, header[8], geo, header[3])
    for i in range(0, len(objects), 2):
        _require(objects[i] == 1, "constraint class")
        var data = receive_vector(prefix, objects[i + 1], commit, 11)
        _require(data[3] == 0.0 and data[4] == 1.0 and data[8] == 0.0, "nonzero domain constraint")
        fixed.append(SavedSP(Int(data[1]), Int(data[2]) + 1))
    objects = _classes(prefix, header[10], geo, header[5])
    for i in range(0, len(objects), 2):
        _require(objects[i] == 1, "pattern class")
        var tag = objects[i + 1]
        var data = receive_ids(prefix, tag, commit, 11)
        _require(
            data[2] == 0 and data[3] == 0 and data[8] in [1, 5], "pattern load or series class"
        )
        var scale = receive_vector(prefix, tag, commit, 2)
        var factor = receive_vector(prefix, data[9], commit, 1)[0]
        var loads = List[SavedLoad]()
        var entries = _classes(prefix, data[4], data[0], data[1])
        for j in range(0, len(entries), 2):
            _require(entries[j] == 1, "nodal load class")
            var load_id = entries[j + 1]
            var load = receive_ids(prefix, load_id, commit, 5)
            _require(load[3] == 0 and 1 <= load[2] <= 6, "nodal load width or flag")
            loads.append(
                SavedLoad(load[0], load[1], receive_vector(prefix, load_id, commit, load[2]))
            )
        patterns.append(
            SavedPattern(data[10], data[8], factor, scale[0], scale[1], data[7] == 0, loads^)
        )
    return SavedDomain(time, nodes^, trusses^, fixed^, patterns^)
