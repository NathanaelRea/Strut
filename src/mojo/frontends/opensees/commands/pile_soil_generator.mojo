from std.collections import Set
from std.ffi import external_call
from std.math import cos, pow, sin, sqrt, tan
from std.pathlib import Path

from ..args import CommandArgs, expect
from ..host import CommandHost

comptime _Properties = SIMD[DType.float64, 16]
comptime _Weight = 0
comptime _Width = 1
comptime _Strength = 2
comptime _Strain = 3
comptime _PressureRatio = 4
comptime _Drag = 5
comptime _Damping = 6
comptime _Capacity = 7
comptime _HalfDisplacement = 8
comptime _Radians = 3.141592654 / 180.0


@fieldwise_init
struct _Interval(ImplicitlyCopyable, Movable):
    var top: Float64
    var bottom: Float64
    var upper: Float64
    var lower: Float64

    def contains(self, elevation: Float64) -> Bool:
        return self.bottom <= elevation <= self.top

    def at(self, elevation: Float64) -> Float64:
        return self.upper + (elevation - self.top) * (self.lower - self.upper) / (
            self.bottom - self.top
        )


struct _Layer(ImplicitlyCopyable, Movable):
    var top: Float64
    var bottom: Float64
    var kind: Int
    var soil_type: Int
    var upper: _Properties
    var lower: _Properties

    def __init__(out self, top: Float64, bottom: Float64, kind: Int, soil_type: Int):
        self.top = top
        self.bottom = bottom
        self.kind = kind
        self.soil_type = soil_type
        self.upper = _Properties(0)
        self.lower = _Properties(0)

    def at(self, elevation: Float64) -> _Properties:
        return self.upper + (elevation - self.top) * (self.lower - self.upper) / (
            self.bottom - self.top
        )


@fieldwise_init
struct _Connection(ImplicitlyCopyable, Movable):
    var first: Int
    var second: Int
    var material: Int


struct _Profile:
    var layers: List[_Layer]
    var multipliers: List[_Interval]
    var loads: List[_Interval]
    var displacements: List[_Interval]
    var top: Float64
    var bottom: Float64

    def __init__(out self):
        self.layers = []
        self.multipliers = []
        self.loads = []
        self.displacements = []
        self.top = -Float64.MAX_FINITE
        self.bottom = Float64.MAX_FINITE

    def layer_at(self, elevation: Float64) -> Int:
        for i in range(len(self.layers)):
            if self.layers[i].bottom <= elevation <= self.layers[i].top:
                return i
        return -1

    def vertical_stress(self, elevation: Float64) -> Float64:
        if elevation > self.top or elevation < self.bottom:
            return 0.0
        var weight = 0.0
        for layer in self.layers:
            if layer.bottom <= elevation <= layer.top:
                weight = layer.at(elevation)[_Weight]
        var stress = 0.0
        for layer in self.layers:
            if elevation <= layer.bottom:
                stress += (
                    0.5 * (layer.upper[_Weight] + layer.lower[_Weight]) * (layer.top - layer.bottom)
                )
            elif elevation < layer.top:
                stress += 0.5 * (layer.upper[_Weight] + weight) * (layer.top - elevation)
        return stress


def _number(value: Float64) -> String:
    var buffer = Array[UInt8, 64](fill=0)
    var n = external_call["strfromd", Int32](
        buffer.unsafe_ptr(), UInt(len(buffer)), "%.6g".as_c_string_span(), value
    )
    return String(unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=Int(n)))


def _layer(fields: List[String], lateral: Bool) raises -> _Layer:
    var kind = Int(String(fields[0][byte=2:]))
    var order: List[Int] = [_Weight]
    if kind == 4:
        order.extend([_Capacity, _HalfDisplacement])
        if lateral:
            order.append(_Drag)
    else:
        order.extend([_Width, _Strength])
        if lateral and kind == 1:
            order.append(_Strain)
        if kind == 3:
            order.extend([_Strain, _PressureRatio])
        if lateral:
            order.append(_Drag)
    var end = 3 + 2 * len(order) + (1 if kind == 4 else 0)
    expect(len(fields) in [end, end + 2], "invalid pile soil layer fields")
    var soil_type = Int(fields[5]) if kind == 4 else (1 if kind == 1 else 2)
    var top = Float64(fields[1])
    var bottom = Float64(fields[2])
    expect(top > bottom, "pile soil layer requires descending elevations")
    var layer = _Layer(top, bottom, kind, soil_type)
    var i = 3
    for property in order:
        layer.upper[property] = Float64(fields[i])
        layer.lower[property] = Float64(fields[i + 1])
        i += 3 if kind == 4 and property == _Weight else 2
    if len(fields) > end:
        layer.upper[_Damping] = Float64(fields[end])
        layer.lower[_Damping] = Float64(fields[end + 1])
    return layer


def _read_profile(text: String, lateral: Bool) raises -> _Profile:
    var profile = _Profile()
    var material_names = ["py1", "py2", "py3", "py4"] if lateral else ["tz1", "tz2", "tz3", "tz4"]
    var multiplier_name = "mp" if lateral else "mt"
    for line in text.split("\n"):
        var fields: List[String] = []
        for token in line.split():
            fields.append(String(token))
        if len(fields) == 0:
            continue
        var name = fields[0]
        if name in material_names:
            var layer = _layer(fields, lateral)
            profile.top = max(profile.top, layer.top)
            profile.bottom = min(profile.bottom, layer.bottom)
            profile.layers.append(layer)
        elif name in [multiplier_name, "load", "sp"]:
            expect(len(fields) == 5, "invalid pile soil " + name + " fields")
            var interval = _Interval(
                Float64(fields[1]), Float64(fields[2]), Float64(fields[3]), Float64(fields[4])
            )
            expect(
                interval.top > interval.bottom, "pile soil pattern requires descending elevations"
            )
            if name == "load":
                profile.loads.append(interval)
            elif name == "sp":
                profile.displacements.append(interval)
            else:
                profile.multipliers.append(interval)
    expect(len(profile.layers) > 0, "no pile soil material layers")
    return profile^


@fieldwise_init
struct _NodeTable(Movable):
    var tags: List[Int]
    var elevations: Dict[Int, Float64]


def _read_nodes(text: String) raises -> _NodeTable:
    var tags: List[Int] = []
    var elevations: Dict[Int, Float64] = {}
    for line in text.split("\n"):
        var fields = String(line).split()
        if len(fields) > 0 and fields[0] == "node":
            expect(len(fields) >= 4, "pile soil requires node tag, x and elevation")
            var tag = Int(fields[1])
            tags.append(tag)
            elevations[tag] = Float64(fields[3])
    return _NodeTable(tags^, elevations^)


def _read_connections(text: String, springs: Bool) raises -> List[_Connection]:
    var result: List[_Connection] = []
    for line in text.split("\n"):
        var fields = String(line).split()
        if len(fields) > 0 and fields[0] == "element":
            expect(len(fields) >= (9 if springs else 5), "invalid pile soil element row")
            var material = Int(fields[6]) if springs else 0
            result.append(_Connection(Int(fields[3]), Int(fields[4]), material))
    return result^


def _attached_nodes(connections: List[_Connection]) -> Set[Int]:
    var nodes = Set[Int]()
    for connection in connections:
        nodes.add(connection.first)
        nodes.add(connection.second)
    return nodes^


def _tributary(
    node: Int,
    elevation: Float64,
    elevations: Dict[Int, Float64],
    piles: List[_Connection],
    spring_nodes: Set[Int],
    springs_only: Bool,
) raises -> SIMD[DType.float64, 2]:
    var ends = SIMD[DType.float64, 2](elevation)
    for pile in piles:
        if (
            pile.first == node
            and pile.second in elevations
            and (not springs_only or pile.second in spring_nodes)
        ):
            ends[0] = elevation + 0.5 * (elevations[pile.second] - elevation)
        if (
            pile.second == node
            and pile.first in elevations
            and (not springs_only or pile.first in spring_nodes)
        ):
            ends[1] = elevation + 0.5 * (elevations[pile.first] - elevation)
    return ends


def _sand_capacity(
    values: _Properties, depth: Float64, stress: Float64, liquefied: Bool
) -> Float64:
    if depth == 0.0:
        return 0.00001
    var width = values[_Width]
    var phi = values[_Strength] * _Radians
    var alpha = 0.5 * phi
    var beta = 45.0 * _Radians + alpha
    var passive = pow(tan(45.0 * _Radians - alpha), 2.0)
    var surface_term = 0.4 * tan(phi) * sin(beta) / (tan(beta - phi) * cos(alpha))
    if not liquefied:
        surface_term *= depth
    var shallow = stress * (
        surface_term
        + tan(beta) / tan(beta - phi) * (width + depth * tan(beta) * tan(alpha))
        + 0.4 * depth * tan(beta) * (tan(phi) * sin(beta) - tan(alpha))
        - passive * width
    )
    var deep = passive * width * stress * (pow(tan(beta), 8.0) - 1.0) + 0.4 * width * stress * tan(
        phi
    ) * pow(tan(beta), 4.0)
    var factor = 0.032 * pow(5.0 - depth / width, 2.6) + 0.88 if depth < 5.0 * width else 0.88
    var ultimate = min(shallow, deep) * factor
    if liquefied:
        var residual = 9.0 * values[_Strain] * stress * width
        ultimate += values[_PressureRatio] * (residual - ultimate)
    return ultimate


def _capacity(kind: Int, v: _Properties, depth: Float64, stress: Float64, lateral: Bool) -> Float64:
    if kind == 4:
        return v[_Capacity]
    if lateral:
        if kind == 1:
            return (
                min(9.0, 3.0 + stress / v[_Strength] + 0.5 / v[_Width] * depth)
                * v[_Strength]
                * v[_Width]
            )
        return _sand_capacity(v, depth, stress, kind == 3)
    if kind == 1:
        return v[_Strength] * v[_Width]
    if kind == 2 and depth == 0.0:
        return 0.00001
    var capacity = 0.4 * stress * tan(v[_Strength] * _Radians) * v[_Width]
    if kind == 3:
        capacity += v[_PressureRatio] * (v[_Strain] * v[_Width] * stress - capacity)
    return capacity


def _py_half_displacement(kind: Int, v: _Properties, depth: Float64, stress: Float64) -> Float64:
    if kind == 4:
        return v[_HalfDisplacement]
    if kind == 1:
        return 2.5 * v[_Width] * v[_Strain]
    if depth == 0.0:
        return 0.00001
    var phi = v[_Strength]
    var modulus = 0.3141 * pow(phi, 3.0) - 32.114 * pow(phi, 2.0) + 1109.2 * phi - 12808.0
    return (
        0.549
        * _sand_capacity(v, depth, stress, False)
        / (modulus * 271.447 * sqrt(stress / 50.0))
        / depth
    )


def _spring_materials(
    profile: _Profile,
    node_tags: List[Int],
    elevations: Dict[Int, Float64],
    springs: List[_Connection],
    piles: List[_Connection],
    pile_nodes: Set[Int],
    spring_nodes: Set[Int],
    lateral: Bool,
) raises -> String:
    var name = "PySimple1" if lateral else "TzSimple1"
    var output = "# " + name + " material definitions\n"
    for i in range(len(springs)):
        var spring = springs[i]
        var attached = 0
        var found = False
        for node in node_tags:
            if node in pile_nodes and node in [spring.first, spring.second]:
                attached = node
                found = True
        if not found:
            continue
        var elevation = elevations[attached]
        var depth = profile.top - elevation
        var at_node = profile.layer_at(elevation)
        expect(at_node >= 0, "pile soil spring elevation lies outside the specified layers")
        var layer = profile.layers[at_node]
        var values = layer.at(elevation)
        var half_displacement = 0.0
        if lateral:
            half_displacement = _py_half_displacement(
                layer.kind, values, depth, profile.vertical_stress(elevation)
            )
        var ends = _tributary(attached, elevation, elevations, piles, spring_nodes, True)
        ends[0] = min(profile.top, ends[0])
        ends[1] = min(profile.top, ends[1])
        if lateral:
            ends[0] = max(profile.bottom, ends[0])
            ends[1] = max(profile.bottom, ends[1])
        var step = (ends[1] - ends[0]) / 10.0
        var total_capacity = 0.0
        for k in range(10):
            var midpoint = ends[0] + 0.5 * step + Float64(k) * step
            var layer_index = profile.layer_at(midpoint)
            if layer_index >= 0:
                layer = profile.layers[layer_index]
                values = layer.at(midpoint)
            # The last multiplier row decides the factor, even if earlier rows match.
            var multiplier = 1.0
            if len(profile.multipliers) > 0:
                var interval = profile.multipliers[len(profile.multipliers) - 1]
                if interval.contains(midpoint):
                    multiplier = interval.at(midpoint)
            # Both generators retain the parent node depth while integrating sublayers.
            total_capacity += (
                _capacity(layer.kind, values, depth, profile.vertical_stress(midpoint), lateral)
                * abs(step)
                * multiplier
            )
        if not lateral:
            half_displacement = (
                values[_HalfDisplacement] if layer.kind
                == 4 else 0.005 * values[_Width] / 3.14159 / 8.0
            )
        var sharing = 1
        for j in range(len(springs)):
            if j != i and springs[j].first in [spring.first, spring.second]:
                sharing += 1
        output += String(
            "uniaxialMaterial ",
            name,
            " ",
            spring.material,
            " ",
            layer.soil_type,
            " ",
            _number(total_capacity / Float64(sharing)),
            " ",
            _number(half_displacement),
            " ",
        )
        if lateral:
            output += _number(values[_Drag]) + " "
        output += _number(values[_Damping]) + "\n"
    return output


def _soil_pattern(
    profile: _Profile,
    node_tags: List[Int],
    elevations: Dict[Int, Float64],
    piles: List[_Connection],
    pile_nodes: Set[Int],
    spring_nodes: Set[Int],
    lateral: Bool,
) raises -> String:
    var output = "# Pile loads and free-field displacements\n"
    var pattern = 0
    var shift = 0.0
    for node in node_tags:
        var elevation = elevations[node]
        var ends = _tributary(node, elevation, elevations, piles, spring_nodes, False)
        var step = (ends[1] - ends[0]) / 10.0
        var load = 0.0
        for k in range(10):
            var midpoint = ends[0] + 0.5 * step + Float64(k) * step
            for interval in profile.loads:
                if interval.contains(midpoint):
                    load += interval.at(midpoint) * abs(step)
                    pattern = 1
        if pattern == 1 and node in pile_nodes:
            var amount = _number(load)
            var components = amount + " 0.0 0.0" if lateral else "0.0 " + amount + " 0.0"
            output += String("load ", node, " ", components, "\n")
        for interval in profile.displacements:
            if interval.contains(elevation):
                shift = interval.at(elevation)
                pattern = 2
        if pattern == 2 and node in spring_nodes and node not in pile_nodes:
            output += String("sp ", node, " ", 1 if lateral else 2, " ", _number(shift), "\n")
    return output


def pile_soil_generation[A: CommandArgs, H: CommandHost](command: String, args: A, host: H) raises:
    expect(
        args.count() in [6, 7], command + " expects four input files and one or two output files"
    )
    var lateral = command == "PySimple1Gen"
    var profile = _read_profile(Path(host.input_path(args.word(1))).read_text(), lateral)
    var nodes = _read_nodes(Path(host.input_path(args.word(2))).read_text())
    var springs = _read_connections(Path(host.input_path(args.word(3))).read_text(), True)
    var piles = _read_connections(Path(host.input_path(args.word(4))).read_text(), False)
    var pile_nodes = _attached_nodes(piles)
    var spring_nodes = _attached_nodes(springs)
    var materials = _spring_materials(
        profile, nodes.tags, nodes.elevations, springs, piles, pile_nodes, spring_nodes, lateral
    )
    Path(args.word(5)).write_text(materials)
    if args.count() == 7:
        var pattern = _soil_pattern(
            profile, nodes.tags, nodes.elevations, piles, pile_nodes, spring_nodes, lateral
        )
        Path(args.word(6)).write_text(pattern)
