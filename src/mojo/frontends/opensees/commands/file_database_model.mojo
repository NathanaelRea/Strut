from .file_database_domain import (
    SavedDomain,
    SavedNode,
    SavedTruss,
    SavedSP,
    SavedLoad,
    SavedPattern,
)
from engine_api.case_builder import CaseBuilder
from engine_api.builder.nodes import add_node
from engine_api.builder.constraints import fix_node
from engine_api.builder.mass import add_mass
from engine_api.builder.elements import add_truss
from engine_api.builder.materials import add_elastic_material
from engine_api.builder.loads import add_load
from engine_api.builder.patterns import add_series, add_plain_pattern
from solver.time_series import TimeSeriesInput
from tag_types import TimeSeriesTypeTag
from ..args import require
from std.math import sqrt


def capture_database_domain(
    builder: CaseBuilder,
    time: Float64,
    solved: Bool,
    states: Dict[Int, List[Float64]],
) raises -> SavedDomain:
    require(
        not len(builder.input.mp_constraints)
        and not len(builder.input.equation_constraints)
        and not builder.patterns_state.has_support_pattern
        and not len(builder.patterns_state.excitation_series),
        "FileDatastore with multipoint, equation or excitation constraints",
    )
    var ids = List[Int]()
    for tag in builder.nodes.keys():
        if tag not in builder.analysis_state.removed_nodes:
            ids.append(tag)
    sort(ids)
    var nodes = List[SavedNode]()
    var fixed = List[SavedSP]()
    for tag in ids:
        var node = builder.nodes[tag]
        require(1 <= node.ndf <= 6, "FileDatastore node width")
        var coords: List[Float64] = [node.x, node.y, node.z]
        coords.resize(node.coordinate_count, 0.0)
        var disp = List[Float64]()
        var vel = List[Float64]()
        var accel = List[Float64]()
        var mass = List[Float64]()
        var load = List[Float64]()
        if tag in states:
            ref row = states[tag]
            for i in range(node.ndf):
                disp.append(row[i])
                vel.append(row[node.ndf + i])
                if row[2 * node.ndf + i] != 0.0 or builder.analysis_state.transient_analysis:
                    accel.append(row[2 * node.ndf + i])
            if len(accel) and len(accel) != node.ndf:
                accel.clear()
                for i in range(node.ndf):
                    accel.append(row[2 * node.ndf + i])
        for entry in builder.input.masses:
            if entry.node == tag:
                mass.resize(node.ndf * node.ndf, 0.0)
                mass[(entry.dof - 1) * (node.ndf + 1)] = entry.value
        if solved:
            for i in range(node.ndf):
                load.append(builder.patterns_state.applied_nodal_loads.get((tag, i + 1), 0.0))
        for i in range(node.constraint_count):
            fixed.append(SavedSP(tag, node.constraint_dof(i)))
        nodes.append(SavedNode(tag, coords^, node.ndf, disp^, vel^, accel^, mass^, load^))
    var trusses = List[SavedTruss]()
    for elem in builder.input.elements:
        if elem.id in builder.analysis_state.removed_elements:
            continue
        require(
            elem.type in ["truss", "corotTruss"]
            and elem.section < 0
            and not elem.truss_aux
            and not elem.actuator
            and (elem.truss_initial_displacement * elem.truss_initial_displacement).reduce_add()
            == 0.0,
            "FileDatastore element class " + elem.type,
        )
        var found = False
        for material in builder.input.materials:
            if material.id != elem.material:
                continue
            require(material.type == "Elastic", "FileDatastore truss material " + material.type)
            var first = builder.nodes[elem.node_1]
            var second = builder.nodes[elem.node_2]
            trusses.append(
                SavedTruss(
                    elem.id,
                    elem.type == "corotTruss",
                    elem.node_1,
                    elem.node_2,
                    first.coordinate_count,
                    first.ndf + second.ndf,
                    elem.area,
                    elem.rho,
                    elem.do_rayleigh,
                    elem.use_cmass,
                    True,
                    material.id,
                    material.E,
                    material.elastic_negative_modulus.or_else(material.E),
                    material.viscous_coefficient,
                )
            )
            found = True
            break
        require(found, "FileDatastore truss material absent")
    var patterns = List[SavedPattern]()
    for tag in builder.patterns_state.pattern_tags:
        require(tag in builder.patterns_state.load_queries, "FileDatastore nonplain load pattern")
        ref rows = builder.patterns_state.load_queries[tag]
        require(not len(rows.element_loads), "FileDatastore element loads")
        ref series = builder.patterns_state.series[rows.time_series].input
        require(
            series.type_tag in [TimeSeriesTypeTag.Linear, TimeSeriesTypeTag.Constant],
            "FileDatastore time series",
        )
        var class_tag = 5 if series.type_tag == TimeSeriesTypeTag.Constant else 1
        var loads = List[SavedLoad]()
        var offset = 0
        for i in range(len(rows.node_tags)):
            var node = rows.node_tags[i]
            var values = List[Float64]()
            var width = builder.nodes[node].ndf
            for i in range(width):
                values.append(rows.node_data[offset + i])
            loads.append(SavedLoad(rows.nodal_load_tags[i], node, values^))
            offset += width
        patterns.append(
            SavedPattern(
                tag,
                class_tag,
                series.factor,
                rows.applied_factor,
                series.pattern_scale,
                rows.frozen,
                loads^,
            )
        )
    require(not len(builder.input.pattern.sp_constraints), "FileDatastore pattern constraints")
    for i in range(len(builder.patterns_state.earlier_plain)):
        ref earlier = builder.patterns_state.earlier_plain[i]
        require(not len(earlier.pattern.sp_constraints), "FileDatastore pattern constraints")
    return SavedDomain(time, nodes^, trusses^, fixed^, patterns^)


@fieldwise_init
struct RestoredModel(Movable):
    var builder: CaseBuilder
    var states: Dict[Int, List[Float64]]


def apply_database_domain(domain: SavedDomain, dimension: Int, dofs: Int) raises -> RestoredModel:
    var builder = CaseBuilder()
    builder.dimension = dimension
    builder.dofs = dofs
    if len(domain.nodes):
        if dimension == 0:
            builder.dimension = len(domain.nodes[0].coordinates)
        if dofs == 0:
            builder.dofs = domain.nodes[0].ndf
    var states = Dict[Int, List[Float64]]()
    for node in domain.nodes:
        require(node.tag not in builder.nodes, "FileDatastore duplicate node tag")
        # Node::recvSelf reads the saved coordinate width independently of
        # the interpreter's current model dimensions, which survive wipe.
        var model_dimension = builder.dimension
        builder.dimension = len(node.coordinates)
        add_node(builder, node.tag, node.coordinates, node.ndf)
        builder.dimension = model_dimension
        var row = List[Float64]()
        for i in range(node.ndf):
            row.append(node.displacement[i] if len(node.displacement) else 0.0)
        for i in range(node.ndf):
            row.append(node.velocity[i] if len(node.velocity) else 0.0)
        for i in range(node.ndf):
            row.append(node.acceleration[i] if len(node.acceleration) else 0.0)
        states[node.tag] = row^
        if len(node.mass):
            var diagonal = List[Float64]()
            for i in range(node.ndf):
                for j in range(node.ndf):
                    require(
                        i == j or node.mass[i * node.ndf + j] == 0.0,
                        "FileDatastore non-diagonal nodal mass",
                    )
                diagonal.append(node.mass[i * (node.ndf + 1)])
            add_mass(builder, node.tag, diagonal)
        for i in range(len(node.load)):
            builder.patterns_state.applied_nodal_loads[(node.tag, i + 1)] = node.load[i]
    for sp in domain.fixed:
        require(sp.node in builder.nodes, "FileDatastore constraint node")
        var width = builder.nodes[sp.node].ndf
        require(1 <= sp.dof <= width, "FileDatastore constraint DOF")
        var mask = List[Int](length=width, fill=0)
        mask[sp.dof - 1] = 1
        fix_node(builder, sp.node, mask)
    for truss in domain.trusses:
        if truss.material not in builder.materials_state.material_tags:
            add_elastic_material(
                builder, truss.material, truss.modulus, truss.viscosity, truss.compression_modulus
            )
        add_truss(
            builder,
            truss.tag,
            truss.i,
            truss.j,
            truss.area,
            truss.material,
            "corotTruss" if truss.corotational else "truss",
        )
        ref elem = builder.input.elements[len(builder.input.elements) - 1]
        elem.rho = truss.rho
        elem.do_rayleigh = truss.rayleigh
        elem.use_cmass = truss.consistent_mass
    for pattern in domain.patterns:
        require(not pattern.frozen, "FileDatastore restoring constant load patterns")
        var series = TimeSeriesInput()
        series.tag = pattern.tag
        series.type_tag = (
            TimeSeriesTypeTag.Constant if pattern.series_class == 5 else TimeSeriesTypeTag.Linear
        )
        series.factor = pattern.series_factor
        add_series(builder, series)
        add_plain_pattern(builder, pattern.tag, series.tag, pattern.scale_factor)
        builder.patterns_state.load_queries[pattern.tag].applied_factor = pattern.current_factor
        for load in pattern.loads:
            require(
                load.node in builder.nodes and len(load.values) == builder.nodes[load.node].ndf,
                "FileDatastore load node or width",
            )
            ref rows = builder.patterns_state.load_queries[pattern.tag]
            rows.node_tags.append(load.node)
            rows.nodal_load_tags.append(load.tag)
            rows.node_data.extend(load.values.copy())
            for i in range(len(load.values)):
                add_load(builder, load.node, i + 1, load.values[i])
    builder.patterns_state.last_application_time = domain.time
    return RestoredModel(builder^, states^)


def restored_truss_force(
    builder: CaseBuilder, states: Dict[Int, List[Float64]], tag: Int
) raises -> List[Float64]:
    for elem in builder.input.elements:
        if elem.id != tag or elem.type not in ["truss", "corotTruss"]:
            continue
        var i = builder.nodes[elem.node_1]
        var j = builder.nodes[elem.node_2]
        var chord = [j.x - i.x, j.y - i.y, j.z - i.z]
        var length = sqrt(chord[0] * chord[0] + chord[1] * chord[1] + chord[2] * chord[2])
        if length == 0.0:
            return List[Float64](length=i.ndf + j.ndf, fill=0.0)
        ref first = states[i.id]
        ref second = states[j.id]
        var strain = 0.0
        var rate = 0.0
        for d in range(i.coordinate_count):
            strain += chord[d] * (second[d] - first[d]) / (length * length)
            rate += chord[d] * (second[j.ndf + d] - first[i.ndf + d]) / (length * length)
        var deformed_length = length
        if elem.type == "corotTruss":
            for d in range(i.coordinate_count):
                chord[d] += second[d] - first[d]
            deformed_length = sqrt(chord[0] * chord[0] + chord[1] * chord[1] + chord[2] * chord[2])
            strain = (deformed_length - length) / length
            rate = 0.0
            for d in range(i.coordinate_count):
                rate += chord[d] * (second[j.ndf + d] - first[i.ndf + d])
            rate /= deformed_length * length
        var axial = 0.0
        for material in builder.input.materials:
            if material.id == elem.material:
                var modulus = (
                    material.E if strain
                    >= 0.0 else material.elastic_negative_modulus.or_else(material.E)
                )
                axial = elem.area * (modulus * strain + material.viscous_coefficient * rate)
                break
        var values = List[Float64](length=i.ndf + j.ndf, fill=0.0)
        for d in range(i.coordinate_count):
            values[d] = -axial * chord[d] / deformed_length
            values[i.ndf + d] = -values[d]
        return values^
    return []
