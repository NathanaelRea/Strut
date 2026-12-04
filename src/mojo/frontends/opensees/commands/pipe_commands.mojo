from elements.pipe_kernel import PipeOptions, PipeMatrix, PipeBasicVector
from ..args import CommandArgs, expect
from engine_api.case_builder import CaseBuilder
from engine_api.builder.elements import append_element, set_element_nodes
from elements.pipe_kernel import (
    PipeVector,
    PipeSectionData,
    PipeElementData,
    pipe_geometry,
    pipe_basic,
)
from solver.run_case.input_types import ElementInput, SectionInput, NodeInput


def pipe_material[A: CommandArgs](mut builder: CaseBuilder, args: A) raises:
    expect(
        args.count() >= 8,
        "Pipe material requires a temperature, modulus, Poisson ratio, and expansion",
    )
    var tag = args.integer(2)
    var count = max(1, args.integer(3))
    expect(args.count() >= 4 + 4 * count, "missing Pipe material temperature points")
    expect(tag not in builder.materials_state.material_tags, "duplicate material tag")
    var points = List[PipeVector]()
    for point in range(count):
        var start = 4 + 4 * point
        var value = PipeVector(
            args.number(start),
            args.number(start + 1),
            args.number(start + 2),
            args.number(start + 3),
        )
        expect(
            value[1] > 0 and value[2] > 0 and value[3] > 0,
            "invalid Pipe material temperature point",
        )
        expect(point == 0 or points[point - 1][0] < value[0], "Pipe temperatures must be ascending")
        points.append(value)
    builder.pipe_materials[tag] = points^
    builder.materials_state.material_tags.add(tag)


def pipe_section[A: CommandArgs](mut builder: CaseBuilder, args: A) raises:
    expect(args.count() >= 5, "Pipe section requires diameter and wall thickness")
    var tag = args.integer(2)
    expect(tag not in builder.pipe_sections, "duplicate Pipe section tag")
    for section in builder.input.sections:
        expect(section.id != tag, "duplicate section tag")
    var diameter = args.number(3)
    var wall = args.number(4)
    expect(diameter > 1e-8 and wall > 1e-8, "invalid Pipe section dimensions")
    var shear = 100.0
    var rho = 0.0
    var i = 5
    while i < args.count():
        var option = args.word(i)
        i += 1
        if option == "-defaultAlphaV":
            shear = -1
        elif option == "-alphaV" and i < args.count():
            shear = args.number(i)
            expect(shear > 0, "Pipe shear factor must be positive")
            i += 1
        elif option == "-rho" and i < args.count():
            rho = max(0.0, args.number(i))
            i += 1
    builder.pipe_sections[tag] = PipeSectionData(diameter, wall, shear, rho)


def _position(node: NodeInput) -> PipeVector:
    return PipeVector(node.x, node.y, node.z, 0)


def pipe_element[A: CommandArgs](mut builder: CaseBuilder, kind: String, args: A) raises:
    var curved = kind == "CurvedPipe"
    var start = 10 if curved else 7
    expect(builder.dimension == 3 and builder.dofs == 6, "Pipe elements require 3D frame nodes")
    expect(args.count() >= start, "missing Pipe element arguments")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "elasticBeamColumn3d"
    set_element_nodes(builder, element, [args.integer(3), args.integer(4)])
    var material = args.integer(5)
    var section = args.integer(6)
    expect(
        material in builder.pipe_materials and section in builder.pipe_sections,
        "Pipe element requires a Pipe material and section",
    )
    var center = PipeVector(0)
    if curved:
        center = PipeVector(args.number(7), args.number(8), args.number(9), 0)
    var temperature = 0.0
    var pressure = 0.0
    var thermal_load = True
    var pressure_load = True
    var intersection = False
    var tolerance = 0.1
    var i = start
    while i < args.count():
        var option = args.word(i)
        i += 1
        if option == "-T0" and i < args.count():
            temperature = args.number(i)
            i += 1
        elif option == "-p" and i < args.count():
            pressure = args.number(i)
            i += 1
        elif option == "-noThermalLoad":
            thermal_load = False
        elif option == "-noPressureLoad":
            pressure_load = False
        elif curved and option == "-TI":
            intersection = True
        elif curved and option == "-tolWall" and i < args.count():
            tolerance = args.number(i)
            expect(0.0 <= tolerance and tolerance <= 1.0, "invalid CurvedPipe wall tolerance")
            i += 1
    var ni = builder.nodes[element.node_1]
    var nj = builder.nodes[element.node_2]
    var dt = 0.5 * (ni.temperature + nj.temperature) - temperature
    var properties = _pipe_properties(builder.pipe_materials[material], dt)
    var cross_section = builder.pipe_sections[section]
    var geometry = pipe_geometry(
        _position(ni), _position(nj), center, curved, intersection, tolerance, cross_section.wall
    )
    var factor = 1.0
    if properties:
        var material_values = properties.value()
        var model = pipe_basic(
            geometry,
            cross_section,
            PipeVector(material_values[1], material_values[2], material_values[3], 0),
            dt,
            pressure,
            thermal_load,
            pressure_load,
        )
        element.pipe = PipeElementData(geometry, model[0].copy(), model[1], model[2])
        factor = model[3]
    else:
        element.pipe = PipeElementData(
            geometry, PipeMatrix(fill=0), PipeBasicVector(0), PipeBasicVector(0)
        )
    var tag = element.id
    element.rho = cross_section.density
    if curved:
        element.rho *= 2 * geometry.radius * geometry.half_angle / geometry.length
    element.do_rayleigh = True
    var sec = SectionInput()
    sec.type = "ElasticSection3d"
    sec.timoshenko = True
    sec.E = builder.pipe_materials[material][0][1]
    sec.A = 1
    sec.G = 1
    sec.J = 1
    sec.Iz = 1
    sec.Iy = 1
    sec.shear_rigidity_y = 1
    sec.shear_rigidity_z = 1
    var internal = 0
    for existing in builder.input.sections:
        internal = max(internal, existing.id)
    sec.id = internal + 1
    element.section = sec.id
    builder.input.sections.append(sec^)
    append_element(builder, element^)
    builder.pipe_options[tag] = PipeOptions(
        material, section, temperature, pressure, thermal_load, pressure_load, factor
    )


def _pipe_properties(points: List[PipeVector], dt: Float64) raises -> Optional[PipeVector]:
    if len(points) == 1:
        return points[0]
    else:
        for p in range(1, len(points)):
            var first = points[p - 1]
            var last = points[p]
            if first[0] <= dt and dt <= last[0]:
                expect(last[0] - first[0] >= 1e-8, "coincident Pipe material temperature points")
                return first + (dt - first[0]) / (last[0] - first[0]) * (last - first)
    return None


def pipe_temperature_updates(
    builder: CaseBuilder, tag: Int, value: Float64
) raises -> Dict[Int, PipeElementData]:
    var updates = Dict[Int, PipeElementData]()
    for element in builder.input.elements:
        if not element.pipe or element.id in builder.analysis_state.removed_elements:
            continue
        if tag != element.node_1 and tag != element.node_2:
            continue
        var options = builder.pipe_options[element.id]
        var t_i = value if element.node_1 == tag else builder.nodes[element.node_1].temperature
        var t_j = value if element.node_2 == tag else builder.nodes[element.node_2].temperature
        var dt = 0.5 * (t_i + t_j) - options.reference_temperature
        var properties = _pipe_properties(builder.pipe_materials[options.material], dt)
        var geometry = element.pipe.value().geometry
        if properties:
            var values = properties.value()
            var model = pipe_basic(
                geometry,
                builder.pipe_sections[options.section],
                PipeVector(values[1], values[2], values[3], 0),
                dt,
                options.pressure,
                options.thermal_load,
                options.pressure_load,
                options.curve_factor,
            )
            updates[element.id] = PipeElementData(geometry, model[0].copy(), model[1], model[2])
        else:
            updates[element.id] = PipeElementData(
                geometry, PipeMatrix(fill=0), PipeBasicVector(0), PipeBasicVector(0)
            )
    return updates^
