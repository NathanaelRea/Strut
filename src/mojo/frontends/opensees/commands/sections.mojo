from ..state import SectionContext, begin_fiber_section, end_fiber_section
from ..reply import Reply
from ..host import CommandHost
from engine_api.case_builder import CaseBuilder
from engine_api.builder.sections import (
    add_section,
    add_aggregator_section,
    add_integrated_fibers,
    elastic_torsion,
)
from engine_api.builder.sections_state import FiberSectionState
from sections.elliptical import EllipticalDefinition
from sections.iso2spring import Iso2springDefinition
from sections.section_integration_2d import reinforced_concrete_fibers, wide_flange_fibers
from solver.run_case.input_types import (
    SectionInput,
    ShellLayerInput,
    FiberPatchInput,
    FiberLayerInput,
    FiberInput,
)
from ..args import CommandArgs, doubles, expect, optional_number, require


def elliptical_code(value: String) raises -> Int:
    var names = ["P", "Vy", "Vz", "T", "My", "Mz"]
    for i in range(len(names)):
        if value == names[i]:
            return i
    raise Error("invalid Elliptical2 response code " + value)


def wide_flange[
    A: CommandArgs
](mut builder: CaseBuilder, var section: SectionInput, n: Int, args: A) raises:
    require(builder.dimension == 2, "wide flange section model dimension")
    expect(n >= 10, "wide flange section expects tag matTag d tw bf tf nfdw nftf")
    var dimensions = doubles(args, 4, 8)
    var nfdw = args.integer(8)
    var nftf = args.integer(9)
    var nfbf = 1
    var nftw = 1
    var i = 10
    if i + 1 < n and not args.token(i).startswith("-"):
        nfbf = args.integer(i)
        nftw = args.integer(i + 1)
        i += 2
    while i < n:
        var option = args.word(i)
        if option in ["-nd", "-GJ"]:
            expect(i + 1 < n, "wide flange section missing " + option + " value")
            i += 1
            var value = args.number(i)
            if option == "-nd":
                section.nd_fiber = True
                section.nd_fiber_alpha = value
        else:
            require(False, "wide flange section option " + option)
        i += 1
    require(
        nfdw > 0
        and nftf > 0
        and nfbf > 0
        and nftw > 0
        and dimensions[1] > 0.0
        and dimensions[2] > 0.0
        and dimensions[3] > 0.0
        and dimensions[0] >= 2.0 * dimensions[3],
        "wide flange section geometry or counts",
    )
    add_integrated_fibers(
        builder,
        section^,
        wide_flange_fibers(
            args.integer(3),
            dimensions[0],
            dimensions[1],
            dimensions[2],
            dimensions[3],
            nfdw,
            nftf,
            nfbf,
            nftw,
        ),
    )


def reinforced_concrete[
    A: CommandArgs
](mut builder: CaseBuilder, var section: SectionInput, n: Int, args: A) raises:
    require(builder.dimension == 2, "reinforced concrete section model dimension")
    expect(n >= 15, "RCSection2d expects material tags, geometry, reinforcement areas and counts")
    require(n == 15, "RCSection2d trailing arguments")
    var dimensions = doubles(args, 6, 12)
    section.h = dimensions[0]
    require(
        dimensions[2] >= 0.0
        and dimensions[0] > 2.0 * dimensions[2]
        and dimensions[1] >= 2.0 * dimensions[2]
        and min(dimensions[3], min(dimensions[4], dimensions[5])) >= 0.0,
        "RCSection2d geometry or reinforcement areas",
    )
    add_integrated_fibers(
        builder,
        section^,
        reinforced_concrete_fibers(
            args.integer(3),
            args.integer(4),
            args.integer(5),
            dimensions[0],
            dimensions[1],
            dimensions[2],
            dimensions[3],
            dimensions[4],
            dimensions[5],
            args.integer(12),
            args.integer(13),
            args.integer(14),
        ),
    )


def read_patch[A: CommandArgs](n: Int, args: A) raises -> FiberPatchInput:
    expect(n >= 2, "patch expects a type")
    var kind = args.word(1)
    var patch = FiberPatchInput()
    patch.type = kind
    if kind == "circ":
        expect(
            n == 9 or n == 11,
            "patch circ expects matTag nCirc nRad yCenter zCenter intRad extRad ?startAng endAng?",
        )
        patch.num_subdiv_circ = args.integer(3)
        patch.num_subdiv_rad = args.integer(4)
        patch.y_center = args.number(5)
        patch.z_center = args.number(6)
        patch.int_rad = args.number(7)
        patch.ext_rad = args.number(8)
        patch.start_ang = optional_number(args, n, 9, 0.0)
        patch.end_ang = optional_number(args, n, 10, 360.0)
    else:
        require(kind in ["rect", "quad", "quadr"], "patch type " + kind)
        expect(n >= (9 if kind == "rect" else 13), "patch " + kind + " has incomplete geometry")
        patch.num_subdiv_y = args.integer(3)
        patch.num_subdiv_z = args.integer(4)
        patch.y_i = args.number(5)
        patch.z_i = args.number(6)
        patch.y_j = args.number(7)
        patch.z_j = args.number(8)
        if kind != "rect":
            patch.type = "quadr"
            patch.y_k = args.number(9)
            patch.z_k = args.number(10)
            patch.y_l = args.number(11)
            patch.z_l = args.number(12)
    patch.material = args.integer(2)
    return patch


def read_layer[A: CommandArgs](n: Int, args: A) raises -> FiberLayerInput:
    expect(n >= 2, "layer expects a type")
    var kind = args.word(1)
    var layer = FiberLayerInput()
    layer.type = kind
    if kind == "straight":
        expect(n >= 9, "layer straight expects matTag numBars barArea yStart zStart yEnd zEnd")
        layer.y_start = args.number(5)
        layer.z_start = args.number(6)
        layer.y_end = args.number(7)
        layer.z_end = args.number(8)
    else:
        require(kind == "circ", "layer type " + kind)
        expect(
            n == 8 or n == 10,
            "layer circ expects matTag numBars barArea yCenter zCenter radius ?startAng endAng?",
        )
        layer.y_center = args.number(5)
        layer.z_center = args.number(6)
        layer.radius = args.number(7)
        layer.has_angles = n == 10
        layer.start_ang = optional_number(args, n, 8, 0.0)
        layer.end_ang = optional_number(args, n, 9, 360.0)
    layer.material = args.integer(2)
    layer.num_bars = args.integer(3)
    layer.bar_area = args.number(4)
    return layer


def add_fiber_args[
    A: CommandArgs
](mut fibers: FiberSectionState, command: String, n: Int, args: A) raises:
    if command == "patch":
        fibers.patches.append(read_patch(n, args))
    elif command == "layer":
        fibers.layers.append(read_layer(n, args))
    else:
        expect(n == 5, "fiber expects y z A matTag")
        var fiber = FiberInput()
        fiber.y = args.number(1)
        fiber.z = args.number(2)
        fiber.area = args.number(3)
        fiber.material = args.integer(4)
        fibers.fibers.append(fiber)


def handle[
    A: CommandArgs, H: CommandHost
](mut builder: CaseBuilder, mut state: SectionContext, args: A, host: H) raises -> Reply:
    var n = args.count()
    expect(n >= 3, "section expects type and tag")
    var kind = args.word(1)
    var tag = args.integer(2)
    var section = SectionInput(tag, kind)
    if kind == "Elastic":
        expect(
            n in [6, 8, 9, 11],
            "section Elastic expects tag E A I ?G alpha? or tag E A Iz Iy G J ?alphaY alphaZ?",
        )
        section.E = args.number(3)
        section.A = args.number(4)
        if n <= 8:
            section.type = "ElasticSection2d"
            section.I = args.number(5)
            if n == 8:
                section.G = args.number(6)
                section.shear_rigidity_y = section.G * section.A * args.number(7)
        else:
            section.type = "ElasticSection3d"
            section.Iz = args.number(5)
            section.Iy = args.number(6)
            section.G = args.number(7)
            section.J = args.number(8)
            if n == 11:
                var ga = section.G * section.A
                section.shear_rigidity_y = ga * args.number(9)
                section.shear_rigidity_z = ga * args.number(10)
    elif kind in ["WFSection2d", "WSection2d"]:
        wide_flange(builder, section^, n, args)
        end_fiber_section(state)
        return Reply()
    elif kind == "RCSection2d":
        reinforced_concrete(builder, section^, n, args)
        end_fiber_section(state)
        return Reply()
    elif kind in ["Elliptical", "Elliptical2"]:
        expect(n >= 10, "Elliptical2 expects seven numeric parameters")
        require(n in [10, 12], "Elliptical2 response code form")
        var values = doubles(args, 3, 10)
        section.type = "Elliptical2"
        section.elliptical = EllipticalDefinition(
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            values[5],
            values[6],
            elliptical_code(args.word(10)) if n == 12 else 5,
            elliptical_code(args.word(11)) if n == 12 else 1,
        )
    elif kind == "Iso2spring":
        expect(n >= 10, "Iso2spring expects tol k1 Fy k2 kv hb Pe ?Po?")
        require(n <= 11, "Iso2spring trailing arguments")
        var values = doubles(args, 3, 10)
        section.iso2spring = Iso2springDefinition(
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            values[5],
            values[6],
            optional_number(args, n, 10, 0.0),
        )
    elif kind in ["Fiber", "fiberSec", "FiberThermal", "NDFiber"]:
        var scripted = host.has_fiber_body()
        var end = n - Int(scripted)
        if scripted:
            expect(n >= 4 and builder.dimension > 0, "section Fiber expects a model, tag and body")
        else:
            expect(builder.dimension > 0, "section Fiber requires a model")
        expect(kind != "FiberThermal" or builder.dimension == 2, "FiberThermal requires a 2D model")
        section.type = "FiberSection3d" if builder.dimension == 3 else "FiberSection2d"
        section.nd_fiber = kind == "NDFiber"
        var i = 3
        var has_torsion = False
        while i < end:
            var option = args.word(i)
            if section.nd_fiber and option == "-noCentroid":
                section.nd_fiber_alpha = 0.0
                i += 1
                continue
            require(
                option == "-GJ" or (option == "-torsion" and builder.dimension == 3),
                "Fiber section option " + option,
            )
            expect(
                i + 1 < end,
                "Fiber "
                + option
                + (" expects a value before the body" if scripted else " expects a value"),
            )
            var gj = args.number(i + 1) if option == "-GJ" else elastic_torsion(
                builder, args.integer(i + 1)
            )
            has_torsion = True
            if builder.dimension == 3 and not section.nd_fiber:
                section.G = gj
                section.J = 1.0
            i += 2
        require(
            not section.nd_fiber or builder.dimension != 3 or has_torsion,
            "3D NDFiber without a torsion definition",
        )
        if scripted:
            var fibers = host.fiber_body(args.word(i))
            add_section(builder, section, fibers)
            end_fiber_section(state)
        else:
            begin_fiber_section(builder, state, section)
        return Reply()
    elif kind in ["Aggregator", "Uniaxial", "Generic1D", "Generic1d"]:
        expect(
            n >= 5 and (kind == "Aggregator" or n == 5),
            "section " + kind + " expects tag and material response pairs",
        )
        expect(n % 2 == 1, "Aggregator response pair is incomplete")
        section.type = "AggregatorSection3d" if builder.dimension == 3 else "AggregatorSection2d"
        for i in range(3, n, 2):
            if args.token(i) == "-section":
                section.base_section = args.integer(i + 1)
                continue
            var material = args.integer(i)
            var response = args.word(i + 1)
            if response == "P":
                section.axial_material = material
            elif response == "Mz":
                section.flexural_material = material
            elif response == "My":
                section.moment_y_material = material
            elif response == "T":
                section.torsion_material = material
            elif response == "Vy":
                section.shear_y_material = material
            elif response == "Vz":
                section.shear_z_material = material
            else:
                require(False, "Aggregator response " + response)
        add_aggregator_section(builder, section)
        end_fiber_section(state)
        return Reply()
    elif kind == "PlateFiber":
        expect(n == 5 or n == 6, "section PlateFiber expects tag matTag h ?Lobatto|Gauss|Legendre?")
        if n == 6:
            require(
                args.word(5) in ["Lobatto", "Gauss", "Legendre"],
                "PlateFiber integration " + args.word(5),
            )
            section.plate_fiber_gauss = args.word(5) != "Lobatto"
        section.plate_fiber_material = args.integer(3)
        section.h = args.number(4)
    elif kind == "ElasticMembranePlateSection":
        expect(n >= 6, "ElasticMembranePlateSection expects tag E nu h ?rho? ?Ep_mod?")
        section.E = args.number(3)
        section.nu = args.number(4)
        section.h = args.number(5)
        section.rho = optional_number(args, n, 6, 0.0)
        section.plate_mod = optional_number(args, n, 7, 1.0)
    elif kind == "LayeredShell":
        expect(
            n >= 6, "LayeredShell expects tag nLayers matTag h or explicit material thickness pairs"
        )
        var count = args.integer(3)
        expect(count >= 3, "LayeredShell requires at least 3 layers")
        expect(
            n == 6 or (n % 2 == 0 and count == (n - 4) // 2),
            "LayeredShell layer pair count does not match nLayers",
        )
        section.type = "LayeredShellSection"
        var layers = List[ShellLayerInput]()
        for i in range(count):
            var layer = ShellLayerInput()
            var index = 4 if n == 6 else 4 + 2 * i
            layer.material = args.integer(index)
            layer.thickness = args.number(index + 1)
            if n == 6:
                layer.thickness /= Float64(count)
            layers.append(layer)
        add_section(builder, section, shell_layers=layers)
        end_fiber_section(state)
        return Reply()
    else:
        require(False, "section type " + kind)
    add_section(builder, section)
    end_fiber_section(state)
    return Reply()
