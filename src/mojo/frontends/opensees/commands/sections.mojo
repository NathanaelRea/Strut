from sections.soil_footing import SoilFootingDefinition
from sections.orbison_yield_section import (
    OrbisonEvolution,
    OrbisonSurface,
    OrbisonSection,
    PlasticStiffnessPoint,
)
from std.memory import ArcPointer
from sections.interaction import InteractionGeometry
from ..state import SectionContext, begin_fiber_section, end_fiber_section
from ..reply import Reply
from .integrated_sections import hollow_section
from .parallel_section import parallel_frame_section
from sections.rct_beam_integration import append_t_beam_fibers
from std.pathlib import Path
from std.math import acos
from ..host import CommandHost
from engine_api.case_builder import CaseBuilder
from engine_api.builder.sections import (
    add_section,
    add_aggregator_section,
    add_integrated_fibers,
    elastic_torsion,
)
from engine_api.builder.sections_state import FiberSectionState
from sections.hinge_expression import hinge_value
from sections.nd_fiber import SectionVector
from sections.asd_coupled_hinge import HingeDefinition, StrengthDomain
from sections.elliptical import EllipticalDefinition
from sections.iso2spring import Iso2springDefinition
from sections.section_integration_2d import (
    IntegratedFiber,
    reinforced_concrete_fibers,
    wide_flange_fibers,
)
from solver.run_case.input_types import (
    SectionInput,
    ShellLayerInput,
    FiberPatchInput,
    FiberLayerInput,
    FiberInput,
)
from ..args import CommandArgs, doubles, integers, expect, optional_number, require


def read_uc_fibers(path: Path, builder: CaseBuilder) raises -> FiberSectionState:
    var contents = path.read_text()
    var words = contents.split()
    var i = 0
    while i < len(words) and String(words[i]) != "#FIBERS":
        i += 1
    expect(i < len(words), "UCFiber data file is missing #FIBERS")
    i += 1
    var fibers = FiberSectionState()
    while i + 6 <= len(words):
        var fiber = FiberInput()
        try:
            _ = Float64(words[i])
            var z = Float64(words[i + 1])
            fiber.y = z
            fiber.z = 0.0
            fiber.area = Float64(words[i + 2])
            _ = Float64(words[i + 3])
            fiber.material = Int(words[i + 5])
        except:
            # The reference stops reading at the first incomplete numeric record.
            break
        expect(
            fiber.material in builder.materials_state.material_tags,
            "UCFiber material does not exist",
        )
        fibers.fibers.append(fiber)
        i += 6
    return fibers^


def elliptical_code(value: String) raises -> Int:
    var names = ["P", "Vy", "Vz", "T", "My", "Mz"]
    for i in range(len(names)):
        if value == names[i]:
            return i
    raise Error("invalid Elliptical2 response code " + value)


def reinforced_t_beam[
    A: CommandArgs
](mut builder: CaseBuilder, var section: SectionInput, args: A, python_semantics: Bool) raises:
    var kind = section.type
    require(builder.dimension == 2, kind + " requires a 2D model")
    expect(args.count() >= 20, kind + " expects concrete and steel tags, dimensions and counts")
    var core = args.integer(3)
    var cover = args.integer(4)
    var steel = args.integer(5)
    for material in [core, cover, steel]:
        require(material in builder.materials_state.material_tags, kind + " material tag")
    var dimensions = doubles(args, 6, 14)
    var counts = integers(args, 14, 20)
    require(
        dimensions[0] > 0.0
        and dimensions[1] > 0.0
        and dimensions[2] > 0.0
        and 0.0 <= dimensions[3] <= dimensions[0]
        and dimensions[4] >= 0.0
        and dimensions[5] >= 0.0
        and 0.0 <= dimensions[6] <= dimensions[3]
        and 0.0 <= dimensions[7] <= dimensions[0] - dimensions[3],
        kind + " invalid section dimensions",
    )
    for count in counts:
        require(count >= 0, kind + " invalid fiber count")
    var fibers = List[IntegratedFiber]()
    var bar_count = append_t_beam_fibers(fibers, core, cover, steel, dimensions, counts)
    section.nd_fiber = kind == "RCTBeamSection2d" or not python_semantics
    if section.nd_fiber:
        require(len(fibers) > bar_count, kind + " requires concrete fibers")
        section.nd_fiber_bar_count = bar_count
    add_integrated_fibers(builder, section^, fibers)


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
        and nftf >= 0
        and nfbf > 0
        and nftw > 0
        and dimensions[1] > 0.0
        and dimensions[2] > 0.0
        and dimensions[3] >= 0.0
        and (
            (nftf == 0 and dimensions[0] > 2.0 * dimensions[3])
            or (nftf > 0 and dimensions[3] > 0.0 and dimensions[0] >= 2.0 * dimensions[3])
        ),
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
](mut fibers: FiberSectionState, command: String, n: Int, args: A, sectorial: Bool = False) raises:
    if command == "patch":
        fibers.patches.append(read_patch(n, args))
    elif command == "layer":
        fibers.layers.append(read_layer(n, args))
    else:
        expect(
            n == 5 or (n == 6 and sectorial),
            "fiber expects y z A matTag and optional sectorial coordinate",
        )
        var fiber = FiberInput()
        fiber.y = args.number(1)
        fiber.z = args.number(2)
        fiber.area = args.number(3)
        fiber.material = args.integer(4)
        if n == 6:
            fiber.sectorial = args.number(5)
        if command == "Hfiber":
            fibers.horizontal.append(fiber)
        else:
            fibers.fibers.append(fiber)


def coupled_hinge[A: CommandArgs](args: A) raises -> HingeDefinition:
    var n = args.count()
    expect(n >= 7, "ASDCoupledHinge3D expects torsion, shear and axial stiffness")
    var stiffness: List[Float64] = [
        args.number(6),
        0.0,
        0.0,
        args.number(4),
        args.number(5),
        args.number(3),
    ]
    var cap = List[Float64]()
    var postcap = List[Float64]()
    var expressions = List[String](length=6, fill=String())
    var defined_stiffness = False
    var domain: Optional[StrengthDomain] = None
    var hardening = 1.001
    var options: List[Float64] = [0.2, 0.5, 0.0, 0.2, 0.5, 0.0]
    options.resize(22, 0.0)
    options[21] = 100.0
    var cycle = True
    var i = 7
    while i < n:
        var flag = args.word(i)
        i += 1
        if flag in ["-initialFlexuralStiffness", "-thetaP", "-thetaPC"]:
            expect(i + 2 <= n, flag + " requires two values")
            var group = 0 if flag == "-initialFlexuralStiffness" else 1 if flag == "-thetaP" else 2
            var pair = List[Float64]()
            for axis in range(2):
                # Most sections use constant properties and do not need an interpreter during analysis.
                try:
                    pair.append(args.number(i + axis))
                    expressions[2 * group + axis] = ""
                except:
                    var raw = args.word(i + axis)
                    var initial = SectionVector(fill=0.0)
                    if axis == 1 and group != 0:
                        initial[0] = 1.1
                    pair.append(hinge_value(raw, initial, axis))
                    expressions[2 * group + axis] = raw^
            if flag == "-initialFlexuralStiffness":
                stiffness[1] = pair[0]
                stiffness[2] = pair[1]
                defined_stiffness = True
            elif flag == "-thetaP":
                cap = pair^
            else:
                postcap = pair^
            i += 2
        elif flag == "-simpleStrengthDomain":
            expect(not domain and i + 5 <= n, "ASDCoupledHinge3D requires one strength domain")
            var values = doubles(args, i, i + 5)
            var axial = List[Float64]()
            for level in [0, 4, 1]:
                for _ in range(4):
                    axial.append(values[level])
            domain = StrengthDomain(
                axial^,
                [0.0, 0.0, 0.0, 0.0, values[2], 0.0, -values[2], 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, values[3], 0.0, -values[3], 0.0, 0.0, 0.0, 0.0],
                4,
            )
            i += 5
        elif flag == "-strengthDomainByPoints":
            expect(not domain and i + 5 <= n, "ASDCoupledHinge3D requires one strength domain")
            var levels = args.integer(i)
            var angles = args.integer(i + 1)
            expect(levels >= 2 and angles >= 3, "invalid strength domain dimensions")
            var columns = List[List[Float64]]()
            for j in range(3):
                var column = args.list(i + 2 + j)
                expect(
                    column.count() == levels * angles,
                    "strength domain vector size differs from dimensions",
                )
                columns.append(doubles(column, 0, column.count()))
            domain = StrengthDomain(columns[0].copy(), columns[1].copy(), columns[2].copy(), angles)
            i += 5
        elif flag == "-hardening":
            expect(i < n, flag + " requires a factor")
            hardening = args.number(i)
            i += 1
        elif flag == "-damageType":
            expect(i + 2 <= n, flag + " requires a type and energy factor")
            var name = args.word(i).lower()
            expect(
                name in ["cycle", "damagecycle", "energy", "damageenergy"], "unknown damage type"
            )
            cycle = name in ["cycle", "damagecycle"]
            options[21] = args.number(i + 1)
            i += 2
        elif flag in [
            "-hystereticParams",
            "-damageUnloadStiffness",
            "-damageReloadStiffness",
            "-damageForce",
        ]:
            var length = 6 if flag == "-hystereticParams" else 5
            var offset = (
                0 if length
                == 6 else 6 if flag
                == "-damageUnloadStiffness" else 11 if flag
                == "-damageReloadStiffness" else 16
            )
            expect(i + length <= n, flag + " parameters missing")
            for j in range(length):
                options[offset + j] = args.number(i + j)
            i += length
        else:
            raise Error("unsupported ASDCoupledHinge3D option " + flag)
    expect(
        Bool(domain) and defined_stiffness and len(cap) == 2 and len(postcap) == 2,
        "ASDCoupledHinge3D requires a strength domain, stiffness and cap deformations",
    )
    return HingeDefinition(
        domain.value().copy(), stiffness^, cap^, postcap^, hardening, options^, cycle, expressions^
    )


def define_yield_surface[
    A: CommandArgs
](mut context: SectionContext, command: String, args: A) raises -> Reply:
    var n = args.count()
    expect(n >= 3, command + " expects type and tag")
    var kind = args.word(1)
    var tag = args.integer(2)
    if command == "plasticMaterial":
        require(kind == "multiLinearKp", "plasticMaterial type " + kind)
        expect(n >= 7 and (n - 3) % 2 == 0, "multiLinearKp expects strain and stiffness arrays")
        expect(tag not in context.plastic_curves, "duplicate plasticMaterial")
        var count = (n - 3) // 2
        var curve: List[PlasticStiffnessPoint] = []
        for i in range(count):
            var strain = args.number(3 + i)
            expect(
                strain == 0.0 if i == 0 else strain > curve[i - 1].strain,
                "multiLinearKp strains must increase from zero",
            )
            curve.append(PlasticStiffnessPoint(strain, args.number(3 + count + i)))
        context.plastic_curves[tag] = ArcPointer(curve^)
    elif command == "ysEvolutionModel":
        expect(tag not in context.yield_evolution, "duplicate ysEvolutionModel")
        if kind == "null":
            expect(n == 5, "2D null evolution expects two scale factors")
            var x = args.number(3)
            var y = args.number(4)
            expect(x > 0.0 and y > 0.0, "yield surface scale factors must be positive")
            context.yield_evolution[tag] = OrbisonEvolution(
                SIMD[DType.float64, 2](x, y), 0.0, None, None
            )
        elif kind == "isotropic2D01":
            expect(n == 6, "isotropic2D01 expects minimum scale and two plastic materials")
            var x = args.integer(4)
            var y = args.integer(5)
            expect(
                x in context.plastic_curves and y in context.plastic_curves,
                "unknown plastic material",
            )
            context.yield_evolution[tag] = OrbisonEvolution(
                SIMD[DType.float64, 2](1.0),
                args.number(3),
                context.plastic_curves[x],
                context.plastic_curves[y],
            )
        else:
            require(False, "ysEvolutionModel type " + kind)
    else:
        require(kind in ["Orbison2D", "Attalla2D", "ElTawil2D"], "yieldSurface_BC type " + kind)
        var eltawil = kind == "ElTawil2D"
        expect(
            n == (8 if eltawil else 6) or (kind == "Attalla2D" and n == 12),
            kind + " argument count",
        )
        expect(tag not in context.yield_surfaces, "duplicate yieldSurface_BC")
        var x = args.number(3)
        var y = args.number(5 if eltawil else 4)
        expect(x > 0.0 and y > 0.0, kind + " capacities must be positive")
        var evolution = args.integer(7 if eltawil else 5)
        expect(evolution in context.yield_evolution, "unknown yield surface evolution")
        var coefficients = SIMD[DType.float64, 8](0.0)
        if eltawil:
            var balance = args.number(4)
            var tension = args.number(6)
            expect(tension < balance and balance < y, "invalid ElTawil2D axial capacities")
            coefficients[0] = (y - balance) / y
            coefficients[1] = (balance - tension) / y
            coefficients[2] = balance / y
        elif kind == "Attalla2D":
            coefficients = SIMD[DType.float64, 8](0.19, 0.54, -1.40, -1.64, 2.21, 2.10, 0.0, 0.0)
            if n == 12:
                for i in range(6):
                    coefficients[i] = args.number(6 + i)
        context.yield_surfaces[tag] = OrbisonSurface(
            SIMD[DType.float64, 2](x, y),
            context.yield_evolution[evolution],
            2 if eltawil else Int(kind == "Attalla2D"),
            coefficients,
        )
    return Reply()


def mvlem_section[
    A: CommandArgs
](mut builder: CaseBuilder, var section: SectionInput, args: A) raises:
    var kind = section.type
    require(builder.dimension == 2, kind + " requires a 2D model")
    expect(args.count() >= 4, kind + " expects a layer count")
    var count = args.integer(3)
    expect(0 < count < args.count(), kind + " invalid layer count")
    var nd = kind != "MVLEM"
    var options: List[String] = ["-thick", "-width", "-mat"]
    if not nd:
        options = [
            "-thick",
            "-width",
            "-rho",
            "-matConcrete",
            "-matSteel",
        ]
    var fields = Dict[String, Int]()
    var i = 4
    while i < args.count():
        var key = args.word(i)
        i += 1
        expect(key in options and i + count <= args.count(), kind + " invalid layer option " + key)
        fields[key] = i
        i += count
    expect(len(fields) == len(options), kind + " requires all layer inputs")
    var width = fields["-width"]
    var thickness = fields["-thick"]
    var material = fields["-mat"] if nd else fields["-matConcrete"]
    var total_width = 0.0
    for i in range(count):
        var h = args.number(width + i)
        var b = args.number(thickness + i)
        expect(h > 0.0 and b > 0.0, kind + " requires positive dimensions")
        total_width += h
    var positions: List[Float64] = []
    var steel_areas: List[Float64] = []
    var right = 0.0
    var fibers: List[IntegratedFiber] = []
    for i in range(count):
        var h = args.number(width + i)
        var b = args.number(thickness + i)
        right += h
        var area = b * h
        var y = (right - 0.5 * h) - 0.5 * total_width
        var tag = args.integer(material + i)
        expect(tag in builder.materials_state.material_tags, kind + " material not found")
        if not nd:
            var rho = args.number(fields["-rho"] + i)
            expect(0.0 <= rho <= 1.0, "MVLEM reinforcement ratio is out of range")
            var steel_area = rho * b * h
            positions.append(y)
            steel_areas.append(steel_area)
            area -= steel_area
        fibers.append(IntegratedFiber(y, 0.0, area, tag))
    if not nd:
        for i in range(count):
            var steel = args.integer(fields["-matSteel"] + i)
            expect(steel in builder.materials_state.material_tags, "MVLEM steel material not found")
            fibers.append(IntegratedFiber(positions[i], 0.0, steel_areas[i], steel))
    section.nd_fiber = nd
    add_integrated_fibers(builder, section^, fibers)


def handle[
    A: CommandArgs, H: CommandHost
](mut builder: CaseBuilder, mut state: SectionContext, args: A, host: H) raises -> Reply:
    var n = args.count()
    expect(n >= 3, "section expects type and tag")
    var kind = args.word(1)
    if host.has_fiber_body() and kind == "fiberSecThermal":
        kind = "FiberThermal"
    if host.has_fiber_body() and kind == "FiberInt" and builder.dimension == 3:
        expect(
            builder.dimension == 3 and n >= 6 and args.word(3) in ["-GJ", "-torsion"],
            "FiberInt requires a 3D fiber section with torsion",
        )
        kind = "Fiber"
    var tag = args.integer(2)
    if kind == "Isolator2spring":
        require(host.python_semantics(), kind + " requires OpenSeesPy")
        kind = "Iso2spring"
    var section = SectionInput(tag, kind)
    if kind in ["MVLEM", "SFIMVLEM", "SFI_MVLEM"]:
        require(host.python_semantics(), kind + " requires OpenSeesPy")
        mvlem_section(builder, section^, args)
        end_fiber_section(state)
        return Reply()
    if host.has_fiber_body() and kind == "FiberInt":
        expect(
            builder.dimension == 2 and n == 11 and args.word(3) == "-NStrip",
            "2D FiberInt expects three strip count/thickness pairs and a fiber body",
        )
        var thickness = List[Float64]()
        for pair in range(3):
            var count = args.integer(4 + pair * 2)
            expect(
                count >= 0 and count <= 100 - len(thickness), "FiberInt strip count out of range"
            )
            for _ in range(count):
                thickness.append(args.number(5 + pair * 2))
        var body = host.fiber_body(args.word(10))
        var tags = List[Int]()
        var areas = List[Float64]()
        for h in body.horizontal:
            tags.append(h.material)
            areas.append(h.area)
        section.interaction_geometry = ArcPointer(InteractionGeometry(thickness^, tags^, areas^))
        section.type = "FiberSection2dInt"
        add_section(builder, section, body)
        end_fiber_section(state)
        return Reply()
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
                section.elastic_frame_form = "Shear"
                section.G = args.number(6)
                section.shear_rigidity_y = section.G * section.A * args.number(7)
        else:
            section.type = "ElasticSection3d"
            section.Iz = args.number(5)
            section.Iy = args.number(6)
            section.G = args.number(7)
            section.J = args.number(8)
            if n == 11:
                section.elastic_frame_form = "Shear"
                var ga = section.G * section.A
                section.shear_rigidity_y = ga * args.number(9)
                section.shear_rigidity_z = ga * args.number(10)
    elif kind == "Parallel":
        section = parallel_frame_section(builder, tag, args)
    elif kind == "ElasticPlateSection":
        expect(n >= 6, "ElasticPlateSection expects tag E nu h")
        section.E = args.number(3)
        section.nu = args.number(4)
        section.h = args.number(5)
    elif kind == "ElasticWarpingShear":
        expect(n >= 11, "ElasticWarpingShear expects tag E A Iz G alpha J B C")
        section.type = "ElasticSection2d"
        section.elastic_frame_form = "Warping"
        section.E = args.number(3)
        section.A = args.number(4)
        section.I = args.number(5)
        section.G = args.number(6)
        section.shear_rigidity_y = section.G * section.A * args.number(7)
        section.J = args.number(8)
        section.warping_b = args.number(9)
        section.warping_c = args.number(10)
    elif kind == "ElasticBD":
        section.elastic_frame_form = "Shear"
        expect(n >= 8, "ElasticBD expects tag E b d G alpha")
        section.type = "ElasticSection2d"
        section.E = args.number(3)
        var width = args.number(4)
        var depth = args.number(5)
        if section.E <= 0.0:
            section.E = 1.0
        if width <= 0.0:
            width = 1.0
        if depth <= 0.0:
            depth = 1.0
        section.A = width * depth
        section.I = width * depth * depth * depth / 12.0
        section.G = args.number(6)
        section.shear_rigidity_y = section.G * section.A * args.number(7)
    elif kind == "ElasticTube":
        section.elastic_frame_form = "Tube"
        expect(n >= 7, "ElasticTube expects tag E nu d tw ?shape?")
        section.type = "ElasticSection3d"
        section.E = args.number(3)
        section.G = 0.5 * section.E / (1.0 + args.number(4))
        var outer = 0.5 * args.number(5)
        var inner = outer - args.number(6)
        var pi = acos(-1.0)
        section.A = pi * (outer * outer - inner * inner)
        section.Iz = 0.25 * pi * (outer * outer * outer * outer - inner * inner * inner * inner)
        section.Iy = section.Iz
        section.J = 2.0 * section.Iz
        if n > 7:
            # The pinned factory reads the option into its argument buffer and
            # passes an uninitialized shape. Its released build has zero shear.
            _ = args.number(7)
        else:
            section.shear_rigidity_y = section.G * section.A
            section.shear_rigidity_z = section.G * section.A
    elif kind in ["RCTBeamSection2d", "RCTBeamSectionUniMat2d"]:
        reinforced_t_beam(builder, section^, args, host.python_semantics())
        end_fiber_section(state)
        return Reply()
    elif kind in ["HSS", "Tube", "RCCircularSection", "RCTunnelSection"]:
        hollow_section(builder, section^, args)
        end_fiber_section(state)
        return Reply()
    elif kind in ["WFSection2d", "WSection2d"]:
        wide_flange(builder, section^, n, args)
        end_fiber_section(state)
        return Reply()
    elif kind == "RCSection2d":
        reinforced_concrete(builder, section^, n, args)
        end_fiber_section(state)
        return Reply()
    elif kind == "Bidirectional":
        expect(n >= 7, "Bidirectional expects tag E sigY Hiso Hkin ?code1 code2?")
        var modulus = args.number(3)
        var strength = args.number(4)
        var kinematic = args.number(6)
        section.elliptical = EllipticalDefinition(
            modulus,
            modulus,
            strength,
            strength,
            args.number(5),
            kinematic,
            kinematic,
            elliptical_code(args.word(7)) if n >= 9 else 1,
            elliptical_code(args.word(8)) if n >= 9 else 0,
        )
    elif kind in ["SoilFootingSection2d", "soilFootingSection2d"]:
        expect(n >= 10, kind + " expects tag FS Vult L Kv Kh Rv deltaL")
        var p = doubles(args, 3, 10)
        expect(
            p[0] > 1.0 and p[1] > 0.0 and p[2] > 0.0 and p[3] > 0.0 and p[4] > 0.0 and p[6] > 0.0,
            "soil footing requires FS > 1 and positive capacity, length, stiffnesses and spacing",
        )
        section.type = "SoilFootingSection2d"
        section.soil_footing = SoilFootingDefinition(p[0], p[1], p[2], p[3], p[4], p[5], p[6])
    elif kind in ["YS_Section2D01", "YS_Section2d01", "YS_Section2D02", "YS_Section2d02"]:
        var degrading = kind.endswith("02")
        var surface_index = 7 if degrading else 6
        expect(n == surface_index + 1 or n == surface_index + 2, kind + " argument count")
        var tag = args.integer(surface_index)
        expect(tag in state.yield_surfaces, "unknown yield surface")
        section.type = "YS_Section2D02" if degrading else "YS_Section2D01"
        var e = args.number(3)
        var a = args.number(4)
        var i = args.number(5)
        section.E = e if e > 0.0 else 1.0
        section.A = a if a > 0.0 else 1.0
        section.I = i if i > 0.0 else 1.0
        section.orbison = OrbisonSection(
            state.yield_surfaces[tag],
            section.E * section.A,
            section.E * section.I,
            max(0.0, args.number(6)) if degrading else 0.0,
            n == surface_index + 1 or args.integer(surface_index + 1) != 0,
        )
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
    elif kind == "ASDCoupledHinge3D":
        section.hinge = coupled_hinge(args)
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
    elif kind == "UCFiber" and host.has_fiber_body():
        expect(
            n >= 4 and builder.dimension == 2, "UCFiber requires a 2D model and a fiber data file"
        )
        section.type = "FiberSection2d"
        var fibers = read_uc_fibers(Path(host.input_path(args.word(3))), builder)
        add_section(builder, section, fibers)
        end_fiber_section(state)
        return Reply()
    elif kind in ["FiberAsym", "fiberSecAsym"]:
        var scripted = host.has_fiber_body()
        var end = n - Int(scripted)
        expect(
            end == 5 or (end == 7 and args.word(5) == "-GJ"), kind + " expects tag ys zs ?-GJ GJ?"
        )
        var center = SIMD[DType.float64, 2](args.number(3), args.number(4))
        require(builder.dimension in [2, 3], kind + " requires a 2D or 3D model")
        section.type = "FiberSection3d" if builder.dimension == 3 else "FiberSection2d"
        if builder.dimension == 3:
            section.nd_fiber = True
            section.shear_center = center
            section.G = args.number(6) if end == 7 else 0.0
            section.J = 1.0
        if scripted:
            add_section(builder, section, host.fiber_body(args.word(end)))
            end_fiber_section(state)
        else:
            begin_fiber_section(builder, state, section)
        return Reply()
    elif kind == "FiberWarping":
        require(
            host.python_semantics() and builder.dimension == 3,
            "FiberWarping requires a 3D OpenSeesPy model",
        )
        section.type = "FiberSection3d"
        section.elastic_frame_form = "Warping3D"
        var i = 3
        while i < n:
            var option = args.word(i)
            if option == "-noCentroid":
                i += 1
                continue
            expect(i + 1 < n, "incomplete FiberWarping torsion definition")
            if option == "-GJ":
                section.G = args.number(i + 1)
                section.J = 1.0
                section.torsion_material = -1
            elif option == "-torsion":
                section.torsion_material = args.integer(i + 1)
                require(
                    section.torsion_material in builder.materials_state.material_tags,
                    "FiberWarping torsion material not found",
                )
                section.J = 0.0
            else:
                raise Error("unknown FiberWarping option " + option)
            i += 2
        require(
            section.J == 1.0 or section.torsion_material >= 0,
            "FiberWarping requires -GJ or -torsion",
        )
        begin_fiber_section(builder, state, section)
        return Reply()
    elif kind in ["Fiber", "fiberSec", "FiberThermal", "NDFiber", "NDFiberWarping"]:
        var scripted = host.has_fiber_body()
        var end = n - Int(scripted)
        if scripted:
            expect(n >= 4 and builder.dimension > 0, "section Fiber expects a model, tag and body")
        else:
            expect(builder.dimension > 0, "section Fiber requires a model")
        expect(
            kind != "FiberThermal" or builder.dimension in [2, 3],
            "FiberThermal requires a frame model",
        )
        section.type = "FiberSection3d" if builder.dimension == 3 else "FiberSection2d"
        section.nd_fiber = kind in ["NDFiber", "NDFiberWarping"]
        section.nd_fiber_warping = kind == "NDFiberWarping" and builder.dimension == 2
        var i = 3
        var has_torsion = False
        while i < end:
            var option = args.word(i)
            if section.nd_fiber and option == "-noCentroid":
                if not section.nd_fiber_warping:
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
            (kind != "FiberThermal" and not section.nd_fiber)
            or builder.dimension != 3
            or has_torsion,
            kind + " requires a 3D torsion definition",
        )
        if scripted:
            var fibers = host.fiber_body(args.word(i))
            add_section(builder, section, fibers)
            end_fiber_section(state)
        else:
            begin_fiber_section(builder, state, section)
        return Reply()
    elif kind in ["Aggregator", "AddDeformation", "Uniaxial", "Generic1D", "Generic1d"]:
        expect(
            n >= 5 and (kind in ["Aggregator", "AddDeformation"] or n == 5),
            "section " + kind + " expects tag and material response pairs",
        )
        expect(n % 2 == 1, "Aggregator response pair is incomplete")
        section.type = "AggregatorSection3d" if builder.dimension == 3 else "AggregatorSection2d"
        var count = 0
        for i in range(3, n, 2):
            if args.token(i) == "-section":
                section.base_section = args.integer(i + 1)
                continue
            var material = args.integer(i)
            var response = args.word(i + 1)
            if count < 6:
                section.aggregator_materials[count] = material
            else:
                raise Error("section Aggregator supports at most six additions")
            if response == "P":
                if count < 6:
                    section.aggregator_order[count] = 1
                section.axial_material = material
            elif response == "Mz":
                if count < 6:
                    section.aggregator_order[count] = 6
                section.flexural_material = material
            elif response == "My":
                if count < 6:
                    section.aggregator_order[count] = 5
                section.moment_y_material = material
            elif response == "T":
                if count < 6:
                    section.aggregator_order[count] = 4
                section.torsion_material = material
            elif response == "Vy":
                if count < 6:
                    section.aggregator_order[count] = 2
                section.shear_y_material = material
            elif response == "Vz":
                if count < 6:
                    section.aggregator_order[count] = 3
                section.shear_z_material = material
            else:
                require(False, "Aggregator response " + response)
            count += 1
        add_aggregator_section(builder, section)
        end_fiber_section(state)
        return Reply()
    elif kind == "DoublePlateFiber":
        expect(n >= 6, "DoublePlateFiber expects tag matTag h d")
        section.plate_fiber_material = args.integer(3)
        require(
            section.plate_fiber_material in builder.materials_state.material_tags,
            "DoublePlateFiber material not found",
        )
        section.h = args.number(4)
        section.plate_fiber_gap = args.number(5)
    elif kind == "PlateFiberThermal":
        expect(n >= 5, "PlateFiberThermal expects tag matTag h")
        section.plate_fiber_material = args.integer(3)
        section.h = args.number(4)
        section.thermal_shell = True
        section.type = "LayeredShellSection"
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
    elif kind == "ElasticMembraneSection":
        expect(n >= 6, "ElasticMembraneSection expects tag E nu thickness ?rho?")
        section.E = args.number(3)
        section.nu = args.number(4)
        section.h = args.number(5)
        section.rho = optional_number(args, n, 6, 0.0)
    elif kind in ["ReinforcedConcreteLayeredMembraneSection", "RCLayeredMembraneSection", "RCLMS"]:
        expect(n >= 11, kind + " expects steel and concrete layers and concrete thicknesses")
        section.type = "ReinforcedConcreteLayeredMembraneSection"
        var n_steel = args.integer(3)
        var n_concrete = args.integer(4)
        expect(n_steel >= 0 and n_concrete > 0, kind + " invalid layer counts")
        var steel = List[Int]()
        var concrete = List[Int]()
        var thicknesses = List[Float64]()
        var i = 5
        while i < n:
            var option = args.word(i)
            i += 1
            var count = n_steel if option == "-reinfSteel" else n_concrete
            expect(i + count <= n, kind + " missing layer arguments")
            if option == "-reinfSteel":
                steel = integers(args, i, i + count)
            elif option == "-conc":
                concrete = integers(args, i, i + count)
            elif option == "-concThick":
                thicknesses = doubles(args, i, i + count)
            else:
                raise Error(kind + " invalid layer option " + option)
            i += count
        expect(
            len(steel) == n_steel
            and len(concrete) == n_concrete
            and len(thicknesses) == n_concrete,
            kind + " incomplete layer specification",
        )
        var layers = List[ShellLayerInput]()
        for j in range(n_concrete + n_steel):
            var layer = ShellLayerInput()
            layer.reinforcement = j >= n_concrete
            if layer.reinforcement:
                layer.material = steel[j - n_concrete]
                layer.thickness = section.h
            else:
                layer.material = concrete[j]
                layer.thickness = thicknesses[j]
                section.h += layer.thickness
            require(
                layer.material in builder.materials_state.material_tags, kind + " missing material"
            )
            layers.append(layer)
        add_section(builder, section, shell_layers=layers)
        end_fiber_section(state)
        return Reply()
    elif kind in ["LayeredMembraneSection", "LMS"]:
        expect(
            n >= 9,
            "LayeredMembraneSection expects tag thickness count -mat tags -thick thicknesses",
        )
        section.type = "LayeredMembraneSection"
        section.h = args.number(3)
        var count = args.integer(4)
        expect(count > 0, "LayeredMembraneSection requires at least one layer")
        var tags = List[Int]()
        var thickness = List[Float64]()
        var i = 5
        while i < n:
            var option = args.word(i)
            i += 1
            if option == "-Eout":
                expect(i < n, "LayeredMembraneSection missing Eout")
                section.E = args.number(i)
                i += 1
            else:
                expect(
                    option in ["-mat", "-thick"] and i + count <= n,
                    "invalid LayeredMembraneSection layer option",
                )
                if option == "-mat":
                    tags.clear()
                    for j in range(count):
                        var material = args.integer(i + j)
                        require(
                            material in builder.materials_state.material_tags,
                            "LayeredMembraneSection material not found",
                        )
                        tags.append(material)
                else:
                    thickness = doubles(args, i, i + count)
                i += count
        expect(
            len(tags) == count and len(thickness) == count,
            "LayeredMembraneSection needs materials and thicknesses",
        )
        var layers = List[ShellLayerInput]()
        for j in range(count):
            var layer = ShellLayerInput()
            layer.material = tags[j]
            layer.thickness = thickness[j]
            layers.append(layer)
        add_section(builder, section, shell_layers=layers)
        end_fiber_section(state)
        return Reply()
    elif kind == "ElasticMembranePlateSection":
        expect(n >= 6, "ElasticMembranePlateSection expects tag E nu h ?rho? ?Ep_mod?")
        section.E = args.number(3)
        section.nu = args.number(4)
        section.h = args.number(5)
        section.rho = optional_number(args, n, 6, 0.0)
        section.plate_mod = optional_number(args, n, 7, 1.0)
    elif kind in ["LayeredShell", "LayeredShellThermal"]:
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
        section.thermal_shell = kind == "LayeredShellThermal"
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
