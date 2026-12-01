from std.ffi import external_call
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
from frontends.tcl.arguments import (
    Raw,
    Words,
    eval,
    doubles,
    expect,
    integer,
    number,
    optional_number,
    require,
    result_string,
    result,
    word,
)


def elliptical_code(value: String) raises -> Int:
    var names = ["P", "Vy", "Vz", "T", "My", "Mz"]
    for i in range(len(names)):
        if value == names[i]:
            return i
    raise Error("invalid Elliptical2 response code " + value)


def wide_flange(
    mut builder: CaseBuilder, var section: SectionInput, interp: Raw, n: Int, w: Words
) raises:
    require(builder.dimension == 2, "wide flange section model dimension")
    expect(n >= 10, "wide flange section expects tag matTag d tw bf tf nfdw nftf")
    var dimensions = doubles(interp, w, 4, 8)
    var nfdw = integer(interp, w, 8)
    var nftf = integer(interp, w, 9)
    var nfbf = 1
    var nftw = 1
    var i = 10
    if i + 1 < n and not word(w, i).startswith("-"):
        nfbf = integer(interp, w, i)
        nftw = integer(interp, w, i + 1)
        i += 2
    while i < n:
        var option = word(w, i)
        if option in ["-nd", "-GJ"]:
            expect(i + 1 < n, "wide flange section missing " + option + " value")
            i += 1
            var value = number(interp, w, i)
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
            integer(interp, w, 3),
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


def reinforced_concrete(
    mut builder: CaseBuilder, var section: SectionInput, interp: Raw, n: Int, w: Words
) raises:
    require(builder.dimension == 2, "reinforced concrete section model dimension")
    expect(n >= 15, "RCSection2d expects material tags, geometry, reinforcement areas and counts")
    require(n == 15, "RCSection2d trailing arguments")
    var dimensions = doubles(interp, w, 6, 12)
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
            integer(interp, w, 3),
            integer(interp, w, 4),
            integer(interp, w, 5),
            dimensions[0],
            dimensions[1],
            dimensions[2],
            dimensions[3],
            dimensions[4],
            dimensions[5],
            integer(interp, w, 12),
            integer(interp, w, 13),
            integer(interp, w, 14),
        ),
    )


def fiber_context(interp: Raw) -> Int:
    var key = String("strut_fiber_section")
    return external_call["Tcl_GetAssocData", Int](interp, key.as_c_string_span().ptr(), Int(0))


def read_patch(interp: Raw, n: Int, w: Words) raises -> FiberPatchInput:
    expect(n >= 2, "patch expects a type")
    var kind = word(w, 1)
    var patch = FiberPatchInput()
    patch.type = kind
    if kind == "circ":
        expect(
            n == 9 or n == 11,
            "patch circ expects matTag nCirc nRad yCenter zCenter intRad extRad ?startAng endAng?",
        )
        patch.num_subdiv_circ = integer(interp, w, 3)
        patch.num_subdiv_rad = integer(interp, w, 4)
        patch.y_center = number(interp, w, 5)
        patch.z_center = number(interp, w, 6)
        patch.int_rad = number(interp, w, 7)
        patch.ext_rad = number(interp, w, 8)
        patch.start_ang = optional_number(interp, w, n, 9, 0.0)
        patch.end_ang = optional_number(interp, w, n, 10, 360.0)
    else:
        require(kind in ["rect", "quad", "quadr"], "patch type " + kind)
        expect(n >= (9 if kind == "rect" else 13), "patch " + kind + " has incomplete geometry")
        patch.num_subdiv_y = integer(interp, w, 3)
        patch.num_subdiv_z = integer(interp, w, 4)
        patch.y_i = number(interp, w, 5)
        patch.z_i = number(interp, w, 6)
        patch.y_j = number(interp, w, 7)
        patch.z_j = number(interp, w, 8)
        if kind != "rect":
            patch.type = "quadr"
            patch.y_k = number(interp, w, 9)
            patch.z_k = number(interp, w, 10)
            patch.y_l = number(interp, w, 11)
            patch.z_l = number(interp, w, 12)
    patch.material = integer(interp, w, 2)
    return patch


def read_layer(interp: Raw, n: Int, w: Words) raises -> FiberLayerInput:
    expect(n >= 2, "layer expects a type")
    var kind = word(w, 1)
    var layer = FiberLayerInput()
    layer.type = kind
    if kind == "straight":
        expect(n >= 9, "layer straight expects matTag numBars barArea yStart zStart yEnd zEnd")
        layer.y_start = number(interp, w, 5)
        layer.z_start = number(interp, w, 6)
        layer.y_end = number(interp, w, 7)
        layer.z_end = number(interp, w, 8)
    else:
        require(kind == "circ", "layer type " + kind)
        expect(
            n == 8 or n == 10,
            "layer circ expects matTag numBars barArea yCenter zCenter radius ?startAng endAng?",
        )
        layer.y_center = number(interp, w, 5)
        layer.z_center = number(interp, w, 6)
        layer.radius = number(interp, w, 7)
        layer.has_angles = n == 10
        layer.start_ang = optional_number(interp, w, n, 8, 0.0)
        layer.end_ang = optional_number(interp, w, n, 9, 360.0)
    layer.material = integer(interp, w, 2)
    layer.num_bars = integer(interp, w, 3)
    layer.bar_area = number(interp, w, 4)
    return layer


def read_fiber_body(interp: Raw, body: String) raises -> FiberSectionState:
    require(fiber_context(interp) == 0, "nested fiber section body")
    var fibers = FiberSectionState()
    var key = String("strut_fiber_section")
    var context = Raw(unsafe_from_address=Int(Pointer(to=fibers)))
    external_call["Tcl_SetAssocData", NoneType](
        interp, key.as_c_string_span().ptr(), Int(0), context
    )
    var code = eval(interp, body)
    external_call["Tcl_DeleteAssocData", NoneType](interp, key.as_c_string_span().ptr())
    expect(code == 0, result_string(interp))
    result(interp, "")
    return fibers^


def handle_fiber_command(interp: Raw, command: String, n: Int, w: Words) raises:
    var context = fiber_context(interp)
    expect(context != 0, command + " is only supported inside a Fiber section")
    var pending = Raw(unsafe_from_address=context).unsafe_bitcast[FiberSectionState]()
    if command == "patch":
        pending[].patches.append(read_patch(interp, n, w))
    elif command == "layer":
        pending[].layers.append(read_layer(interp, n, w))
    else:
        expect(n == 5, "fiber expects y z A matTag")
        var fiber = FiberInput()
        fiber.y = number(interp, w, 1)
        fiber.z = number(interp, w, 2)
        fiber.area = number(interp, w, 3)
        fiber.material = integer(interp, w, 4)
        pending[].fibers.append(fiber)


def handle(
    mut builder: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command != "section":
        handle_fiber_command(interp, command, n, w)
        return
    expect(n >= 3, "section expects type and tag")
    var kind = word(w, 1)
    var tag = integer(interp, w, 2)
    var section = SectionInput(tag, kind)
    if kind == "Elastic":
        expect(
            n in [6, 8, 9, 11],
            "section Elastic expects tag E A I ?G alpha? or tag E A Iz Iy G J ?alphaY alphaZ?",
        )
        section.E = number(interp, w, 3)
        section.A = number(interp, w, 4)
        if n <= 8:
            section.type = "ElasticSection2d"
            section.I = number(interp, w, 5)
            if n == 8:
                section.G = number(interp, w, 6)
                section.shear_rigidity_y = section.G * section.A * number(interp, w, 7)
        else:
            section.type = "ElasticSection3d"
            section.Iz = number(interp, w, 5)
            section.Iy = number(interp, w, 6)
            section.G = number(interp, w, 7)
            section.J = number(interp, w, 8)
            if n == 11:
                var ga = section.G * section.A
                section.shear_rigidity_y = ga * number(interp, w, 9)
                section.shear_rigidity_z = ga * number(interp, w, 10)
    elif kind in ["WFSection2d", "WSection2d"]:
        wide_flange(builder, section^, interp, n, w)
        return
    elif kind == "RCSection2d":
        reinforced_concrete(builder, section^, interp, n, w)
        return
    elif kind in ["Elliptical", "Elliptical2"]:
        expect(n >= 10, "Elliptical2 expects seven numeric parameters")
        require(n in [10, 12], "Elliptical2 response code form")
        var values = doubles(interp, w, 3, 10)
        section.type = "Elliptical2"
        section.elliptical = EllipticalDefinition(
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            values[5],
            values[6],
            elliptical_code(word(w, 10)) if n == 12 else 5,
            elliptical_code(word(w, 11)) if n == 12 else 1,
        )
    elif kind == "Iso2spring":
        expect(n >= 10, "Iso2spring expects tol k1 Fy k2 kv hb Pe ?Po?")
        require(n <= 11, "Iso2spring trailing arguments")
        var values = doubles(interp, w, 3, 10)
        section.iso2spring = Iso2springDefinition(
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            values[5],
            values[6],
            optional_number(interp, w, n, 10, 0.0),
        )
    elif kind in ["Fiber", "fiberSec", "FiberThermal", "NDFiber"]:
        expect(n >= 4 and builder.dimension > 0, "section Fiber expects a model, tag and body")
        expect(kind != "FiberThermal" or builder.dimension == 2, "FiberThermal requires a 2D model")
        section.type = "FiberSection3d" if builder.dimension == 3 else "FiberSection2d"
        section.nd_fiber = kind == "NDFiber"
        var i = 3
        var has_torsion = False
        while i < n - 1:
            var option = word(w, i)
            if section.nd_fiber and option == "-noCentroid":
                section.nd_fiber_alpha = 0.0
                i += 1
                continue
            require(
                option == "-GJ" or (option == "-torsion" and builder.dimension == 3),
                "Fiber section option " + option,
            )
            expect(i + 1 < n - 1, "Fiber " + option + " expects a value before the body")
            var gj = number(interp, w, i + 1) if option == "-GJ" else elastic_torsion(
                builder, integer(interp, w, i + 1)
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
        var fibers = read_fiber_body(interp, word(w, i))
        add_section(builder, section, fibers)
        return
    elif kind in ["Aggregator", "Uniaxial", "Generic1D", "Generic1d"]:
        expect(
            n >= 5 and (kind == "Aggregator" or n == 5),
            "section " + kind + " expects tag and material response pairs",
        )
        expect(n % 2 == 1, "Aggregator response pair is incomplete")
        section.type = "AggregatorSection3d" if builder.dimension == 3 else "AggregatorSection2d"
        for i in range(3, n, 2):
            if word(w, i) == "-section":
                section.base_section = integer(interp, w, i + 1)
                continue
            var material = integer(interp, w, i)
            var response = word(w, i + 1)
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
        return
    elif kind == "PlateFiber":
        expect(n == 5 or n == 6, "section PlateFiber expects tag matTag h ?Lobatto|Gauss|Legendre?")
        if n == 6:
            require(
                word(w, 5) in ["Lobatto", "Gauss", "Legendre"],
                "PlateFiber integration " + word(w, 5),
            )
            section.plate_fiber_gauss = word(w, 5) != "Lobatto"
        section.plate_fiber_material = integer(interp, w, 3)
        section.h = number(interp, w, 4)
    elif kind == "ElasticMembranePlateSection":
        expect(n >= 6, "ElasticMembranePlateSection expects tag E nu h ?rho? ?Ep_mod?")
        section.E = number(interp, w, 3)
        section.nu = number(interp, w, 4)
        section.h = number(interp, w, 5)
        section.rho = optional_number(interp, w, n, 6, 0.0)
        section.plate_mod = optional_number(interp, w, n, 7, 1.0)
    elif kind == "LayeredShell":
        expect(
            n >= 6, "LayeredShell expects tag nLayers matTag h or explicit material thickness pairs"
        )
        var count = integer(interp, w, 3)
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
            layer.material = integer(interp, w, index)
            layer.thickness = number(interp, w, index + 1)
            if n == 6:
                layer.thickness /= Float64(count)
            layers.append(layer)
        add_section(builder, section, shell_layers=layers)
        return
    else:
        require(False, "section type " + kind)
    add_section(builder, section)
