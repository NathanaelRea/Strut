from ..args import CommandArgs, expect, require
from engine_api.case_builder import CaseBuilder
from engine_api.builder.sections import add_integrated_fibers, elastic_torsion
from sections.hollow_integration import append_annulus, append_ring, hss_fibers
from sections.section_integration_2d import IntegratedFiber
from solver.run_case.input_types import SectionInput


def hollow_section[
    A: CommandArgs
](mut builder: CaseBuilder, var section: SectionInput, args: A) raises:
    var kind = section.type
    var end = (
        8 if kind == "Tube" else 9 if kind == "HSS" else 13 if kind == "RCCircularSection" else 15
    )
    var n = args.count()
    expect(n >= end, kind + " has incomplete geometry or fiber counts")
    require(builder.dimension in [2, 3], kind + " requires a 2D or 3D model")
    var shape = 1.0
    var torsion_tag = -1
    var has_torsion = False
    var i = end
    while i < n:
        var option = args.word(i)
        i += 1
        if kind in ["HSS", "Tube"] and option == "-nd":
            section.nd_fiber = True
        elif kind in ["HSS", "Tube"] and option == "-shape":
            expect(i < n, kind + " missing shape factor")
            shape = args.number(i)
            section.nd_fiber = True
            i += 1
        elif option == "-GJ":
            expect(i < n, kind + " missing torsional rigidity")
            section.G = args.number(i)
            section.J = 1.0
            torsion_tag = -1
            has_torsion = True
            i += 1
        elif option == "-torsion":
            expect(i < n, kind + " missing torsion material")
            torsion_tag = args.integer(i)
            has_torsion = torsion_tag in builder.materials_state.material_tags
            i += 1
    if builder.dimension == 3:
        section.nd_fiber_alpha = shape
        require(section.nd_fiber or has_torsion, kind + " missing torsion")
        if not section.nd_fiber and torsion_tag >= 0:
            section.G = elastic_torsion(builder, torsion_tag)
            section.J = 1.0

    var mat = args.integer(3)
    require(mat in builder.materials_state.material_tags, kind + " references an unknown material")
    var fibers = List[IntegratedFiber]()
    if kind == "HSS":
        fibers = hss_fibers(
            mat, args.number(4), args.number(5), args.number(6), args.integer(7), args.integer(8)
        )
    elif kind == "Tube":
        var thickness = args.number(5)
        append_annulus(
            fibers,
            0.5 * args.number(4) - thickness,
            thickness,
            args.integer(7),
            args.integer(6),
            mat,
        )
    elif kind == "RCCircularSection":
        var cover_mat = args.integer(4)
        var steel = args.integer(5)
        require(
            cover_mat in builder.materials_state.material_tags
            and steel in builder.materials_state.material_tags,
            kind + " references an unknown material",
        )
        var cover = args.number(7)
        var core_radius = 0.5 * args.number(6) - cover
        var wedges = args.integer(11)
        append_annulus(fibers, 0.0, core_radius, args.integer(9), wedges, mat)
        append_annulus(fibers, core_radius, cover, args.integer(10), wedges, cover_mat)
        append_ring(fibers, core_radius, args.number(8), args.integer(12), steel)
    else:
        var steel = args.integer(4)
        require(
            steel in builder.materials_state.material_tags, kind + " references an unknown material"
        )
        var inner = 0.5 * args.number(5)
        var thickness = args.number(6)
        append_annulus(fibers, inner, thickness, args.integer(11), args.integer(12), mat)
        append_ring(fibers, inner + args.number(7), args.number(9), args.integer(13), steel)
        append_ring(
            fibers, inner + thickness - args.number(8), args.number(10), args.integer(14), steel
        )
    add_integrated_fibers(builder, section^, fibers)
