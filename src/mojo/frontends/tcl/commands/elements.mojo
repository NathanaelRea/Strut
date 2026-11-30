from engine_api.case_builder import CaseBuilder
from engine_api.builder.sections import add_generated_elastic_section
from solver.run_case.input_types import SectionInput, ElementInput, element_type_tag
from ..arguments import Raw, Words, expect, require, word, integer, number, result
from engine_api.builder.elements import add_truss


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "element":
        expect(n >= 2, "element expects a type")
        if word(w, 1) == "elasticBeamColumn":
            elastic_beam(s, interp, n, w)
            return
        var kind = word(w, 1)
        require(kind in ["truss", "Truss", "corotTruss", "CorotTruss"], "element type " + kind)
        require(n == 7, kind + " section-tag or trailing-argument form")
        add_truss(
            s,
            integer(interp, w, 2),
            integer(interp, w, 3),
            integer(interp, w, 4),
            number(interp, w, 5),
            integer(interp, w, 6),
            "truss" if kind in ["truss", "Truss"] else "corotTruss",
        )


def elastic_beam(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    var explicit_count = 12 if s.dimension == 3 else 9
    require(n >= explicit_count, "elasticBeamColumn section-tag form")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.node_1 = integer(interp, w, 3)
    element.node_2 = integer(interp, w, 4)
    element.node_count = 2
    require(
        s.analysis_state.steps == 0 and element.id not in s.elements_state.element_tags,
        "elasticBeamColumn command order",
    )
    expect(
        element.node_1 in s.nodes and element.node_2 in s.nodes, "elasticBeamColumn node not found"
    )
    var section = SectionInput()
    section.A = number(interp, w, 5)
    section.E = number(interp, w, 6)
    if s.dimension == 3:
        section.type = "ElasticSection3d"
        section.G = number(interp, w, 7)
        section.J = number(interp, w, 8)
        section.Iy = number(interp, w, 9)
        section.Iz = number(interp, w, 10)
        element.type = "elasticBeamColumn3d"
    else:
        section.type = "ElasticSection2d"
        section.I = number(interp, w, 7)
        element.type = "elasticBeamColumn2d"
    var transform = integer(interp, w, explicit_count - 1)
    expect(transform in s.transforms, "geomTransf tag " + String(transform) + " not defined")
    s.transforms[transform].apply(element)
    if s.dimension == 2:
        element.has_geom_vecxz = False
        element.geom_vecxz_1 = 0.0
        element.geom_vecxz_2 = 0.0
        element.geom_vecxz_3 = 0.0
    var i = explicit_count
    var has_density = False
    while i < n:
        var option = word(w, i)
        if not has_density and option != "" and not option.startswith("-"):
            element.rho = number(interp, w, i)
            has_density = True
        elif option == "-mass":
            expect(i + 1 < n, "elasticBeamColumn -mass expects a numeric density")
            i += 1
            element.rho = number(interp, w, i)
            has_density = True
        elif option in ["-cMass", "cMass"]:
            element.use_cmass = True
        elif option in ["-lMass", "lMass"]:
            element.use_cmass = False
        else:
            require(False, "elasticBeamColumn option " + option)
        i += 1
    element.section = add_generated_elastic_section(s, section^)
    element.type_tag = element_type_tag(element.type)
    s.elements_state.element_tags.add(element.id)
    s.input.elements.append(element^)
