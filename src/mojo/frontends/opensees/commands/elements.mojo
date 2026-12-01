from .absorbing_elements import absorbing_boundary, lysmer_triangle, pml_element
from std.utils import StaticTuple
from .contact_elements import contact_element, pile_toe
from .beam_integration import define_hinge_integration, define_user_hinge, define_moment_integration
from engine_api.builder.beam_integration import hinge_quadrature
from .joint2d import damage_model, joint2d
from elements.mvlem import MVLEMFiber
from elements.multi_fp_2d import MultiFP2dParameters, MultiFPGeometry
from elements.rubber_bearing import RubberBearingParameters
from frontends.tcl.arguments import optional_number, optional_integer
from engine_api.builder.friction import use_friction_model
from engine_api.builder.damping import has_damping
from engine_api.builder.sections import add_integrated_beam_section
from elements.beam_integration import BeamPointQuadrature
from std.collections import Set
from elements.catenary_cable import CatenaryCable
from elements.continuum import continuum_nodes, continuum_dimension
from engine_api.case_builder import CaseBuilder
from solver.run_case.input_types import SectionInput, ElementInput
from frontends.tcl.arguments import (
    Raw,
    Words,
    integers,
    expect,
    require,
    word,
    integer,
    number,
    list_items,
    doubles,
)
from engine_api.builder.elements import (
    add_truss,
    add_section_truss,
    add_beam_section,
    add_hinge_section,
    add_block,
    append_element,
    apply_beam_transform,
    set_element_nodes,
)
from elements.force_beam_column_cbdi import CbdiSettings


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "damageModel":
        damage_model(s, interp, n, w)
        return
    if command == "beamIntegration":
        define_beam_integration(s, interp, n, w)
        return
    if command in ["block2D", "block3D"]:
        block(s, interp, n, w, command == "block3D")
        return
    if command == "element":
        expect(n >= 2, "element expects a type")
        if word(w, 1) == "elasticBeamColumn":
            elastic_beam(s, interp, n, w)
            return
        var kind = word(w, 1)
        if kind in ["Joint2D", "Joint2d", "joint2D"]:
            joint2d(s, interp, n, w)
            return
        if kind == "nonlinearBeamColumn":
            kind = "forceBeamColumn"
        if kind in ["zeroLength", "zeroLengthSection", "CoupledZeroLength", "twoNodeLink"]:
            link(s, interp, n, w, kind)
            return
        if kind in ["ASDAbsorbingBoundary2D", "ASDAbsorbingBoundary3D"]:
            absorbing_boundary(s, interp, n, w, kind)
            return
        if kind == "LysmerTriangle":
            lysmer_triangle(s, interp, n, w)
            return
        if kind.upper() in ["PML", "PMLVISCOUS", "PML2D_12", "PML2D_3", "PML2D_5"]:
            pml_element(s, interp, n, w, kind.upper())
            return
        if kind == "mixedQuad":
            kind = "bbarQuad"
        if kind in ["ElasticTimoshenkoBeam", "elasticTimoshenkoBeam"]:
            timoshenko_beam(s, interp, n, w)
            return
        if kind in [
            "zeroLengthContact2D",
            "zeroLengthContact3D",
            "zeroLengthContactNTS2D",
            "zeroLengthInterface2D",
        ]:
            require(n >= 3, kind + " element tag")
            contact_element(s, interp, n, w, kind)
            return
        if kind in ["PileToe3D", "PileToe3d"]:
            pile_toe(s, interp, n, w)
            return
        if kind in ["brickUP", "bbarBrickUP", "20_8_BrickUP"]:
            brick_up(s, interp, n, w, kind)
            return
        if kind in ["SSPbrickUP", "quadUP", "9_4_QuadUP", "bbarQuadUP"]:
            soil(s, interp, n, w, kind)
            return
        if kind in ["SSPquadUP", "SSPQuadUP"]:
            ssp_quad_up(s, interp, n, w)
            return
        if kind == "ASDEmbeddedNodeElement":
            embedded_node(s, interp, n, w)
            return
        if kind == "zeroLengthContactASDimplex":
            asd_contact(s, interp, n, w)
            return
        if kind == "zeroLengthND":
            nd_link(s, interp, n, w)
            return
        if kind == "beamColumnJoint":
            beam_column_joint(s, interp, n, w)
            return
        if kind in [
            "shell",
            "ShellMITC4",
            "shellMITC4",
            "ShellDKGT",
            "ShellDKGQ",
            "ShellNLDKGQ",
            "ShellNLDKGT",
            "ShellMITC9",
            "ASDShellT3",
            "ASDShellQ4",
        ]:
            shell(s, interp, n, w, kind)
            return
        if kind in [
            "flatSliderBearing",
            "singleFPBearing",
            "RJWatsonEqsBearing",
            "elastomericBearingPlasticity",
            "elastomericBearingBoucWen",
        ]:
            bearing(s, interp, n, w, kind)
            return
        if kind in ["TripleFrictionPendulum", "MultiFP2d", "MultiFPB2d"]:
            pendulum(s, interp, n, w, kind)
            return
        if kind in ["HDR", "LeadRubberX", "ElastomericX"]:
            rubber_bearing(s, interp, n, w, kind)
            return
        if kind in ["MVLEM", "SFI_MVLEM", "MVLEM_3D", "SFI_MVLEM_3D"]:
            wall(s, interp, n, w, kind)
            return
        if kind == "BeamContact2D":
            beam_contact(s, interp, n, w)
            return
        if kind == "beamWithHinges":
            hinge_beam(s, interp, n, w)
            return
        if kind == "CatenaryCable":
            cable(s, interp, n, w)
            return
        if continuum_nodes(kind) > 0 or kind in ["quad", "stdQuad", "tri31"]:
            solid(s, interp, n, w, kind)
            return
        if kind in [
            "forceBeamColumn",
            "forceBeamColumnCBDI",
            "dispBeamColumn",
            "dispBeamColumnThermal",
            "mixedBeamColumn",
            "elasticForceBeamColumn",
        ]:
            integrated_beam(s, interp, n, w, kind)
            return
        require(kind in ["truss", "Truss", "corotTruss", "CorotTruss"], "element type " + kind)
        require(n in [6, 7], kind + " argument form")
        var tag = integer(interp, w, 2)
        var a = integer(interp, w, 3)
        var b = integer(interp, w, 4)
        var normalized = "truss" if kind in ["truss", "Truss"] else "corotTruss"
        if n == 6:
            add_section_truss(s, tag, a, b, integer(interp, w, 5), normalized)
        else:
            add_truss(s, tag, a, b, number(interp, w, 5), integer(interp, w, 6), normalized)


def elastic_beam(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    var explicit_count = 12 if s.dimension == 3 else 9
    expect(
        n >= (7 if s.dimension == 3 else 9), "elasticBeamColumn expects properties and transform"
    )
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
    var option_start = explicit_count
    if s.dimension == 3 and n < explicit_count:
        element.type = "elasticBeamColumn3d"
        element.section = integer(interp, w, 5)
        option_start = 7
    else:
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
    var transform = integer(interp, w, option_start - 1)
    expect(transform in s.transforms, "geomTransf tag " + String(transform) + " not defined")
    apply_beam_transform(s, element, transform)
    _ = beam_options(element, interp, n, w, option_start, False)
    if option_start == explicit_count:
        element.section = add_beam_section(s, section^)
    append_element(s, element^)


def beam_options(
    mut element: ElementInput,
    interp: Raw,
    n: Int,
    w: Words,
    start: Int,
    cbdi: Bool,
    mixed: Bool = False,
    elastic_force: Bool = False,
) raises -> Bool:
    var i = start
    var iterations = 10
    var tolerance = 1.0e-12
    var has_density = False
    var nonlinear = False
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
        elif option in ["-cMass", "cMass"] or (elastic_force and option == "-cmass"):
            element.use_cmass = True
        elif option in ["-lMass", "lMass"]:
            element.use_cmass = False
        elif option == "-iter":
            expect(i + 2 < n, "beam element -iter expects max_iters tol")
            iterations = integer(interp, w, i + 1)
            tolerance = number(interp, w, i + 2)
            i += 2
        elif mixed and option == "-geomNonlinear":
            nonlinear = True
        elif mixed and option == "-doRayleigh":
            expect(i + 1 < n, "mixedBeamColumn -doRayleigh expects an integer")
            i += 1
            element.do_rayleigh = integer(interp, w, i) == 1
        else:
            require(False, "beam element option " + option)
        i += 1
    if cbdi:
        expect(iterations > 0 and tolerance > 0.0, "invalid CBDI iteration limit or tolerance")
        element.cbdi = CbdiSettings(iterations, tolerance)
    return nonlinear


def validate_beam_rule(rule: String, count: Int) raises:
    var minimum = 1 if rule in ["Legendre", "Radau"] else 3 if rule == "CompositeSimpson" else 2
    require(count >= minimum, rule + " integration point count")
    require(rule != "NewtonCotes" or count <= 10, "NewtonCotes integration point count")
    require(
        rule != "CompositeSimpson" or count % 2 == 1, "CompositeSimpson integration point count"
    )


def define_beam_integration(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    expect(n >= 2, "beamIntegration expects a rule")
    var rule = word(w, 1)
    if rule == "NewtoCotes":
        rule = "NewtonCotes"
    expect(n >= 3, "beamIntegration expects a tag")
    var tag = integer(interp, w, 2)
    expect(tag not in s.elements_state.beam_integrations, "duplicate beamIntegration tag")
    if rule in [
        "HingeRadau",
        "HingeRadauTwo",
        "HingeMidpoint",
        "HingeEndpoint",
        "ConcentratedCurvature",
        "ConcentratedPlasticity",
    ]:
        define_hinge_integration(s, interp, n, w, rule^, tag)
        return
    if rule in ["FixedLocation", "LowOrder"]:
        define_moment_integration(s, interp, n, w, tag, rule == "FixedLocation")
        return
    if rule == "UserHinge":
        define_user_hinge(s, interp, n, w, tag)
        return
    var custom = rule in ["UserDefined", "MidDistance"]
    require(
        custom
        or rule
        in ["Lobatto", "Legendre", "Radau", "Trapezoidal", "NewtonCotes", "CompositeSimpson"],
        "beamIntegration rule " + rule,
    )
    expect(n >= 5, "beamIntegration expects a tag and section data")
    var points: List[Int] = []
    var quadrature = BeamPointQuadrature()
    if custom:
        var count = integer(interp, w, 3)
        require(1 <= count <= 20, rule + " integration point count")
        var end = 4 + count
        var expected = end + count * (2 if rule == "UserDefined" else 1)
        require(n == expected, rule + " integration data form")
        points = integers(interp, w, 4, end)
        quadrature.count = count
        for i in range(count):
            quadrature.locations[i] = number(interp, w, end + i)
        if rule == "UserDefined":
            for i in range(count):
                quadrature.weights[i] = number(interp, w, end + count + i)
        else:
            var previous = 0.0
            for i in range(count - 1):
                var boundary = 0.5 * (quadrature.locations[i] + quadrature.locations[i + 1])
                quadrature.weights[i] = boundary - previous
                previous = boundary
            quadrature.weights[count - 1] = 1.0 - previous
        rule = "Custom"
    elif n == 5:
        var section = integer(interp, w, 3)
        var count = integer(interp, w, 4)
        validate_beam_rule(rule, count)
        require(count <= 20, "beamIntegration point count")
        points.resize(count, section)
    else:
        var count = integer(interp, w, 3)
        validate_beam_rule(rule, count)
        expect(n - 4 == count, "beamIntegration section tags do not match the point count")
        require(count <= 20, "beamIntegration point count")
        points = integers(interp, w, 4, n)
    s.elements_state.beam_integrations[tag] = (rule^, points^, quadrature)


def integrated_beam(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    require(s.dimension in [2, 3], kind + " model dimension")
    expect(n >= 7, kind + " expects an integration specification")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.node_1 = integer(interp, w, 3)
    element.node_2 = integer(interp, w, 4)
    element.node_count = 2
    expect(element.node_1 in s.nodes and element.node_2 in s.nodes, kind + " node not found")
    var mixed = kind == "mixedBeamColumn"
    var elastic_force = kind == "elasticForceBeamColumn"
    var force = mixed or elastic_force or kind in ["forceBeamColumn", "forceBeamColumnCBDI"]
    element.type = ("forceBeamColumn" if force else "dispBeamColumn") + String(s.dimension) + "d"
    element.do_rayleigh = force
    element.thermal_beam = kind == "dispBeamColumnThermal"
    require(not element.thermal_beam or s.dimension == 2, kind + " model dimension")
    var rules = ["Lobatto", "Legendre", "Radau", "Trapezoidal", "NewtonCotes", "CompositeSimpson"]
    var specification = list_items(interp, w, 6)
    var transform: Int
    var options: Int
    var integration_tag: Optional[Int] = None
    if specification[0] == 1 and (n == 7 or word(w, 7).startswith("-")):
        try:
            integration_tag = Int(word(w, 6))
        except:
            pass
    var sections: List[Int] = []
    var quadrature = BeamPointQuadrature()
    if integration_tag and integration_tag.value() in s.elements_state.beam_integrations:
        ref definition = s.elements_state.beam_integrations[integration_tag.value()]
        element.integration = definition[0]
        sections = definition[1].copy()
        quadrature = definition[2]
        if integration_tag.value() in s.elements_state.hinge_integrations:
            quadrature = hinge_quadrature(
                s, element, s.elements_state.hinge_integrations[integration_tag.value()]
            )
        element.section = sections[0]
        element.num_int_pts = len(sections)
        if not (mixed or elastic_force):
            require(quadrature.count == 0, kind + " custom integration")
            for section in sections:
                require(section == element.section, kind + " nonuniform sections")
        transform = integer(interp, w, 5)
        options = 7
    elif specification[0] == 3:
        transform = integer(interp, w, 5)
        element.integration = word(specification[1], 0)
        element.section = integer(interp, specification[1], 1)
        element.num_int_pts = integer(interp, specification[1], 2)
        options = 7
    elif n >= 9 and word(w, 6) in rules:
        transform = integer(interp, w, 5)
        element.integration = word(w, 6)
        element.section = integer(interp, w, 7)
        element.num_int_pts = integer(interp, w, 8)
        options = 9
    else:
        require(n >= 8, kind + " integration tag reference")
        element.integration = "Lobatto" if force else "Legendre"
        element.num_int_pts = integer(interp, w, 5)
        require(specification[0] == 1, kind + " nonuniform sections")
        element.section = integer(interp, w, 6)
        transform = integer(interp, w, 7)
        options = 8
    require(not mixed or len(sections) > 0, "mixedBeamColumn requires a beamIntegration tag")
    require(not mixed or element.num_int_pts <= 10, "mixedBeamColumn integration point count")
    if not quadrature.count:
        require(element.integration in rules, kind + " integration " + element.integration)
        validate_beam_rule(element.integration, element.num_int_pts)
    expect(transform in s.transforms, "geomTransf tag " + String(transform) + " not defined")
    apply_beam_transform(s, element, transform)
    var nonlinear = beam_options(
        element,
        interp,
        n,
        w,
        options,
        kind == "forceBeamColumnCBDI" and s.dimension == 2,
        mixed,
        elastic_force,
    )
    if mixed or elastic_force:
        if len(sections) == 0:
            require(1 <= element.num_int_pts <= 20, kind + " integration point count")
            sections.resize(element.num_int_pts, element.section)
        element.section = add_integrated_beam_section(s, sections, mixed, nonlinear, quadrature)
        element.use_cmass = False
    append_element(s, element^)


def plane_formulation(kind: String) raises -> String:
    if kind in ["PlaneStress", "PlaneStress2D"]:
        return "PlaneStress"
    if kind in ["PlaneStrain", "PlaneStrain2D"]:
        return "PlaneStrain"
    require(False, "quad formulation " + kind)
    return ""


def solid(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    var count = continuum_nodes(kind)
    if count > 0:
        var dim = continuum_dimension(kind)
        require(s.dimension == dim and s.dofs == dim, kind + " model dimension or DOFs")
    else:
        count = 3 if kind == "tri31" else 4
    var start = 3 + count
    expect(n > start, kind + " expects connectivity and material properties")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = "fourNodeQuad" if kind in ["quad", "stdQuad"] else kind
    set_element_nodes(s, element, integers(interp, w, 3, start))
    solid_properties(element, interp, n, w, kind, start)
    append_element(s, element^)


def solid_properties(
    mut element: ElementInput, interp: Raw, n: Int, w: Words, kind: String, start: Int
) raises:
    var options = n - start
    if kind in ["stdBrick", "bbarBrick", "SSPbrick"]:
        require(options in [1, 4], kind + " body force form")
        element.material = integer(interp, w, start)
        if options > 1:
            element.quad_body_x = number(interp, w, start + 1)
            element.quad_body_y = number(interp, w, start + 2)
            element.continuum_body_z = number(interp, w, start + 3)
    elif kind in ["FourNodeTetrahedron", "TenNodeTetrahedron"]:
        require(options in [1, 2, 3, 4], kind + " material or load form")
        element.material = integer(interp, w, start)
        element.quad_body_x = optional_number(interp, w, n, start + 1, 0.0)
        element.quad_body_y = optional_number(interp, w, n, start + 2, 0.0)
        element.continuum_body_z = optional_number(interp, w, n, start + 3, 0.0)
    elif kind == "bbarQuad":
        require(options in [1, 2], kind + " thickness/material form")
        element.material = integer(interp, w, n - 1)
        element.thickness = number(interp, w, start) if options == 2 else 1.0
        element.formulation = "PlaneStrain"
    elif kind == "SSPquad":
        require(options in [3, 5], kind + " material/formulation/thickness form")
        element.material = integer(interp, w, start)
        element.formulation = plane_formulation(word(w, start + 1))
        element.thickness = number(interp, w, start + 2)
        if options == 5:
            element.quad_body_x = number(interp, w, start + 3)
            element.quad_body_y = number(interp, w, start + 4)
    else:
        require(
            options == 3 or (options == 7 and kind not in ["tri31", "enhancedQuad"]),
            kind + " material or load form",
        )
        element.thickness = number(interp, w, start)
        element.formulation = plane_formulation(word(w, start + 1))
        element.material = integer(interp, w, start + 2)
        if options == 7:
            element.quad_pressure = number(interp, w, start + 3)
            element.rho = number(interp, w, start + 4)
            element.quad_density = element.rho
            element.quad_body_x = number(interp, w, start + 5)
            element.quad_body_y = number(interp, w, start + 6)


def read_orientation(mut element: ElementInput, values: List[Float64], use_x: Bool):
    if use_x:
        element.has_orient_x = True
        element.orient_x_1 = values[0]
        element.orient_x_2 = values[1]
        element.orient_x_3 = values[2]
    if len(values) == 6 or not use_x:
        var start = len(values) - 3
        element.has_orient_y = True
        element.orient_y_1 = values[start]
        element.orient_y_2 = values[start + 1]
        element.orient_y_3 = values[start + 2]


def link(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    expect(n >= 6, kind + " expects tag, nodes and properties")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = kind
    set_element_nodes(s, element, integers(interp, w, 3, 5))
    if kind == "zeroLengthSection":
        element.section = integer(interp, w, 5)
        var i = 6
        while i < n:
            var option = word(w, i)
            i += 1
            if option == "-orient":
                require(i + 6 <= n, "zeroLengthSection six-component orientation")
                read_orientation(element, doubles(interp, w, i, i + 6), True)
                i += 6
            elif option == "-doRayleigh" and i < n:
                element.do_rayleigh = integer(interp, w, i) != 0
                i += 1
    elif kind == "CoupledZeroLength":
        expect(n in [8, 9], kind + " expects directions and material")
        element.dir_count = 2
        element.dir_1 = integer(interp, w, 5)
        element.dir_2 = integer(interp, w, 6)
        element.material_count = 1
        element.material_1 = integer(interp, w, 7)
        element.do_rayleigh = n == 9 and integer(interp, w, 8) == 1
    else:
        expect(word(w, 5) == "-mat", kind + " expects -mat")
        var split = 6
        while split < n and word(w, split) not in ["-dir", "-dof"]:
            split += 1
        var count = split - 6
        expect(
            split < n and count > 0 and split + count < n,
            kind + " requires one direction per material",
        )
        require(count <= 6, kind + " more than six materials")
        element.material_count = count
        element.dir_count = count
        var mats = integers(interp, w, 6, split)
        var dirs = integers(interp, w, split + 1, split + 1 + count)
        if count >= 1:
            element.material_1 = mats[0]
            element.dir_1 = dirs[0]
        if count >= 2:
            element.material_2 = mats[1]
            element.dir_2 = dirs[1]
        if count >= 3:
            element.material_3 = mats[2]
            element.dir_3 = dirs[2]
        if count >= 4:
            element.material_4 = mats[3]
            element.dir_4 = dirs[3]
        if count >= 5:
            element.material_5 = mats[4]
            element.dir_5 = dirs[4]
        if count >= 6:
            element.material_6 = mats[5]
            element.dir_6 = dirs[5]
        var i = split + 1 + count
        while i < n:
            var option = word(w, i)
            i += 1
            if option == "-doRayleigh":
                element.do_rayleigh = True
                if kind == "zeroLength" and i < n:
                    element.do_rayleigh = integer(interp, w, i) != 0
                    i += 1
            elif option == "-orient":
                var values: List[Float64] = []
                while i < n and len(values) < 6:
                    try:
                        values.append(number(interp, w, i))
                    except:
                        break
                    i += 1
                if kind == "zeroLength" and s.dimension == 2:
                    expect(len(values) in [3, 6], "invalid zeroLength orientation")
                    element.has_orient_x = True
                    element.orient_x_1 = values[0]
                    element.orient_x_2 = values[1]
                    element.orient_x_3 = values[2]
                    element.has_orient_y = True
                    element.orient_y_1 = -values[1]
                    element.orient_y_2 = values[0]
                    element.orient_y_3 = 0.0
                else:
                    expect(
                        len(values) == 6 or (kind == "twoNodeLink" and len(values) == 3),
                        kind + " invalid orientation",
                    )
                    read_orientation(element, values, len(values) == 6 or s.dimension <= 2)
            elif kind == "zeroLength" and option == "-damp":
                expect(i < n, "zeroLength -damp requires a tag")
                element.damping_tag = integer(interp, w, i)
                i += 1
            elif kind == "zeroLength" and option == "-dampMats":
                expect(i + count <= n, "zeroLength requires one damping material per material")
                var damping = integers(interp, w, i, i + count)
                element.damp_material_count = count
                if count >= 1:
                    element.damp_material_1 = damping[0]
                if count >= 2:
                    element.damp_material_2 = damping[1]
                if count >= 3:
                    element.damp_material_3 = damping[2]
                if count >= 4:
                    element.damp_material_4 = damping[3]
                if count >= 5:
                    element.damp_material_5 = damping[4]
                if count >= 6:
                    element.damp_material_6 = damping[5]
                i += count
            elif kind == "twoNodeLink" and option == "-pDelta":
                var length = 2 if s.dimension == 2 else 4
                expect(i + length <= n, "twoNodeLink -pDelta requires ratios")
                element.has_pdelta = True
                element.pdelta_1 = number(interp, w, i) if length == 4 else 0.0
                element.pdelta_2 = number(interp, w, i + 1) if length == 4 else 0.0
                element.pdelta_3 = number(interp, w, i + length - 2)
                element.pdelta_4 = number(interp, w, i + length - 1)
                i += length
            elif kind == "twoNodeLink" and option == "-shearDist":
                var length = 1 if s.dimension == 2 else 2
                expect(i + length <= n, "twoNodeLink -shearDist requires ratios")
                element.has_shear_dist = True
                element.shear_dist_1 = number(interp, w, i)
                if length == 2:
                    element.shear_dist_2 = number(interp, w, i + 1)
                i += length
            elif kind == "twoNodeLink" and option == "-mass":
                expect(i < n, "twoNodeLink -mass requires a value")
                element.element_mass = number(interp, w, i)
                i += 1
            else:
                require(False, kind + " option " + option)
    append_element(s, element^)


def cable(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    expect(n == 15, "CatenaryCable expects tag, nodes and cable properties")
    var element = ElementInput()
    element.type = "CatenaryCable"
    element.id = integer(interp, w, 2)
    set_element_nodes(s, element, integers(interp, w, 3, 5))
    var values = doubles(interp, w, 5, 13)
    element.cable = CatenaryCable(
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        integer(interp, w, 13),
        integer(interp, w, 14),
    )
    element.rho = values[6]
    append_element(s, element^)


def embedded_node(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    expect(n >= 7, "ASDEmbeddedNodeElement expects a constrained and three retained nodes")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = "ASDEmbeddedNodeElement"
    var nodes = integers(interp, w, 3, 7)
    var explicit_pressure_penalty = False
    var i = 7
    while i < n:
        var option = word(w, i)
        if option == "-rot":
            element.embedded_rotations = True
        elif option == "-p":
            element.embedded_pressure = True
        elif option in ["-K", "-KP"]:
            expect(i + 1 < n, "ASDEmbeddedNodeElement missing " + option + " value")
            i += 1
            var penalty = number(interp, w, i)
            if option == "-K":
                element.embedded_penalty = penalty
            else:
                explicit_pressure_penalty = True
                element.embedded_pressure_penalty = penalty
        elif i == 7:
            try:
                nodes.append(Int(option))
            except:
                pass
        i += 1
    expect(
        not (element.embedded_rotations and element.embedded_pressure),
        "ASDEmbeddedNodeElement cannot combine -rot and -p",
    )
    if not explicit_pressure_penalty:
        element.embedded_pressure_penalty = element.embedded_penalty
    set_element_nodes(s, element, nodes)
    if len(nodes) == 5:
        element.solid_extra_nodes = None
        element.extra_nodes[0] = nodes[4]
    append_element(s, element^)


def nd_link(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    expect(n >= 6, "zeroLengthND expects two nodes and an nD material")
    require(n in [6, 7, 13, 14], "zeroLengthND argument form")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = "zeroLengthND"
    set_element_nodes(s, element, integers(interp, w, 3, 5))
    element.material = integer(interp, w, 5)
    var start = 6
    if n in [7, 14]:
        var material = integer(interp, w, start)
        if material in s.materials_state.material_tags:
            element.material_1 = material
            element.material_count = 1 if material >= 0 else 0
        start += 1
    if start < n:
        require(word(w, start) == "-orient", "zeroLengthND orientation option")
        read_orientation(element, doubles(interp, w, start + 1, n), True)
    append_element(s, element^)


def beam_column_joint(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    expect(n >= 20, "beamColumnJoint expects four nodes and 13 material tags")
    require(n in [20, 22], "beamColumnJoint height and width factor form")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = "beamColumnJoint"
    set_element_nodes(s, element, integers(interp, w, 3, 7))
    element.joint_materials = integers(interp, w, 7, 20)
    if n == 22:
        element.joint_height_factor = number(interp, w, 20)
        element.joint_width_factor = number(interp, w, 21)
    append_element(s, element^)


def asd_contact(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    expect(n >= 8, "zeroLengthContactASDimplex expects two nodes, Kn, Kt and mu")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = "zeroLengthContactASDimplex"
    set_element_nodes(s, element, integers(interp, w, 3, 5))
    element.contact_normal_stiffness = number(interp, w, 5)
    element.contact_tangential_stiffness = number(interp, w, 6)
    element.contact_friction_ratio = number(interp, w, 7)
    element.contact_normal_x = 1.0
    var i = 8
    while i < n:
        var option = word(w, i)
        i += 1
        if option == "-orient":
            expect(i + 3 <= n, "zeroLengthContactASDimplex requires three orientation components")
            element.contact_normal_x = number(interp, w, i)
            element.contact_normal_y = number(interp, w, i + 1)
            element.contact_normal_z = number(interp, w, i + 2)
            i += 3
        elif option == "-intType":
            expect(i < n, "zeroLengthContactASDimplex missing integration type")
            element.contact_implex = integer(interp, w, i) == 1
            i += 1
    append_element(s, element^)


def ssp_quad_up(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    expect(n >= 15, "SSPquadUP expects four nodes, a material and seven fluid parameters")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = "SSPquadUP"
    set_element_nodes(s, element, integers(interp, w, 3, 7))
    element.material = integer(interp, w, 7)
    element.thickness = number(interp, w, 8)
    element.up_bulk = number(interp, w, 9)
    element.quad_density = number(interp, w, 10)
    element.up_perm_x = number(interp, w, 11)
    element.up_perm_y = number(interp, w, 12)
    element.up_void_ratio = number(interp, w, 13)
    element.up_stabilization = number(interp, w, 14)
    if n in [17, 21]:
        element.quad_body_x = number(interp, w, 15)
        element.quad_body_y = number(interp, w, 16)
    if n == 21:
        element.up_side_pressure[0] = number(interp, w, 18)
        element.up_side_pressure[1] = number(interp, w, 20)
        element.up_side_pressure[2] = number(interp, w, 17)
        element.up_side_pressure[3] = number(interp, w, 19)
    append_element(s, element^)


def soil(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    var brick = kind == "SSPbrickUP"
    var count = 8 if brick else 9 if kind == "9_4_QuadUP" else 4
    var start = 3 + count
    var required = start + (8 if brick else 6)
    if brick:
        require(n in [required, required + 3], kind + " body acceleration form")
    else:
        require(
            required <= n <= required + (3 if count == 4 else 2), kind + " fluid parameter form"
        )
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = kind
    var connectivity = integers(interp, w, 3, start)
    set_element_nodes(s, element, connectivity)
    element.solid_extra_nodes = None
    for i in range(4, count):
        element.extra_nodes[i - 4] = connectivity[i]
    if not brick:
        element.thickness = number(interp, w, start)
        start += 1
    element.material = integer(interp, w, start)
    element.up_bulk = number(interp, w, start + 1)
    element.quad_density = number(interp, w, start + 2)
    element.up_perm_x = number(interp, w, start + 3)
    element.up_perm_y = number(interp, w, start + 4)
    if brick:
        element.up_perm_z = number(interp, w, start + 5)
        element.up_void_ratio = number(interp, w, start + 6)
        element.up_stabilization = number(interp, w, start + 7)
    if n > required:
        element.quad_body_x = number(interp, w, required)
    if n > required + 1:
        element.quad_body_y = number(interp, w, required + 1)
    if n > required + 2:
        if brick:
            element.up_body_z = number(interp, w, required + 2)
        else:
            element.quad_pressure = number(interp, w, required + 2)
    append_element(s, element^)


def shell(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    require(s.dimension == 3 and s.dofs == 6, kind + " model dimension or DOFs")
    var triangle = kind == "ASDShellT3"
    var quadrilateral = kind == "ASDShellQ4"
    var count = 3 if kind in ["ShellDKGT", "ShellNLDKGT", "ASDShellT3"] else 4
    if kind == "ShellMITC9":
        count = 9
    var start = 3 + count
    expect(n > start, kind + " expects nodes and a section")
    require(n == start + 1 or triangle or quadrilateral, kind + " section or option form")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = "shell" if kind in ["ShellMITC4", "shellMITC4"] else kind
    var nodes = integers(interp, w, 3, start)
    set_element_nodes(s, element, nodes)
    if count == 9:
        element.solid_extra_nodes = None
        for index in range(4, count):
            element.extra_nodes[index - 4] = nodes[index]
    element.section = integer(interp, w, start)
    var i = start + 1
    while i < n:
        var option = word(w, i)
        if option in ["-corotational", "-Corotational"]:
            element.geom_transf = "Corotational"
        elif quadrilateral and option == "-noeas":
            element.shell_eas = False
        elif quadrilateral and option == "-drillingStab":
            expect(i + 1 < n, "ASDShellQ4 -drillingStab expects a factor")
            i += 1
            element.shell_drilling_stab = min(1.0, max(0.0, number(interp, w, i)))
        elif triangle and option == "-reducedIntegration":
            element.shell_reduced = True
        elif triangle and option == "-drillingNL":
            element.shell_nonlinear_drilling = True
        elif triangle and option == "-damp":
            require(i + 1 < n, "ASDShellT3 -damp without a tag")
            i += 1
            element.damping_tag = integer(interp, w, i)
            expect(has_damping(s, element.damping_tag), "ASDShellT3 damping tag not found")
        elif triangle and option == "-local":
            expect(i + 3 < n, "ASDShellT3 -local expects three components")
            for component in range(3):
                element.shell_local_x[component] = number(interp, w, i + 1 + component)
            i += 3
        else:
            require(False, kind + " option " + option)
        i += 1
    append_element(s, element^)


def bearing(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    var planar = s.dimension == 2 and s.dofs == 3
    require(planar or (s.dimension == 3 and s.dofs == 6), kind + " model dimension or DOFs")
    var sliding = kind in ["flatSliderBearing", "singleFPBearing", "RJWatsonEqsBearing"]
    var single = kind == "singleFPBearing"
    var watson = kind == "RJWatsonEqsBearing"
    var bouc_wen = kind == "elastomericBearingBoucWen"
    var flags: List[String] = ["-P"]
    if watson:
        flags.append("-Vy")
        if not planar:
            flags.append("-Vz")
    if not planar:
        flags.append("-T")
        flags.append("-My")
    flags.append("-Mz")
    var start = 5 + (3 if single else 2 if sliding else 8 if bouc_wen else 5)
    expect(n >= start + 2 * len(flags), kind + " expects bearing properties and materials")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = kind
    set_element_nodes(s, element, integers(interp, w, 3, 5))
    element.bearing.iterations = 25
    element.bearing.tolerance = 1.0e-12
    if sliding:
        element.friction = use_friction_model(s, integer(interp, w, 5))
        element.shear_dist_1 = 0.0
        element.bearing.uplift_factor = 1.0e-6 if single else 1.0e-12
        element.bearing.stiffness = number(interp, w, start - 1)
        if single:
            element.bearing.radius = number(interp, w, 6)
    else:
        element.bearing.stiffness = number(interp, w, 5)
        element.bearing.yield_force = number(interp, w, 6)
        element.bearing.alpha1 = number(interp, w, 7)
        element.bearing.alpha2 = number(interp, w, 8)
        element.bearing.exponent = number(interp, w, 9)
        if bouc_wen:
            element.bearing.eta = number(interp, w, 10)
            element.bearing.beta = number(interp, w, 11)
            element.bearing.gamma = number(interp, w, 12)
    var materials: List[Int] = []
    for j in range(len(flags)):
        var index = start + 2 * j
        expect(word(w, index) == flags[j], kind + " requires " + flags[j] + " in material order")
        var material = integer(interp, w, index + 1)
        expect(material in s.materials_state.material_tags, kind + " material not found")
        materials.append(material)
    element.material_count = len(materials)
    element.material_1 = materials[0]
    element.material_2 = materials[1]
    if len(materials) > 2:
        element.material_3 = materials[2]
    if len(materials) > 3:
        element.material_4 = materials[3]
    if len(materials) > 4:
        element.material_5 = materials[4]
        element.material_6 = materials[5]
    var seen = Set[String]()
    var i = start + 2 * len(flags)
    while i < n:
        var option = word(w, i)
        expect(option not in seen, kind + " duplicate option " + option)
        seen.add(option)
        i += 1
        if option == "-orient":
            var values: List[Float64] = []
            while i < n and len(values) < 6:
                try:
                    values.append(number(interp, w, i))
                except:
                    break
                i += 1
            expect(
                len(values) == 6 or (not planar and len(values) == 3), kind + " invalid orientation"
            )
            read_orientation(element, values, len(values) == 6)
        elif option == "-doRayleigh":
            element.do_rayleigh = True
        elif option == "-inclVertDisp" and single:
            element.bearing.include_vertical = True
        elif option == "-iter" and (sliding or bouc_wen):
            expect(i + 1 < n, kind + " -iter expects maxIter and tol")
            element.bearing.iterations = integer(interp, w, i)
            element.bearing.tolerance = number(interp, w, i + 1)
            i += 2
        elif (
            option == "-mass"
            or option == "-shearDist"
            or (option == "-kFactUplift" and (single or watson))
        ):
            require(
                not (option == "-shearDist" and single and planar),
                "2D singleFPBearing option -shearDist",
            )
            expect(i < n, kind + " " + option + " expects a value")
            var value = number(interp, w, i)
            if option == "-mass":
                element.element_mass = value
            elif option == "-shearDist":
                element.has_shear_dist = True
                element.shear_dist_1 = value
            else:
                element.bearing.uplift_factor = value
            i += 1
        else:
            require(False, kind + " option " + option)
    append_element(s, element^)


def pendulum_geometry(values: List[Float64], start: Int) -> MultiFPGeometry:
    var geometry = MultiFPGeometry(fill=0)
    for i in range(3):
        geometry[i] = values[start + i]
    return geometry^


def pendulum(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    expect(n >= 6, kind + " expects tag, nodes and parameters")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    set_element_nodes(s, element, integers(interp, w, 3, 5))
    if kind == "TripleFrictionPendulum":
        require(s.dimension == 3 and s.dofs == 6, kind + " model dimension or DOFs")
        expect(
            n == 23, kind + " expects three friction models, four materials and eleven parameters"
        )
        element.type = kind
        for i in range(3):
            element.pendulum_friction.append(use_friction_model(s, integer(interp, w, 5 + i)))
            element.triple_pendulum.lengths[i] = number(interp, w, 12 + i)
            element.triple_pendulum.limits[i] = number(interp, w, 15 + i)
        var mats = integers(interp, w, 8, 12)
        for tag in mats:
            expect(tag in s.materials_state.material_tags, kind + " material not found")
        element.material_count = 4
        element.material_1 = mats[0]
        element.material_2 = mats[1]
        element.material_3 = mats[2]
        element.material_4 = mats[3]
        element.triple_pendulum.weight = number(interp, w, 18)
        element.triple_pendulum.yield_displacement = number(interp, w, 19)
        element.triple_pendulum.tension_stiffness = number(interp, w, 20)
        element.triple_pendulum.minimum_vertical_force = number(interp, w, 21)
        element.triple_pendulum.tolerance = number(interp, w, 22)
    else:
        require(s.dimension == 2 and s.dofs in [2, 3], kind + " model dimension or DOFs")
        element.type = "MultiFP2d"
        element.do_rayleigh = True
        if n == 9 and word(w, 5) == "-material":
            element.material_count = 2
            element.material_1 = integer(interp, w, 6)
            element.material_2 = integer(interp, w, 7)
            expect(
                element.material_1 in s.materials_state.material_tags
                and element.material_2 in s.materials_state.material_tags,
                kind + " material not found",
            )
            element.multi_fp.append(MultiFP2dParameters(number(interp, w, 8)))
        elif n == 23 and word(w, 5) == "-triple":
            var values = doubles(interp, w, 6, n)
            element.multi_fp.append(
                MultiFP2dParameters(
                    pendulum_geometry(values, 0),
                    pendulum_geometry(values, 3),
                    pendulum_geometry(values, 6),
                    pendulum_geometry(values, 9),
                    pendulum_geometry(values, 12),
                    values[15],
                    values[16],
                )
            )
        else:
            require(False, kind + " material or triple form")
    append_element(s, element^)


def rubber_bearing(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    require(s.dimension == 3 and s.dofs == 6, kind + " model dimension or DOFs")
    var p = RubberBearingParameters()
    p.hdr = kind == "HDR"
    p.lead_core = kind == "LeadRubberX"
    var required = 22 if p.hdr else 14
    var orientation = required + 6
    var maximum = orientation + (6 if p.hdr else 16 if p.lead_core else 11)
    require(
        n == required or orientation <= n <= maximum, kind + " orientation or positional options"
    )
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = kind
    set_element_nodes(s, element, integers(interp, w, 3, 5))
    var geometry = 5 if p.hdr else 7
    p.shear_modulus = number(interp, w, geometry)
    p.bulk_modulus = number(interp, w, geometry + 1)
    p.inner_diameter = number(interp, w, geometry + 2)
    p.outer_diameter = number(interp, w, geometry + 3)
    p.shim_thickness = number(interp, w, geometry + 4)
    p.rubber_thickness = number(interp, w, geometry + 5)
    p.layers = number(interp, w, geometry + 6)
    if p.hdr:
        p.layers = Float64(Int(p.layers))
        p.cavitation = True
        p.buckling = True
        p.axial_variation = True
        for i in range(10):
            p.hdr_coefficients[i] = number(interp, w, geometry + 7 + i)
    else:
        p.yield_force = number(interp, w, 5)
        p.post_yield_ratio = number(interp, w, 6)
    if n >= orientation:
        read_orientation(element, doubles(interp, w, required, orientation), True)
        p.cavitation_parameter = optional_number(interp, w, n, orientation, p.cavitation_parameter)
        p.damage_index = optional_number(interp, w, n, orientation + 1, p.damage_index)
        p.strength_degradation = optional_number(
            interp, w, n, orientation + 2, p.strength_degradation
        )
        if n > orientation + 3:
            element.has_shear_dist = True
            element.shear_dist_1 = number(interp, w, orientation + 3)
        element.element_mass = optional_number(interp, w, n, orientation + 4, 0.0)
        if p.hdr:
            p.cover = optional_number(interp, w, n, orientation + 5, p.cover)
        else:
            p.damping = optional_number(interp, w, n, orientation + 5, p.damping)
            p.cover = optional_number(interp, w, n, orientation + 6, p.cover)
            var tags = orientation + 7
            if p.lead_core:
                p.lead_density = optional_number(interp, w, n, tags, p.lead_density)
                p.lead_specific_heat = optional_number(interp, w, n, tags + 1, p.lead_specific_heat)
                p.steel_conductivity = optional_number(interp, w, n, tags + 2, p.steel_conductivity)
                p.steel_diffusivity = optional_number(interp, w, n, tags + 3, p.steel_diffusivity)
                tags += 4
                p.heating = optional_integer(interp, w, n, tags + 4, 0) == 1
            p.cavitation = optional_integer(interp, w, n, tags, 0) == 1
            p.buckling = optional_integer(interp, w, n, tags + 1, 0) == 1
            p.shear_variation = optional_integer(interp, w, n, tags + 2, 0) == 1
            p.axial_variation = optional_integer(interp, w, n, tags + 3, 0) == 1
    element.rubber_bearing.append(p^)
    append_element(s, element^)


def beam_contact(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    expect(n in [11, 12], "BeamContact2D expects four nodes, material, width and tolerances")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = "BeamContact2D"
    set_element_nodes(s, element, integers(interp, w, 3, 7))
    element.material = integer(interp, w, 7)
    element.thickness = number(interp, w, 8)
    element.contact_gap_tol = number(interp, w, 9)
    element.contact_force_tol = number(interp, w, 10)
    element.contact_initial = optional_integer(interp, w, n, 11, 0) == 0
    append_element(s, element^)


def wall(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    var spatial = kind in ["MVLEM_3D", "SFI_MVLEM_3D"]
    var sfi = kind in ["SFI_MVLEM", "SFI_MVLEM_3D"]
    var start = 8 if spatial or not sfi else 7
    expect(n >= start, kind + " expects tag, nodes, panel count and geometry options")
    var count = integer(interp, w, start - (1 if spatial else 2))
    expect(count > 0 and (not sfi or count <= 999), kind + " invalid panel count")
    var options: List[String] = ["-width", "-thick"]
    if sfi:
        options.append("-mat")
    else:
        options.append("-rho")
        options.append("-matConcrete")
        options.append("-matSteel")
        options.append("-matShear")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = kind
    element.do_rayleigh = True
    if spatial:
        element.wall.c = 0.4
        element.wall3d_thickness_modifier = 0.63
        element.wall3d_poisson = 0.25
        set_element_nodes(s, element, integers(interp, w, 3, 7))
    else:
        var first = 3 if sfi else 4
        set_element_nodes(s, element, integers(interp, w, first, first + 2))
        element.wall.c = number(interp, w, start - 1)
    var offsets: Dict[String, Int] = {}
    var i = start
    while i < n:
        var flag = word(w, i)
        if spatial and flag in ["-CoR", "-ThickMod", "-Poisson", "-Density", "-Eave"]:
            require(i + 1 < n and (sfi or flag != "-Eave"), kind + " option " + flag)
            var value = number(interp, w, i + 1)
            if flag == "-CoR":
                element.wall.c = value
            elif flag == "-ThickMod":
                element.wall3d_thickness_modifier = value
            elif flag == "-Poisson":
                element.wall3d_poisson = value
            elif flag == "-Density":
                element.rho = value
            else:
                element.wall3d_modulus = value
            i += 2
            continue
        require(flag in options, kind + " option " + flag)
        expect(flag not in offsets, kind + " repeated option " + flag)
        var size = 1 if flag == "-matShear" else count
        expect(size < n - i, kind + " incomplete option " + flag)
        offsets[flag] = i + 1
        i += size + 1
    expect(len(offsets) == len(options), kind + " missing panel options")
    if not sfi:
        if not spatial:
            _ = number(interp, w, 3)
        element.material = integer(interp, w, offsets["-matShear"])
    for j in range(count):
        var width = number(interp, w, offsets["-width"] + j)
        var thickness = number(interp, w, offsets["-thick"] + j)
        var rho = number(interp, w, offsets["-rho"] + j) if not sfi else 0.0
        var concrete = integer(interp, w, offsets["-mat" if sfi else "-matConcrete"] + j)
        var steel = integer(interp, w, offsets["-matSteel"] + j) if not sfi else -1
        expect(
            width > 0 and thickness > 0 and 0.0 <= rho <= 1.0, kind + " invalid panel properties"
        )
        element.wall.fibers.append(MVLEMFiber(width, thickness, rho, concrete, steel))
    append_element(s, element^)


def hinge_beam(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    if s.dimension == 3:
        spatial_hinge_beam(s, interp, n, w)
        return
    require(s.dimension == 2 and s.dofs == 3, "beamWithHinges model dimension or DOFs")
    var transform_index = 12
    expect(
        n > transform_index, "beamWithHinges expects end sections, lengths, interior and transform"
    )
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    set_element_nodes(s, element, integers(interp, w, 3, 5))
    var section = SectionInput()
    var first = integer(interp, w, 5)
    var first_length = number(interp, w, 6)
    var last = integer(interp, w, 7)
    var last_length = number(interp, w, 8)
    section.E = number(interp, w, 9)
    section.A = number(interp, w, 10)
    var transform = integer(interp, w, transform_index)
    expect(transform in s.transforms, "beamWithHinges geomTransf not found")
    apply_beam_transform(s, element, transform)
    var iterations = 10
    var tolerance = 1.0e-10
    var has_density = False
    var i = transform_index + 1
    while i < n:
        var option = word(w, i)
        if option == "-mass":
            expect(i + 1 < n, "beamWithHinges -mass expects a density")
            i += 1
            element.rho = number(interp, w, i)
            has_density = True
        elif not has_density and option != "" and not option.startswith("-"):
            element.rho = number(interp, w, i)
            has_density = True
        elif option == "-iter":
            expect(i + 2 < n, "beamWithHinges -iter expects max_iters tol")
            iterations = integer(interp, w, i + 1)
            tolerance = number(interp, w, i + 2)
            i += 2
        else:
            require(False, "beamWithHinges option " + option)
        i += 1
    section.type = "HingeRadauSection2d"
    section.I = number(interp, w, 11)
    section.hinge_radau.section_i = first
    section.hinge_radau.section_j = last
    section.hinge_radau.length_i = first_length
    section.hinge_radau.length_j = last_length
    section.hinge_radau.max_iters = iterations
    section.hinge_radau.tolerance = tolerance
    element.type = "forceBeamColumn2d"
    element.do_rayleigh = True
    element.integration = "HingeRadau"
    element.num_int_pts = 6
    element.section = add_hinge_section(s, section^)
    append_element(s, element^)


def spatial_hinge_beam(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    require(s.dofs == 6 and n >= 16, "3D beamWithHinges argument form")
    var first = integer(interp, w, 5)
    var last = integer(interp, w, 7)
    require(
        number(interp, w, 6) >= 0.0 and number(interp, w, 8) >= 0.0,
        "3D beamWithHinges hinge lengths",
    )
    var e = number(interp, w, 9)
    var a = number(interp, w, 10)
    var iz = number(interp, w, 11)
    var iy = number(interp, w, 12)
    var g = number(interp, w, 13)
    var j = number(interp, w, 14)
    var found = 0
    for section in s.input.sections:
        if section.id == first or section.id == last:
            require(
                section.type == "ElasticSection3d"
                and section.E == e
                and section.G == g
                and section.A == a
                and section.Iy == iy
                and section.Iz == iz
                and section.J == j
                and section.shear_rigidity_y == 0.0
                and section.shear_rigidity_z == 0.0,
                "3D beamWithHinges requires identical elastic interior and end sections",
            )
            found += 1
    expect(found == (1 if first == last else 2), "3D beamWithHinges section not found")
    var element = ElementInput()
    var tag = integer(interp, w, 2)
    element.id = tag
    element.type = "forceBeamColumn3d"
    element.do_rayleigh = True
    element.section = first
    element.integration = "Lobatto"
    element.num_int_pts = 3
    set_element_nodes(s, element, integers(interp, w, 3, 5))
    apply_beam_transform(s, element, integer(interp, w, 15))
    require(element.geom_transf == "Linear", "3D beamWithHinges transformation")
    var i = 16
    while i < n:
        var option = word(w, i)
        if option == "-mass":
            require(i + 1 < n, "3D beamWithHinges mass option")
            element.rho = number(interp, w, i + 1)
            i += 2
        elif option == "-iter":
            require(i + 2 < n, "3D beamWithHinges iteration option")
            _ = integer(interp, w, i + 1)
            _ = number(interp, w, i + 2)
            i += 3
        else:
            require(False, "3D beamWithHinges option " + option)
    append_element(s, element^)
    s.elements_state.uniform_elastic_hinges_3d.add(tag)


def block(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, spatial: Bool) raises:
    var command = "block3D" if spatial else "block2D"
    var base = 4 if spatial else 3
    expect(n >= base + 5, command + " expects subdivisions, tags, element and coordinates")
    var nx = integer(interp, w, 1)
    var ny = integer(interp, w, 2)
    var nz = integer(interp, w, 3) if spatial else 0
    expect(
        nx > 0 and ny > 0 and (not spatial or nz > 0), command + " requires positive subdivisions"
    )
    var first_node = integer(interp, w, base)
    var first_element = integer(interp, w, base + 1)
    var kind = word(w, base + 2)
    var start = base + 3
    var end = n - 1
    var count: Int
    if spatial:
        require(s.dimension == 3 and s.dofs == 3, command + " requires a 3D solid model")
        require(
            kind in ["stdBrick", "bbarBrick", "SSPbrick"],
            command + " element type " + kind,
        )
        count = 8
    else:
        require(s.dimension in [2, 3], command + " model dimension")
        if kind in ["ASDAbsorbingBoundary2D", "ASDAbsorbingBoundary3D"]:
            absorbing_boundary(s, interp, n, w, kind)
            return
        if kind == "LysmerTriangle":
            lysmer_triangle(s, interp, n, w)
            return
        if kind.upper() in ["PML", "PMLVISCOUS", "PML2D_12", "PML2D_3", "PML2D_5"]:
            pml_element(s, interp, n, w, kind.upper())
            return
        if kind == "mixedQuad":
            kind = "bbarQuad"
        elif kind in ["shell", "Shell", "shellMITC4", "ShellMITC4"]:
            kind = "shell"
        require(
            kind
            in [
                "quad",
                "stdQuad",
                "shell",
                "bbarQuad",
                "enhancedQuad",
                "SSPquad",
                "quad8n",
                "quad9n",
                "quad3d",
            ],
            command + " element type " + kind,
        )
        count = 8 if kind == "quad8n" else 9 if kind == "quad9n" else 4
        if end - start >= 2 and word(w, end - 2) == "-numEleNodes":
            var requested = integer(interp, w, end - 1)
            require(requested in [4, count], command + " incompatible -numEleNodes")
            end -= 2
    expect(end > start, command + " missing element properties")
    var options = w
    if end - start == 1:
        var unpacked = list_items(interp, w, start)
        options = unpacked[1]
        start = 0
        end = unpacked[0]
    var element = ElementInput()
    element.type = "fourNodeQuad" if kind in ["quad", "stdQuad"] else kind
    if kind == "shell":
        require(
            s.dimension == 3 and s.dofs == 6 and end - start == 1, command + " shell section form"
        )
        element.section = integer(interp, options, start)
    else:
        if continuum_nodes(kind) > 0:
            var dimension = continuum_dimension(kind)
            require(
                s.dimension == dimension and s.dofs == dimension,
                command + " model dimension or DOFs",
            )
        solid_properties(element, interp, end, options, kind, start)
    var coordinates = list_items(interp, w, n - 1)
    var row = s.dimension + 1
    expect(coordinates[0] % row == 0, command + " incomplete coordinate row")
    var points: Dict[Int, List[Float64]] = {}
    var order: List[Int] = []
    for i in range(0, coordinates[0], row):
        var point = integer(interp, coordinates[1], i) - 1
        expect(0 <= point < (27 if spatial else 9), command + " invalid geometry node tag")
        if point not in points:
            order.append(point)
        points[point] = doubles(interp, coordinates[1], i + 1, i + row)
    add_block(s, element, points^, order, (nx, ny, nz), first_node, first_element, count)


def brick_up(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    var count = 20 if kind == "20_8_BrickUP" else 8
    var start = 3 + count
    var end = start + 6
    require(n >= end, kind + " arguments")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = kind
    var nodes = integers(interp, w, 3, start)
    set_element_nodes(s, element, nodes)
    if count == 8:
        element.solid_extra_nodes = None
        for i in range(4, count):
            element.extra_nodes[i - 4] = nodes[i]
    element.material = integer(interp, w, start)
    element.up_bulk = number(interp, w, start + 1)
    element.quad_density = number(interp, w, start + 2)
    element.up_perm_x = number(interp, w, start + 3)
    element.up_perm_y = number(interp, w, start + 4)
    element.up_perm_z = number(interp, w, start + 5)
    var body = StaticTuple[Float64, 3](fill=0.0)
    var axis = 0
    for i in range(end, n):
        if word(w, i) == "-lumped":
            require(count == 8, kind + " lumped mass")
            element.up_lumped_mass = True
        else:
            require(axis < 3, kind + " body acceleration form")
            body[axis] = number(interp, w, i)
            axis += 1
    element.quad_body_x = body[0]
    element.quad_body_y = body[1]
    element.up_body_z = body[2]
    append_element(s, element^)


def timoshenko_beam(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    var spatial = s.dimension == 3
    require(s.dimension in [2, 3] and n >= 7, "ElasticTimoshenkoBeam argument form")
    var suffix = "3d" if spatial else "2d"
    var section_type = "ElasticSection" + suffix
    var start = 5
    while start < n and word(w, start) not in ["-mass", "-cMass", "-geomNonlinear"]:
        start += 1
    var section = SectionInput()
    section.type = section_type
    if start == 7:
        var section_tag = integer(interp, w, 5)
        var found = False
        for candidate in s.input.sections:
            if candidate.id == section_tag:
                require(candidate.type == section_type, "ElasticTimoshenkoBeam section type")
                section = candidate.copy()
                found = True
                break
        expect(found, "ElasticTimoshenkoBeam section not found")
        if section.G == 0.0:
            section.G = 1.0
        if section.shear_rigidity_y == 0.0:
            section.shear_rigidity_y = section.G * section.A
        if spatial and section.shear_rigidity_z == 0.0:
            section.shear_rigidity_z = section.G * section.A
    else:
        require(start == (14 if spatial else 11), "ElasticTimoshenkoBeam property form")
        section.E = number(interp, w, 5)
        section.G = number(interp, w, 6)
        section.A = number(interp, w, 7)
        if spatial:
            section.J = number(interp, w, 8)
            section.Iy = number(interp, w, 9)
            section.Iz = number(interp, w, 10)
            section.shear_rigidity_y = section.G * number(interp, w, 11)
            section.shear_rigidity_z = section.G * number(interp, w, 12)
        else:
            section.I = number(interp, w, 8)
            section.shear_rigidity_y = section.G * number(interp, w, 9)
    var element = ElementInput()
    element.type = "elasticBeamColumn" + suffix
    element.id = integer(interp, w, 2)
    set_element_nodes(s, element, integers(interp, w, 3, 5))
    apply_beam_transform(s, element, integer(interp, w, start - 1))
    section.timoshenko = True
    while start < n:
        var option = word(w, start)
        if option == "-geomNonlinear":
            section.timoshenko_geom_nonlinear = True
        elif option == "-mass":
            expect(start + 1 < n, "ElasticTimoshenkoBeam -mass expects a value")
            start += 1
            element.rho = number(interp, w, start)
        elif option == "-cMass":
            element.use_cmass = True
        else:
            require(False, "ElasticTimoshenkoBeam option " + option)
        start += 1
    element.section = add_hinge_section(s, section^)
    append_element(s, element^)
