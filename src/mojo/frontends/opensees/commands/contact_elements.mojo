from engine_api.case_builder import CaseBuilder
from engine_api.builder.elements import append_element, apply_beam_transform, set_element_nodes
from solver.run_case.input_types import ElementInput
from frontends.tcl.arguments import Raw, Words, integer, integers, number, require, word


def contact_element(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, kind: String) raises:
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = kind
    if kind in ["zeroLengthContact2D", "zeroLengthContact3D"]:
        var planar = kind == "zeroLengthContact2D"
        require((planar and n == 11) or (not planar and n in [10, 12]), kind + " argument form")
        set_element_nodes(s, element, integers(interp, w, 3, 5))
        element.contact_normal_stiffness = number(interp, w, 5)
        element.contact_tangential_stiffness = number(interp, w, 6)
        element.contact_friction_ratio = number(interp, w, 7)
        if planar:
            require(word(w, 8) == "-normal", kind + " orientation form")
            element.contact_normal_x = number(interp, w, 9)
            element.contact_normal_y = number(interp, w, 10)
        else:
            element.contact_cohesion = number(interp, w, 8)
            element.contact_direction = integer(interp, w, 9)
            if n == 12 and element.contact_direction == 0:
                element.contact_origin_x = number(interp, w, 10)
                element.contact_origin_y = number(interp, w, 11)
    else:
        var interface = kind == "zeroLengthInterface2D"
        var start = 11 if interface else 8
        require(
            n >= start + 5
            and word(w, 3) == "-sNdNum"
            and word(w, 5) in ["-pNdNum", "-mNdNum"]
            and word(w, start - 1) == "-Nodes",
            kind + " argument form",
        )
        var secondary = integer(interp, w, 4)
        var primary = integer(interp, w, 6)
        require(
            secondary >= 0
            and primary >= 0
            and secondary <= n - start - 3
            and primary == n - start - 3 - secondary,
            kind + " node counts",
        )
        if interface:
            require(word(w, 7) == "-dof", kind + " DOF form")
            element.contact_secondary_dof = integer(interp, w, 8)
            element.contact_primary_dof = integer(interp, w, 9)
        element.contact_secondary_count = secondary
        set_element_nodes(s, element, integers(interp, w, start, n - 3))
        element.contact_normal_stiffness = number(interp, w, n - 3)
        element.contact_tangential_stiffness = number(interp, w, n - 2)
        element.contact_friction_ratio = number(interp, w, n - 1)
    append_element(s, element^)


def pile_toe(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    require(n == 9 and s.dimension == 3, "PileToe3D argument form")
    var element = ElementInput()
    element.id = integer(interp, w, 2)
    element.type = "PileToe3D"
    set_element_nodes(s, element, integers(interp, w, 3, 6))
    element.pile_toe_radius = number(interp, w, 6)
    element.pile_toe_subgrade = number(interp, w, 7)
    apply_beam_transform(s, element, integer(interp, w, 8))
    require(element.has_geom_vecxz, "PileToe3D transform orientation")
    append_element(s, element^)
