from engine_api.case_builder import CaseBuilder
from engine_api.builder.elements import append_element, apply_beam_transform, set_element_nodes
from solver.run_case.input_types import ElementInput
from ..args import CommandArgs, integers, require


def contact_element[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    if kind == "zeroLengthImpact3D":
        require(
            n >= 13,
            kind
            + " requires two nodes, direction, gap, friction, Kt, Kn, Kn2, yield displacement and"
            " cohesion",
        )
        set_element_nodes(s, element, integers(args, 3, 5))
        element.contact_direction = args.integer(5)
        element.impact_normal = (args.number(6), args.number(10), args.number(11))
        element.contact_friction_ratio = args.number(7)
        element.contact_tangential_stiffness = args.number(8)
        element.contact_normal_stiffness = args.number(9)
        element.contact_cohesion = args.number(12)
    elif kind in ["zeroLengthContact2D", "zeroLengthContact3D"]:
        var planar = kind == "zeroLengthContact2D"
        require((planar and n == 11) or (not planar and n in [10, 12]), kind + " argument form")
        set_element_nodes(s, element, integers(args, 3, 5))
        element.contact_normal_stiffness = args.number(5)
        element.contact_tangential_stiffness = args.number(6)
        element.contact_friction_ratio = args.number(7)
        if planar:
            require(args.word(8) == "-normal", kind + " orientation form")
            element.contact_normal_x = args.number(9)
            element.contact_normal_y = args.number(10)
        else:
            element.contact_cohesion = args.number(8)
            element.contact_direction = args.integer(9)
            if n == 12 and element.contact_direction == 0:
                element.contact_origin_x = args.number(10)
                element.contact_origin_y = args.number(11)
    else:
        var interface = kind == "zeroLengthInterface2D"
        var start = 11 if interface else 8
        require(
            n >= start + 5
            and args.word(3) == "-sNdNum"
            and args.word(5) in ["-pNdNum", "-mNdNum"]
            and args.word(start - 1) == "-Nodes",
            kind + " argument form",
        )
        var secondary = args.integer(4)
        var primary = args.integer(6)
        require(
            secondary >= 0
            and primary >= 0
            and secondary <= n - start - 3
            and primary == n - start - 3 - secondary,
            kind + " node counts",
        )
        if interface:
            require(args.word(7) == "-dof", kind + " DOF form")
            element.contact_secondary_dof = args.integer(8)
            element.contact_primary_dof = args.integer(9)
        element.contact_secondary_count = secondary
        set_element_nodes(s, element, integers(args, start, n - 3))
        element.contact_normal_stiffness = args.number(n - 3)
        element.contact_tangential_stiffness = args.number(n - 2)
        element.contact_friction_ratio = args.number(n - 1)
    append_element(s, element^)


def pile_toe[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    require(n == 9 and s.dimension == 3, "PileToe3D argument form")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "PileToe3D"
    set_element_nodes(s, element, integers(args, 3, 6))
    element.pile_toe_radius = args.number(6)
    element.pile_toe_subgrade = args.number(7)
    apply_beam_transform(s, element, args.integer(8))
    require(element.has_geom_vecxz, "PileToe3D transform orientation")
    append_element(s, element^)
