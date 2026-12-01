from engine_api.session import CaseSession
from frontends.tcl.arguments import (
    Raw,
    Words,
    eval,
    expect,
    integer,
    optional_integer,
    require,
    result_string,
    word,
)


def value_list(
    interp: Raw, values: List[Float64], start: Int, count: Int, format_spec: String
) raises -> String:
    var text = String()
    for i in range(count):
        if eval(interp, "format " + format_spec + " " + String(values[start + i])) != 0:
            raise Error(result_string(interp))
        if i > 0:
            text += " "
        text += result_string(interp)
    return text^


def node_response(
    mut session: CaseSession,
    interp: Raw,
    command: String,
    n: Int,
    words: Words,
    dofs: Int,
    opened: Bool,
    live: Bool,
) raises -> String:
    expect(2 <= n <= 3, "node query requires an existing node and optional DOF")
    var tag = integer(interp, words, 1)
    var dof = optional_integer(interp, words, n, 2, 0)
    expect(dof <= dofs, "node " + String(tag) + " has " + String(dofs) + " DOFs")
    var start = 0
    var values: List[Float64] = []
    if opened:
        var response = session.node_state(tag)
        var field = 0
        if command == "nodeVel":
            field = 1
        elif command == "nodeAccel":
            field = 2
        start = field * response.node_dofs
        swap(values, response.values)
    else:
        values.resize(dofs, 0.0)
    if dof > 0:
        return value_list(interp, values, start + dof - 1, 1, "%.17g" if live else "%.15g")
    return value_list(interp, values, start, dofs, "%.17g" if live else "%.15g")


def element_response(
    mut session: CaseSession,
    interp: Raw,
    command: String,
    n: Int,
    words: Words,
    model_dimension: Int,
    element_type: String,
    live: Bool,
) raises -> String:
    expect(n >= 2, command + " expects an element")
    var tag = integer(interp, words, 1)
    var kind = String("forces")
    var section = 1
    var dof = 0
    var material_stress = False
    if command == "eleForce":
        expect(n <= 3, "eleForce expects an element and optional DOF")
        dof = optional_integer(interp, words, n, 2, 0)
    else:
        expect(n >= 3, "eleResponse expects an element and response")
        kind = word(words, 2)
    var response_kind: String
    if kind in ["forces", "force", "globalForce", "globalForces"]:
        require(command == "eleForce" or n == 3, "eleResponse trailing arguments")
        response_kind = "element_force"
    elif live and kind in ["localForce", "localForces"]:
        require(n == 3, "eleResponse trailing arguments")
        response_kind = "element_local_force"
    elif live and kind in ["axialForce", "material"]:
        require(element_type in ["truss", "corotTruss"], "eleResponse " + kind)
        material_stress = kind == "material"
        require(
            (material_stress and n == 4 and word(words, 3) == "stress")
            or (not material_stress and n == 3),
            "eleResponse " + kind,
        )
        response_kind = "element_basic_force"
    elif live and kind in ["basicForce", "basicForces"]:
        require(n == 3, "eleResponse trailing arguments")
        response_kind = "element_basic_force"
    elif kind in [
        "basicDeformation",
        "basicDeformations",
        "basicDisp",
        "basicDisplacement",
    ]:
        require(n == 3, "eleResponse trailing arguments")
        require(
            element_type in ["elasticBeamColumn2d", "forceBeamColumn2d", "dispBeamColumn2d"]
            or (live and element_type in ["truss", "corotTruss", "zeroLength", "twoNodeLink"]),
            "eleResponse " + kind + " for " + element_type,
        )
        response_kind = "element_deformation"
    elif live and kind == "section":
        require(
            element_type
            in ["forceBeamColumn2d", "forceBeamColumn3d", "dispBeamColumn2d", "dispBeamColumn3d"],
            "eleResponse section for " + element_type,
        )
        require(n == 5, "eleResponse section expects a section number and response")
        section = integer(interp, words, 3)
        var section_kind = word(words, 4)
        if section_kind in ["force", "forces"]:
            response_kind = "section_force"
        elif section_kind in ["deformation", "deformations"]:
            response_kind = "section_deformation"
        else:
            raise Error("unsupported section response " + section_kind)
    else:
        raise Error("unsupported eleResponse " + kind)

    var values = session.element_response(tag, response_kind, section, material_stress)
    if model_dimension == 1 and response_kind == "element_force":
        for i in range(len(values) // 2):
            values[i] = values[2 * i]
        values.resize(len(values) // 2, 0.0)
    expect(dof <= len(values), "eleForce DOF out of range")
    return value_list(
        interp,
        values,
        dof - 1 if dof > 0 else 0,
        1 if dof > 0 else len(values),
        "%.17g" if live else "%.15g",
    )
