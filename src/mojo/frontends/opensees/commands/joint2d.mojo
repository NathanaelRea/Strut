from engine_api.case_builder import CaseBuilder
from engine_api.builder.joint2d import add_joint2d, define_joint_damage
from elements.joint2d_damage import Joint2DDamageDef
from solver.run_case.input_types import RecorderInput
from tag_types import RecorderTypeTag
from frontends.tcl.arguments import Raw, Words, doubles, integer, integers, require, word


def damage_model(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    require(n >= 3, "damageModel form")
    var model = word(w, 1)
    var tag = integer(interp, w, 2)
    var measure = ""
    var end = n
    if model == "NormalizedPeak":
        require(n == 6, "NormalizedPeak damageModel form")
        end -= 1
        measure = word(w, end).lower()
        if measure in ["plasticdefo", "plasticstrain", "plasticdeformation"]:
            measure = "plastic"
        elif measure == "totalenergy":
            measure = "energy"
        elif measure in ["strain", "defo"]:
            measure = "deformation"
        require(
            measure in ["force", "deformation", "plastic", "energy"],
            "NormalizedPeak measure " + measure,
        )
    else:
        require(
            (model == "HystereticEnergy" and n == 5)
            or (model == "ParkAng" and n == 6)
            or (model == "Mehanny" and n in [8, 10, 12]),
            "damageModel " + model + " argument form",
        )
    var parameters = doubles(interp, w, 3, end)
    if model == "Mehanny":
        if len(parameters) == 5:
            parameters.append(0.0)
            parameters.append(0.0)
        if len(parameters) == 7:
            parameters.append(1.0)
            parameters.append(1.0)
    define_joint_damage(s, tag, Joint2DDamageDef(model^, measure^, parameters^))


def joint2d(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    require(n in [10, 12, 14, 20], "Joint2D argument form")
    var short_form = n <= 12
    var end = 10 if short_form else 14
    var materials: List[Int]
    if short_form:
        materials = [0, 0, 0, 0, integer(interp, w, 8)]
    else:
        materials = integers(interp, w, 8, 13)
    var damage: List[Int] = []
    if n > end:
        require(word(w, end).lower() == "-damage", "Joint2D damage option")
        damage = integers(interp, w, end + 1, n)
    add_joint2d(
        s,
        integer(interp, w, 2),
        integers(interp, w, 3, 7),
        integer(interp, w, 7),
        materials^,
        integer(interp, w, end - 1),
        damage,
    )


def joint2d_response(mut rec: RecorderInput, interp: Raw, w: Words, i: Int, n: Int) raises -> Bool:
    var kind = word(w, i)
    if kind in ["node", "internalNode"]:
        kind = "internalNode"
    elif kind in ["size", "jointSize"]:
        kind = "jointSize"
    elif kind in ["moment", "force"]:
        kind = "moment"
    elif kind in ["defo", "deformations", "deformation"]:
        kind = "deformation"
    elif kind in ["defoANDforce", "deformationANDforce", "deformationsANDforces"]:
        kind = "deformationANDforce"
    elif kind in ["stiff", "stiffness"]:
        kind = "stiffness"
    elif kind in ["plasticRotation", "plasticDeformation"]:
        kind = "plasticRotation"
    elif kind in ["damage", "damages"]:
        kind = "damage"
    elif kind in ["energy", "Energy"]:
        kind = "energy"
    elif kind in ["spring", "material"]:
        require(n - i == 3, "Joint2D spring recorder response form")
        kind = "spring"
        rec.integration_point = integer(interp, w, i + 1) - 1
        rec.continuum_material_response = word(w, i + 2)
    else:
        return False
    rec.type_tag = RecorderTypeTag.ContinuumResponse
    rec.continuum_response = kind^
    return True
