from engine_api.case_builder import CaseBuilder
from engine_api.builder.joint2d import add_joint2d, define_joint_damage
from elements.joint2d_damage import Joint2DDamageDef
from solver.run_case.input_types import RecorderInput
from tag_types import RecorderTypeTag
from ..args import CommandArgs, doubles, integers, require


def damage_model[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    require(n >= 3, "damageModel form")
    var model = args.word(1)
    var tag = args.integer(2)
    var measure = ""
    var end = n
    if model == "NormalizedPeak":
        require(n == 6, "NormalizedPeak damageModel form")
        end -= 1
        measure = args.word(end).lower()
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
    elif model == "Kratzig":
        require(n in [7, 8], "Kratzig damageModel form")
        end = 5
    else:
        require(
            (model == "HystereticEnergy" and n == 5)
            or (model == "ParkAng" and n == 6)
            or (model == "Mehanny" and n in [8, 10, 12]),
            "damageModel " + model + " argument form",
        )
    var parameters = doubles(args, 3, end)
    if model == "Kratzig":
        require(parameters[0] > 0.0, "Kratzig positive limit")
        parameters[1] = abs(parameters[1]) if parameters[1] != 0.0 else parameters[0]
    if model == "Mehanny":
        if len(parameters) == 5:
            parameters.append(0.0)
            parameters.append(0.0)
        if len(parameters) == 7:
            parameters.append(1.0)
            parameters.append(1.0)
    define_joint_damage(s, tag, Joint2DDamageDef(model^, measure^, parameters^))


def joint2d[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    require(n in [10, 12, 14, 20], "Joint2D argument form")
    var short_form = n <= 12
    var end = 10 if short_form else 14
    var materials: List[Int]
    if short_form:
        materials = [0, 0, 0, 0, args.integer(8)]
    else:
        materials = integers(args, 8, 13)
    var damage: List[Int] = []
    if n > end:
        require(args.word(end).lower() == "-damage", "Joint2D damage option")
        damage = integers(args, end + 1, n)
    add_joint2d(
        s,
        args.integer(2),
        integers(args, 3, 7),
        args.integer(7),
        materials^,
        args.integer(end - 1),
        damage,
    )


def joint3d_response_name(kind: String) -> String:
    if kind in ["node", "internalNode"]:
        return "internalNode"
    if kind in ["size", "jointSize"]:
        return "jointSize"
    if kind in ["moment", "moments", "force", "forces"]:
        return "moment"
    if kind in ["defo", "deformations", "deformation"]:
        return "deformation"
    if kind in ["defoANDforce", "deformationANDforce", "deformationsANDforces"]:
        return "deformationANDforce"
    if kind in ["stiff", "stiffness"]:
        return "stiffness"
    if kind in ["plasticRotation", "plasticDeformation"]:
        return "plasticRotation"
    return ""


def inno3d_response_name(kind: String) -> String:
    var lower = kind.lower()
    if lower == "extdisp":
        return "extDisp"
    if lower == "intdisp":
        return "intDisp"
    if lower in ["disp", "reaction"]:
        return lower^
    if lower in ["matstress", "stress"]:
        return "matStress"
    if lower in ["matstrain", "strain"]:
        return "matStrain"
    if lower in ["matstressstrain", "stressstrain"]:
        return "matStressStrain"
    if lower in ["spring", "-spring", "material", "-material"]:
        return "spring"
    return ""


def joint2d_response[
    A: CommandArgs
](mut rec: RecorderInput, args: A, i: Int, n: Int) raises -> Bool:
    var kind = args.word(i)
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
        rec.integration_point = args.integer(i + 1) - 1
        rec.continuum_material_response = args.word(i + 2)
    else:
        return False
    rec.type_tag = RecorderTypeTag.ContinuumResponse
    rec.continuum_response = kind^
    return True
