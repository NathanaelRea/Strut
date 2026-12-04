from std.memory import ArcPointer
from materials.uniaxial.core import UniMaterialDef
from materials.uniaxial.backbone import BackboneKind, backbone_response
from tag_types import UniMaterialTypeTag
from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, expect, require, doubles
from ..reply import Reply


def define_backbone[A: CommandArgs](mut builder: CaseBuilder, args: A) raises -> Reply:
    var n = args.count()
    expect(n >= 3, "hystereticBackbone expects type and tag")
    var name = args.word(1)
    var tag = args.integer(2)
    expect(tag not in builder.materials_state.backbones, "duplicate hysteretic backbone tag")
    var kind: Int
    var end: Int
    if name in ["Bilinear", "Trilinear", "Multilinear"]:
        kind = BackboneKind.Multilinear
        end = 7 if name == "Bilinear" else 9 if name == "Trilinear" else n - (n - 3) % 2
        expect(n >= (7 if name == "Bilinear" else 9), name + " expects strain/stress pairs")
    elif name == "Arctangent":
        kind = BackboneKind.Arctangent
        expect(n >= 5, name + " expects E Fy or A gamma alpha")
        end = min(n, 6)
    elif name == "Mander":
        kind = BackboneKind.Mander
        end = 6
    elif name == "Raynor":
        kind = BackboneKind.Raynor
        end = 10
    elif name == "WeakRock":
        kind = BackboneKind.WeakRock
        end = 6
    elif name == "VuggyLimestone":
        kind = BackboneKind.VuggyLimestone
        end = 5
    elif name == "ReeseSand":
        kind = BackboneKind.ReeseSand
        end = 8
    elif name == "ReeseStiffClayAboveWS":
        kind = BackboneKind.ReeseStiffClayAboveWS
        end = min(n, 6)
    elif name == "ReeseStiffClayBelowWS":
        kind = BackboneKind.ReeseStiffClayBelowWS
        end = 7
    elif name == "CementedSoil":
        kind = BackboneKind.CementedSoil
        end = 8
    elif name == "LiquefiedSand":
        kind = BackboneKind.LiquefiedSand
        end = 7
    elif name == "ReeseSoftClay":
        kind = BackboneKind.ReeseSoftClay
        expect(n >= 8, "ReeseSoftClay expects pu y50 n and two trailing tokens")
        end = 6
    else:
        require(False, "hystereticBackbone type " + name)
        return Reply()
    expect(n >= end, name + " backbone missing parameters")
    var values = doubles(args, 3, end)
    if kind == BackboneKind.ReeseStiffClayAboveWS:
        expect(
            len(values) >= 2 and values[0] > 0.0 and values[1] > 0.0,
            "ReeseStiffClayAboveWS expects positive pu and y50",
        )
        if len(values) == 3:
            expect(0.0 <= values[2] <= 1.0, "ReeseStiffClayAboveWS hl out of range")
    if name in ["LiquefiedSand"]:
        for value in values:
            expect(value >= 0.0, name + " expects nonnegative parameters")
    if name in ["WeakRock", "VuggyLimestone", "CementedSoil", "ReeseStiffClayBelowWS"]:
        for value in values:
            expect(value > 0.0, name + " expects positive parameters")
    var tangent = backbone_response(kind, values, 0.0)[1]
    var definition = UniMaterialDef(UniMaterialTypeTag.Backbone, tangent, 1.0, Float64(kind), 0.0)
    definition.parameters = ArcPointer(values^)
    builder.materials_state.backbones[tag] = definition^
    return Reply()
