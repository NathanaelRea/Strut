from std.os import abort
from std.pathlib import Path
from std.sys.arg import argv

from json_native import JsonDocument, JsonValueTag
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_commit,
    uniaxial_set_trial_strain_rate,
)
from solver.run_case.input_types import (
    MaterialInput,
    read_small_material_def,
    read_wall_material_def,
)
from strut_io import load_json_native
from tag_types import UniMaterialTypeTag


def arg_value(args: Span[StaticString, ImmStaticOrigin], name: String) -> String:
    for i in range(len(args) - 1):
        if String(args[i]) == name:
            return String(args[i + 1])
    return ""


def _json_key(doc: JsonDocument, object_index: Int, key: StringSpan) raises -> Int:
    if object_index < 0:
        return -1
    if doc.node_tag(object_index) != JsonValueTag.Object:
        return -1
    return doc.object_find(object_index, key)


def _json_number_value(doc: JsonDocument, node_index: Int, field: String) -> Float64:
    if doc.node_tag(node_index) != JsonValueTag.Number:
        abort(field + " must be a number")
    return doc.node_number(node_index)


def _json_int_value(doc: JsonDocument, node_index: Int, field: String) -> Int:
    return Int(_json_number_value(doc, node_index, field))


def _json_string_value(doc: JsonDocument, node_index: Int, field: String) -> String:
    if doc.node_tag(node_index) != JsonValueTag.String:
        abort(field + " must be a string")
    return doc.node_text(node_index)


def _json_get_float(
    doc: JsonDocument, object_index: Int, key: StringSpan, default: Float64
) raises -> Float64:
    var node_index = _json_key(doc, object_index, key)
    if node_index < 0:
        return default
    return _json_number_value(doc, node_index, String(key))


def _json_get_int(
    doc: JsonDocument, object_index: Int, key: StringSpan, default: Int
) raises -> Int:
    var node_index = _json_key(doc, object_index, key)
    if node_index < 0:
        return default
    return _json_int_value(doc, node_index, String(key))


def _json_get_string(
    doc: JsonDocument, object_index: Int, key: StringSpan, default: String
) raises -> String:
    var node_index = _json_key(doc, object_index, key)
    if node_index < 0:
        return default
    return _json_string_value(doc, node_index, String(key))


def _parse_material_input(doc: JsonDocument, material_index: Int) raises -> MaterialInput:
    var parsed = MaterialInput()
    var params_index = _json_key(doc, material_index, "params")
    parsed.id = _json_get_int(doc, material_index, "id", -1)
    parsed.type = _json_get_string(doc, material_index, "type", "")
    if (
        parsed.type == "ElasticPP"
        or parsed.type == "ElasticBilin"
        or parsed.type == "Ratchet"
        or parsed.type in ["Hardening", "Hardening02"]
        or parsed.type == "ElasticMultiLinear"
        or parsed.type == "MultiLinear"
        or parsed.type == "ElasticPPGap"
        or parsed.type == "HookGap"
        or parsed.type == "HystereticPoly"
        or parsed.type == "UniaxialJ2Plasticity"
        or parsed.type == "Concrete01WithSITC"
        or parsed.type == "GNG"
        or parsed.type == "ElasticThermal"
        or parsed.type == "Concrete02IS"
        or parsed.type == "Steel02Thermal"
        or parsed.type == "SteelECThermal"
        or parsed.type == "StainlessECThermal"
        or parsed.type == "HyperbolicGapMaterial"
        or parsed.type == "FlagShape"
        or parsed.type == "OriginCentered"
        or parsed.type == "Cable"
        or parsed.type == "Elastic2"
        or parsed.type == "JankowskiImpact"
        or parsed.type == "ElasticPowerFunc"
        or parsed.type == "ImpactMaterial"
        or parsed.type == "Impact"
        or parsed.type == "Pinching4"
        or parsed.type == "ShearPanel"
        or parsed.type == "ReinforcingSteel"
        or parsed.type == "Concrete04"
        or parsed.type == "Concrete06"
        or parsed.type == "Steel4"
        or parsed.type == "ModIMKPinching"
        or parsed.type == "Bilin02"
        or parsed.type == "BilinearOilDamper"
        or parsed.type == "CoulombDamper"
        or parsed.type == "Hertzdamp"
        or parsed.type == "Maxwell"
        or parsed.type == "MaxwellMaterial"
        or parsed.type == "HertzDamp"
        or parsed.type == "ViscousDamper"
        or parsed.type == "ViscoelasticGap"
        or parsed.type == "BarSlip"
        or parsed.type == "Concrete07"
        or parsed.type == "ConfinedConcrete01"
        or parsed.type == "Steel02Fatigue"
        or parsed.type == "SteelBRB"
        or parsed.type == "SteelMP"
        or parsed.type == "BoucWen"
        or parsed.type == "BoucWenOriginal"
        or parsed.type == "BWBN"
        or parsed.type == "ConcreteD"
        or parsed.type == "ConcretewBeta"
        or parsed.type == "DegradingPinchedBW"
        or parsed.type == "Trilinwp"
        or parsed.type == "Trilinwp2"
        or parsed.type
        in [
            "AxialSp",
            "AxialSpHD",
            "UVCuniaxial",
            "KikuchiAikenHDR",
            "KikuchiAikenLRB",
            "ECC01",
            "Cast",
            "CastFuse",
            "SPSW02",
            "ConcreteSakaiKawashima",
            "FRCC",
            "ASDConcrete1D",
            "LimitState",
            "PinchingLimitState",
            "ASDSteel1D",
            "GMG_CyclicReinforcedConcrete",
            "OOHysteretic",
            "SLModel",
            "Masonry",
            "Masonryt",
            "FRPConfinedConcrete02",
            "DoddRestr",
            "SteelDRC",
            "DowelType",
            "Dodd_Restrepo",
            "DoddRestrepo",
            "Restrepo",
            "Bilinear",
            "Clough",
            "clough",
            "CloughHenry",
            "CloughDamage",
            "Clough_Damage",
            "Pinching",
            "pinching",
            "PinchingDamage",
            "Pinching_Damage",
            "pinchingDamage",
            "pinching_Damage",
            "SmoothPSConcrete",
            "SAWS",
            "SAWSMaterial",
            "Bond_SP01",
            "Bond",
            "SteelFractureDI",
            "SMA",
            "ASD_SMA_3K",
            "ResilienceMaterialHR",
            "ResilienceLow",
            "Steel03",
            "BoucWenInfill",
            "TDConcrete",
            "TDConcreteEXP",
            "TDConcreteNL",
            "TDConcreteMC10",
            "TDConcreteMC10NL",
            "ConcreteZBH_original",
            "ConcreteZBH_smoothed",
            "ConcreteZBH_fitted",
        ]
        or parsed.type == "Backbone"
        or parsed.type == "SelfCentering"
        or parsed.type == "HystereticSM"
        or parsed.type == "IMKBilin"
        or parsed.type == "IMKPinching"
        or parsed.type == "IMKPeakOriented"
    ):
        parsed.direct_uniaxial_def = read_small_material_def(doc, params_index, parsed.type)
        return parsed^
    if parsed.type == "ConcreteCM" or parsed.type == "SteelMPF":
        parsed.direct_uniaxial_def = read_wall_material_def(doc, params_index, parsed.type)
        return parsed^
    parsed.E = _json_get_float(doc, params_index, "E", 0.0)
    parsed.Fy = _json_get_float(doc, params_index, "Fy", 0.0)
    parsed.E0 = _json_get_float(doc, params_index, "E0", 0.0)
    parsed.b = _json_get_float(doc, params_index, "b", 0.0)
    parsed.fpc = _json_get_float(doc, params_index, "fpc", 0.0)
    parsed.epsc0 = _json_get_float(doc, params_index, "epsc0", 0.0)
    parsed.fpcu = _json_get_float(doc, params_index, "fpcu", 0.0)
    parsed.epscu = _json_get_float(doc, params_index, "epscu", 0.0)
    parsed.has_r0 = _json_key(doc, params_index, "R0") >= 0
    parsed.has_cr1 = _json_key(doc, params_index, "cR1") >= 0
    parsed.has_cr2 = _json_key(doc, params_index, "cR2") >= 0
    if parsed.has_r0:
        parsed.R0 = _json_get_float(doc, params_index, "R0", 0.0)
    if parsed.has_cr1:
        parsed.cR1 = _json_get_float(doc, params_index, "cR1", 0.0)
    if parsed.has_cr2:
        parsed.cR2 = _json_get_float(doc, params_index, "cR2", 0.0)
    parsed.has_a1 = _json_key(doc, params_index, "a1") >= 0
    parsed.has_a2 = _json_key(doc, params_index, "a2") >= 0
    parsed.has_a3 = _json_key(doc, params_index, "a3") >= 0
    parsed.has_a4 = _json_key(doc, params_index, "a4") >= 0
    if parsed.has_a1:
        parsed.a1 = _json_get_float(doc, params_index, "a1", 0.0)
    if parsed.has_a2:
        parsed.a2 = _json_get_float(doc, params_index, "a2", 0.0)
    if parsed.has_a3:
        parsed.a3 = _json_get_float(doc, params_index, "a3", 0.0)
    if parsed.has_a4:
        parsed.a4 = _json_get_float(doc, params_index, "a4", 0.0)
    parsed.has_siginit = _json_key(doc, params_index, "sigInit") >= 0
    if parsed.has_siginit:
        parsed.sigInit = _json_get_float(doc, params_index, "sigInit", 0.0)
    parsed.has_rat = _json_key(doc, params_index, "rat") >= 0
    parsed.has_ft = _json_key(doc, params_index, "ft") >= 0
    parsed.has_ets = _json_key(doc, params_index, "Ets") >= 0
    if parsed.has_rat:
        parsed.rat = _json_get_float(doc, params_index, "rat", 0.0)
    if parsed.has_ft:
        parsed.ft = _json_get_float(doc, params_index, "ft", 0.0)
    if parsed.has_ets:
        parsed.Ets = _json_get_float(doc, params_index, "Ets", 0.0)
    return parsed^


def make_uniaxial_def(material: MaterialInput) raises -> UniMaterialDef:
    var mat_type = material.type
    if mat_type == "Elastic":
        return UniMaterialDef(UniMaterialTypeTag.Elastic, material.E, 0.0, 0.0, 0.0)
    if mat_type == "Steel01":
        var mat_def = UniMaterialDef(
            UniMaterialTypeTag.Steel01, material.Fy, material.E0, material.b, material.a1
        )
        mat_def.p4 = material.a2 if material.has_a2 else 1.0
        mat_def.p5 = material.a3
        mat_def.p6 = material.a4 if material.has_a4 else 1.0
        return mat_def
    if mat_type == "Concrete01":
        var fpc = material.fpc
        var epsc0 = material.epsc0
        var fpcu = material.fpcu
        var epscu = material.epscu
        if fpc > 0.0:
            fpc = -fpc
        if epsc0 > 0.0:
            epsc0 = -epsc0
        if fpcu > 0.0:
            fpcu = -fpcu
        if epscu > 0.0:
            epscu = -epscu
        return UniMaterialDef(UniMaterialTypeTag.Concrete01, fpc, epsc0, fpcu, epscu)
    if (
        mat_type == "ConcreteCM"
        or mat_type == "SteelMPF"
        or mat_type == "ElasticPP"
        or mat_type == "ElasticBilin"
        or mat_type == "Ratchet"
        or mat_type in ["Hardening", "Hardening02"]
        or mat_type == "ElasticMultiLinear"
        or mat_type == "MultiLinear"
        or mat_type == "ElasticPPGap"
        or mat_type == "HookGap"
        or mat_type == "HystereticPoly"
        or mat_type == "UniaxialJ2Plasticity"
        or mat_type == "Concrete01WithSITC"
        or mat_type == "GNG"
        or mat_type == "ElasticThermal"
        or mat_type == "Concrete02IS"
        or mat_type == "Steel02Thermal"
        or mat_type == "SteelECThermal"
        or mat_type == "StainlessECThermal"
        or mat_type == "HyperbolicGapMaterial"
        or mat_type == "FlagShape"
        or mat_type == "OriginCentered"
        or mat_type == "Cable"
        or mat_type == "Elastic2"
        or mat_type == "JankowskiImpact"
        or mat_type == "ElasticPowerFunc"
        or mat_type == "ImpactMaterial"
        or mat_type == "Impact"
        or mat_type == "Pinching4"
        or mat_type == "ShearPanel"
        or mat_type == "ReinforcingSteel"
        or mat_type == "Concrete04"
        or mat_type == "Concrete06"
        or mat_type == "Steel4"
        or mat_type == "ModIMKPinching"
        or mat_type == "Bilin02"
        or mat_type == "BilinearOilDamper"
        or mat_type == "CoulombDamper"
        or mat_type == "Hertzdamp"
        or mat_type == "Maxwell"
        or mat_type == "MaxwellMaterial"
        or mat_type == "HertzDamp"
        or mat_type == "ViscousDamper"
        or mat_type == "ViscoelasticGap"
        or mat_type == "BarSlip"
        or mat_type == "Concrete07"
        or mat_type == "ConfinedConcrete01"
        or mat_type == "Steel02Fatigue"
        or mat_type == "SteelBRB"
        or mat_type == "SteelMP"
        or mat_type == "BoucWen"
        or mat_type == "BoucWenOriginal"
        or mat_type == "BWBN"
        or mat_type == "ConcreteD"
        or mat_type == "ConcretewBeta"
        or mat_type == "DegradingPinchedBW"
        or mat_type == "Trilinwp"
        or mat_type == "Trilinwp2"
        or mat_type
        in [
            "AxialSp",
            "AxialSpHD",
            "UVCuniaxial",
            "KikuchiAikenHDR",
            "KikuchiAikenLRB",
            "ECC01",
            "Cast",
            "CastFuse",
            "SPSW02",
            "ConcreteSakaiKawashima",
            "FRCC",
            "ASDConcrete1D",
            "LimitState",
            "PinchingLimitState",
            "ASDSteel1D",
            "GMG_CyclicReinforcedConcrete",
            "OOHysteretic",
            "SLModel",
            "Masonry",
            "Masonryt",
            "FRPConfinedConcrete02",
            "DoddRestr",
            "SteelDRC",
            "DowelType",
            "Dodd_Restrepo",
            "DoddRestrepo",
            "Restrepo",
            "Bilinear",
            "Clough",
            "clough",
            "CloughHenry",
            "CloughDamage",
            "Clough_Damage",
            "Pinching",
            "pinching",
            "PinchingDamage",
            "Pinching_Damage",
            "pinchingDamage",
            "pinching_Damage",
            "SmoothPSConcrete",
            "SAWS",
            "SAWSMaterial",
            "Bond_SP01",
            "Bond",
            "SteelFractureDI",
            "SMA",
            "ASD_SMA_3K",
            "ResilienceMaterialHR",
            "ResilienceLow",
            "Steel03",
            "BoucWenInfill",
            "TDConcrete",
            "TDConcreteEXP",
            "TDConcreteNL",
            "TDConcreteMC10",
            "TDConcreteMC10NL",
            "ConcreteZBH_original",
            "ConcreteZBH_smoothed",
            "ConcreteZBH_fitted",
        ]
        or mat_type == "Backbone"
        or mat_type == "SelfCentering"
        or mat_type == "HystereticSM"
        or mat_type == "IMKBilin"
        or mat_type == "IMKPinching"
        or mat_type == "IMKPeakOriented"
    ):
        return material.direct_uniaxial_def
    if mat_type == "Steel02":
        var R0 = 15.0
        var cR1 = 0.925
        var cR2 = 0.15
        var a1 = 0.0
        var a2 = 1.0
        var a3 = 0.0
        var a4 = 1.0
        var sig_init = 0.0
        if material.has_r0:
            R0 = material.R0
            cR1 = material.cR1
            cR2 = material.cR2
        if material.has_a1:
            a1 = material.a1
            a2 = material.a2
            a3 = material.a3
            a4 = material.a4
        if material.has_siginit:
            sig_init = material.sigInit
        return UniMaterialDef(
            UniMaterialTypeTag.Steel02,
            material.Fy,
            material.E0,
            material.b,
            R0,
            cR1,
            cR2,
            a1,
            a2,
            a3,
            a4,
            sig_init,
        )
    if mat_type == "Concrete02":
        var fpc = material.fpc
        var epsc0 = material.epsc0
        var fpcu = material.fpcu
        var epscu = material.epscu
        if fpc > 0.0:
            fpc = -fpc
        if epsc0 > 0.0:
            epsc0 = -epsc0
        if fpcu > 0.0:
            fpcu = -fpcu
        if epscu > 0.0:
            epscu = -epscu
        var rat = 0.1
        var ft = 0.1 * fpc
        if ft < 0.0:
            ft = -ft
        var Ets = 0.1 * fpc / epsc0
        if material.has_rat:
            rat = material.rat
            ft = material.ft
            Ets = material.Ets
        return UniMaterialDef(
            UniMaterialTypeTag.Concrete02,
            fpc,
            epsc0,
            fpcu,
            epscu,
            rat,
            ft,
            Ets,
            0.0,
            0.0,
            0.0,
            0.0,
        )
    abort("unsupported material type for material path: " + mat_type)


def run_material_path() raises:
    var args = argv()
    var input_path = arg_value(args, "--input")
    var output_path = arg_value(args, "--output")
    if input_path == "" or output_path == "":
        abort("usage: material_path.strut --input <json> --output <csv>")

    var doc = load_json_native(input_path)
    var root = doc.root_index
    var material_index = _json_key(doc, root, "material")
    if material_index < 0:
        abort("material_path requires material")
    var strain_history = _json_key(doc, root, "strain_history")
    if strain_history < 0 or doc.node_tag(strain_history) != JsonValueTag.Array:
        abort("material_path requires strain_history array")

    var rates = _json_key(doc, root, "strain_rate_history")
    if rates >= 0 and (
        doc.node_tag(rates) != JsonValueTag.Array
        or doc.node_len(rates) != doc.node_len(strain_history)
    ):
        abort("strain_rate_history must match strain_history")
    var dt = _json_get_float(doc, root, "dt", 0.0)

    var material = _parse_material_input(doc, material_index)
    var mat_def = make_uniaxial_def(material)
    var state = UniMaterialState(mat_def)

    var out = String("strain,stress\n")
    for i in range(doc.node_len(strain_history)):
        var strain = _json_number_value(
            doc,
            doc.array_item(strain_history, i),
            "strain_history",
        )
        var rate = 0.0
        if rates >= 0:
            rate = _json_number_value(doc, doc.array_item(rates, i), "strain_rate_history")
        uniaxial_set_trial_strain_rate(mat_def, state, strain, rate, dt)
        out = out + String(strain) + "," + String(state.sig_t) + "\n"
        uniaxial_commit(state)

    Path(output_path).write_text(out)


def main():
    try:
        run_material_path()
    except:
        abort("material_path failed")
