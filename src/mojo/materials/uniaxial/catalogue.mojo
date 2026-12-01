from std.memory import ArcPointer
from std.os import abort

from materials.uniaxial.core import UniMaterialDef
from materials.uniaxial.sand_cpt import qb_sand_cpt_points, tz_sand_cpt_points
from tag_types import UniMaterialTypeTag

comptime STEEL02_DEFAULT_R0: Float64 = 15.0
comptime STEEL02_DEFAULT_CR1: Float64 = 0.925
comptime STEEL02_DEFAULT_CR2: Float64 = 0.15
comptime STEEL02_DEFAULT_A1: Float64 = 0.0
comptime STEEL02_DEFAULT_A2: Float64 = 1.0
comptime STEEL02_DEFAULT_A3: Float64 = 0.0
comptime STEEL02_DEFAULT_A4: Float64 = 1.0
comptime STEEL02_DEFAULT_SIG_INIT: Float64 = 0.0


def sand_cpt_arity(kind: String, count: Int) -> Bool:
    if kind == "QbSandCPT":
        return count == 4
    return kind == "TzSandCPT" and count in [8, 9]


def lower_sand_cpt(kind: String, values: List[Float64]) -> UniMaterialDef:
    if kind == "QbSandCPT":
        var points = qb_sand_cpt_points(values[0], values[1], values[2], values[3])
        var definition = UniMaterialDef(UniMaterialTypeTag.QbSandCPT, 0.0, 0.0, 0.0, 0.0)
        definition.points = ArcPointer(points^)
        return definition^
    var points = tz_sand_cpt_points(
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8] if len(values) == 9 else 29.0,
    )
    var definition = UniMaterialDef(UniMaterialTypeTag.TzSandCPT, 0.0, 0.0, 0.0, 0.0)
    definition.points = ArcPointer(points^)
    return definition^


def steel02_fatigue_arity(count: Int) -> Bool:
    return count in [9, 12, 16, 17]


def lower_steel02_fatigue(values: List[Float64]) -> UniMaterialDef:
    var count = len(values)
    var steel: List[Float64] = [
        STEEL02_DEFAULT_R0,
        STEEL02_DEFAULT_CR1,
        STEEL02_DEFAULT_CR2,
        STEEL02_DEFAULT_A1,
        STEEL02_DEFAULT_A2,
        STEEL02_DEFAULT_A3,
        STEEL02_DEFAULT_A4,
    ]
    var fatigue_start = 3
    if count >= 12:
        for i in range(3):
            steel[i] = values[3 + i]
        fatigue_start = 6
    if count >= 16:
        for i in range(4):
            steel[3 + i] = values[6 + i]
        fatigue_start = 10
    var definition = UniMaterialDef(
        UniMaterialTypeTag.Steel02Fatigue,
        values[0],
        values[1],
        values[2],
        steel[0],
        steel[1],
        steel[2],
        steel[3],
        steel[4],
        steel[5],
        steel[6],
        values[16] if count == 17 else STEEL02_DEFAULT_SIG_INIT,
    )
    var fatigue_values: List[Float64] = [
        values[fatigue_start],
        values[fatigue_start + 1],
        values[fatigue_start + 2],
        values[fatigue_start + 4],
        values[fatigue_start + 5],
    ]
    definition.parameters = ArcPointer(fatigue_values^)
    return definition^


def steel02_accepts_arity(count: Int) -> Bool:
    return count in [3, 6, 10, 11]


def validate_steel02_base(Fy: Float64, E0: Float64, b: Float64):
    if Fy < 0.0:
        abort("Steel02 Fy must be >= 0")
    if E0 <= 0.0:
        abort("Steel02 E0 must be > 0")
    if b < 0.0 or b >= 1.0:
        abort("Steel02 b must be in [0, 1)")


def lower_steel02[
    validate_options: Bool
](
    Fy: Float64,
    E0: Float64,
    b: Float64,
    transition: Optional[Tuple[Float64, Float64, Float64]],
    isotropic: Optional[Tuple[Float64, Float64, Float64, Float64]],
    sig_init: Optional[Float64],
) -> UniMaterialDef:
    var R0, cR1, cR2 = transition.or_else(
        (STEEL02_DEFAULT_R0, STEEL02_DEFAULT_CR1, STEEL02_DEFAULT_CR2)
    )
    comptime if validate_options:
        if R0 <= 0.0:
            abort("Steel02 R0 must be > 0")
        if cR2 <= 0.0:
            abort("Steel02 cR2 must be > 0")

    var a1, a2, a3, a4 = isotropic.or_else(
        (STEEL02_DEFAULT_A1, STEEL02_DEFAULT_A2, STEEL02_DEFAULT_A3, STEEL02_DEFAULT_A4)
    )
    comptime if validate_options:
        if a2 <= 0.0:
            abort("Steel02 a2 must be > 0")
        if a4 <= 0.0:
            abort("Steel02 a4 must be > 0")

    return UniMaterialDef(
        UniMaterialTypeTag.Steel02,
        Fy,
        E0,
        b,
        R0,
        cR1,
        cR2,
        a1,
        a2,
        a3,
        a4,
        sig_init.or_else(STEEL02_DEFAULT_SIG_INIT),
    )


def is_small_direct_uniaxial_kind(kind: String) -> Bool:
    return (
        kind == "ElasticPP"
        or kind == "ElasticBilin"
        or kind == "Ratchet"
        or kind == "Hardening"
        or kind == "ElasticMultiLinear"
        or kind == "MultiLinear"
        or kind == "ElasticPPGap"
        or kind == "Pinching4"
        or kind == "ReinforcingSteel"
        or kind == "Concrete04"
        or kind == "Concrete06"
        or kind == "Steel4"
        or kind == "ModIMKPinching"
        or kind == "Bilin02"
        or kind == "BilinearOilDamper"
        or kind == "CoulombDamper"
        or kind == "Hertzdamp"
        or kind == "Maxwell"
        or kind == "MaxwellMaterial"
        or kind == "HertzDamp"
        or kind == "ViscoelasticGap"
        or kind == "BarSlip"
        or kind == "Concrete07"
        or kind == "ConfinedConcrete01"
        or kind == "Steel02Fatigue"
        or kind == "SteelBRB"
        or kind == "SteelMP"
        or kind == "BoucWen"
        or kind == "PySimple3"
        or kind == "PyLiq1"
        or kind == "TzLiq1"
        or kind == "QbSandCPT"
        or kind == "TzSandCPT"
        or kind == "SelfCentering"
        or kind == "HystereticSM"
        or kind == "IMKBilin"
        or kind == "IMKPinching"
    )


def is_direct_uniaxial_kind(kind: String) -> Bool:
    return kind == "ConcreteCM" or kind == "SteelMPF" or is_small_direct_uniaxial_kind(kind)


def is_supported_uniaxial_kind(kind: String) -> Bool:
    return (
        kind == "Elastic"
        or kind == "MinMax"
        or kind == "Steel01"
        or kind == "Steel01Thermal"
        or kind == "Concrete01"
        or kind == "Steel02"
        or kind == "Concrete02"
        or kind == "Bilin"
        or kind == "ModIMKPeakOriented"
        or kind == "Hysteretic"
        or kind == "PySimple1"
        or kind == "PySimple2"
        or kind == "TzSimple1"
        or kind == "QzSimple1"
        or kind == "Damper"
        or kind == "DamperMaterial"
        or kind == "ViscousDamper"
        or kind == "Fatigue"
        or kind == "HystereticSmooth"
        or kind == "HystereticAsym"
        or kind == "ENT"
        or kind == "Parallel"
        or kind == "Series"
        or kind == "TensionOnly"
        or kind == "InitStrainMaterial"
        or kind == "InitStressMaterial"
        or is_direct_uniaxial_kind(kind)
    )
