from std.collections import Array
from std.memory import ArcPointer
from std.os import abort
from materials.uniaxial.bar_slip import bar_slip_backbone
from materials.uniaxial.confined_concrete01 import (
    ConfinedConcreteParameters,
    ConfinedTransverseSteel,
    confined_concrete_envelope,
)
from materials.uniaxial.core import UniMaterialDef
from materials.uniaxial.multilinear import StressStrainPoint, elastic_multilinear_response
from materials.uniaxial.pinching4 import Pinching4History
from materials.uniaxial.reinforcing_steel import ReinforcingSteelHistory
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
        or kind == "BWBN"
        or kind == "Backbone"
        or kind == "BoucWenOriginal"
        or kind == "Cable"
        or kind == "Concrete01WithSITC"
        or kind == "Concrete02IS"
        or kind == "Concrete02Thermal"
        or kind == "ConcreteD"
        or kind == "ConcreteECThermal"
        or kind == "ConcretewBeta"
        or kind == "DegradingPinchedBW"
        or kind == "Elastic2"
        or kind == "ElasticPowerFunc"
        or kind == "ElasticThermal"
        or kind == "FlagShape"
        or kind == "GNG"
        or kind == "Hardening02"
        or kind == "HookGap"
        or kind == "HyperbolicGapMaterial"
        or kind == "HystereticPoly"
        or kind == "IMKPeakOriented"
        or kind == "Impact"
        or kind == "ImpactMaterial"
        or kind == "JankowskiImpact"
        or kind == "OriginCentered"
        or kind == "QzLiq1"
        or kind == "ShearPanel"
        or kind == "StainlessECThermal"
        or kind == "Steel02Thermal"
        or kind == "SteelECThermal"
        or kind == "UniaxialJ2Plasticity"
        or kind == "ASDConcrete1D"
        or kind == "ASDSteel1D"
        or kind == "ASD_SMA_3K"
        or kind == "AxialSp"
        or kind == "AxialSpHD"
        or kind == "Bilinear"
        or kind == "Bond"
        or kind == "Bond_SP01"
        or kind == "BoucWenInfill"
        or kind == "Cast"
        or kind == "CastFuse"
        or kind == "Clough"
        or kind == "CloughDamage"
        or kind == "CloughHenry"
        or kind == "Clough_Damage"
        or kind == "ConcreteL01"
        or kind == "ConcreteL01Material"
        or kind == "ConcreteSakaiKawashima"
        or kind == "ConcreteZ01"
        or kind == "ConcreteZ01Material"
        or kind == "ConcreteZBH_fitted"
        or kind == "ConcreteZBH_original"
        or kind == "ConcreteZBH_smoothed"
        or kind == "DoddRestr"
        or kind == "DoddRestrepo"
        or kind == "Dodd_Restrepo"
        or kind == "DowelType"
        or kind == "ECC01"
        or kind == "FRCC"
        or kind == "FRPConfinedConcrete02"
        or kind == "GMG_CyclicReinforcedConcrete"
        or kind == "KikuchiAikenHDR"
        or kind == "KikuchiAikenLRB"
        or kind == "LimitState"
        or kind == "Masonry"
        or kind == "Masonryt"
        or kind == "OOHysteretic"
        or kind == "PYUCLA"
        or kind == "Pinching"
        or kind == "PinchingDamage"
        or kind == "PinchingLimitState"
        or kind == "Pinching_Damage"
        or kind == "ResilienceLow"
        or kind == "ResilienceMaterialHR"
        or kind == "Restrepo"
        or kind == "SAWS"
        or kind == "SAWSMaterial"
        or kind == "SLModel"
        or kind == "SMA"
        or kind == "SPSW02"
        or kind == "SmoothPSConcrete"
        or kind == "Steel03"
        or kind == "Steel2"
        or kind == "SteelDRC"
        or kind == "SteelFractureDI"
        or kind == "SteelZ01"
        or kind == "SteelZ01Material"
        or kind == "TDConcrete"
        or kind == "TDConcreteEXP"
        or kind == "TDConcreteMC10"
        or kind == "TDConcreteMC10NL"
        or kind == "TDConcreteNL"
        or kind == "TendonL01"
        or kind == "TendonL01Material"
        or kind == "Trilinwp"
        or kind == "Trilinwp2"
        or kind == "UVCuniaxial"
        or kind == "clough"
        or kind == "pinching"
        or kind == "pinchingDamage"
        or kind == "pinching_Damage"
        or kind == "pyUCLA"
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
        or is_simple_soil_kind(kind)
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
        or kind == "Continuum"
        or kind == "Creep"
        or kind == "CreepShrinkageACI209"
        or kind == "DuctileFracture"
        or kind == "Multiplier"
        or kind == "PathIndependent"
        or kind == "Penalty"
        or kind == "SimpleFracture"
        or kind == "SimpleFractureMaterial"
        or is_direct_uniaxial_kind(kind)
    )


comptime DAMPER_DEFAULT_GAP: Float64 = 0.0
comptime DAMPER_DEFAULT_METHOD: Float64 = 1.0
comptime DAMPER_DEFAULT_REL_TOL: Float64 = 1.0e-6
comptime DAMPER_DEFAULT_ABS_TOL: Float64 = 1.0e-10
comptime DAMPER_DEFAULT_MAX_HALF: Float64 = 15.0
comptime HERTZDAMP_DEFAULT_EXPONENT: Float64 = 1.5
comptime COULOMB_DEFAULT_TOL: Float64 = 1.0e-6
comptime COULOMB_DEFAULT_OUT_TANGENT: Float64 = 1.0
comptime COULOMB_DEFAULT_METHOD: Int = 1
comptime COULOMB_DEFAULT_NUM_FLIPPED: Int = 2
comptime OIL_DAMPER_DEFAULT_FR: Float64 = 1.0
comptime OIL_DAMPER_DEFAULT_P: Float64 = 1.0
comptime PY_SIMPLE_3_DEFAULT_DASHPOT: Float64 = 0.0
comptime HARDENING_DEFAULT_ETA: Float64 = 0.0
comptime GAP_DEFAULT_ETA: Float64 = 0.0
comptime ELASTIC_PP_DEFAULT_OFFSET: Float64 = 0.0
comptime ELASTIC_MULTILINEAR_DEFAULT_ETA: Float64 = 0.0
comptime LIQUEFACTION_MISSING_TAG: Int = -1


def lower_viscous_damper(
    K: Float64,
    C: Float64,
    alpha: Float64,
    gap: Float64,
    method: Float64,
    rel_tol: Float64,
    abs_tol: Float64,
    max_half: Float64,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.ViscousDamper,
        K,
        C,
        1.0 if alpha < 0.0 else alpha,
        gap,
        method,
        rel_tol,
        abs_tol,
        max_half,
        0.0,
        0.0,
        0.0,
    )


def lower_oil_damper[
    json_order: Bool
](
    K: Float64,
    C: Float64,
    Fr: Float64,
    p: Float64,
    gap: Float64,
    method: Float64,
    rel_tol: Float64,
    abs_tol: Float64,
    max_half: Float64,
) -> UniMaterialDef:
    # Preserve max operand order for the two syntaxes, including signed zero.
    var ratio = max(p, 0.0) if json_order else max(0.0, p)
    return UniMaterialDef(
        UniMaterialTypeTag.BilinearOilDamper,
        K,
        C,
        Fr,
        ratio,
        gap,
        method,
        rel_tol,
        abs_tol,
        max_half,
        0.0,
        0.0,
    )


def lower_maxwell(
    K: Float64, C: Float64, alpha: Float64, length: Float64, return_displacement: Bool
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.Maxwell,
        K,
        C,
        1.0 if alpha < 0.0 else alpha,
        length,
        1.0 if return_displacement else 0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


def lower_hertz(Kh: Float64, damping: Float64, gap: Float64, exponent: Float64) -> UniMaterialDef:
    return UniMaterialDef(UniMaterialTypeTag.Hertzdamp, Kh, damping, -abs(gap), exponent)


def lower_viscoelastic_gap(K: Float64, C: Float64, gap: Float64) -> UniMaterialDef:
    return UniMaterialDef(UniMaterialTypeTag.ViscoelasticGap, K, C, -abs(gap), 0.0)


def lower_coulomb_damper(
    tangent: Float64,
    friction: Float64,
    tolerance: Float64,
    out_tangent: Float64,
    method: Float64,
    num_flipped: Float64,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.CoulombDamper,
        tangent,
        friction,
        tolerance,
        out_tangent,
        method,
        num_flipped,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


def lower_py_simple_3(
    pult: Float64, pyield: Float64, ke: Float64, C: Float64, dashpot: Float64
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.PySimple3,
        pult,
        pyield,
        ke,
        C,
        dashpot,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


def lower_liquefaction(
    is_py: Bool,
    soil_type: Float64,
    ultimate: Float64,
    displacement: Float64,
    drag: Float64,
    dashpot: Float64,
    residual: Float64,
    element_1: Float64,
    element_2: Float64,
    series: Float64,
    is_qz: Bool = False,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.PyLiq1 if is_py else (
            UniMaterialTypeTag.QzLiq1 if is_qz else UniMaterialTypeTag.TzLiq1
        ),
        soil_type,
        ultimate,
        displacement,
        drag,
        dashpot,
        residual,
        element_1,
        element_2,
        series,
        0.0,
        0.0,
    )


def lower_elastic_pp(
    E: Float64, positive: Float64, negative: Float64, offset: Float64
) -> UniMaterialDef:
    return UniMaterialDef(UniMaterialTypeTag.ElasticPP, E, abs(positive), -abs(negative), offset)


def lower_hardening(
    E: Float64,
    yield_stress: Float64,
    isotropic: Float64,
    kinematic: Float64,
    eta: Float64,
    drain: Bool = False,
) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.DrainHardening if drain else UniMaterialTypeTag.Hardening,
        E,
        yield_stress,
        isotropic,
        kinematic,
    )
    definition.p4 = eta
    return definition^


def lower_elastic_pp_gap[
    json_order: Bool
](E: Float64, Fy: Float64, gap: Float64, eta: Float64, damage: Bool) -> UniMaterialDef:
    var modulus = E if E != 0.0 else abs(Fy) / 0.002
    var hardening = eta
    comptime if json_order:
        if eta >= 1.0:
            hardening = 0.0
    else:
        if not (eta < 1.0):
            hardening = 0.0
    var definition = UniMaterialDef(UniMaterialTypeTag.ElasticPPGap, modulus, Fy, gap, hardening)
    definition.p4 = 1.0 if damage else 0.0
    return definition^


def lower_elastic_bilin(
    first: Float64,
    second: Float64,
    breakpoint: Float64,
    negative_first: Float64,
    negative_second: Float64,
    negative_breakpoint: Float64,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.ElasticBilin,
        first,
        second,
        abs(breakpoint),
        negative_first,
        negative_second,
        -abs(negative_breakpoint),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )


def lower_ratchet(E: Float64, travel: Float64, initial: Float64, mode: Float64) -> UniMaterialDef:
    return UniMaterialDef(UniMaterialTypeTag.Ratchet, E, travel, initial, mode)


def lower_multilinear(
    kind: String, var points: List[StressStrainPoint], eta: Float64
) -> UniMaterialDef:
    var definition: UniMaterialDef
    if kind == "ElasticMultiLinear":
        var segment = 0
        var response = elastic_multilinear_response(points, segment, 0.0, 0.0)
        definition = UniMaterialDef(
            UniMaterialTypeTag.ElasticMultiLinear, response[1], eta, Float64(segment), 0.0
        )
    else:
        definition = UniMaterialDef(
            UniMaterialTypeTag.MultiLinear, points[0].stress / points[0].strain, 0.0, 0.0, 0.0
        )
    definition.points = ArcPointer(points^)
    return definition^


def pack_hysteretic_values(kind: String, values: List[Float64]) -> Array[Float64, 24]:
    var packed = Array[Float64, 24](fill=0.0)
    if kind == "Hysteretic" and len(values) <= 13:
        for i in range(len(values)):
            var position = i if i < 2 else i + 2 if i < 6 else i + 4
            packed[position] = values[i]
        for i in range(2):
            packed[2 + i] = 0.5 * (packed[i] + packed[4 + i])
            packed[8 + i] = 0.5 * (packed[6 + i] + packed[10 + i])
    else:
        for i in range(len(values)):
            packed[i] = values[i]
    return packed^


# The no-tension OpenSees constructor sets beta to zero. Strut retains its
# historical 0.1 in the stored definition, where the tensile branch is disabled.
comptime CONCRETE04_DEFAULT_ETU: Float64 = 0.0
comptime CONCRETE04_DEFAULT_BETA: Float64 = 0.1
comptime CONCRETE_CM_DEFAULT_GAP_CLOSE: Int = 0
comptime CONCRETE_CM_DEFAULT_MONOTONIC: Int = 0
comptime STEELBRB_DEFAULT_TOLERANCE: Float64 = 1.0e-14
comptime STEELMPF_DEFAULT_A1: Float64 = 0.0
comptime STEELMPF_DEFAULT_A2: Float64 = 1.0
comptime STEELMPF_DEFAULT_A3: Float64 = 0.0
comptime STEELMPF_DEFAULT_A4: Float64 = 1.0
comptime SELFCENTERING_DEFAULT_SLIP: Float64 = 0.0
comptime SELFCENTERING_DEFAULT_BEAR: Float64 = 0.0
comptime SELFCENTERING_DEFAULT_RBEAR: Float64 = 0.0
comptime BOUCWEN_DEFAULT_TOLERANCE: Float64 = 1.0e-8
comptime BOUCWEN_DEFAULT_ITERATIONS: Int = 20


def lower_concrete06(
    fc: Float64,
    eo: Float64,
    r: Float64,
    k: Float64,
    alphaC: Float64,
    fcr: Float64,
    ecr: Float64,
    b: Float64,
    alphaT: Float64,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.Concrete06,
        -abs(fc),
        -abs(eo),
        r,
        k,
        alphaC,
        fcr,
        ecr,
        b,
        alphaT,
        0.0,
        0.0,
    )


def lower_selfcentering(
    k1: Float64,
    k2: Float64,
    ActF: Float64,
    beta: Float64,
    SlipDef: Float64,
    BearDef: Float64,
    rBear: Float64,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.SelfCentering,
        k1,
        k2,
        ActF,
        beta,
        SlipDef,
        BearDef,
        rBear,
        0.0,
        0.0,
        0.0,
        0.0,
    )


def lower_boucwen(
    alpha: Float64,
    k0: Float64,
    exponent: Float64,
    gamma: Float64,
    beta: Float64,
    A0: Float64,
    deltaA: Float64,
    deltaNu: Float64,
    deltaEta: Float64,
    tolerance: Float64,
    iterations: Float64,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.BoucWen,
        alpha,
        k0,
        exponent,
        gamma,
        beta,
        A0,
        deltaA,
        deltaNu,
        deltaEta,
        tolerance,
        iterations,
    )


def lower_concrete_cm(
    fpcc: Float64,
    epcc: Float64,
    Ec: Float64,
    rc: Float64,
    xcrn: Float64,
    ft: Float64,
    et: Float64,
    rt: Float64,
    xcrp: Float64,
    gap_close: Float64,
    monotonic: Float64,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.ConcreteCM,
        fpcc,
        epcc,
        Ec,
        rc,
        xcrn,
        ft,
        et,
        rt,
        xcrp,
        gap_close,
        monotonic,
    )


def lower_steelmpf(
    fyp: Float64,
    fyn: Float64,
    E0: Float64,
    bp: Float64,
    bn: Float64,
    R0: Float64,
    cR1: Float64,
    cR2: Float64,
    a1: Float64,
    a2: Float64,
    a3: Float64,
    a4: Float64,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.SteelMPF, fyp, fyn, E0, bp, bn, R0, cR1, cR2, a1, a2, a3, a4
    )


def lower_concrete07(
    fpc: Float64,
    epsc0: Float64,
    Ec: Float64,
    fpt: Float64,
    epst0: Float64,
    xcrp: Float64,
    xcrn: Float64,
    r: Float64,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.Concrete07, fpc, epsc0, Ec, fpt, epst0, xcrp, xcrn, r, 0.0, 0.0, 0.0
    )


def lower_steelbrb(
    E: Float64,
    sigmaY0: Float64,
    sigmaY_T: Float64,
    alpha_T: Float64,
    beta_T: Float64,
    delta_T: Float64,
    sigmaY_C: Float64,
    alpha_C: Float64,
    beta_C: Float64,
    delta_C: Float64,
    tolerance: Float64,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.SteelBRB,
        E,
        sigmaY0,
        sigmaY_T,
        alpha_T,
        beta_T,
        delta_T,
        sigmaY_C,
        alpha_C,
        beta_C,
        delta_C,
        tolerance,
    )


def lower_concrete04(
    fpc: Float64,
    epsc0: Float64,
    epscu: Float64,
    Ec: Float64,
    ft: Float64,
    etu: Float64,
    beta: Float64,
) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.Concrete04, -abs(fpc), -abs(epsc0), -abs(epscu), Ec
    )
    definition.p4 = max(ft, 0.0)
    definition.p5 = etu
    definition.p6 = beta
    return definition^


comptime BAR_SLIP_ARITY = 10
comptime BAR_SLIP_DEFAULT_DAMAGE = 1
comptime BAR_SLIP_DEFAULT_UNIT = 0


def bar_slip_unit_code(name: String) -> Int:
    var units: List[String] = ["", "mpa", "psi", "pa", "psf", "ksi", "ksf"]
    for i in range(len(units)):
        if units[i] == name:
            return i
    return -1


def lower_bar_slip(
    inputs: List[Float64], weak: Bool, column: Bool, damage: Int, unit: Int
) -> UniMaterialDef:
    var values = bar_slip_backbone(inputs, weak, column, damage, unit)
    var history = Pinching4History(values, False, damage)
    var definition = UniMaterialDef(
        UniMaterialTypeTag.BarSlip, history.initial_tangent, 0.0, Float64(damage), 0.0
    )
    definition.parameters = ArcPointer(values^)
    return definition^


def default_confined_concrete_parameters(
    section: Int, strength: Float64, modulus: Float64
) -> ConfinedConcreteParameters:
    return ConfinedConcreteParameters(
        section, abs(strength), 1.0, modulus, 0, 0.0, 0.05, 0, 0.0, 0.0, False, False, 1.0e-6, 500
    )


def lower_confined_concrete(
    params: ConfinedConcreteParameters, steel: List[ConfinedTransverseSteel]
) -> UniMaterialDef:
    var envelope, tangent, peak_strain, ultimate_strain = confined_concrete_envelope(params, steel)
    var definition = UniMaterialDef(
        UniMaterialTypeTag.ConfinedConcrete01, tangent, peak_strain, ultimate_strain, 0.0
    )
    definition.parameters = envelope
    return definition^


comptime REINFORCING_STEEL_REQUIRED_ARITY = 6
comptime REINFORCING_STEEL_PACKED_ARITY = 19


def append_reinforcing_steel_defaults(mut values: List[Float64]):
    var defaults: List[Float64] = [
        0.0,
        0.0,
        1.0,
        1.0,
        0.5,
        0.0,
        -4.46,
        0.0,
        1.0 / 3.0,
        18.0,
        4.0,
        0.0,
        0.01,
    ]
    for value in defaults:
        values.append(value)


def lower_reinforcing_steel(var values: List[Float64]) -> UniMaterialDef:
    var history = ReinforcingSteelHistory(values)
    var definition = UniMaterialDef(
        UniMaterialTypeTag.ReinforcingSteel,
        history.natural_modulus,
        0.0,
        0.0,
        0.0,
    )
    definition.parameters = ArcPointer(values^)
    return definition^


comptime IMK_BILIN_ARITY = 21
comptime IMK_PINCHING_ARITY = 25
comptime IMK_PEAK_ORIENTED_ARITY = 23
comptime MOD_IMK_PINCHING_ARITY = 26
comptime MOD_IMK_PINCHING_WITH_STIFFNESS_ARITY = 27
comptime HYSTERETIC_SM_ARITY = 37
comptime PINCHING4_SYMMETRIC_ARITY = 27
comptime PINCHING4_ASYMMETRIC_ARITY = 38
comptime STEEL4_PACKED_ARITY = 25
comptime BILIN02_ARITY = 23
comptime BILIN02_WITH_STIFFNESS_ARITY = 24

comptime STEEL_MP_DEFAULT_R0: Float64 = 20.0
comptime STEEL_MP_DEFAULT_CR1: Float64 = 18.5
comptime STEEL_MP_DEFAULT_CR2: Float64 = 0.15
comptime STEEL_MP_DEFAULT_A1: Float64 = 0.0
comptime STEEL_MP_DEFAULT_A2: Float64 = 0.0


def lower_parameterized_material[
    kind: Int
](var values: List[Float64], cycle_damage: Bool = False) -> UniMaterialDef:
    var stiffness: Float64
    var damage = 0.0
    comptime if kind == UniMaterialTypeTag.ModIMKPinching:
        if len(values) == MOD_IMK_PINCHING_ARITY:
            values.append(0.0)
        stiffness = values[0] * (1.0 + values[26])
    elif kind == UniMaterialTypeTag.HystereticSM:
        stiffness = values[0] / values[1]
    elif kind == UniMaterialTypeTag.Pinching4:
        var history = Pinching4History(values, cycle_damage)
        stiffness = history.initial_tangent
        damage = 1.0 if cycle_damage else 0.0
    elif kind == UniMaterialTypeTag.Steel4:
        stiffness = values[1]
    else:
        comptime assert (
            kind == UniMaterialTypeTag.IMKBilin
            or kind == UniMaterialTypeTag.IMKPinching
            or kind == UniMaterialTypeTag.IMKPeakOriented
        )
        stiffness = values[0]
    var definition = UniMaterialDef(kind, stiffness, damage, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    return definition^


def lower_bilin02(values: List[Float64]) -> UniMaterialDef:
    var parameters = Array[Float64, 24](fill=0.0)
    for i in range(len(values)):
        parameters[i] = values[i]
    var definition = UniMaterialDef(UniMaterialTypeTag.Bilin, parameters)
    definition.bilin.update_capping_slope = False
    return definition^


def lower_steel_mp(
    Fy: Float64,
    E0: Float64,
    b: Float64,
    R0: Float64 = STEEL_MP_DEFAULT_R0,
    cR1: Float64 = STEEL_MP_DEFAULT_CR1,
    cR2: Float64 = STEEL_MP_DEFAULT_CR2,
    a1: Float64 = STEEL_MP_DEFAULT_A1,
    a2: Float64 = STEEL_MP_DEFAULT_A2,
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.SteelMP, Fy, E0, b, R0, cR1, cR2, a1, a2, 0.0, 0.0, 0.0
    )


def _require_hysteretic_sm(condition: Bool) raises:
    if not condition:
        raise Error("unsupported builder state")


def _expand_hysteretic_sm_envelope(
    raw: List[Float64],
    direction: Float64,
    xy_order: Bool,
    mut output: List[Float64],
) raises:
    _require_hysteretic_sm(len(raw) in [4, 6, 8, 10, 12, 14])
    var strain_index = 0 if xy_order else 1
    var stress_index = 1 - strain_index
    var last = len(raw) - 2
    var left_x = direction * raw[last - 2 + strain_index]
    var right_x = direction * raw[last + strain_index]
    var left_y = direction * raw[last - 2 + stress_index]
    var right_y = direction * raw[last + stress_index]
    _require_hysteretic_sm(direction * raw[strain_index] > 0 and direction * raw[stress_index] > 0)
    var previous = direction * raw[strain_index]
    for i in range(0, len(raw), 2):
        var strain = direction * raw[i + strain_index]
        _require_hysteretic_sm(i == 0 or strain > previous)
        previous = strain
        if i < last:
            output.append(direction * raw[i + stress_index])
            output.append(strain)
    var slope = (right_y - left_y) / (right_x - left_x)
    for i in range(last // 2, 6):
        var strain = left_x + 0.1 * Float64(i + 1) * (right_x - left_x)
        output.append(left_y + (strain - left_x) * slope)
        output.append(strain)
    output.append(right_y)
    output.append(right_x)


def _append_hysteretic_sm_pair(
    mut values: List[Float64],
    pair: List[Float64],
    default: Float64,
    absolute: Bool = False,
) raises:
    _require_hysteretic_sm(len(pair) <= 2)
    var first = pair[0] if len(pair) > 0 else default
    var second = pair[1] if len(pair) == 2 else first
    values.append(abs(first) if absolute else first)
    values.append(abs(second) if absolute else second)


def lower_hysteretic_sm_envelopes(
    positive: List[Float64],
    negative: List[Float64],
    pinch: List[Float64],
    damage: List[Float64],
    beta: Float64,
    degradation: List[Float64],
    rotation: List[Float64],
    xy_order: Bool,
    deformation_limits: List[Float64] = [],
    force_limits: List[Float64] = [],
) raises -> UniMaterialDef:
    var values: List[Float64] = []
    _expand_hysteretic_sm_envelope(positive, 1.0, xy_order, values)
    if len(negative) == 0:
        for i in range(14):
            var value = values[i]
            values.append(value)
    else:
        _expand_hysteretic_sm_envelope(negative, -1.0, xy_order, values)
    _append_hysteretic_sm_pair(values, pinch, 1.0)
    _append_hysteretic_sm_pair(values, damage, 0.0)
    values.append(beta)
    _append_hysteretic_sm_pair(values, degradation, 0.0)
    _append_hysteretic_sm_pair(values, rotation, 0.0, True)
    if len(deformation_limits) or len(force_limits):
        values.append(Float64(len(deformation_limits)))
        values.extend(deformation_limits.copy())
        values.extend(force_limits.copy())
    return lower_parameterized_material[UniMaterialTypeTag.HystereticSM](values^)


def steel4_default_values(fy: Float64, stiffness: Float64) -> List[Float64]:
    var ultimate = 1.0e8 * fy
    var values: List[Float64] = [
        fy,
        stiffness,
        0.0,
        50.0,
        0.1,
        0.15,
        0.0,
        50.0,
        0.1,
        0.15,
        0.0,
        1.0,
        0.0,
        50.0,
        0.0,
        0.0,
        1.0,
        0.0,
        50.0,
        ultimate,
        50.0,
        ultimate,
        50.0,
        50.0,
        0.0,
    ]
    return values^


comptime ELASTIC_DEFAULT_VISCOSITY: Float64 = 0.0
comptime ENT_DEFAULT_A: Float64 = 0.0
comptime ENT_DEFAULT_B: Float64 = 1.0
comptime VISCOUS_DEFAULT_EXPONENT: Float64 = 1.0
comptime SOIL_DEFAULT_DRAG: Float64 = 0.0
comptime SOIL_DEFAULT_DASHPOT: Float64 = 0.0
comptime SMOOTH_HYSTERETIC_DEFAULT_BETA: Float64 = 0.0
comptime SMOOTH_HYSTERETIC_DEFAULT_GAMMA: Float64 = 0.0


def normalize_viscous_exponent(alpha: Float64) -> Float64:
    return alpha if alpha >= 0.0 else VISCOUS_DEFAULT_EXPONENT


def steel01_accepts_arity(kind: String, count: Int) -> Bool:
    return count == 3 or (kind == "Steel01" and count == 7)


def is_simple_soil_kind(kind: String) -> Bool:
    return kind in ("PySimple1", "PySimple2", "TzSimple1", "TzSimple2", "QzSimple1", "QzSimple2")


def simple_soil_accepts_arity(kind: String, count: Int) -> Bool:
    var minimum = 4 if kind in ("PySimple1", "PySimple2") else 3
    var maximum = 4 if kind in ["TzSimple1", "TzSimple2"] else 5
    return count >= minimum and (count <= maximum or kind in ["TzSimple2", "QzSimple2"])


def lower_elastic(
    modulus: Float64, eta: Float64, negative_modulus: Float64, asymmetric: Bool
) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.Elastic,
        modulus,
        eta,
        negative_modulus,
        1.0 if asymmetric else 0.0,
    )


def lower_ent(modulus: Float64, a: Float64, b: Float64) -> UniMaterialDef:
    return UniMaterialDef(UniMaterialTypeTag.ENT, modulus, a, b, 0.0)


def lower_viscous(coefficient: Float64, exponent: Float64) -> UniMaterialDef:
    if exponent != VISCOUS_DEFAULT_EXPONENT:
        abort("Viscous currently requires alpha = 1")
    return UniMaterialDef(UniMaterialTypeTag.Viscous, coefficient, 0.0, 0.0, 0.0)


def lower_steel01[
    validate: Bool, allow_softening: Bool = False
](
    thermal: Bool,
    Fy: Float64,
    E0: Float64,
    b: Float64,
    a1: Float64,
    a2: Optional[Float64],
    a3: Float64,
    a4: Optional[Float64],
) -> UniMaterialDef:
    comptime if validate:
        if Fy <= 0.0:
            abort("Steel01 Fy must be > 0")
        if E0 <= 0.0:
            abort("Steel01 E0 must be > 0")
        if b >= 1.0:
            abort("Steel01 b must be < 1")
        if b < 0.0 and (thermal or not allow_softening):
            abort("Steel01 b must be nonnegative in this analysis")
    var tag = UniMaterialTypeTag.Steel01Thermal if thermal else UniMaterialTypeTag.Steel01
    var definition = UniMaterialDef(tag, Fy, E0, b, a1)
    definition.p4 = a2.or_else(1.0)
    definition.p5 = a3
    definition.p6 = a4.or_else(1.0)
    return definition^


def lower_simple_soil(
    kind: String,
    soil_type: Int,
    ultimate: Float64,
    disp50: Float64,
    drag: Float64,
    dashpot: Float64,
) -> UniMaterialDef:
    var tag = UniMaterialTypeTag.PySimple1
    var p3 = drag
    var p4 = dashpot
    if kind == "PySimple2":
        tag = UniMaterialTypeTag.PySimple2
    elif kind in ["TzSimple1", "TzSimple2"]:
        tag = UniMaterialTypeTag.TzSimple2 if kind == "TzSimple2" else UniMaterialTypeTag.TzSimple1
        p3 = dashpot
        p4 = 0.0
    elif kind in ["QzSimple1", "QzSimple2"]:
        tag = UniMaterialTypeTag.QzSimple2 if kind == "QzSimple2" else UniMaterialTypeTag.QzSimple1
    return UniMaterialDef(
        tag, Float64(soil_type), ultimate, disp50, p3, p4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    )


def lower_smooth_hysteretic(
    kind: String,
    ka: Float64,
    kb: Float64,
    fbar: Float64,
    beta1: Float64,
    beta2: Float64,
    gamma: Float64,
) -> UniMaterialDef:
    if ka <= 0.0 or kb >= ka or fbar <= 0.0:
        abort(kind + " requires ka > 0, kb < ka, and fbar > 0")
    var tag = (
        UniMaterialTypeTag.HystereticAsym if kind
        == "HystereticAsym" else UniMaterialTypeTag.HystereticSmooth
    )
    var definition = UniMaterialDef(tag, ka, kb, fbar, beta1)
    definition.p4 = beta2
    definition.p5 = gamma
    return definition^


def lower_concrete[
    concrete02: Bool, validate: Bool, compare_harness: Bool = False
](
    input_fpc: Float64,
    input_epsc0: Float64,
    input_fpcu: Float64,
    input_epscu: Float64,
    tension: Optional[Tuple[Float64, Float64, Float64]] = None,
    partial_tension: Bool = False,
) -> UniMaterialDef:
    var fpc = input_fpc
    var epsc0 = input_epsc0
    var fpcu = input_fpcu
    var epscu = input_epscu
    if fpc > 0.0:
        fpc = -fpc
    if epsc0 > 0.0:
        epsc0 = -epsc0
    if fpcu > 0.0:
        fpcu = -fpcu
    if epscu > 0.0:
        epscu = -epscu
    comptime if validate:
        var kind = "Concrete02" if concrete02 else "Concrete01"
        if fpc >= 0.0:
            abort(kind + " fpc must be < 0")
        if epsc0 >= 0.0:
            abort(kind + " epsc0 must be < 0")
        if epscu >= 0.0:
            abort(kind + " epscu must be < 0")
        if epscu >= epsc0:
            abort(kind + " epscu must be < epsc0")
        if fpcu > 0.0 or fpcu < fpc:
            abort(kind + " fpcu must be between fpc and 0")
    comptime if not concrete02:
        return UniMaterialDef(UniMaterialTypeTag.Concrete01, fpc, epsc0, fpcu, epscu)
    comptime if validate:
        if partial_tension:
            abort("Concrete02 requires rat, ft, Ets together")
    var rat = 0.1
    var ft = 0.1 * fpc
    # The micro comparison previously negated unconditionally, including at signed zero.
    comptime if compare_harness:
        ft = -0.1 * fpc
    else:
        if ft < 0.0:
            ft = -ft
    var ets = 0.1 * fpc / epsc0
    if tension:
        rat, ft, ets = tension.value()
    comptime if validate:
        if rat == 1.0:
            abort("Concrete02 rat must not be 1")
        if ets < 0.0 or (ets == 0.0 and ft != 0.0):
            abort("Concrete02 Ets must be > 0 when ft is nonzero")
    return UniMaterialDef(
        UniMaterialTypeTag.Concrete02, fpc, epsc0, fpcu, epscu, rat, ft, ets, 0.0, 0.0, 0.0, 0.0
    )


def lower_envelope_material[tag: Int](values: Array[Float64, 24]) -> UniMaterialDef:
    return UniMaterialDef(tag, values)


def planar_initial_modulus(
    kind: String,
    E: Float64,
    E0: Float64,
    fpc: Float64,
    epsc0: Float64,
    values: Array[Float64, 24],
    direct_modulus: Float64,
) raises -> Float64:
    if kind in ["Elastic", "ElasticPP"]:
        return E
    if kind in ["Steel01", "Steel02", "SteelMPF"]:
        return E0
    if kind in ["Concrete01", "Concrete02"] and epsc0 != 0.0:
        return abs(2.0 * fpc / epsc0)
    if kind in ["Bilin", "ModIMKPeakOriented"]:
        return values[0] * (1.0 + values[23])
    if kind == "Hysteretic":
        return values[0] / values[1]
    if kind in ["IMKBilin", "IMKPinching", "ElasticBilin"]:
        return direct_modulus
    if kind == "ViscousDamper":
        return 0.0
    raise Error("unsupported material for planar eigen stiffness")
