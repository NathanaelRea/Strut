from materials.uniaxial.catalogue import (
    BAR_SLIP_ARITY,
    BAR_SLIP_DEFAULT_DAMAGE,
    BAR_SLIP_DEFAULT_UNIT,
    BILIN02_ARITY,
    BILIN02_WITH_STIFFNESS_ARITY,
    BOUCWEN_DEFAULT_ITERATIONS,
    BOUCWEN_DEFAULT_TOLERANCE,
    CONCRETE04_DEFAULT_BETA,
    CONCRETE04_DEFAULT_ETU,
    CONCRETE_CM_DEFAULT_GAP_CLOSE,
    CONCRETE_CM_DEFAULT_MONOTONIC,
    COULOMB_DEFAULT_METHOD,
    COULOMB_DEFAULT_NUM_FLIPPED,
    COULOMB_DEFAULT_OUT_TANGENT,
    COULOMB_DEFAULT_TOL,
    DAMPER_DEFAULT_ABS_TOL,
    DAMPER_DEFAULT_GAP,
    DAMPER_DEFAULT_MAX_HALF,
    DAMPER_DEFAULT_METHOD,
    DAMPER_DEFAULT_REL_TOL,
    ELASTIC_DEFAULT_VISCOSITY,
    ELASTIC_PP_DEFAULT_OFFSET,
    ENT_DEFAULT_A,
    ENT_DEFAULT_B,
    GAP_DEFAULT_ETA,
    HARDENING_DEFAULT_ETA,
    HERTZDAMP_DEFAULT_EXPONENT,
    IMK_BILIN_ARITY,
    IMK_PINCHING_ARITY,
    LIQUEFACTION_MISSING_TAG,
    MOD_IMK_PINCHING_ARITY,
    MOD_IMK_PINCHING_WITH_STIFFNESS_ARITY,
    OIL_DAMPER_DEFAULT_FR,
    OIL_DAMPER_DEFAULT_P,
    PINCHING4_ASYMMETRIC_ARITY,
    PINCHING4_SYMMETRIC_ARITY,
    PY_SIMPLE_3_DEFAULT_DASHPOT,
    SELFCENTERING_DEFAULT_BEAR,
    SELFCENTERING_DEFAULT_RBEAR,
    SELFCENTERING_DEFAULT_SLIP,
    SMOOTH_HYSTERETIC_DEFAULT_BETA,
    SMOOTH_HYSTERETIC_DEFAULT_GAMMA,
    SOIL_DEFAULT_DASHPOT,
    SOIL_DEFAULT_DRAG,
    STEELBRB_DEFAULT_TOLERANCE,
    STEELMPF_DEFAULT_A1,
    STEELMPF_DEFAULT_A2,
    STEELMPF_DEFAULT_A3,
    STEELMPF_DEFAULT_A4,
    append_reinforcing_steel_defaults,
    bar_slip_unit_code,
    default_confined_concrete_parameters,
    is_simple_soil_kind,
    lower_concrete07,
    lower_coulomb_damper,
    lower_hertz,
    lower_liquefaction,
    lower_oil_damper,
    lower_py_simple_3,
    lower_steelbrb,
    lower_viscoelastic_gap,
    sand_cpt_arity,
    simple_soil_accepts_arity,
    steel01_accepts_arity,
    steel02_accepts_arity,
    steel02_fatigue_arity,
    steel4_default_values,
)
from ..reply import Reply
from std.math import sqrt
from materials.uniaxial.confined_concrete01 import (
    ConfinedTransverseSteel,
)
from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, expect, require, doubles, optional_number
from engine_api.builder.materials import (
    add_elastic_material,
    add_elastic_pp_material,
    add_ent,
    add_steel01,
    add_steel02,
    add_concrete,
    add_soil_spring,
    add_viscous,
    add_viscous_damper,
    add_hardening,
    add_gap,
    add_elastic_bilin,
    add_ratchet,
    add_concrete04,
    add_concrete06,
    add_steelmpf,
    add_selfcentering,
    add_boucwen,
    add_concrete_cm,
    add_material_wrapper,
    add_composite_material,
    add_hysteretic_values,
    add_smooth_hysteretic,
    add_hysteretic_sm,
    add_multilinear,
    add_parameterized_material,
    add_direct_uniaxial,
    add_bar_slip,
    add_bilin02,
    add_maxwell,
    add_sand_cpt,
    add_steel02_fatigue,
    add_steel_mp,
    add_confined_concrete,
)


def handle[A: CommandArgs](mut s: CaseBuilder, command: String, args: A) raises -> Reply:
    var n = args.count()
    if command == "uniaxialMaterial":
        expect(n >= 3, "uniaxialMaterial expects type and tag")
        var kind = args.word(1)
        var tag = args.integer(2)
        require(
            tag not in s.materials_state.material_tags,
            "uniaxial material redefinition for tag " + String(tag),
        )
        if kind == "Elastic":
            expect(4 <= n <= 6, "Elastic expects tag E ?eta? ?Eneg?")
            var negative_modulus: Optional[Float64] = None
            if n == 6:
                negative_modulus = args.number(5)
            add_elastic_material(
                s,
                tag,
                args.number(3),
                optional_number(args, n, 4, ELASTIC_DEFAULT_VISCOSITY),
                negative_modulus,
            )
        elif kind == "ElasticPP":
            expect(5 <= n <= 7, "ElasticPP expects tag E epsyP ?epsyN? ?eps0?")
            var positive = args.number(4)
            var negative = optional_number(args, n, 5, -positive)
            var offset = optional_number(args, n, 6, ELASTIC_PP_DEFAULT_OFFSET)
            add_elastic_pp_material(s, tag, args.number(3), positive, negative, offset)
        elif kind == "ENT":
            expect(4 <= n <= 6, kind + " has an invalid number of parameters")
            add_ent(
                s,
                tag,
                args.number(3),
                optional_number(args, n, 4, ENT_DEFAULT_A),
                optional_number(args, n, 5, ENT_DEFAULT_B),
                n == 6,
            )
        elif kind == "Steel01" or kind == "Steel01Thermal":
            require(
                kind != "Steel01Thermal" or n != 10, "Steel01Thermal isotropic hardening parameters"
            )
            expect(
                steel01_accepts_arity(kind, n - 3),
                kind + " has an invalid number of parameters",
            )
            add_steel01(
                s,
                tag,
                kind,
                args.number(3),
                args.number(4),
                args.number(5),
                doubles(args, 6, n),
            )
        elif kind == "Steel02":
            expect(steel02_accepts_arity(n - 3), kind + " has an invalid number of parameters")
            add_steel02(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                doubles(args, 6, n),
            )
        elif kind == "Concrete01" or kind == "Concrete02":
            require(kind != "Concrete02" or n != 7, "Concrete02 without rat, ft and Ets")
            expect(
                n >= (7 if kind == "Concrete01" else 10),
                kind + " has an invalid number of parameters",
            )
            var limit = 7 if kind == "Concrete01" else 10
            add_concrete(
                s,
                tag,
                kind,
                args.number(3),
                args.number(4),
                args.number(5),
                args.number(6),
                optional_number(args, limit, 7, 0.0),
                optional_number(args, limit, 8, 0.0),
                optional_number(args, limit, 9, 0.0),
            )
        elif is_simple_soil_kind(kind):
            expect(
                simple_soil_accepts_arity(kind, n - 3),
                kind + " has an invalid number of parameters",
            )
            var drag = SOIL_DEFAULT_DRAG
            var dashpot = optional_number(args, n, 6, SOIL_DEFAULT_DASHPOT)
            if kind != "TzSimple1":
                drag = dashpot
                dashpot = optional_number(args, n, 7, SOIL_DEFAULT_DASHPOT)
            add_soil_spring(
                s,
                tag,
                kind,
                args.integer(3),
                args.number(4),
                args.number(5),
                drag,
                dashpot,
            )
        elif kind in ["QbSandCPT", "TzSandCPT"]:
            expect(sand_cpt_arity(kind, n - 3), kind + " parameter count")
            add_sand_cpt(s, tag, kind, doubles(args, 3, n))
        elif kind in ["PyLiq1", "TzLiq1"]:
            liquefaction(s, n, args, tag, kind)
        elif kind == "PySimple3":
            expect(n >= 7, "PySimple3 expects tag pult pyield ke C ?dashpot?")
            require(n <= 8, "PySimple3 trailing arguments")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                lower_py_simple_3(
                    args.number(3),
                    args.number(4),
                    args.number(5),
                    args.number(6),
                    optional_number(args, n, 7, PY_SIMPLE_3_DEFAULT_DASHPOT),
                ),
            )
        elif kind in ["Maxwell", "MaxwellMaterial"]:
            expect(n >= 7, "Maxwell expects tag K C alpha L ?-returnD?")
            require(n <= 8, "Maxwell trailing arguments")
            var displacement = n == 8 and args.word(7) in ["-returnD", "-D"]
            var p = doubles(args, 3, 7)
            add_maxwell(s, tag, p[0], p[1], p[2], p[3], displacement)
        elif kind == "Hertzdamp":
            expect(n >= 6, "Hertzdamp expects tag Kh xiNorm gap ?n?")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                lower_hertz(
                    args.number(3),
                    args.number(4),
                    args.number(5),
                    optional_number(args, n, 6, HERTZDAMP_DEFAULT_EXPONENT),
                ),
            )
        elif kind == "CoulombDamper":
            add_coulomb_damper(s, tag, n, args)
        elif kind in ["Damper", "DamperMaterial"]:
            expect(n >= 4, "Damper expects tag material")
            add_material_wrapper(s, tag, "Damper", args.integer(3))
        elif kind == "ViscoelasticGap":
            expect(n >= 6, "ViscoelasticGap expects tag K C gap")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                lower_viscoelastic_gap(
                    args.number(3),
                    args.number(4),
                    args.number(5),
                ),
            )
        elif kind == "BilinearOilDamper":
            expect(n in [5, 7, 8, 12], "BilinearOilDamper expects 2, 4, 5 or 9 parameters")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                lower_oil_damper[False](
                    args.number(3),
                    args.number(4),
                    optional_number(args, n, 5, OIL_DAMPER_DEFAULT_FR),
                    optional_number(args, n, 6, OIL_DAMPER_DEFAULT_P),
                    optional_number(args, n, 7, DAMPER_DEFAULT_GAP),
                    optional_number(args, n, 8, DAMPER_DEFAULT_METHOD),
                    optional_number(args, n, 9, DAMPER_DEFAULT_REL_TOL),
                    optional_number(args, n, 10, DAMPER_DEFAULT_ABS_TOL),
                    optional_number(args, n, 11, DAMPER_DEFAULT_MAX_HALF),
                ),
            )
        elif kind == "BarSlip":
            bar_slip(s, n, args, tag)
        elif kind == "Viscous":
            expect(n in [5, 6], kind + " has an invalid number of parameters")
            if n == 6:
                # Validate minVel, which the typed JSON input currently drops.
                _ = args.number(5)
            add_viscous(s, tag, args.number(3), args.number(4))
        elif kind == "ViscousDamper":
            expect(n in [6, 7, 11], kind + " has an invalid number of parameters")
            add_viscous_damper(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                optional_number(args, n, 6, DAMPER_DEFAULT_GAP),
                optional_number(args, n, 7, DAMPER_DEFAULT_METHOD),
                optional_number(args, n, 8, DAMPER_DEFAULT_REL_TOL),
                optional_number(args, n, 9, DAMPER_DEFAULT_ABS_TOL),
                optional_number(args, n, 10, DAMPER_DEFAULT_MAX_HALF),
            )
        elif kind == "Hardening":
            expect(n >= 7, kind + " has an invalid number of parameters")
            add_hardening(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                args.number(6),
                optional_number(args, n, 7, HARDENING_DEFAULT_ETA),
            )
        elif kind == "ElasticPPGap":
            expect(6 <= n <= 8, kind + " has an invalid number of parameters")
            var mode = args.word(7) if n == 8 else "noDamage"
            expect(
                mode in ["damage", "Damage", "noDamage", "NoDamage"],
                "ElasticPPGap expects damage or noDamage",
            )
            add_gap(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                optional_number(args, n, 6, GAP_DEFAULT_ETA),
                mode in ["damage", "Damage"],
            )
        elif kind == "ElasticBilin" or kind == "ElasticBilinear":
            expect(n in [6, 9], kind + " has an invalid number of parameters")
            var first = args.number(3)
            var second = args.number(4)
            var breakpoint = args.number(5)
            add_elastic_bilin(
                s,
                tag,
                first,
                second,
                breakpoint,
                optional_number(args, n, 6, first),
                optional_number(args, n, 7, second),
                optional_number(args, n, 8, breakpoint),
            )
        elif kind == "Ratchet":
            expect(n == 7, kind + " has an invalid number of parameters")
            add_ratchet(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                args.integer(6),
            )
        elif kind == "Concrete04":
            expect(n in [7, 9, 10], kind + " has an invalid number of parameters")
            var ft: Optional[Float64] = None
            if n >= 9:
                ft = args.number(7)
            add_concrete04(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                args.number(6),
                ft,
                optional_number(args, n, 8, CONCRETE04_DEFAULT_ETU),
                optional_number(args, n, 9, CONCRETE04_DEFAULT_BETA),
            )
        elif kind == "Concrete07":
            expect(n >= 11, "Concrete07 expects eight parameters")
            var p = doubles(args, 3, 11)
            add_direct_uniaxial(
                s,
                tag,
                kind,
                lower_concrete07(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]),
            )
        elif kind in ["ConfinedConcrete01", "ConfinedConcrete"]:
            add_confined(s, tag, n, args)
        elif kind == "Concrete06":
            expect(n == 12, kind + " has an invalid number of parameters")
            add_concrete06(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                args.number(6),
                args.number(7),
                args.number(8),
                args.number(9),
                args.number(10),
                args.number(11),
            )
        elif kind == "Steel02Fatigue":
            expect(
                steel02_fatigue_arity(n - 3),
                "Steel02Fatigue expects 9, 12, 16, or 17 parameters",
            )
            add_steel02_fatigue(s, tag, doubles(args, 3, n))
        elif kind == "SteelBRB":
            expect(n in [13, 14], "SteelBRB expects 10 parameters and optional tolerance")
            var p = doubles(args, 3, 13)
            add_direct_uniaxial(
                s,
                tag,
                kind,
                lower_steelbrb(
                    p[0],
                    p[1],
                    p[2],
                    p[3],
                    p[4],
                    p[5],
                    p[6],
                    p[7],
                    p[8],
                    p[9],
                    optional_number(args, n, 13, STEELBRB_DEFAULT_TOLERANCE),
                ),
            )
        elif kind == "SteelMP":
            expect(n >= 6 and (n <= 8 or n >= 11), "incomplete SteelMP parameters")
            add_steel_mp(s, tag, doubles(args, 3, 11 if n >= 11 else 6))
        elif kind == "SteelMPF":
            expect(n in [11, 15], kind + " has an invalid number of parameters")
            add_steelmpf(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                args.number(6),
                args.number(7),
                args.number(8),
                args.number(9),
                args.number(10),
                optional_number(args, n, 11, STEELMPF_DEFAULT_A1),
                optional_number(args, n, 12, STEELMPF_DEFAULT_A2),
                optional_number(args, n, 13, STEELMPF_DEFAULT_A3),
                optional_number(args, n, 14, STEELMPF_DEFAULT_A4),
            )
        elif kind == "SelfCentering":
            expect(7 <= n <= 10, kind + " has an invalid number of parameters")
            add_selfcentering(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                args.number(6),
                optional_number(args, n, 7, SELFCENTERING_DEFAULT_SLIP),
                optional_number(args, n, 8, SELFCENTERING_DEFAULT_BEAR),
                optional_number(args, n, 9, SELFCENTERING_DEFAULT_RBEAR),
            )
        elif kind == "BoucWen":
            expect(12 <= n <= 14, kind + " has an invalid number of parameters")
            var iterations = args.integer(13) if n == 14 else BOUCWEN_DEFAULT_ITERATIONS
            add_boucwen(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                args.number(6),
                args.number(7),
                args.number(8),
                args.number(9),
                args.number(10),
                args.number(11),
                optional_number(args, n, 12, BOUCWEN_DEFAULT_TOLERANCE),
                iterations,
            )
        elif kind == "ConcreteCM":
            expect(n in [12, 13, 14], kind + " has an invalid number of parameters")
            if n == 14:
                require(args.word(12) == "-GapClose", "ConcreteCM option " + args.word(12))
            var gap_close = args.integer(13) if n == 14 else CONCRETE_CM_DEFAULT_GAP_CLOSE
            var monotonic = args.integer(12) if n == 13 else CONCRETE_CM_DEFAULT_MONOTONIC
            add_concrete_cm(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                args.number(6),
                args.number(7),
                args.number(8),
                args.number(9),
                args.number(10),
                args.number(11),
                gap_close,
                monotonic,
            )
        elif kind in [
            "MinMax",
            "Fatigue",
            "TensionOnly",
            "InitStrain",
            "InitStrainMaterial",
            "InitStress",
            "InitStressMaterial",
        ]:
            parse_wrapper(s, args, n, tag, kind)
        elif kind == "Parallel" or kind == "Series":
            parse_composite(s, args, n, tag, kind)
        elif kind == "Bilin02":
            expect(
                n - 3 in [BILIN02_ARITY, BILIN02_WITH_STIFFNESS_ARITY],
                "Bilin02 expects 23 or 24 parameters",
            )
            add_bilin02(s, tag, doubles(args, 3, n))
        elif kind == "ModIMKPinching":
            expect(
                n - 3 in [MOD_IMK_PINCHING_ARITY, MOD_IMK_PINCHING_WITH_STIFFNESS_ARITY],
                "ModIMKPinching expects 26 or 27 parameters",
            )
            add_parameterized_material(s, tag, kind, doubles(args, 3, n))
        elif kind in ["Bilin", "ModIMKPeakOriented", "Hysteretic"]:
            var count = n - 3
            expect(
                count in [12, 13, 16, 17] if kind == "Hysteretic" else count in [23, 24],
                kind + " has an invalid number of parameters",
            )
            add_hysteretic_values(s, tag, kind, doubles(args, 3, n))
        elif kind == "HystereticSmooth" or kind == "HystereticAsym":
            var end = 7 if kind == "HystereticSmooth" else 9
            expect(end <= n <= end + 1, kind + " has an invalid number of parameters")
            var ka = args.number(3)
            var kb = args.number(4)
            var fbar = args.number(5)
            expect(
                ka > 0 and kb < ka and fbar > 0, kind + " requires ka > 0, kb < ka, and fbar > 0"
            )
            add_smooth_hysteretic(
                s,
                tag,
                kind,
                ka,
                kb,
                fbar,
                args.number(6),
                optional_number(args, end, 7, SMOOTH_HYSTERETIC_DEFAULT_BETA),
                optional_number(args, end, 8, SMOOTH_HYSTERETIC_DEFAULT_GAMMA),
                n > end and args.word(end) == "-alpha",
            )
        elif kind in ["MultiLinear", "ElasticMultiLinear"]:
            parse_multilinear(s, args, n, tag, kind)
        elif kind in ["IMKBilin", "IMKPinching"]:
            expect(
                n - 3 == (IMK_BILIN_ARITY if kind == "IMKBilin" else IMK_PINCHING_ARITY),
                kind + " has an invalid number of parameters",
            )
            add_parameterized_material(s, tag, kind, doubles(args, 3, n))
        elif kind == "Pinching4":
            expect(
                n - 4 in [PINCHING4_SYMMETRIC_ARITY, PINCHING4_ASYMMETRIC_ARITY],
                "Pinching4 expects 27 or 38 numbers and a damage mode",
            )
            var mode = args.word(n - 1)
            var cycle = mode in ["cycle", "Cycle", "DamageCycle", "damageCycle"]
            require(
                cycle or mode in ["energy", "Energy", "DamageEnergy", "damageEnergy"],
                "Pinching4 damage mode " + mode,
            )
            add_parameterized_material(s, tag, kind, doubles(args, 3, n - 1), cycle)
        elif kind == "ReinforcingSteel":
            parse_reinforcing_steel(s, args, n, tag)
        elif kind == "HystereticSM":
            parse_hysteretic_sm(s, args, n, tag)
        elif kind == "Steel4":
            parse_steel4(s, args, n, tag)
        else:
            require(False, "uniaxial material " + kind)
        return Reply(clear=True)
    return Reply()


def liquefaction[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, tag: Int, kind: String) raises:
    var py = kind == "PyLiq1"
    var end = 9 if py else 7
    expect(n >= end + 2, kind + " expects soil parameters and element tags or -timeSeries")
    require(n == end + 2, kind + " trailing arguments")
    var element_1 = LIQUEFACTION_MISSING_TAG
    var element_2 = LIQUEFACTION_MISSING_TAG
    var series = LIQUEFACTION_MISSING_TAG
    if args.token(end) == "-timeSeries":
        series = args.integer(end + 1)
    else:
        element_1 = args.integer(end)
        element_2 = args.integer(end + 1)
    add_direct_uniaxial(
        s,
        tag,
        kind,
        lower_liquefaction(
            py,
            Float64(args.integer(3)),
            args.number(4),
            args.number(5),
            args.number(6) if py else 0.0,
            args.number(7 if py else 6),
            args.number(8) if py else 0.0,
            Float64(element_1),
            Float64(element_2),
            Float64(series),
        ),
    )


def bar_slip[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, tag: Int) raises:
    expect(
        n - BAR_SLIP_ARITY in [5, 7],
        "BarSlip expects ten numeric parameters, bond and location, and optional damage and units",
    )
    var bond = args.word(13).lower()
    var location = args.word(14).lower()
    expect(bond in ["strong", "weak"], "invalid BarSlip bond")
    expect(
        location in ["beam", "beamtop", "beambot", "beambottom", "column"],
        "invalid BarSlip location",
    )
    var damage = BAR_SLIP_DEFAULT_DAMAGE
    var unit = BAR_SLIP_DEFAULT_UNIT
    if n == BAR_SLIP_ARITY + 7:
        var mode = args.word(15).lower()
        expect(mode in ["nodamage", "damage1", "damage2"], "invalid BarSlip damage mode")
        damage = 0 if mode == "nodamage" else 2 if mode == "damage2" else 1
        var name = args.word(16).lower()
        unit = bar_slip_unit_code(name)
        expect(unit > 0, "invalid BarSlip units")
    add_bar_slip(s, tag, doubles(args, 3, 13), bond == "weak", location == "column", damage, unit)


def parse_wrapper[
    A: CommandArgs
](mut s: CaseBuilder, args: A, n: Int, tag: Int, kind: String) raises:
    expect(n >= 4, kind + " expects an existing material tag")
    var base = args.integer(3)
    expect(base in s.materials_state.material_tags, kind + " requires an existing material")
    if kind in ["InitStress", "InitStressMaterial", "InitStrain", "InitStrainMaterial"]:
        expect(n == 5, kind + " expects a material tag and initial offset")
        var canonical = (
            "InitStressMaterial" if kind
            in ["InitStress", "InitStressMaterial"] else "InitStrainMaterial"
        )
        add_material_wrapper(s, tag, canonical, base, args.number(4))
        return
    if kind == "TensionOnly":
        expect(n == 4, "TensionOnly expects tag existingMaterial")
    elif kind == "MinMax":
        expect(n in [4, 6, 8], "MinMax expects tag existingMaterial ?-min strain? ?-max strain?")
    else:
        expect(n % 2 == 0, "Fatigue expects option/value pairs")
    var minimum = -1.0e16
    var maximum = 1.0e16
    var scale = 0.191
    var limit = 1.0
    var slope = -0.458
    for i in range(4, n, 2):
        var option = args.word(i)
        require(
            option in ["-min", "-max"] or (kind == "Fatigue" and option in ["-E0", "-m", "-Dmax"]),
            kind + " option " + option,
        )
        var value = args.number(i + 1)
        if option == "-min":
            minimum = value
        elif option == "-max":
            maximum = value
        elif option == "-E0":
            scale = value
        elif option == "-Dmax":
            limit = value
        else:
            slope = value
    add_material_wrapper(s, tag, kind, base, 0.0, minimum, maximum, scale, limit, slope)


def parse_composite[
    A: CommandArgs
](mut s: CaseBuilder, args: A, n: Int, tag: Int, kind: String) raises:
    var children: List[Int] = []
    var factors: List[Float64] = []
    var iterations = 1
    var tolerance = 1.0e-10
    for i in range(3, n):
        var token = args.token(i)
        if kind == "Parallel" and token == "-factors":
            expect(n - i - 1 == len(children), "Parallel requires one factor per material")
            factors = doubles(args, i + 1, n)
            break
        if kind == "Series" and token == "-iter":
            expect(i + 3 == n, "Series -iter expects maxIterations and tolerance")
            iterations = args.integer(i + 1)
            tolerance = args.number(i + 2)
            break
        var child = args.integer(i)
        expect(
            child in s.materials_state.material_tags, kind + " requires existing child materials"
        )
        children.append(child)
    expect(len(children) > 0, kind + " requires existing child materials")
    add_composite_material(s, tag, kind, children, factors, iterations, tolerance)


def parse_multilinear[
    A: CommandArgs
](mut s: CaseBuilder, args: A, n: Int, tag: Int, kind: String) raises:
    var deformations: List[Float64] = []
    var forces: List[Float64] = []
    var eta = 0.0
    expect(n >= 7, kind + " expects at least two points")
    if kind == "MultiLinear":
        expect(n % 2 == 1, "MultiLinear expects strain/stress pairs")
        for i in range(3, n, 2):
            deformations.append(args.number(i))
            forces.append(args.number(i + 1))
    else:
        var first = 3
        if args.token(first) != "-strain":
            eta = args.number(first)
            first += 1
        expect(args.word(first) == "-strain", "ElasticMultiLinear expects -strain")
        var split = first + (n - first) // 2
        expect(
            n >= first + 6 and (n - first) % 2 == 0 and args.word(split) == "-stress",
            "ElasticMultiLinear expects equally sized -strain and -stress lists",
        )
        deformations = doubles(args, first + 1, split)
        forces = doubles(args, split + 1, n)
    add_multilinear(s, tag, kind, deformations, forces, eta)


def parse_reinforcing_steel[A: CommandArgs](mut s: CaseBuilder, args: A, n: Int, tag: Int) raises:
    expect(n >= 9, "ReinforcingSteel expects tag fy fu Es Esh esh eult")
    var values = doubles(args, 3, 9)
    append_reinforcing_steel_defaults(values)
    var i = 9
    while i < n:
        var option = args.word(i)
        var start: Int
        var count: Int
        if option == "-GABuck":
            start, count = 7, 4
            values[6] = 1.0
        elif option == "-DMBuck":
            start, count = 7, 2
            values[6] = 2.0
        elif option == "-CMFatigue":
            start, count = 11, 3
        elif option == "-MPCurveParams":
            start, count = 14, 3
        elif option == "-IsoHard":
            start, count = 17, 2
        else:
            require(False, "ReinforcingSteel option " + option)
            return
        expect(
            i + count < n, "ReinforcingSteel " + option + " expects " + String(count) + " numbers"
        )
        for j in range(count):
            values[start + j] = args.number(i + j + 1)
        if option == "-DMBuck":
            expect(
                0.75 <= values[8] <= 1.0,
                "ReinforcingSteel -DMBuck alpha must be between 0.75 and 1.0",
            )
        i += count + 1
    add_parameterized_material(s, tag, "ReinforcingSteel", values^)


def parse_steel4[A: CommandArgs](mut s: CaseBuilder, args: A, n: Int, tag: Int) raises:
    expect(n >= 5, "Steel4 expects tag Fy E0")
    var fy = args.number(3)
    var stiffness = args.number(4)
    var values = steel4_default_values(fy, stiffness)
    var asymmetric = False
    var i = 5
    while i < n:
        var option = args.word(i)
        i += 1
        if option == "-asym":
            asymmetric = True
            continue
        if option == "-mem" or option == "-init":
            expect(i < n, "Steel4 " + option + " expects a value")
            if option == "-mem":
                var memory = args.integer(i)
                expect(memory >= 0, "Steel4 -mem expects a nonnegative size")
                values[23] = Float64(memory)
            else:
                values[24] = args.number(i)
            i += 1
            continue
        var start: Int
        var positive: Int
        var negative: Int
        if option == "-kin":
            start, positive, negative = 2, 4, 4
        elif option == "-iso":
            start, positive, negative = 10, 5, 4
        elif option == "-ult":
            start, positive, negative = 19, 2, 2
        else:
            require(False, "Steel4 option " + option)
            return
        var count = positive + negative if asymmetric else positive
        expect(i + count <= n, "Steel4 " + option + " expects " + String(count) + " numbers")
        for j in range(count):
            values[start + j] = args.number(i + j)
        if not asymmetric:
            for j in range(negative):
                values[start + positive + j] = values[start + j]
        i += count
    add_parameterized_material(s, tag, "Steel4", values^)


def read_numeric_prefix[A: CommandArgs](args: A, n: Int, mut i: Int, mut values: List[Float64]):
    while i < n:
        try:
            values.append(args.number(i))
        except:
            return
        i += 1


def parse_hysteretic_sm[A: CommandArgs](mut s: CaseBuilder, args: A, n: Int, tag: Int) raises:
    var positional: List[Float64] = []
    var groups: List[List[Float64]] = [[], [], [], [], [], []]
    var beta = 0.0
    var xy_order = False
    var i = 3
    read_numeric_prefix(args, n, i, positional)
    while i < n:
        var raw = args.word(i)
        var flag = String(raw[byte=1:]) if raw.startswith("-") else raw
        i += 1
        if flag in ["XYorder", "xyOrder"]:
            xy_order = True
            continue
        var index: Int
        if flag in ["posEnv", "Env", "env", "posEnvXY", "EnvXY", "envXY"]:
            index = 0
            xy_order = xy_order or flag in ["posEnvXY", "EnvXY", "envXY"]
        elif flag in ["negEnv", "negEnvXY"]:
            index = 1
        elif flag == "pinch":
            index = 2
        elif flag == "damage":
            index = 3
        elif flag == "degEnv":
            index = 4
        elif flag == "rotY":
            index = 5
        elif flag == "beta":
            var values: List[Float64] = []
            read_numeric_prefix(args, n, i, values)
            expect(len(values) == 1, "HystereticSM beta expects one number")
            beta = values[0]
            continue
        else:
            require(False, "HystereticSM option " + raw)
            return
        var start = i
        read_numeric_prefix(args, n, i, groups[index])
        expect(i > start, "HystereticSM " + raw + " expects numbers")

    if len(positional) > 0:
        var count = len(positional)
        if count % 2 == 1:
            count -= 1
            beta = positional[count]
        var envelope_size = (count - 4) // 2
        expect(
            count >= 12 and count % 4 == 0 and envelope_size <= 14,
            (
                "HystereticSM positional form expects equal envelopes, pinch, damage, and optional"
                " beta"
            ),
        )
        for j in range(envelope_size):
            groups[0].append(positional[j])
            groups[1].append(positional[envelope_size + j])
        for j in range(2):
            groups[2].append(positional[count - 4 + j])
            groups[3].append(positional[count - 2 + j])
    add_hysteretic_sm(
        s, tag, groups[0], groups[1], groups[2], groups[3], beta, groups[4], groups[5], xy_order
    )


def add_coulomb_damper[A: CommandArgs](mut builder: CaseBuilder, tag: Int, n: Int, args: A) raises:
    expect(n >= 5, "CoulombDamper expects tangent and friction force")
    var tangent = args.number(3)
    var friction = args.number(4)
    var tolerance = COULOMB_DEFAULT_TOL
    var damp_out_tangent = COULOMB_DEFAULT_OUT_TANGENT
    var method = COULOMB_DEFAULT_METHOD
    var num_flipped = COULOMB_DEFAULT_NUM_FLIPPED
    var i = 5
    while i < n:
        var option = args.word(i)
        i += 1
        if option == "-reduceFc":
            method = 2
        elif i < n and option == "-tol":
            tolerance = args.number(i)
            i += 1
        elif i < n and option == "-numFlipped":
            num_flipped = args.integer(i)
            i += 1
        elif i < n and option == "-dampOutTangent":
            damp_out_tangent = args.number(i)
            if damp_out_tangent > 0.0:
                method = 3
            i += 1
    add_direct_uniaxial(
        builder,
        tag,
        "CoulombDamper",
        lower_coulomb_damper(
            tangent,
            friction,
            tolerance,
            damp_out_tangent,
            Float64(method),
            Float64(num_flipped),
        ),
    )


def _confined_word[A: CommandArgs](args: A, n: Int, mut i: Int) raises -> String:
    expect(i < n, "ConfinedConcrete01 missing section or option")
    var value = args.word(i)
    i += 1
    return value^


def _confined_number[A: CommandArgs](args: A, n: Int, mut i: Int) raises -> Float64:
    expect(i < n, "ConfinedConcrete01 missing numeric parameter")
    var value = args.number(i)
    i += 1
    return value


def _confined_reinforcement[
    A: CommandArgs
](args: A, n: Int, mut i: Int, length: Float64,) raises -> ConfinedTransverseSteel:
    expect(i + 6 <= n, "ConfinedConcrete01 incomplete transverse reinforcement")
    var p = doubles(args, i, i + 6)
    i += 6
    return ConfinedTransverseSteel(length, p[0], p[1], p[2], p[3], p[4], p[5])


def add_confined[A: CommandArgs](mut builder: CaseBuilder, tag: Int, n: Int, args: A) raises:
    var i = 3
    var shape = _confined_word(args, n, i)
    var section: Int
    if shape == "S1" or shape == "s1":
        section = 1
    elif shape == "S2" or shape == "s2":
        section = 2
    elif shape == "S3" or shape == "s3":
        section = 3
    elif shape == "S4a" or shape == "s4a":
        section = 41
    elif shape == "S4b" or shape == "s4b":
        section = 42
    elif shape == "S5" or shape == "s5":
        section = 5
    elif shape == "C" or shape == "c":
        section = 6
    elif shape == "R" or shape == "r":
        section = 7
    else:
        require(False, "ConfinedConcrete01 section " + shape)
        return

    var strength = _confined_number(args, n, i)
    var modulus = _confined_number(args, n, i)
    var params = default_confined_concrete_parameters(section, strength, modulus)
    var ultimate = _confined_word(args, n, i)
    if ultimate == "-scott" or ultimate == "-Scott":
        params.ultimate_mode = 1
    else:
        if ultimate == "-gamma":
            params.ultimate_mode = 2
        params.ultimate = abs(_confined_number(args, n, i))
    var poisson = _confined_word(args, n, i)
    if poisson == "-varub" or poisson == "-varUB":
        params.poisson_mode = 1
    elif poisson == "-varnoub" or poisson == "-varNoUB":
        params.poisson_mode = 2
    else:
        params.poisson = _confined_number(args, n, i)

    var first_length = _confined_number(args, n, i) / 2.0
    var lengths = List[Float64]()
    if section == 2 or section == 3:
        lengths.append(first_length * sqrt(2.0) / 2.0)
    elif section == 5 or section == 42:
        lengths.append(first_length)
    if section == 41 or section == 42 or section == 7:
        lengths.append(_confined_number(args, n, i) / 2.0)
    if section == 41:
        lengths.append(first_length)
        lengths.append(_confined_number(args, n, i) / 2.0)
    var external = _confined_reinforcement(args, n, i, first_length)
    var steel: List[ConfinedTransverseSteel] = [external]
    for i in range(len(lengths)):
        var internal = external
        internal.half_length = lengths[i]
        if section == 2:
            internal.area = external.area * sqrt(2.0) / 2.0 / 2.0
            internal.inertia = 0.0
        steel.append(internal)
    params.longitudinal_diameter = _confined_number(args, n, i)

    while i < n:
        var option = _confined_word(args, n, i)
        if option == "-stRatio":
            params.strength_ratio = _confined_number(args, n, i)
            if params.strength_ratio < 0.0 or params.strength_ratio > 1.0:
                raise Error("ConfinedConcrete01 -stRatio must lie between zero and one")
        elif option == "-epscuLimit":
            params.ultimate_limit = _confined_number(args, n, i)
        elif option == "-internal" or option == "-internalT":
            if section != 2 and section != 3 and section != 5 and section != 41 and section != 42:
                raise Error("ConfinedConcrete01 -internal requires S2, S3, S4a, S4b, or S5")
            var index = len(steel) - 1
            var length = steel[index].half_length
            var internal = _confined_reinforcement(args, n, i, length)
            if section == 2:
                internal.area = internal.diameter * sqrt(2.0) / 2.0 / 2.0
                internal.inertia = 0.0
            steel[index] = internal
        elif option == "-wrap":
            var cover = _confined_number(args, n, i)
            var area = _confined_number(args, n, i)
            var spacing = _confined_number(args, n, i)
            var yield_stress = _confined_number(args, n, i)
            var elastic_modulus = _confined_number(args, n, i)
            var wrap = ConfinedTransverseSteel(
                steel[0].half_length + steel[0].diameter / 2.0 + cover,
                0.0,
                spacing,
                yield_stress,
                elastic_modulus,
                1.0,
                1.0,
            )
            wrap.area = area
            steel.append(wrap)
            if section == 7:
                var other = wrap
                other.half_length = steel[1].half_length + steel[1].diameter / 2.0 + cover
                steel.append(other)
        elif option == "-gravel":
            params.gravel = True
        elif option == "-silica":
            params.silica = True
        elif option == "-tol":
            params.tolerance = _confined_number(args, n, i)
        elif option == "-maxNumIter":
            expect(i < n, "ConfinedConcrete01 expects max iterations")
            params.max_iterations = args.integer(i)
            i += 1
        else:
            require(False, "ConfinedConcrete01 option " + option)

    add_confined_concrete(builder, tag, params, steel)
