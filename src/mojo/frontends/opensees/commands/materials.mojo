from .asd_concrete_1d import parse_asd_concrete_1d
from .limit_state import add_limit_state, add_pinching_limit_state
from .asd_steel_1d import parse_asd_steel_1d
from materials.uniaxial.snap_cyclic import (
    snap_cyclic_mode,
    snap_cyclic_numeric_count,
    snap_cyclic_linked_damage,
)
from solver.run_case.input_types import MaterialInput
from solver.run_case.loader import continuum_uniaxial_definition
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
from elements.joint2d_damage import Joint2DDamageDef
from materials.uniaxial.hysteretic_poly import hysteretic_poly_definition
from materials.uniaxial.ductile_fracture import (
    ductile_fracture_option_names,
    ductile_fracture_option_defaults,
)
from materials.uniaxial.core import (
    gmg_cyclic_reinforced_concrete_definition,
    ductile_fracture_properties,
    UniMaterialDef,
    elastic_power_definition,
    origin_centered_definition,
    concrete02_is_definition,
    kikuchi_aiken_definition,
    ecc01_definition,
    cast_definition,
    spsw02_definition,
    frcc_definition,
    shear_panel_definition,
    frp_confined_concrete02_definition,
    dodd_restr_definition,
    steel_drc_definition,
    oo_hysteretic_branch,
    oo_hysteretic_definition,
    sl_model_definition,
    masonry_definition,
    dowel_type_definition,
    dodd_restrepo_definition,
    snap_bilinear_definition,
    snap_cyclic_definition,
    smooth_ps_concrete_definition,
    saws_definition,
    bond_sp01_definition,
    concrete02_thermal_definition,
    gng_definition,
    elastic_thermal_definition,
    bwbn_definition,
    trilinwp_definition,
    axial_spring_definition,
    concrete_d_definition,
    concrete_beta_definition,
    uvc_uniaxial_definition,
    asd_sma_definition,
    resilience_hr_definition,
    resilience_low_definition,
    steel2_definition,
    steel03_definition,
    steel_z01_definition,
    tendon_l01_definition,
    concrete_z01_definition,
    td_concrete_definition,
    concrete_zbh_definition,
    thermal_steel_definition,
    td_concrete_parameter_count,
    bouc_wen_infill_definition,
    sma_definition,
    steel_fracture_di_definition,
    degrading_pinched_bw_definition,
    hyperbolic_gap_definition,
)
from tag_types import UniMaterialTypeTag
from ..args import CommandArgs, expect, require, doubles, optional_number
from engine_api.builder.materials import (
    add_asd_steel_slip,
    add_elastic_material,
    add_material,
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
    add_creep_wrapper,
    add_penalty_material,
    add_ductile_fracture,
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


def handle[
    A: CommandArgs
](mut s: CaseBuilder, command: String, args: A, python_semantics: Bool = False) raises -> Reply:
    var n = args.count()
    if command == "uniaxialMaterial":
        expect(n >= 3, "uniaxialMaterial expects type and tag")
        var kind = args.word(1)
        if kind == "Hardening2":
            kind = "Hardening"
        elif kind == "BilinMaterial":
            kind = "Bilin"
        elif kind == "MinMaxMaterial":
            kind = "MinMax"
        var tag = args.integer(2)
        require(
            tag not in s.materials_state.uniaxial_tags,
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
        elif kind == "Continuum":
            expect(n >= 4, "Continuum expects tag ndMatTag")
            var base = args.integer(3)
            var found = False
            for source in s.input.materials:
                if source.id == base and source.nd_material:
                    _ = continuum_uniaxial_definition(source)
                    found = True
                    break
            expect(found, "Continuum nD material not found")
            var material = MaterialInput()
            material.id = tag
            material.type = "Continuum"
            material.base_material = base
            add_material(s, material)
        elif kind == "ElasticThermal":
            expect(n >= 5, "ElasticThermal expects tag E alpha ?softening? ?eta? ?Eneg?")
            var softening = args.token(5) if n > 5 else ""
            var mode = 0
            if softening in ["-SteelSoft", "-SSoft", "-sSoft"]:
                mode = 1
            elif softening in ["-ConcreteSoft", "-CSoft", "-cSoft"]:
                mode = 2
            add_direct_uniaxial(
                s,
                tag,
                kind,
                elastic_thermal_definition(
                    args.number(3),
                    args.number(4),
                    optional_number(args, n, 6, 0.0),
                    optional_number(args, n, 7, 0.0),
                    mode,
                ),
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
        elif kind in ["pyUCLA", "PYUCLA"]:
            expect(n == 7, "pyUCLA expects soilType, pult, y50 and Cd")
            var soil_type = args.integer(3)
            add_direct_uniaxial(
                s,
                tag,
                "pyUCLA",
                UniMaterialDef(
                    UniMaterialTypeTag.PyUCLA,
                    args.number(4),
                    args.number(5),
                    args.number(6),
                    Float64(soil_type),
                ),
            )
        elif kind == "Steel2":
            add_direct_uniaxial(s, tag, kind, steel2_definition(doubles(args, 3, n)))
        elif kind == "Steel02Thermal":
            expect(n in [6, 9, 13, 14], kind + " has an invalid number of parameters")
            add_direct_uniaxial(s, tag, kind, thermal_steel_definition(kind, doubles(args, 3, n)))
        elif kind == "SteelECThermal" or kind == "StainlessECThermal":
            expect(
                n in [6, 7, 10, 11] if kind == "SteelECThermal" else n in [7, 8],
                kind + " has an invalid number of parameters",
            )
            var named_grade = kind == "StainlessECThermal" or n in [7, 11]
            var grade = args.word(3) if named_grade else ""
            var values = doubles(args, 4 if named_grade else 3, n)
            add_direct_uniaxial(s, tag, kind, thermal_steel_definition(kind, values, grade))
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
        elif kind == "UniaxialJ2Plasticity":
            expect(n >= 7, "UniaxialJ2Plasticity expects tag E sigmaY Hkin Hiso")
            # The factory checks the number of inputs without reading any coefficients.
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(UniMaterialTypeTag.UniaxialJ2Plasticity, 0.0, 0.0, 0.0, 0.0),
            )
        elif kind == "Concrete01WithSITC":
            expect(n >= 7, "Concrete01WithSITC expects tag fpc epsc0 fpcu epscu ?endStrainSITC?")
            var definition = UniMaterialDef(
                UniMaterialTypeTag.Concrete01WithSITC,
                -abs(args.number(3)),
                -abs(args.number(4)),
                -abs(args.number(5)),
                -abs(args.number(6)),
            )
            definition.p4 = optional_number(args, n, 7, 0.03)
            add_direct_uniaxial(s, tag, kind, definition^)
        elif kind == "ConcreteECThermal":
            expect(n == 10, "ConcreteECThermal expects tag fpc epsc0 fpcu epscu rat ft Ets")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                concrete02_thermal_definition(
                    doubles(args, 3, 10), UniMaterialTypeTag.ConcreteECThermal
                ),
            )
        elif kind == "Concrete02Thermal":
            expect(n == 10, "Concrete02Thermal expects tag fpc epsc0 fpcu epscu rat ft Ets")
            add_direct_uniaxial(s, tag, kind, concrete02_thermal_definition(doubles(args, 3, 10)))
        elif kind in ["Creep", "CreepShrinkageACI209"]:
            require(python_semantics, "uniaxialMaterial " + kind)
            var wrapped = n == 12
            var revised = kind == "CreepShrinkageACI209"
            expect(
                wrapped or n == (15 if revised else 17),
                kind + " expects a wrapped material with eight creep values or built-in concrete",
            )
            var base = -1
            var concrete = SIMD[DType.float64, 4](0.0)
            var start = 4
            if wrapped:
                base = args.integer(3)
            else:
                var modulus = args.number(6 if revised else 7)
                concrete = SIMD[DType.float64, 4](
                    modulus, args.number(3), args.number(4), args.number(5)
                )
                start = 7 if revised else 9
            add_creep_wrapper(s, tag, kind, base, doubles(args, start, start + 8), concrete)
        elif kind == "Concrete02IS":
            expect(n in [8, 11], "Concrete02IS expects tag E0 fpc epsc0 fpcu epscu ?rat ft Ets?")
            var values = doubles(args, 3, n)
            add_direct_uniaxial(s, tag, kind, concrete02_is_definition(values))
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
            if kind not in ["TzSimple1", "TzSimple2"]:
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
        elif kind in ["PyLiq1", "TzLiq1", "QzLiq1"]:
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
        elif kind == "Hertzdamp" or (kind == "HertzDamp" and python_semantics):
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
        elif kind in ["Hardening", "Hardening02"]:
            expect(n >= 7, kind + " has an invalid number of parameters")
            add_hardening(
                s,
                tag,
                args.number(3),
                args.number(4),
                args.number(5),
                args.number(6),
                optional_number(args, n, 7, HARDENING_DEFAULT_ETA) if kind == "Hardening" else 0.0,
                drain=kind == "Hardening02",
            )
        elif kind == "GNG":
            expect(n >= 6, "GNG expects tag E sigY P ?eta?")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                gng_definition(
                    args.number(3), args.number(4), args.number(5), optional_number(args, n, 6, 0.0)
                ),
            )
        elif kind == "HookGap":
            expect(n >= 5, "HookGap expects tag E gap or tag E gapNeg gapPos")
            var gap = args.number(4)
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.HookGap,
                    args.number(3),
                    -abs(gap),
                    optional_number(args, n, 5, gap),
                    0.0,
                ),
            )
        elif kind in ["ImpactMaterial", "Impact"]:
            expect(n >= 7, "ImpactMaterial expects tag K1 K2 deltaY gap")
            add_direct_uniaxial(
                s,
                tag,
                "ImpactMaterial",
                UniMaterialDef(
                    UniMaterialTypeTag.ImpactMaterial,
                    args.number(3),
                    args.number(4),
                    -abs(args.number(5)),
                    -abs(args.number(6)),
                ),
            )
        elif kind == "JankowskiImpact":
            expect(n >= 7, "JankowskiImpact expects tag Kh xi mEff gap ?n?")
            var definition = UniMaterialDef(
                UniMaterialTypeTag.JankowskiImpact,
                args.number(3),
                args.number(4),
                args.number(5),
                -abs(args.number(6)),
            )
            definition.p4 = optional_number(args, n, 7, 1.5)
            add_direct_uniaxial(s, tag, kind, definition^)
        elif kind == "ElasticPowerFunc":
            expect(7 <= n <= 134, "ElasticPowerFunc expects tag ?eta? -coeff c ... -exp e ...")
            var start = 4 if n % 2 == 0 else 3
            var terms = (n - start - 2) // 2
            var exponent_flag = start + 1 + terms
            expect(
                args.word(start) in ["-coeff", "-coefficient", "-coefficients"],
                "ElasticPowerFunc expects -coeff",
            )
            expect(
                args.word(exponent_flag) in ["-exp", "-exponent", "-exponents"],
                "ElasticPowerFunc expects -exp",
            )
            var eta = args.number(3) if start == 4 else 0.0
            var values = doubles(args, start + 1, exponent_flag)
            for i in range(exponent_flag + 1, n):
                values.append(args.number(i))
            add_direct_uniaxial(s, tag, kind, elastic_power_definition(values^, eta))
        elif kind == "OriginCentered":
            expect(n == 9, "OriginCentered expects tag f1 e1 f2 e2 f3 e3")
            add_direct_uniaxial(s, tag, kind, origin_centered_definition(doubles(args, 3, n)))
        elif kind == "Cable":
            expect(n == 7, "Cable expects tag prestress E effectiveUnitWeight elementLength")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.Cable,
                    args.number(3),
                    args.number(4),
                    args.number(5),
                    args.number(6),
                ),
            )
        elif kind == "Elastic2":
            expect(n in [4, 5], "Elastic2 expects tag E ?eta?")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.Elastic2,
                    args.number(3),
                    optional_number(args, n, 4, 0.0),
                    0.0,
                    0.0,
                ),
            )
        elif kind == "FlagShape":
            expect(n >= 6, "FlagShape expects tag E fy Eh ?beta?")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.FlagShape,
                    args.number(3),
                    args.number(4),
                    args.number(5),
                    optional_number(args, n, 6, 0.0),
                ),
            )
        elif kind == "HyperbolicGapMaterial":
            expect(n >= 8, "HyperbolicGapMaterial expects tag Kmax Kur Rf Fult gap")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                hyperbolic_gap_definition(
                    args.number(3), args.number(4), args.number(5), args.number(6), args.number(7)
                ),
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
        elif kind == "Backbone":
            expect(n >= 4, "Backbone expects tag backboneTag ?multiplier?")
            var base = args.integer(3)
            expect(
                base in s.materials_state.backbones,
                "unknown hysteretic backbone tag " + String(base),
            )
            var definition = s.materials_state.backbones[base]
            definition.p1 = optional_number(args, n, 4, 1.0)
            definition.p0 *= definition.p1
            add_direct_uniaxial(s, tag, kind, definition^)
        elif kind == "DegradingPinchedBW":
            expect(n >= 22, "DegradingPinchedBW expects tag, 18 properties and an iteration count")
            var parameters = doubles(args, 3, 21)
            parameters.append(Float64(args.integer(21)))
            add_direct_uniaxial(s, tag, kind, degrading_pinched_bw_definition(parameters^))
        elif kind in ["ConcreteZBH_original", "ConcreteZBH_smoothed", "ConcreteZBH_fitted"]:
            var end = 23 if kind == "ConcreteZBH_fitted" else 21
            expect(n >= end, kind + " has an invalid number of parameters")
            add_direct_uniaxial(s, tag, kind, concrete_zbh_definition(kind, doubles(args, 3, end)))
        elif kind in ["SteelZ01", "SteelZ01Material"]:
            expect(n in [7, 9], kind + " expects tag fy E0 fpc rho ?ac rc?")
            add_direct_uniaxial(s, tag, "SteelZ01", steel_z01_definition(doubles(args, 3, n)))
        elif kind in ["TendonL01", "TendonL01Material"]:
            expect(n in [8, 10], kind + " expects tag fpy Eps fpu rho epsp ?ac rc?")
            add_direct_uniaxial(s, tag, "TendonL01", tendon_l01_definition(doubles(args, 3, n)))
        elif kind in ["ConcreteL01", "ConcreteL01Material"]:
            expect(n >= 5, kind + " expects tag fpc epsc0")
            add_direct_uniaxial(
                s, tag, "ConcreteL01", concrete_z01_definition(args.number(3), args.number(4), True)
            )
        elif kind in ["ConcreteZ01", "ConcreteZ01Material"]:
            expect(n >= 5, kind + " expects tag fpc epsc0")
            add_direct_uniaxial(
                s, tag, "ConcreteZ01", concrete_z01_definition(args.number(3), args.number(4))
            )
        elif kind == "Steel03":
            expect(n == 9 or n >= 13, "Steel03 expects tag Fy E b R0 cR1 cR2 ?a1 a2 a3 a4?")
            add_direct_uniaxial(s, tag, kind, steel03_definition(doubles(args, 3, min(n, 13))))
        elif kind in [
            "TDConcrete",
            "TDConcreteEXP",
            "TDConcreteNL",
            "TDConcreteMC10",
            "TDConcreteMC10NL",
        ]:
            expect(n == 3 + td_concrete_parameter_count(kind), kind + " argument count")
            add_direct_uniaxial(s, tag, kind, td_concrete_definition(kind, doubles(args, 3, n)))
        elif kind == "BoucWenInfill":
            expect(
                n >= 18,
                (
                    "BoucWenInfill expects tag mass alpha beta0 eta0 n k xy deltak deltaf psi Zs As"
                    " epsp tol maxNumIter"
                ),
            )
            var properties = doubles(args, 3, 17)
            properties.append(Float64(args.integer(17)))
            add_direct_uniaxial(s, tag, kind, bouc_wen_infill_definition(properties^))
        elif kind == "ResilienceLow":
            expect(n == 8, "ResilienceLow expects tag PY DPmax Pmax Ke Kd")
            add_direct_uniaxial(s, tag, kind, resilience_low_definition(doubles(args, 3, n)))
        elif kind == "ResilienceMaterialHR":
            expect(n == 10, "ResilienceMaterialHR expects tag DY PY DPmax Pmax Ke Kd coefficient")
            add_direct_uniaxial(s, tag, kind, resilience_hr_definition(doubles(args, 3, n)))
        elif kind == "SMA":
            expect(n >= 9, "SMA expects tag E eps_L sig_AM_s sig_AM_f sig_MA_s sig_MA_f")
            add_direct_uniaxial(s, tag, kind, sma_definition(doubles(args, 3, 9)))
        elif kind == "ASD_SMA_3K":
            expect(n >= 7, "ASD_SMA_3K expects tag k1 k2 k3 sigF ?beta?")
            add_direct_uniaxial(s, tag, kind, asd_sma_definition(doubles(args, 3, min(n, 8))))
        elif kind == "KikuchiAikenHDR" or kind == "KikuchiAikenLRB":
            parse_kikuchi_aiken(s, args, n, tag, kind)
        elif kind == "ECC01":
            expect(n >= 17, "ECC01 expects tag and fourteen material properties")
            add_direct_uniaxial(s, tag, kind, ecc01_definition(doubles(args, 3, 17)))
        elif kind == "Cast" or kind == "CastFuse":
            expect(n == 17, kind + " expects tag and fourteen material properties")
            add_direct_uniaxial(s, tag, kind, cast_definition(doubles(args, 3, 17)))
        elif kind == "Bilinear":
            expect(n >= 15, "Bilinear expects nine properties and three damage tags")
            var damage = parse_snap_damage(s, args, 12, 3)
            add_direct_uniaxial(
                s, tag, kind, snap_bilinear_definition(doubles(args, 3, 12), damage)
            )
        elif snap_cyclic_mode(kind) >= 0:
            var mode = snap_cyclic_mode(kind)
            var stop = 3 + snap_cyclic_numeric_count(mode)
            var count = 4 if snap_cyclic_linked_damage(mode) else 0
            expect(n >= stop + count, kind + " expects its material properties and damage tags")
            var damage = parse_snap_damage(s, args, stop, count)
            add_direct_uniaxial(
                s, tag, kind, snap_cyclic_definition(mode, doubles(args, 3, stop), damage)
            )
        elif kind == "SPSW02":
            parse_spsw02(s, args, n, tag)
        elif kind == "ConcreteSakaiKawashima":
            expect(n == 6, "ConcreteSakaiKawashima expects tag E0 sigCC epsCC")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.ConcreteSakaiKawashima,
                    args.number(3),
                    args.number(4),
                    args.number(5),
                    0.0,
                ),
            )
        elif kind in ["Dodd_Restrepo", "DoddRestrepo", "Restrepo"]:
            expect(
                10 <= n <= 12,
                kind + " expects tag Fy Fsu ESH ESU Youngs ESHI FSHI <OmegaFac> <Conv>",
            )
            add_direct_uniaxial(s, tag, kind, dodd_restrepo_definition(doubles(args, 3, n)))
        elif kind == "DowelType":
            expect(n >= 20, "DowelType expects eleven hysteresis properties and an envelope")
            var values = doubles(args, 3, 14)
            values.extend(doubles(args, 15, n))
            add_direct_uniaxial(s, tag, kind, dowel_type_definition(args.word(14), values^))
        elif kind in ["Masonry", "Masonryt"]:
            expect(n >= 24, kind + " expects 21 numeric properties")
            add_direct_uniaxial(
                s, tag, kind, masonry_definition(doubles(args, 3, 24), kind == "Masonryt")
            )
        elif kind == "SLModel":
            expect(n >= 19, "SLModel expects 16 numeric properties")
            add_direct_uniaxial(s, tag, kind, sl_model_definition(doubles(args, 3, 19)))
        elif kind == "OOHysteretic":
            expect(n >= 7, "OOHysteretic expects backbone, unloading, stiffness and strength tags")
            var positive = args.integer(3)
            var values = parse_oo_branch(s, args, 3)
            if n >= 11:
                values.extend(parse_oo_branch(s, args, 7))
            else:
                values.extend(values.copy())
            var pinch_strain = args.number(n - 2) if n in [9, 13] else 0.0
            var pinch_force = args.number(n - 1) if n in [9, 13] else 1.0
            var initial = s.materials_state.backbones[positive].p0
            add_direct_uniaxial(
                s, tag, kind, oo_hysteretic_definition(values^, initial, pinch_strain, pinch_force)
            )
        elif kind == "ASDConcrete1D":
            add_direct_uniaxial(s, tag, kind, parse_asd_concrete_1d(args, n))
        elif kind == "LimitState":
            add_limit_state(s, tag, args, n)
        elif kind in ["PinchingLimitState", "PinchingLimitStateMaterial"]:
            add_pinching_limit_state(s, tag, args, n)
        elif kind == "ASDSteel1D":
            var parsed_steel = parse_asd_steel_1d(args, n)
            if parsed_steel[1] >= 0:
                add_asd_steel_slip(s, tag, parsed_steel[1], parsed_steel[0])
            else:
                add_direct_uniaxial(s, tag, kind, parsed_steel[0])
        elif kind == "GMG_CyclicReinforcedConcrete":
            expect(n == 34, "GMG_CyclicReinforcedConcrete expects tag and 31 parameters")
            add_direct_uniaxial(
                s, tag, kind, gmg_cyclic_reinforced_concrete_definition(doubles(args, 3, n))
            )
        elif kind == "SteelDRC":
            expect(n >= 8, "SteelDRC expects tag Es fy eu fu esh and optional flags")
            var values = doubles(args, 3, 8)
            values.extend([3.0, 0.0, 0.0, -1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
            var index = 8
            while index < n:
                var flag = args.word(index).lower()
                index += 1
                expect(index < n, "missing SteelDRC value for " + flag)
                if flag == "-psh":
                    values[5] = args.number(index)
                elif flag == "-shpoint":
                    expect(index + 1 < n, "SteelDRC -shPoint expects esh1 and fsh1")
                    values[6] = args.number(index)
                    index += 1
                    values[7] = args.number(index)
                elif flag == "-fractstrain":
                    values[8] = args.number(index)
                elif flag in ["-omegafactor", "-omegafac"]:
                    values[9] = args.number(index)
                elif flag == "-bausch":
                    values[10] = Float64(args.integer(index))
                elif flag == "-stiffoutput":
                    values[11] = Float64(args.integer(index))
                elif flag == "-viscousdamper":
                    expect(
                        index + 1 < n, "SteelDRC -viscousDamper expects a coefficient and exponent"
                    )
                    values[12] = args.number(index)
                    index += 1
                    values[13] = args.number(index)
                elif flag == "-dfu":
                    values[14] = args.number(index)
                else:
                    raise Error("unknown SteelDRC option " + flag)
                index += 1
            add_direct_uniaxial(s, tag, kind, steel_drc_definition(values^))
        elif kind == "DoddRestr":
            expect(
                n in [12, 15],
                "DoddRestr expects tag E0 fy esh esh1 fsh1 esu fsu Pmajor Pminor <slcf tlcf Dcrit>",
            )
            add_direct_uniaxial(s, tag, kind, dodd_restr_definition(doubles(args, 3, n)))
        elif kind == "FRPConfinedConcrete02":
            expect(
                n in [9, 12, 14],
                "FRPConfinedConcrete02 expects fc0 Ec ec0, optional confinement, then ft Ets Unit",
            )
            var values = doubles(args, 3, 6)
            var start = 6
            if n == 12:
                expect(
                    args.word(6) == "-Ultimate", "FRPConfinedConcrete02 expects -Ultimate fcc ecu"
                )
                start = 7
            elif n == 14:
                expect(
                    args.word(6) == "-JacketC",
                    "FRPConfinedConcrete02 expects -JacketC t Efrp eps_h_rup R",
                )
                start = 7
            values.extend(doubles(args, start, n))
            add_direct_uniaxial(s, tag, kind, frp_confined_concrete02_definition(values^))
        elif kind == "FRCC":
            expect(n >= 27, "FRCC expects tag and twenty-four material properties")
            add_direct_uniaxial(s, tag, kind, frcc_definition(doubles(args, 3, 27)))
        elif kind == "SmoothPSConcrete":
            expect(6 <= n <= 9, kind + " expects tag fc fu Ec <eps0> <epsu> <eta>")
            add_direct_uniaxial(s, tag, kind, smooth_ps_concrete_definition(doubles(args, 3, n)))
        elif kind in ["SAWS", "SAWSMaterial"]:
            expect(n >= 13, kind + " expects tag F0 FI dU S0 R1 R2 R3 R4 alpha beta")
            add_direct_uniaxial(s, tag, kind, saws_definition(doubles(args, 3, 13)))
        elif kind == "Bond_SP01" or kind == "Bond":
            expect(n in [9, 13], kind + " expects tag fy sy fu su b R <Cd db fc la>")
            add_direct_uniaxial(s, tag, kind, bond_sp01_definition(doubles(args, 3, n)))
        elif kind == "SteelFractureDI":
            expect(n == 18, "SteelFractureDI expects tag and fifteen material properties")
            add_direct_uniaxial(s, tag, kind, steel_fracture_di_definition(doubles(args, 3, n)))
        elif kind == "UVCuniaxial":
            expect(n >= 10, "UVCuniaxial expects tag E fy QInf b DInf a N and backstress pairs")
            var count = args.integer(9)
            expect(0 <= count <= 8 and n >= 10 + 2 * count, "UVCuniaxial invalid backstress count")
            var parameters = doubles(args, 3, 9)
            parameters.append(Float64(count))
            for i in range(10, 10 + 2 * count):
                parameters.append(args.number(i))
            add_direct_uniaxial(s, tag, kind, uvc_uniaxial_definition(parameters))
        elif kind == "ConcretewBeta":
            expect(n >= 14, "ConcretewBeta requires eleven envelope properties")
            var values = doubles(args, 3, 14)
            values.extend([0.5, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            var index = 14
            while index < n:
                var option = args.word(index)
                index += 1
                var first: Int
                var count = 1
                if option == "-lambda":
                    first = 11
                elif option == "-alpha":
                    first = 12
                elif option == "-beta":
                    first = 13
                    count = 4
                elif option == "-M":
                    first = 17
                elif option == "-E":
                    first = 18
                elif option == "-conf":
                    first = 19
                    count = 2
                else:
                    raise Error("invalid ConcretewBeta option " + option)
                expect(index + count <= n, "missing ConcretewBeta property for " + option)
                for j in range(count):
                    values[first + j] = args.number(index + j)
                index += count
            add_direct_uniaxial(s, tag, kind, concrete_beta_definition(values^))
        elif kind == "ConcreteD":
            expect(n in [10, 12], "ConcreteD expects tag and seven or nine material properties")
            add_direct_uniaxial(s, tag, kind, concrete_d_definition(doubles(args, 3, n)))
        elif kind in ["AxialSp", "AxialSpHD"]:
            expect(n >= 6, kind + " expects tag sce fty fcy and optional ratios")
            var hardening = kind == "AxialSpHD"
            var parameters = doubles(args, 3, min(n, 12 if hardening else 10))
            add_direct_uniaxial(s, tag, kind, axial_spring_definition(parameters, hardening))
        elif kind in ["Trilinwp", "Trilinwp2"]:
            var symmetric = kind == "Trilinwp2"
            var end = 18 if symmetric else 22
            expect(n > end, kind + " expects tag, backbone and pinching parameters, and type")
            var parameters = doubles(args, 3, end)
            parameters.append(Float64(args.integer(end)))
            add_direct_uniaxial(s, tag, kind, trilinwp_definition(parameters, symmetric))
        elif kind == "BWBN":
            expect(
                n >= 17,
                (
                    "BWBN expects tag alpha k0 n gamma beta A0 q zetas p Shi deltaShi lambda"
                    " tolerance maxIterations"
                ),
            )
            var parameters = doubles(args, 3, 16)
            parameters.append(Float64(args.integer(16)))
            add_direct_uniaxial(s, tag, kind, bwbn_definition(parameters))
        elif kind == "BoucWenOriginal":
            expect(
                n >= 6, kind + " expects tag E fy alphaL ?alphaNL mu eta beta gamma tol maxIter?"
            )
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.BoucWenOriginal,
                    args.number(3),
                    args.number(4),
                    args.number(5),
                    optional_number(args, n, 6, 0),
                    optional_number(args, n, 7, 2),
                    optional_number(args, n, 8, 1),
                    optional_number(args, n, 9, 0.5),
                    optional_number(args, n, 10, 0.5),
                    optional_number(args, n, 11, 1.0e-8),
                    Float64(args.integer(12)) if n > 12 else 25.0,
                    0.0,
                ),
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
        elif kind == "DuctileFracture":
            expect(n >= 7, kind + " expects tag material and fracture coefficient options")
            var names = ductile_fracture_option_names()
            var values = ductile_fracture_option_defaults()
            var i = 4
            while i + 1 < n:
                var option = args.word(i)
                i += 1
                for j in range(len(names)):
                    if option == "-" + names[j]:
                        values[j] = args.number(i)
                        i += 1
                        break
            add_ductile_fracture(s, tag, args.integer(3), ductile_fracture_properties(values))
        elif kind in ["SimpleFractureMaterial", "SimpleFracture"]:
            expect(n >= 5, "SimpleFracture expects tag existingMaterial maxStrain")
            add_material_wrapper(s, tag, "SimpleFracture", args.integer(3), args.number(4))
        elif kind == "PathIndependent":
            expect(n >= 4, "PathIndependent expects tag existingMaterial")
            add_material_wrapper(s, tag, kind, args.integer(3))
        elif kind == "Penalty":
            require(python_semantics, "uniaxialMaterial Penalty")
            expect(n >= 5, "Penalty expects tag material penalty ?-noStress?")
            add_penalty_material(
                s, tag, args.integer(3), args.number(4), n < 6 or args.token(5) != "-noStress"
            )
        elif kind == "Multiplier":
            expect(n >= 5, "Multiplier expects tag existingMaterial factor")
            add_material_wrapper(s, tag, kind, args.integer(3), args.number(4))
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
        elif kind == "HystereticPoly":
            expect(n in [8, 9], "HystereticPoly expects tag ka kb a b1 b2 ?tol?")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                hysteretic_poly_definition(
                    args.number(3),
                    args.number(4),
                    args.number(5),
                    args.number(6),
                    args.number(7),
                    optional_number(args, n, 8, 1.0e-20),
                ),
            )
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
        elif kind == "IMKPeakOriented":
            expect(n >= 26, "IMKPeakOriented expects 23 parameters")
            add_parameterized_material(s, tag, kind, doubles(args, 3, 26))
        elif kind in ["IMKBilin", "IMKPinching"]:
            expect(
                n - 3 == (IMK_BILIN_ARITY if kind == "IMKBilin" else IMK_PINCHING_ARITY),
                kind + " has an invalid number of parameters",
            )
            add_parameterized_material(s, tag, kind, doubles(args, 3, n))
        elif kind == "ShearPanel":
            expect(n in [31, 42], "ShearPanel expects 28 or 39 numeric properties")
            var values = doubles(args, 3, n)
            if python_semantics:
                # OPS_ShearPanelMaterial supplies gammaK1 for every damage term.
                var start = len(values) - 17
                var gamma = values[start]
                for i in range(start + 1, start + 15):
                    values[i] = gamma
            add_direct_uniaxial(s, tag, kind, shear_panel_definition(values^))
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


def parse_oo_branch[A: CommandArgs](s: CaseBuilder, args: A, start: Int) raises -> List[Float64]:
    var backbone = args.integer(start)
    var unloading = (0, args.integer(start + 1))
    var stiffness = (1, args.integer(start + 2))
    var strength = (2, args.integer(start + 3))
    expect(backbone in s.materials_state.backbones, "unknown OOHysteretic backbone tag")
    ref rules = s.materials_state.oo_rules
    expect(unloading in rules, "unknown OOHysteretic unloading rule tag")
    expect(stiffness in rules, "unknown OOHysteretic stiffness degradation tag")
    expect(strength in rules, "unknown OOHysteretic strength degradation tag")
    return oo_hysteretic_branch(
        s.materials_state.backbones[backbone], rules[unloading], rules[stiffness], rules[strength]
    )


def liquefaction[
    A: CommandArgs
](mut s: CaseBuilder, n: Int, args: A, tag: Int, kind: String) raises:
    var py = kind == "PyLiq1"
    var tz = kind == "TzLiq1"
    var end = 7 if tz else 9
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
            0.0 if tz else args.number(6),
            args.number(6 if tz else 7),
            0.0 if tz else args.number(8),
            Float64(element_1),
            Float64(element_2),
            Float64(series),
            is_qz=not py and not tz,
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
    expect(base in s.materials_state.uniaxial_tags, kind + " requires an existing material")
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
            child in s.materials_state.uniaxial_tags, kind + " requires existing child materials"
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
    var groups: List[List[Float64]] = [[], [], [], [], [], [], [], []]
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
        elif flag in ["defoLimitStates", "defoLimitState"]:
            index = 6
        elif flag in ["forceLimitStates", "forceLimitState"]:
            index = 7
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
        s,
        tag,
        groups[0],
        groups[1],
        groups[2],
        groups[3],
        beta,
        groups[4],
        groups[5],
        xy_order,
        groups[6],
        groups[7],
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


def parse_kikuchi_aiken[
    A: CommandArgs
](mut s: CaseBuilder, args: A, n: Int, tag: Int, name: String,) raises:
    var hdr = name == "KikuchiAikenHDR"
    var required = 6 if hdr else 11
    expect(n >= required, name + " has an invalid number of parameters")
    var kind = 0
    if hdr:
        var aliases = ["X0.6", "X0.6-0MPa", "X0.4", "X0.4-0MPa", "X0.3", "X0.3-0MPa"]
        var word = args.word(3)
        for i in range(len(aliases)):
            if word == aliases[i] or word == String(i + 1):
                kind = i + 1
    else:
        kind = args.integer(3)
    var values: List[Float64] = [Float64(kind)]
    values.extend(doubles(args, 4, required))
    values.extend([1.0 if hdr else 15.0, 1.0, 1.0, 1.0, 1.0])
    var index = required
    while index < n:
        var flag = args.word(index)
        index += 1
        var start = 0
        var count: Int
        if flag == "-coMSS":
            start = 3
            count = 2
        elif hdr and flag == "-coGHU":
            count = 3
        elif not hdr and flag == "-coKQ":
            start = 1
            count = 2
        elif not hdr and flag == "-T":
            count = 1
        else:
            raise Error("unknown " + name + " option " + flag)
        if index + count <= n:
            for i in range(count):
                values[required - 3 + start + i] = args.number(index + i)
            index += count
    add_direct_uniaxial(s, tag, name, kikuchi_aiken_definition(values, hdr))


def parse_spsw02[A: CommandArgs](mut s: CaseBuilder, args: A, n: Int, tag: Int) raises:
    expect(n >= 10, "SPSW02 expects E0 b and -geom or -params")
    var flag = args.word(5)
    var geometry = flag == "-geom"
    expect(geometry or flag == "-params", "SPSW02 expects -geom or -params")
    var index = 10 if geometry else 12
    expect(n >= index, "incomplete SPSW02 properties")
    var values: List[Float64] = doubles(args, 3, 5)
    values.extend(doubles(args, 6, index))
    var curvature = 50.0
    if index + 3 <= n:
        var option = args.word(index)
        index += 1
        if option == "-R":
            curvature = args.number(index)
            index += 1
    values.append(curvature)
    if index + 3 <= n and args.word(index) == "-Damage":
        expect(index + 5 < n, "SPSW02 -Damage expects five properties")
        values.extend(doubles(args, index + 1, index + 6))
    else:
        values.extend([1.0e20, values[1], 10000.0, 1.0, 0.001])
    add_direct_uniaxial(s, tag, "SPSW02", spsw02_definition(values, geometry))


def parse_snap_damage[
    A: CommandArgs
](s: CaseBuilder, args: A, offset: Int, slots: Int) raises -> List[Optional[Joint2DDamageDef]]:
    var damage: List[Optional[Joint2DDamageDef]] = []
    for i in range(offset, offset + slots):
        var damage_tag = Int(args.number(i))
        if damage_tag != 0:
            expect(damage_tag in s.elements_state.joint_damage_models, "SNAP damage tag")
            damage.append(s.elements_state.joint_damage_models[damage_tag].copy())
        else:
            damage.append(None)
    return damage^
