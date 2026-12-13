from materials.asd_plastic_von_mises import (
    ASDVonMisesDefinition,
    ASDPlasticVoigt,
    asd_backstress_name,
    asd_backstress_supported,
)
from materials.multiaxial_cyclic_plasticity import MCPDefinition
from ..reply import Reply
from materials.von_papa_damage import von_papa_definition
from materials.rc_plane_stress import RCPlaneStressInput, RCReinforcementInput
from materials.thermal_isotropic import ThermalIsotropicDefinition, thermoelastic_softening
from materials.j2_cyclic_bounding_surface import J2CyclicBoundingSurfaceDef
from materials.cyc_liq_cpsp import CycLiqCPSPDef
from materials.cyc_liq_cp import CycLiqCPDef
from materials.bounding_cam_clay import BoundingCamClayDef
from engine_api.case_builder import CaseBuilder
from engine_api.builder.nd_materials import (
    add_nd_material,
    set_soil_parameter,
    add_sanisand_ms,
    add_manzari_dafalias,
    add_stress_density,
    add_pm4silt,
    add_pm4sand,
    add_fluid_solid_porous,
    add_initial_state_wrapper,
    add_pressure_independent_material,
    add_pressure_dependent_material,
)
from materials.drucker_prager import DruckerPragerDefinition
from materials.fsam import FSAMInput
from materials.asd_concrete_3d import ASDConcrete3D, asd_crack_normals
from materials.asd_concrete_hardening import ASDHardeningLaw, asd_strength_laws
from materials.uvc_nd import UVCDefinition
from materials.linear_cap import LinearCapDefinition
from materials.cap_plasticity import CapPlasticityDefinition, default_cap_plasticity
from materials.concrete_mcft import ConcreteMcftDefinition
from materials.linear_elastic_ggmax import GGMaxDefinition
from materials.j2_fiber import J2FiberDefinition
from materials.composite_3d_input import Composite3DInput, OrthotropicNDParameters
from materials.initial_nd_state import InitialNDMaterialInput
from materials.rotating_membrane import RotatingConcreteInput, SmearedSteelInput
from materials.j2_plasticity import J2Definition
from materials.thermal_j2 import thermal_j2_elastic_definition
from materials.plastic_damage_concrete import PlasticDamageConcrete
from materials.pressure_dependent_elastic import PressureDependentElasticDef
from materials.pressure_depend_multi_yield import PressureDependMultiYieldDef
from materials.pressure_depend_multi_yield_02 import PressureDependMultiYield02Parameters
from materials.pressure_depend_multi_yield_03 import PressureDependMultiYield03Parameters
from materials.pressure_independ_multi_yield import PressureIndependMultiYieldDef
from solver.run_case.input_types import MaterialInput, ShellLayerInput
from ..args import (
    CommandArgs,
    doubles,
    element_response_index,
    expect,
    optional_integer,
    optional_number,
    require,
)


def asd_plastic[A: CommandArgs](mut material: MaterialInput, n: Int, args: A) raises:
    expect(n >= 7, "ASDPlasticMaterial3D requires yield, flow, elasticity and hardening types")
    var yield_type = args.word(3)
    var flow_type = args.word(4)
    var elastic_type = args.word(5)
    var hardening = args.word(6)
    var dp_yield = yield_type == "DruckerPrager_YF"
    var dp_flow = flow_type == "DruckerPrager_PF"
    var mohr_yield = yield_type == "MohrCoulomb_YF"
    var mohr_flow = flow_type == "MohrCoulomb_PF"
    var scalar: String = "DP_cohesion" if dp_yield else "YieldStress"
    var yield_policy = -1
    var flow_policy = -1
    for yp in range(3):
        for fp in range(3):
            if not asd_backstress_supported(yp, fp, mohr_yield, mohr_flow, dp_flow):
                continue
            var spec = String("BackStress(", asd_backstress_name(yp), "):")
            if not mohr_yield:
                spec += scalar + "(ScalarLinearHardeningFunction):"
            if fp != yp:
                spec += String("BackStress(", asd_backstress_name(fp), "):")
            if dp_flow and not dp_yield:
                spec += "DP_cohesion(ScalarLinearHardeningFunction):"
            if spec == hardening:
                yield_policy = yp
                flow_policy = fp
    expect(
        elastic_type == "LinearIsotropic3D_EL"
        and (dp_yield or mohr_yield or yield_type == "VonMises_YF")
        and (dp_flow or mohr_flow or flow_type == "VonMises_PF")
        and yield_policy >= 0,
        "Unsupported ASDPlasticMaterial3D combination "
        + yield_type
        + " "
        + flow_type
        + " "
        + elastic_type
        + " "
        + hardening,
    )
    var definition = ASDVonMisesDefinition(
        0,
        0,
        ASDPlasticVoigt(0),
        0,
        0,
        0,
        0,
        0,
        1,
        1,
        1e-6,
        1e-6,
        0.01,
        110,
        dp_yield,
        dp_flow,
        0,
        0,
        0,
        0,
        0,
        100,
        0,
        mohr_yield,
        mohr_flow,
        0,
        0,
        0,
        0,
        yield_policy,
        flow_policy,
    )
    var i = 7
    while i < n:
        var begin = args.word(i)
        i += 1
        if begin == "Begin_Internal_Variables":
            while i < n and args.word(i) != "End_Internal_Variables":
                var name = args.word(i)
                i += 1
                if name == "BackStress":
                    expect(i + 6 <= n, "ASDPlasticMaterial3D BackStress requires six components")
                    for component in range(6):
                        definition.initial_backstress[component] = args.number(i + component)
                    i += 6
                elif name == scalar and not mohr_yield:
                    expect(i < n, "ASDPlasticMaterial3D requires an initial value for " + scalar)
                    definition.initial_yield = args.number(i)
                    i += 1
                elif name == "DP_cohesion" and dp_flow:
                    expect(i < n, "ASDPlasticMaterial3D requires an initial value for DP_cohesion")
                    definition.initial_flow_cohesion = args.number(i)
                    i += 1
                else:
                    raise Error("Unsupported ASDPlasticMaterial3D internal variable " + name)
        elif begin == "Begin_Model_Parameters":
            while i < n and args.word(i) != "End_Model_Parameters":
                var name = args.word(i)
                var value = args.number(i + 1)
                if name == "YoungsModulus":
                    definition.modulus = value
                elif name == "PoissonsRatio":
                    definition.poisson = value
                elif name == "MC_phi" and (mohr_yield or mohr_flow):
                    definition.mohr_friction = value
                elif name == "MC_c" and (mohr_yield or mohr_flow):
                    definition.mohr_cohesion = value
                elif name == "MC_ds" and (mohr_yield or mohr_flow):
                    definition.mohr_perturbation = value
                elif name == "MC_psi" and mohr_flow:
                    definition.mohr_dilation = value
                elif name == "InitialP0":
                    definition.initial_pressure = value
                elif name == "MassDensity":
                    material.rho = value
                elif name == "TensorLinearHardeningParameter":
                    definition.linear_kinematic = value
                elif name == "AF_ha":
                    definition.af_kinematic = value
                elif name == "AF_cr":
                    definition.recovery = value
                elif name == "ScalarLinearHardeningParameter":
                    definition.isotropic = value
                elif name == "DP_xi_c" and dp_yield:
                    definition.cohesion = value
                elif name == "DP_eta" and dp_yield:
                    definition.friction = value
                elif name == "DP_etabar" and dp_flow:
                    definition.dilation = value
                i += 2
        elif begin == "Begin_Integration_Options":
            while i < n and args.word(i) != "End_Integration_Options":
                var name = args.word(i)
                if name == "integration_method":
                    var method = args.word(i + 1)
                    expect(
                        method
                        in [
                            "Forward_Euler",
                            "Runge_Kutta_45_Error_Control",
                            "Modified_Euler_Error_Control",
                        ],
                        "Unsupported ASDPlasticMaterial3D integration method " + method,
                    )
                    definition.integration_method = (
                        2 if method
                        == "Modified_Euler_Error_Control" else (
                            0 if method == "Forward_Euler" else 1
                        )
                    )
                elif name == "tangent_type":
                    var tangent = args.word(i + 1)
                    expect(
                        tangent == "Elastic" or tangent == "Continuum" or tangent == "Secant",
                        "Unsupported ASDPlasticMaterial3D tangent " + tangent,
                    )
                    definition.tangent_mode = 2 if tangent == "Secant" else (
                        1 if tangent == "Continuum" else 0
                    )
                elif name == "return_to_yield_surface":
                    var mode = args.word(i + 1)
                    expect(
                        mode in ["Disabled", "One_Step_Return", "Iterative_Return"],
                        "Unsupported ASDPlasticMaterial3D return mode " + mode,
                    )
                    definition.return_mode = 2 if mode == "Iterative_Return" else (
                        0 if mode == "Disabled" else 1
                    )
                elif name == "f_absolute_tol":
                    definition.yield_tolerance = args.number(i + 1)
                elif name == "stress_absolute_tol":
                    definition.error_tolerance = args.number(i + 1)
                elif name == "rk45_dT_min":
                    definition.minimum_step = args.number(i + 1)
                elif name == "rk45_niter_max":
                    definition.maximum_steps = args.integer(i + 1)
                elif name == "n_max_iterations":
                    definition.return_iterations = args.integer(i + 1)
                else:
                    raise Error("Unsupported ASDPlasticMaterial3D integration option " + name)
                i += 2
        else:
            raise Error("Unsupported ASDPlasticMaterial3D input block " + begin)
        expect(i < n, "Missing end of ASDPlasticMaterial3D input block " + begin)
        i += 1
    material.type = "ASDPlasticMaterial3D"
    material.asd_plastic = definition


def asd_curve[A: CommandArgs](args: A, mut i: Int, n: Int) raises -> List[Float64]:
    expect(i < n, "ASDConcrete3D missing hardening list")
    var values: List[Float64] = []
    while i < n:
        try:
            values.append(args.number_token(i))
        except:
            break
        i += 1
    if len(values) == 0:
        var items = args.list(i)
        values = doubles(items, 0, items.count())
        i += 1
    return values^


def asd_hardening(
    modulus: Float64, strain: List[Float64], stress: List[Float64], damage: List[Float64]
) raises -> ASDHardeningLaw:
    require(
        len(strain) > 0
        and len(strain) == len(stress)
        and (len(damage) == 0 or len(damage) == len(strain)),
        "ASDConcrete3D hardening list lengths",
    )
    var nonzero_strain = False
    var nonzero_stress = False
    for i in range(len(strain)):
        nonzero_strain = nonzero_strain or strain[i] != 0.0
        nonzero_stress = nonzero_stress or stress[i] != 0.0
    require(
        nonzero_strain
        and nonzero_stress
        and (len(strain) > 1 or (strain[0] != 0.0 and stress[0] != 0.0)),
        "ASDConcrete3D degenerate hardening law",
    )
    return ASDHardeningLaw(modulus, strain, stress, damage)


def asd_concrete[A: CommandArgs](mut material: MaterialInput, n: Int, args: A) raises:
    expect(n >= 5, "ASDConcrete3D expects tag E nu")
    material.E = args.number(3)
    material.nu = args.number(4)
    var kc = 2.0 / 3.0
    var eta = 0.0
    var cdf = 0.0
    var length = 1.0
    var regularize = False
    var tangent = False
    var implex = False
    var alpha = 1.0
    var control = False
    var tolerance = 0.05
    var minimum_step = 0.01
    var divisions_t = 0
    var divisions_c = 0
    var smoothing = 45.0
    var fc: Optional[Float64] = None
    var ft: Optional[Float64] = None
    var curves: Dict[String, List[Float64]] = {}
    var i = 5
    while i < n:
        var option = args.word(i)
        i += 1
        if option == "-implex":
            implex = True
        elif option == "-tangent":
            tangent = True
        elif option == "-implexControl":
            expect(i + 2 <= n, "ASDConcrete3D -implexControl expects two values")
            control = True
            tolerance = args.number(i)
            minimum_step = args.number(i + 1)
            i += 2
        elif option == "-crackPlanes":
            expect(i + 3 <= n, "ASDConcrete3D -crackPlanes expects three values")
            divisions_t = args.integer(i)
            divisions_c = args.integer(i + 1)
            smoothing = args.number(i + 2)
            i += 3
        elif option in ["-Te", "-Ts", "-Td", "-Ce", "-Cs", "-Cd"]:
            curves[option] = asd_curve(args, i, n)
        elif option in [
            "-rho",
            "-fc",
            "-ft",
            "-Kc",
            "-eta",
            "-cdf",
            "-implexAlpha",
            "-autoRegularization",
        ]:
            expect(i < n, "ASDConcrete3D missing " + option + " value")
            var value = args.number(i)
            i += 1
            if option == "-rho":
                material.rho = value
            elif option == "-fc":
                fc = value
            elif option == "-ft":
                ft = value
            elif option == "-Kc":
                kc = value
            elif option == "-eta":
                eta = value
            elif option == "-cdf":
                cdf = value
            elif option == "-implexAlpha":
                alpha = value
            else:
                regularize = True
                length = value
    expect(material.E > 0.0 and 2.0 / 3.0 <= kc <= 1.0, "ASDConcrete3D invalid E or Kc")
    if ft:
        material.has_ft = True
        material.ft = ft.value()
    var tensile: ASDHardeningLaw
    var compressive: ASDHardeningLaw
    if fc:
        var strength = fc.value()
        var tension = ft.or_else(0.1 * strength)
        require(strength > 0.0 and tension > 0.0, "ASDConcrete3D generated law strengths")
        require(not regularize or length > 0.0, "ASDConcrete3D reference length")
        var generated = asd_strength_laws(material.E, strength, tension, length, regularize)
        tensile = generated[0]
        compressive = generated[1]
        length = generated[2]
    else:
        require(
            "-Te" in curves and "-Ts" in curves and "-Ce" in curves and "-Cs" in curves,
            "ASDConcrete3D hardening data",
        )
        var te = curves.pop("-Te")
        var ts = curves.pop("-Ts")
        var ce = curves.pop("-Ce")
        var cs = curves.pop("-Cs")
        var td = curves.pop("-Td") if "-Td" in curves else List[Float64]()
        var cd = curves.pop("-Cd") if "-Cd" in curves else List[Float64]()
        tensile = asd_hardening(material.E, te, ts, td)
        compressive = asd_hardening(material.E, ce, cs, cd)
    var ft_max = tensile.max_stress()
    var ratio = max(5.0, compressive.max_stress() / ft_max) if ft_max > 0.0 else 1.0
    material.asd_concrete = ASDConcrete3D(
        material.E,
        material.nu,
        kc,
        eta,
        cdf,
        tensile^,
        compressive^,
        ratio,
        asd_crack_normals(divisions_t),
        asd_crack_normals(divisions_c),
        abs(smoothing) * 3.14159265358979323846 / 180.0,
        length,
        regularize,
        tangent,
        implex,
        alpha,
        control,
        tolerance,
        minimum_step,
        1.0,
    )


def add_soil[
    A: CommandArgs
](mut builder: CaseBuilder, var material: MaterialInput, n: Int, args: A) raises:
    var clay = material.type == "MultiYieldSurfaceClay"
    var independent = material.type == "PressureIndependMultiYield" or clay
    var variant_02 = material.type == "PressureDependMultiYield02"
    var required_end = 9 if independent else 16 if variant_02 else 18
    expect(n >= required_end, "incomplete " + material.type + " parameters")
    material.soil_dimensions = args.integer(3)
    material.rho = args.number(4)
    if clay:
        expect(material.soil_dimensions in [2, 3], "MultiYieldSurfaceClay requires nd=2 or nd=3")
        material.rho = max(0.0, material.rho)
        # The pinned factory reads only the six required values.
        require(
            n <= 13
            and optional_number(args, n, 9, 0.0) == 0.0
            and optional_number(args, n, 10, 100.0) == 100.0
            and optional_number(args, n, 11, 0.0) == 0.0
            and optional_integer(args, n, 12, 20) == 20,
            "MultiYieldSurfaceClay ignored optional parameters",
        )
    expect(material.rho >= 0.0, "soil material requires nonnegative density")
    var shear = args.number(5)
    var bulk = args.number(6)
    var count_index = 12 if independent else required_end
    var count = optional_integer(args, n, count_index, 20)
    var maximum = 100 if variant_02 else 40
    var curve_count = -count if -maximum < count < 0 else 0
    var tail = count_index + 1 + 2 * curve_count
    if n > count_index:
        var optional_count = 0 if independent else 12 if variant_02 else 8
        expect(
            tail <= n <= tail + optional_count,
            "invalid " + material.type + " reduction curve or optional parameters",
        )
    var curve = doubles(args, count_index + 1, tail)
    var surfaces = curve_count if curve_count else count
    if independent:
        add_pressure_independent_material(
            builder,
            material,
            PressureIndependMultiYieldDef(
                material.rho,
                shear,
                bulk,
                args.number(7),
                args.number(8),
                optional_number(args, n, 9, 0.0),
                optional_number(args, n, 10, 100.0),
                optional_number(args, n, 11, 0.0),
                surfaces,
                curve,
                clay,
            ),
        )
        return

    var dilate1 = args.number(13)
    var dilate2 = args.number(14)
    var liquefy_pressure = 0.0
    var liquefy_size = 0.0
    var liquefy_translation = 0.0
    var variant = PressureDependMultiYield02Parameters(variant_02, 5.0, 0.0, 0.0, 1.0, 0.0)
    if variant_02:
        var contraction3 = dilate1
        dilate1 = dilate2
        dilate2 = optional_number(args, n, tail + 1, 3.0)
        variant = PressureDependMultiYield02Parameters(
            True,
            optional_number(args, n, tail, 5.0),
            contraction3,
            args.number(15),
            optional_number(args, n, tail + 2, 1.0),
            optional_number(args, n, tail + 3, 0.0),
        )
        tail += 4
    else:
        liquefy_pressure = args.number(15)
        liquefy_size = args.number(16)
        liquefy_translation = args.number(17)

    add_pressure_dependent_material(
        builder,
        material,
        PressureDependMultiYieldDef(
            shear,
            bulk,
            args.number(7),
            args.number(8),
            args.number(9),
            args.number(10),
            args.number(11),
            args.number(12),
            dilate1,
            dilate2,
            liquefy_pressure,
            liquefy_size,
            liquefy_translation,
            surfaces,
            curve,
            optional_number(args, n, tail, 0.6),
            optional_number(args, n, tail + 1, 0.9),
            optional_number(args, n, tail + 2, 0.02),
            optional_number(args, n, tail + 3, 0.7),
            optional_number(args, n, tail + 4, 101.0),
            optional_number(args, n, tail + 5, 0.1 if variant_02 else 0.3),
            optional_number(args, n, tail + 6, 0.0),
            optional_number(args, n, tail + 7, 1.0),
            variant,
        ),
    )


def add_soil_03[
    A: CommandArgs
](mut builder: CaseBuilder, var material: MaterialInput, n: Int, args: A) raises:
    expect(n >= 21, "incomplete PressureDependMultiYield03 parameters")
    material.soil_dimensions = Int(args.number(3))
    material.rho = args.number(4)
    expect(material.rho >= 0.0, "soil material requires nonnegative density")
    var p = doubles(args, 5, 21)
    var count = optional_integer(args, n, 21, 20)
    var curve_count = -count if -100 < count < 0 else 0
    var tail = 22 + 2 * curve_count
    if n > 21:
        expect(n >= tail, "incomplete PressureDependMultiYield03 reduction curve")
        require(n <= tail + 4, "PressureDependMultiYield03 trailing arguments")
    add_pressure_dependent_material(
        builder,
        material,
        PressureDependMultiYieldDef(
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            p[6],
            p[8],
            p[13],
            p[14],
            0.0,
            0.0,
            0.0,
            curve_count if curve_count else count,
            doubles(args, 22, tail),
            0.6,
            0.9,
            0.02,
            0.7,
            optional_number(args, n, tail + 2, 101.0),
            optional_number(args, n, tail + 3, 1.73),
            0.0,
            1.0,
            PressureDependMultiYield02Parameters(
                True,
                p[9],
                p[10],
                p[15],
                optional_number(args, n, tail, 1.0),
                optional_number(args, n, tail + 1, 0.0),
            ),
            PressureDependMultiYield03Parameters(Int(p[7]), p[11], p[12]),
        ),
    )


def handle[
    A: CommandArgs
](mut builder: CaseBuilder, command: String, args: A, python: Bool = False) raises -> Reply:
    var n = args.count()
    require(builder.dimension > 0, "command")
    expect(n >= 4, "nDMaterial expects type, tag and parameters")
    var kind = args.word(1)
    if kind == "PlaneStressMaterial":
        kind = "PlaneStress"
    elif kind == "PlateFiberMaterial":
        kind = "PlateFiber"
    elif kind == "BeamFiberMaterial":
        kind = "BeamFiber"
    elif kind == "BeamFiberMaterial2d":
        kind = "BeamFiber2d"
    var material = MaterialInput()
    material.id = args.integer(2)
    material.type = kind
    if kind in ["ElasticIsotropic", "ElasticIsotropic3D"]:
        expect(n == 5 or n == 6, "ElasticIsotropic expects tag E nu ?rho?")
        material.type = "ElasticIsotropic"
        material.isotropic_3d = kind == "ElasticIsotropic3D"
        material.E = args.number(3)
        material.nu = args.number(4)
        material.rho = optional_number(args, n, 5, 0.0)
    elif kind in ["ElasticIsotropicThermal", "ElasticIsotropic3DThermal"]:
        expect(n >= 5, kind + " expects tag E nu ?rho alpha ?softening??")
        material.type = "ElasticIsotropicThermal"
        material.E = args.number(3)
        material.nu = args.number(4)
        if n >= 7:
            material.rho = args.number(5)
            material.alpha = args.number(6)
        material.thermal_isotropic = ThermalIsotropicDefinition(
            material.E,
            material.nu,
            material.rho,
            material.alpha,
            thermoelastic_softening(args.word(7)) if n == 8 else 0,
        )
    elif kind in ["IncrementalElasticIsotropic3D", "incrementalElasticIsotropic3D"]:
        expect(n >= 5, kind + " expects tag E nu ?rho?")
        material.type = "IncrementalElasticIsotropic3D"
        material.E = args.number(3)
        material.nu = args.number(4)
        material.rho = optional_number(args, n, 5, 0.0)
    elif kind == "SAniSandMS":
        expect(n >= 22, kind + " missing required parameters")
        require(n <= 27, kind + " trailing arguments")
        add_sanisand_ms(builder, material, doubles(args, 3, n))
        return Reply()
    elif kind == "ManzariDafalias":
        expect(n >= 21, kind + " missing required parameters")
        require(n <= 26, kind + " trailing arguments")
        add_manzari_dafalias(builder, material, doubles(args, 3, n))
        return Reply()
    elif kind == "ManzariDafaliasRO":
        expect(n >= 24, kind + " missing required parameters")
        require(n <= 30, kind + " trailing arguments")
        add_manzari_dafalias(builder, material, doubles(args, 3, n))
        return Reply()
    elif kind == "PM4Sand":
        expect(n >= 7, kind + " missing required parameters")
        require(n <= 31, kind + " trailing arguments")
        add_pm4sand(builder, material, doubles(args, 3, n))
        return Reply()
    elif kind == "PM4Silt":
        expect(n >= 8, kind + " missing required parameters")
        require(n <= 32, kind + " trailing arguments")
        add_pm4silt(builder, material, doubles(args, 3, n))
        return Reply()
    elif kind in ["stressDensity", "StressDensity", "StressDensityModel"]:
        expect(n >= 20, kind + " missing required parameters")
        require(n == 20, kind + " extended parameters")
        add_stress_density(builder, material, doubles(args, 3, n))
        return Reply()
    elif kind == "CycLiqCP":
        expect(n >= 14, kind + " expects 11 material parameters")
        var p = doubles(args, 3, 14)
        material.rho = optional_number(args, n, 14, 0.0)
        material.cyc_liq_cp = CycLiqCPDef(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], material.rho
        )
    elif kind == "CycLiqCPSP":
        expect(n >= 18, kind + " expects 15 material parameters")
        var p = doubles(args, 3, 18)
        material.rho = optional_number(args, n, 18, 0.0)
        material.cyc_liq_cpsp = CycLiqCPSPDef(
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
            p[10],
            p[11],
            p[12],
            p[13],
            p[14],
            material.rho,
        )
    elif kind == "BoundingCamClay":
        expect(n >= 12, kind + " expects 9 material parameters")
        var p = doubles(args, 3, 12)
        material.rho = p[0]
        material.C = p[1]
        material.alpha = p[5]
        material.bounding_cam_clay = BoundingCamClayDef(
            material.rho, p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]
        )
    elif kind == "J2CyclicBoundingSurface":
        expect(n == 12, kind + " expects 9 material parameters")
        var p = doubles(args, 3, 12)
        material.rho = p[3]
        material.K = p[1]
        material.j2_cyclic_bounding_surface = J2CyclicBoundingSurfaceDef(
            p[0], p[1], p[2], material.rho, p[4], p[5], p[6], p[7], p[8]
        )
    elif kind == "AcousticMedium":
        expect(n >= 5, "AcousticMedium requires tag, bulk modulus and density")
        material.K = args.number(3)
        material.rho = args.number(4)
        material.C = optional_number(args, n, 5, 0.0)
    elif kind in ["ContactMaterial2D", "ContactMaterial3D"]:
        expect(n == 7, kind + " expects tag mu G c t")
        for i in range(4):
            material.contact_parameters[i] = args.number(i + 3)
        expect(
            material.contact_parameters[1] > 0.0,
            kind + " requires positive tangential stiffness",
        )
    elif kind == "ASDConcrete3D":
        asd_concrete(material, n, args)
    elif kind in ["J2Plasticity", "J2", "J2PlasticityThermal", "J2Thermal"]:
        expect(n >= 9, kind + " expects tag K G sig0 sigInf delta H ?eta?")
        if kind in ["J2Plasticity", "J2"]:
            require(n <= 10, kind + " trailing arguments")
        var p = doubles(args, 3, 9)
        material.type = kind
        if kind == "J2":
            material.type = "J2Plasticity"
        elif kind == "J2Thermal":
            material.type = "J2PlasticityThermal"
        material.K = p[0]
        material.j2 = J2Definition(
            p[0], p[1], p[2], p[3], p[4], p[5], optional_number(args, n, 9, 0.0), None
        )
        if material.type == "J2PlasticityThermal":
            material.thermal_isotropic = thermal_j2_elastic_definition(material.j2.value())
    elif kind in ["J2BeamFiber", "J2PlateFibre"]:
        expect(n >= 8, kind + " expects tag E nu sigmaY Hiso Hkin ?rho? ?sigmaYn?")
        var plate = kind == "J2PlateFibre"
        var p = doubles(args, 3, 8)
        var density = optional_number(args, n, 8, 0.0)
        material.rho = density if plate else 0.0
        material.j2_fiber = J2FiberDefinition(
            p[0],
            p[1],
            abs(p[2]) if plate else p[2],
            abs(optional_number(args, n, 9, p[2])) if plate else p[2],
            p[3],
            p[4],
            5 if plate else (2 if builder.dimension == 2 else 3),
        )
    elif kind in ["Simplified3DJ2", "3DJ2", "PlaneStressSimplifiedJ2"]:
        expect(n >= 8, kind + " expects tag G K sig0 H_kin H_iso")
        var p = doubles(args, 3, 8)
        material.type = (
            "PlaneStressSimplifiedJ2" if kind == "PlaneStressSimplifiedJ2" else "Simplified3DJ2"
        )
        material.K = p[1]
        material.j2 = J2Definition(p[1], p[0], p[2], p[2], 0.0, p[4], 0.0, p[3])
    elif kind in [
        "PlasticDamageConcrete",
        "PlasticDamageConcrete3d",
        "PlasticDamageConcretePlaneStress",
    ]:
        expect(7 <= n <= 11, kind + " expects tag E nu ft fc ?beta Ap An Bn?")
        if kind == "PlasticDamageConcrete":
            material.type = "PlasticDamageConcrete3d"
        material.E = args.number(3)
        material.nu = args.number(4)
        material.ft = args.number(5)
        material.has_ft = True
        material.concrete_damage = PlasticDamageConcrete(
            material.E,
            material.nu,
            material.ft,
            args.number(6),
            optional_number(args, n, 7, 0.6),
            optional_number(args, n, 8, 0.5),
            optional_number(args, n, 9, 2.0),
            optional_number(args, n, 10, 0.75),
        )
    elif kind == "ElasticPlaneStress":
        expect(n == 6, kind + " expects tag E nu rho")
        material.E = args.number(3)
        material.nu = args.number(4)
        material.rho = args.number(5)
    elif kind == "ElasticOrthotropicPlaneStress":
        expect(n == 9, kind + " expects tag E1 E2 nu12 nu21 G12 rho")
        for i in range(5):
            material.orthotropic[i] = args.number(3 + i)
        material.rho = args.number(8)
    elif kind in ["ElasticOrthotropic", "ElasticOrthotropic3D"]:
        expect(n in [12, 13], kind + " expects nine elastic constants and optional density")
        material.type = "ElasticOrthotropic"
        for i in range(9):
            material.orthotropic[i] = args.number(3 + i)
        material.rho = optional_number(args, n, 12, 0.0)
    elif kind == "InitStrain" or kind in [
        "InitStress",
        "InitStressMaterial",
        "InitStressND",
        "InitStressNDMaterial",
    ]:
        material.base_material = args.integer(3)
        expect(
            material.base_material in builder.materials_state.nd_tags,
            kind + " base material not found",
        )
        var strain = Array[Float64, 6](fill=0.0)
        var stress: Optional[Float64] = None
        if kind == "InitStrain":
            expect(n in [5, 10], kind + " expects one or six initial strain values")
            if n == 5:
                var value = args.number(4)
                for i in range(3):
                    strain[i] = value
            else:
                for i in range(6):
                    strain[i] = args.number(4 + i)
        else:
            expect(n >= 5, kind + " expects tag matTag sig0 ?dimension?")
            material.type = "InitStressNDMaterial"
            stress = args.number(4)
            if n >= 6:
                # The scalar factory reads the dimension but uses the copied material's order.
                _ = args.integer(5)
        material.initial_nd = InitialNDMaterialInput(strain^, stress)
    elif kind == "Orthotropic":
        expect(
            n >= 19,
            "Orthotropic expects a base material, nine elastic constants, and six stress factors",
        )
        var child = args.integer(3)
        expect(child in builder.materials_state.nd_tags, kind + " constituent material not found")
        var values = OrthotropicNDParameters(fill=0.0)
        for i in range(15):
            values[i] = args.number(4 + i)
        for i in range(9, 15):
            expect(values[i] > 0.0, "Orthotropic requires positive stress factors")
        material.composite_3d = Composite3DInput(
            [child],
            [1.0],
            False,
            10,
            1.0e-4,
            1.0e-8,
            False,
            None,
            values^,
        )
    elif kind == "MinMax":
        expect(n >= 4, "nD MinMax expects a constituent material")
        var child = args.integer(3)
        expect(child in builder.materials_state.nd_tags, kind + " constituent material not found")
        var minimum = -1.0e16
        var maximum = 1.0e16
        var index = 4
        while index + 1 < n:
            var word = args.word(index).lower()
            if word == "-min":
                minimum = args.number(index + 1)
            elif word == "-max":
                maximum = args.number(index + 1)
            else:
                raise Error("invalid nD MinMax option " + word)
            index += 2
        material.type = "MinMaxND"
        material.composite_3d = Composite3DInput(
            [child],
            [1.0],
            False,
            10,
            1.0e-4,
            1.0e-8,
            False,
            (minimum, maximum),
            None,
        )
    elif kind in ["Parallel3D", "Series3D"]:
        var children: List[Int] = []
        var weights: List[Float64] = []
        var max_iterations = 10
        var relative_tolerance = 1.0e-4
        var absolute_tolerance = 1.0e-8
        var verbose = False
        var index = 3
        while index < n:
            var word = args.word(index)
            if word in ["-weights", "-maxIter", "-relTol", "-absTol", "-verbose"]:
                break
            var child = args.integer(index)
            expect(
                child in builder.materials_state.nd_tags,
                kind + " constituent material not found",
            )
            children.append(child)
            index += 1
        while index < n:
            var word = args.word(index)
            index += 1
            if word == "-weights":
                expect(len(weights) == 0, kind + " duplicate -weights")
                while index < n and args.word(index) not in [
                    "-weights",
                    "-maxIter",
                    "-relTol",
                    "-absTol",
                    "-verbose",
                ]:
                    weights.append(args.number(index))
                    index += 1
            elif kind == "Series3D" and word == "-verbose":
                verbose = True
            elif kind == "Series3D" and word in ["-maxIter", "-relTol", "-absTol"]:
                expect(index < n, kind + " missing option value")
                if word == "-maxIter":
                    max_iterations = abs(args.integer(index))
                elif word == "-relTol":
                    relative_tolerance = abs(args.number(index))
                else:
                    absolute_tolerance = abs(args.number(index))
                index += 1
        if len(weights) == 0:
            weights.resize(len(children), 1.0)
        expect(
            len(children) > 0 and len(weights) == len(children),
            kind + " requires equal numbers of materials and weights",
        )
        material.composite_3d = Composite3DInput(
            children^,
            weights^,
            kind == "Series3D",
            max_iterations,
            relative_tolerance,
            absolute_tolerance,
            verbose,
            None,
            None,
        )
    elif kind == "PlaneStressRebarMaterial":
        expect(n >= 5, kind + " expects tag material angle")
        material.base_material = args.integer(3)
        expect(
            material.base_material in builder.materials_state.uniaxial_tags,
            kind + " uniaxial material not found",
        )
        material.angle = args.number(4)
    elif kind == "PlaneStressLayeredMaterial":
        var layers = args.integer(3)
        expect(
            1 <= layers <= (n - 4) // 2,
            kind + " expects tag nLayers followed by material/thickness pairs",
        )
        for i in range(layers):
            var layer = ShellLayerInput()
            layer.material = args.integer(4 + 2 * i)
            layer.thickness = args.number(5 + 2 * i)
            expect(
                layer.material in builder.materials_state.nd_tags and layer.thickness >= 0.0,
                kind + " requires an existing material and nonnegative thickness",
            )
            material.plane_stress_layers.append(layer)
    elif kind in ["SmearedSteelDoubleLayer", "SmearedSteelDoubleLayerT2DMaterial01"]:
        expect(n == 8, kind + " expects tag steel1 steel2 ratio1 ratio2 angle")
        material.type = "SmearedSteelDoubleLayer"
        material.smeared_steel = SmearedSteelInput(
            args.integer(3), args.integer(4), args.number(5), args.number(6), args.number(7)
        )
        var steel = material.smeared_steel.value()
        expect(
            steel.steel1 in builder.materials_state.uniaxial_tags
            and steel.steel2 in builder.materials_state.uniaxial_tags,
            kind + " steel material not found",
        )
    elif kind in ["OrthotropicRAConcrete", "OrthotropicRotatingAngleConcreteT2DMaterial01"]:
        expect(n >= 7, kind + " expects tag concrete epscr epsc rho ?damage options?")
        material.type = "OrthotropicRAConcrete"
        var concrete = args.integer(3)
        expect(
            concrete in builder.materials_state.uniaxial_tags, kind + " concrete material not found"
        )
        material.rho = args.number(6)
        var coefficient = 0.14
        var exponent = 0.6
        for i in range(7, n - 1, 2):
            var option = args.word(i)
            if option == "-damageCte1":
                coefficient = args.number(i + 1)
            elif option == "-damageCte2":
                exponent = args.number(i + 1)
            else:
                raise Error(kind + " invalid damage option " + option)
        material.rotating_concrete = RotatingConcreteInput(
            concrete, args.number(4), args.number(5), coefficient, exponent
        )
    elif kind in ["UVCmultiaxial", "UVCplanestress"]:
        expect(n >= 11, kind + " expects tag E nu fy QInf b DInf a N followed by N C/gamma pairs")
        var count = args.integer(10)
        expect(
            0 <= count <= 8 and n >= 11 + 2 * count, kind + " requires up to eight backstress pairs"
        )
        var backstress: List[Float64] = []
        for i in range(2 * count):
            backstress.append(args.number(11 + i))
        material.uvc = UVCDefinition(
            args.number(3),
            args.number(4),
            args.number(5),
            args.number(6),
            args.number(7),
            args.number(8),
            args.number(9),
            backstress^,
            kind == "UVCplanestress",
        )
    elif kind in ["ConcreteMcftNonlinear5", "ConcreteMcftNonlinear7"] or (
        not python and kind in ["ConcreteMcftNonLinear5", "ConcreteMcftNonLinear7"]
    ):
        expect(n >= 11, kind + " expects tag fcu ecu Ec fcr Esv fyv alphaV RoV")
        var incremental = kind.endswith("5")
        material.type = "ConcreteMcftNonLinear5" if incremental else "ConcreteMcftNonLinear7"
        _ = args.number(8)  # fyv is consumed by the upstream constructor.
        _ = args.number(9)  # alphaV is consumed by the upstream constructor.
        material.concrete_mcft = ConcreteMcftDefinition(
            incremental,
            args.number(3),
            args.number(4),
            args.number(5),
            args.number(6),
            args.number(7),
            args.number(10),
        )
    elif kind in [
        "ReinforcedConcretePlaneStress",
        "ReinforceConcretePlaneStress",
        "FAReinforcedConcretePlaneStress",
        "FAReinforceConcretePlaneStress",
        "RAFourSteelRCPlaneStress",
        "FAFourSteelRCPlaneStress",
        "PrestressedConcretePlaneStress",
        "FAPrestressedConcretePlaneStress",
        "RAFourSteelPCPlaneStress",
        "FAFourSteelPCPlaneStress",
    ]:
        var fixed = kind.startswith("FA")
        var four = "FourSteel" in kind
        var prestressed = "Prestressed" in kind or "SteelPC" in kind
        var count = 4 if four else 2
        # The rotating two-layer factory reads two unused integers in both frontends.
        var dummy_count = 2 if kind == "PrestressedConcretePlaneStress" else 0
        var angle_start = 6 + count + dummy_count
        var ratio_start = angle_start + count
        var prestress_start = ratio_start + count
        var prestress_count = (2 if four else 1) if prestressed else 0
        var strength_start = prestress_start + prestress_count
        var modulus = strength_start + (3 if prestressed else 2)
        expect(n >= modulus + 2, kind + " has too few arguments")
        if not four and not prestressed:
            material.type = (
                "FAReinforcedConcretePlaneStress" if fixed else "ReinforcedConcretePlaneStress"
            )
        material.rho = args.number(3)
        var reinforcement: List[RCReinforcementInput] = []
        for i in range(count):
            var tag = args.integer(4 + i)
            var found = False
            for entry in builder.input.materials:
                found = found or (entry.id == tag and entry.type in ["SteelZ01", "TendonL01"])
            expect(found, kind + " requires SteelZ01 or TendonL01 component " + String(tag))
            reinforcement.append(
                RCReinforcementInput(
                    tag,
                    args.number(angle_start + i),
                    args.number(ratio_start + i),
                    args.number(prestress_start + i) if i < prestress_count else 0.0,
                )
            )
        var concrete = [args.integer(4 + count), args.integer(5 + count)]
        for tag in concrete:
            var found = False
            for entry in builder.input.materials:
                found = found or (entry.id == tag and entry.type in ["ConcreteZ01", "ConcreteL01"])
            expect(found, kind + " requires ConcreteZ01 or ConcreteL01 component " + String(tag))
        for i in range(dummy_count):
            _ = args.integer(6 + count + i)
        var first_yield = args.number(strength_start + 1)
        material.rc_plane_stress = RCPlaneStressInput(
            fixed,
            prestressed,
            concrete[0],
            concrete[1],
            abs(args.number(strength_start)),
            first_yield,
            args.number(strength_start + 2) if prestressed else first_yield,
            args.number(modulus),
            reinforcement^,
        )
        _ = args.number(modulus + 1)
    elif kind == "VonPapaDamage":
        expect(python, "VonPapaDamage is available through OpenSeesPy")
        expect(n == 24, "VonPapaDamage expects a tag and 21 material parameters")
        var values: List[Float64] = []
        for i in range(3, n):
            values.append(args.number(i))
        var definition = von_papa_definition(values)
        material.rho = definition.density
        material.von_papa = definition
    elif kind in ["MultiaxialCyclicPlasticity", "MCP"]:
        expect(n >= 12, kind + " expects tag rho K G Su Ho h m beta K0 ?eta?")
        material.type = "MultiaxialCyclicPlasticity"
        material.rho = args.number(3)
        material.mcp = MCPDefinition(
            args.number(4),
            args.number(5),
            args.number(6),
            args.number(7),
            args.number(8),
            args.number(9),
            args.number(10),
        )
        _ = args.number(11)
        if n >= 13:
            _ = args.number(12)
    elif kind in ["ASDPlasticMaterial3D", "ASDPlasticMaterial"]:
        asd_plastic(material, n, args)
    elif kind == "CapPlasticity":
        expect(n >= 7, "CapPlasticity expects tag ndm rho G K")
        var dimensions = args.integer(3)
        expect(dimensions in [2, 3], "CapPlasticity dimension must be two or three")
        material.rho = args.number(4)
        var shear = args.number(5)
        var bulk = args.number(6)
        if python:
            expect(n != 12, "CapPlasticity cannot read ten optional parameters from five arguments")
            material.cap_plasticity = default_cap_plasticity(dimensions, shear, bulk)
        elif n == 7:
            material.cap_plasticity = default_cap_plasticity(dimensions, shear, bulk)
        else:
            expect(n >= 17, "CapPlasticity requires all ten optional shape parameters")
            material.cap_plasticity = CapPlasticityDefinition(
                dimensions,
                shear,
                bulk,
                args.number(7),
                args.number(8),
                args.number(9),
                args.number(10),
                args.number(11),
                args.number(12),
                args.number(13),
                args.number(14),
                -abs(args.number(15)),
                args.number(16),
            )
    elif kind == "TruncatedDP":
        expect(7 <= n <= 11, "TruncatedDP expects tag ndm rho G K ?theta? ?alpha? ?T? ?tol?")
        var dimensions = args.integer(3)
        expect(dimensions in [2, 3], "TruncatedDP dimension must be two or three")
        material.rho = args.number(4)
        material.linear_cap = LinearCapDefinition(
            dimensions,
            args.number(5),
            args.number(6),
            args.number(7) if n >= 8 else 0.11,
            args.number(8) if n >= 9 else 2.6614e7,
            -abs(args.number(9)) if n >= 10 else -2.0684e6,
        )
        if n == 11:
            _ = args.number(10)
    elif kind == "LinearElasticGGmax":
        expect(n >= 7, kind + " expects tag G K|nu rho curveType ?chi? ?curve parameters?")
        material.rho = args.number(5)
        var curve = args.integer(6)
        var chi = 0.0
        var start = 7
        if curve != 0 or (n - start) % 2 == 1:
            chi = optional_number(args, n, start, 0.0)
            start += 1
        var parameters = Array[Float64, 3](fill=0.0)
        if curve != 0:
            for i in range(min(n - start, 3)):
                parameters[i] = args.number(start + i)
        var definition = GGMaxDefinition(
            args.number(3), args.number(4), chi, curve, parameters^, [], []
        )
        if curve == 0:
            expect(n - start >= 4, kind + " expects at least two strain/ratio pairs")
            for i in range(start, n, 2):
                definition.add_curve_point(args.number(i), args.number(i + 1))
        material.ggmax = definition^
    elif kind == "PressureDependentElastic3D":
        expect(n >= 6, kind + " expects tag E nu rho ?exponent pressure cutoff?")
        require(n <= 9, kind + " trailing arguments")
        material.E = args.number(3)
        material.nu = args.number(4)
        material.rho = args.number(5)
        material.pressure_dependent_elastic = PressureDependentElasticDef(
            material.E,
            material.nu,
            material.rho,
            optional_number(args, n, 6, 0.6),
            optional_number(args, n, 7, 100.0),
            optional_number(args, n, 8, 0.5),
        )
    elif kind == "FluidSolidPorous":
        expect(n in [6, 7], kind + " expects tag nd soilMaterial bulkModulus ?atmPressure?")
        material.soil_dimensions = args.integer(3)
        material.base_material = args.integer(4)
        material.porous_bulk = max(0.0, args.number(5))
        material.porous_atmospheric = optional_number(args, n, 6, 101.0)
        add_fluid_solid_porous(builder, material)
        return Reply()
    elif kind in ["DruckerPrager", "DruckerPragerThermal"]:
        expect(n >= 14, kind + " expects 11 to 13 material parameters")
        if kind == "DruckerPrager":
            require(n <= 16, kind + " trailing arguments")
        var p = doubles(args, 3, min(n, 16))
        material.drucker_prager = DruckerPragerDefinition(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]
        )
        if n >= 15:
            material.rho = p[11]
    elif kind == "FSAM":
        expect(n == 11, "FSAM expects tag rho steelX steelY concrete rhoX rhoY nu dowel")
        material.fsam = FSAMInput(
            args.number(3),
            args.integer(4),
            args.integer(5),
            args.integer(6),
            args.number(7),
            args.number(8),
            args.number(9),
            args.number(10),
        )
    elif kind == "ConcreteS":
        expect(n == 8, "ConcreteS expects tag E nu fc ft Es")
        material.E = args.number(3)
        material.nu = args.number(4)
        material.fc = args.number(5)
        material.ft = args.number(6)
        material.Es = args.number(7)
    elif kind in ["BeamFiber2dPS", "BeamFiberMaterial2dPS", "PlaneStrain", "PlaneStrainMaterial"]:
        expect(n >= 4, kind + " expects tag matTag")
        material.type = (
            "BeamFiber2dPS" if kind in ["BeamFiber2dPS", "BeamFiberMaterial2dPS"] else "PlaneStrain"
        )
        material.base_material = args.integer(3)
        expect(
            material.base_material in builder.materials_state.nd_tags,
            kind + " base material not found",
        )
    elif kind in ["PlateFiberMaterialThermal", "PlateFiberThermal"]:
        expect(n >= 4, kind + " expects tag matTag")
        material.type = "PlateFiberMaterialThermal"
        material.base_material = args.integer(3)
        var has_thermal_base = False
        for base in builder.input.materials:
            if base.id == material.base_material and base.nd_material:
                has_thermal_base = Bool(base.thermal_isotropic)
                break
        expect(has_thermal_base, kind + " requires a thermal 3D base material")
    elif kind in ["PlateFiber", "PlaneStress", "BeamFiber", "BeamFiber2d"]:
        expect(n == 4, kind + " material expects tag matTag")
        material.base_material = args.integer(3)
    elif kind == "PlateFromPlaneStressThermal":
        expect(n >= 5, kind + " expects tag matTag gmod")
        material.base_material = args.integer(3)
        expect(
            material.base_material in builder.materials_state.nd_tags,
            kind + " base material not found",
        )
        material.gmod = args.number(4)
    elif kind in ["PlateFromPlaneStress", "PlateFromPlaneStressMaterial"]:
        expect(n == 5, "PlateFromPlaneStress expects tag matTag gmod")
        material.type = "PlateFromPlaneStress"
        material.base_material = args.integer(3)
        material.gmod = args.number(4)
    elif kind in ["PlateRebarThermal", "PlateRebarMaterialThermal"]:
        expect(n >= 5, kind + " expects tag matTag angle")
        material.type = "PlateRebarThermal"
        material.base_material = args.integer(3)
        expect(
            material.base_material in builder.materials_state.uniaxial_tags,
            kind + " base material not found",
        )
        material.angle = args.number(4)
    elif kind in ["PlateRebar", "PlateRebarMaterial"]:
        expect(n == 5, "PlateRebar expects tag matTag angle")
        material.type = "PlateRebar"
        material.base_material = args.integer(3)
        material.angle = args.number(4)
    elif kind == "InitialStateAnalysisWrapper":
        expect(n == 5, "InitialStateAnalysisWrapper expects tag materialTag nd")
        add_initial_state_wrapper(builder, material.id, args.integer(3), args.integer(4))
        return Reply()
    elif kind == "PressureDependMultiYield03":
        add_soil_03(builder, material, n, args)
        return Reply()
    elif kind in [
        "PressureIndependMultiYield",
        "MultiYieldSurfaceClay",
        "PressureDependMultiYield",
        "PressureDependMultiYield02",
    ]:
        add_soil(builder, material, n, args)
        return Reply()
    else:
        require(False, "nDMaterial " + kind)
    add_nd_material(builder, material)
    return Reply()


def handle_soil_parameter[
    A: CommandArgs
](mut builder: CaseBuilder, n: Int, args: A) raises -> Optional[Reply]:
    if n < 4 or args.word(1) not in ["-val", "-value"]:
        return None
    var tagged = args.token(n - 2) in [
        "combinedBulkModulus",
        "updateMaterialStage",
        "FirstCall",
        "IntegrationScheme",
        "refShearModulus",
        "ShearModulus",
        "poissonRatio",
        "voidRatio",
        "PostShake",
        "Su_factor",
        "materialState",
        "Jacobian",
        "stressCorrection",
        "shearModulus",
        "bulkModulus",
        "frictionAngle",
        "cohesion",
    ]
    var name = args.word(n - 2 if tagged else n - 1)
    if not tagged and name not in [
        "G",
        "K",
        "cohesion",
        "E",
        "nu",
        "v",
        "rho",
        "materialState",
        "poissonRatio",
        "updateStride",
        "updateOnDemand",
        "requestUpdate",
        "debugUpdate",
        "strideByStep",
        "updateStrideByStep",
        "gammaScale",
        "equivLinearFactor",
        "chi",
        "dampingCoeff",
        "dampUseInitial",
        "dampingUseInitial",
        "eps0",
        "eps0_11",
        "eps0_22",
        "eps0_33",
        "eps0_12",
        "eps0_23",
        "eps0_13",
    ]:
        return None
    var tag: Optional[Int] = None
    if tagged:
        # OPS_setParameter forwards char** to the material's atoi selector.
        tag = element_response_index(args, n - 1)
    var point = 0
    var end = n - 2 if tagged else n - 1
    if end >= 7 and args.token(end - 2) == "material":
        point = args.integer(end - 1)
        end -= 2
    var ids: List[Int] = []
    if end == 3:
        for element in builder.input.elements:
            ids.append(element.id)
    elif args.word(3) == "-eleRange":
        require(end == 6, "soil parameter element range")
        var first = args.integer(4)
        var last = args.integer(5)
        for element in builder.input.elements:
            if min(first, last) <= element.id <= max(first, last):
                ids.append(element.id)
    else:
        require(args.word(3) in ["-ele", "-eles", "-element"], "soil parameter element selection")
        for i in range(4, end):
            ids.append(args.integer(i))
    var status = set_soil_parameter(builder, ids, point, tag, name, args.number(2))
    return Optional(Reply(status.value()) if status else Reply(clear=True))
