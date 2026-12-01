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
from materials.j2_plasticity import J2Definition
from materials.plastic_damage_concrete import PlasticDamageConcrete
from materials.pressure_dependent_elastic import PressureDependentElasticDef
from materials.pressure_depend_multi_yield import PressureDependMultiYieldDef
from materials.pressure_depend_multi_yield_02 import PressureDependMultiYield02Parameters
from materials.pressure_depend_multi_yield_03 import PressureDependMultiYield03Parameters
from materials.pressure_independ_multi_yield import PressureIndependMultiYieldDef
from solver.run_case.input_types import MaterialInput
from frontends.tcl.arguments import (
    Raw,
    Words,
    doubles,
    expect,
    integer,
    list_items,
    number,
    optional_integer,
    optional_number,
    require,
    result,
    word,
)


def asd_curve(interp: Raw, w: Words, mut i: Int, n: Int) raises -> List[Float64]:
    expect(i < n, "ASDConcrete3D missing hardening list")
    var values: List[Float64] = []
    while i < n:
        try:
            values.append(Float64(word(w, i)))
        except:
            break
        i += 1
    if len(values) == 0:
        var items = list_items(interp, w, i)
        values = doubles(interp, items[1], 0, items[0])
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


def asd_concrete(mut material: MaterialInput, interp: Raw, n: Int, w: Words) raises:
    expect(n >= 5, "ASDConcrete3D expects tag E nu")
    material.E = number(interp, w, 3)
    material.nu = number(interp, w, 4)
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
        var option = word(w, i)
        i += 1
        if option == "-implex":
            implex = True
        elif option == "-tangent":
            tangent = True
        elif option == "-implexControl":
            expect(i + 2 <= n, "ASDConcrete3D -implexControl expects two values")
            control = True
            tolerance = number(interp, w, i)
            minimum_step = number(interp, w, i + 1)
            i += 2
        elif option == "-crackPlanes":
            expect(i + 3 <= n, "ASDConcrete3D -crackPlanes expects three values")
            divisions_t = integer(interp, w, i)
            divisions_c = integer(interp, w, i + 1)
            smoothing = number(interp, w, i + 2)
            i += 3
        elif option in ["-Te", "-Ts", "-Td", "-Ce", "-Cs", "-Cd"]:
            curves[option] = asd_curve(interp, w, i, n)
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
            var value = number(interp, w, i)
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


def add_soil(
    mut builder: CaseBuilder, var material: MaterialInput, interp: Raw, n: Int, w: Words
) raises:
    var clay = material.type == "MultiYieldSurfaceClay"
    var independent = material.type == "PressureIndependMultiYield" or clay
    var variant_02 = material.type == "PressureDependMultiYield02"
    var required_end = 9 if independent else 16 if variant_02 else 18
    expect(n >= required_end, "incomplete " + material.type + " parameters")
    material.soil_dimensions = integer(interp, w, 3)
    material.rho = number(interp, w, 4)
    if clay:
        expect(material.soil_dimensions in [2, 3], "MultiYieldSurfaceClay requires nd=2 or nd=3")
        material.rho = max(0.0, material.rho)
        # The pinned factory reads only the six required values.
        require(
            n <= 13
            and optional_number(interp, w, n, 9, 0.0) == 0.0
            and optional_number(interp, w, n, 10, 100.0) == 100.0
            and optional_number(interp, w, n, 11, 0.0) == 0.0
            and optional_integer(interp, w, n, 12, 20) == 20,
            "MultiYieldSurfaceClay ignored optional parameters",
        )
    expect(material.rho >= 0.0, "soil material requires nonnegative density")
    var shear = number(interp, w, 5)
    var bulk = number(interp, w, 6)
    var count_index = 12 if independent else required_end
    var count = optional_integer(interp, w, n, count_index, 20)
    var maximum = 100 if variant_02 else 40
    var curve_count = -count if -maximum < count < 0 else 0
    var tail = count_index + 1 + 2 * curve_count
    if n > count_index:
        var optional_count = 0 if independent else 12 if variant_02 else 8
        expect(
            tail <= n <= tail + optional_count,
            "invalid " + material.type + " reduction curve or optional parameters",
        )
    var curve = doubles(interp, w, count_index + 1, tail)
    var surfaces = curve_count if curve_count else count
    if independent:
        add_pressure_independent_material(
            builder,
            material,
            PressureIndependMultiYieldDef(
                material.rho,
                shear,
                bulk,
                number(interp, w, 7),
                number(interp, w, 8),
                optional_number(interp, w, n, 9, 0.0),
                optional_number(interp, w, n, 10, 100.0),
                optional_number(interp, w, n, 11, 0.0),
                surfaces,
                curve,
                clay,
            ),
        )
        return

    var dilate1 = number(interp, w, 13)
    var dilate2 = number(interp, w, 14)
    var liquefy_pressure = 0.0
    var liquefy_size = 0.0
    var liquefy_translation = 0.0
    var variant = PressureDependMultiYield02Parameters(variant_02, 5.0, 0.0, 0.0, 1.0, 0.0)
    if variant_02:
        var contraction3 = dilate1
        dilate1 = dilate2
        dilate2 = optional_number(interp, w, n, tail + 1, 3.0)
        variant = PressureDependMultiYield02Parameters(
            True,
            optional_number(interp, w, n, tail, 5.0),
            contraction3,
            number(interp, w, 15),
            optional_number(interp, w, n, tail + 2, 1.0),
            optional_number(interp, w, n, tail + 3, 0.0),
        )
        tail += 4
    else:
        liquefy_pressure = number(interp, w, 15)
        liquefy_size = number(interp, w, 16)
        liquefy_translation = number(interp, w, 17)

    add_pressure_dependent_material(
        builder,
        material,
        PressureDependMultiYieldDef(
            shear,
            bulk,
            number(interp, w, 7),
            number(interp, w, 8),
            number(interp, w, 9),
            number(interp, w, 10),
            number(interp, w, 11),
            number(interp, w, 12),
            dilate1,
            dilate2,
            liquefy_pressure,
            liquefy_size,
            liquefy_translation,
            surfaces,
            curve,
            optional_number(interp, w, n, tail, 0.6),
            optional_number(interp, w, n, tail + 1, 0.9),
            optional_number(interp, w, n, tail + 2, 0.02),
            optional_number(interp, w, n, tail + 3, 0.7),
            optional_number(interp, w, n, tail + 4, 101.0),
            optional_number(interp, w, n, tail + 5, 0.1 if variant_02 else 0.3),
            optional_number(interp, w, n, tail + 6, 0.0),
            optional_number(interp, w, n, tail + 7, 1.0),
            variant,
        ),
    )


def add_soil_03(
    mut builder: CaseBuilder, var material: MaterialInput, interp: Raw, n: Int, w: Words
) raises:
    expect(n >= 21, "incomplete PressureDependMultiYield03 parameters")
    material.soil_dimensions = Int(number(interp, w, 3))
    material.rho = number(interp, w, 4)
    expect(material.rho >= 0.0, "soil material requires nonnegative density")
    var p = doubles(interp, w, 5, 21)
    var count = optional_integer(interp, w, n, 21, 20)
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
            doubles(interp, w, 22, tail),
            0.6,
            0.9,
            0.02,
            0.7,
            optional_number(interp, w, n, tail + 2, 101.0),
            optional_number(interp, w, n, tail + 3, 1.73),
            0.0,
            1.0,
            PressureDependMultiYield02Parameters(
                True,
                p[9],
                p[10],
                p[15],
                optional_number(interp, w, n, tail, 1.0),
                optional_number(interp, w, n, tail + 1, 0.0),
            ),
            PressureDependMultiYield03Parameters(Int(p[7]), p[11], p[12]),
        ),
    )


def handle(
    mut builder: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    require(builder.dimension > 0, "command")
    expect(n >= 4, "nDMaterial expects type, tag and parameters")
    var kind = word(w, 1)
    var material = MaterialInput()
    material.id = integer(interp, w, 2)
    material.type = kind
    if kind in ["ElasticIsotropic", "ElasticIsotropic3D"]:
        expect(n == 5 or n == 6, "ElasticIsotropic expects tag E nu ?rho?")
        material.type = "ElasticIsotropic"
        material.E = number(interp, w, 3)
        material.nu = number(interp, w, 4)
        material.rho = optional_number(interp, w, n, 5, 0.0)
    elif kind == "SAniSandMS":
        expect(n >= 22, kind + " missing required parameters")
        require(n <= 27, kind + " trailing arguments")
        add_sanisand_ms(builder, material, doubles(interp, w, 3, n))
        return
    elif kind == "ManzariDafalias":
        expect(n >= 21, kind + " missing required parameters")
        require(n <= 26, kind + " trailing arguments")
        add_manzari_dafalias(builder, material, doubles(interp, w, 3, n))
        return
    elif kind == "PM4Sand":
        expect(n >= 7, kind + " missing required parameters")
        require(n <= 31, kind + " trailing arguments")
        add_pm4sand(builder, material, doubles(interp, w, 3, n))
        return
    elif kind == "PM4Silt":
        expect(n >= 8, kind + " missing required parameters")
        require(n <= 32, kind + " trailing arguments")
        add_pm4silt(builder, material, doubles(interp, w, 3, n))
        return
    elif kind in ["stressDensity", "StressDensity"]:
        expect(n >= 20, kind + " missing required parameters")
        require(n == 20, kind + " extended parameters")
        add_stress_density(builder, material, doubles(interp, w, 3, n))
        return
    elif kind == "CycLiqCP":
        expect(n >= 14, kind + " expects 11 material parameters")
        var p = doubles(interp, w, 3, 14)
        material.rho = optional_number(interp, w, n, 14, 0.0)
        material.cyc_liq_cp = CycLiqCPDef(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], material.rho
        )
    elif kind == "CycLiqCPSP":
        expect(n >= 18, kind + " expects 15 material parameters")
        var p = doubles(interp, w, 3, 18)
        material.rho = optional_number(interp, w, n, 18, 0.0)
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
        var p = doubles(interp, w, 3, 12)
        material.rho = p[0]
        material.C = p[1]
        material.alpha = p[5]
        material.bounding_cam_clay = BoundingCamClayDef(
            material.rho, p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]
        )
    elif kind == "J2CyclicBoundingSurface":
        expect(n == 12, kind + " expects 9 material parameters")
        var p = doubles(interp, w, 3, 12)
        material.rho = p[3]
        material.K = p[1]
        material.j2_cyclic_bounding_surface = J2CyclicBoundingSurfaceDef(
            p[0], p[1], p[2], material.rho, p[4], p[5], p[6], p[7], p[8]
        )
    elif kind == "ContactMaterial2D":
        expect(n == 7, "ContactMaterial2D expects tag mu G c t")
        for i in range(4):
            material.contact_parameters[i] = number(interp, w, i + 3)
        expect(
            material.contact_parameters[1] > 0.0,
            "ContactMaterial2D requires positive tangential stiffness",
        )
    elif kind == "ASDConcrete3D":
        asd_concrete(material, interp, n, w)
    elif kind in ["J2Plasticity", "J2"]:
        expect(n >= 9, "J2Plasticity expects tag K G sig0 sigInf delta H ?eta?")
        require(n <= 10, "J2Plasticity trailing arguments")
        var p = doubles(interp, w, 3, 9)
        material.type = "J2Plasticity"
        material.K = p[0]
        material.j2 = J2Definition(
            p[0], p[1], p[2], p[3], p[4], p[5], optional_number(interp, w, n, 9, 0.0)
        )
    elif kind in [
        "PlasticDamageConcrete",
        "PlasticDamageConcrete3d",
        "PlasticDamageConcretePlaneStress",
    ]:
        expect(7 <= n <= 11, kind + " expects tag E nu ft fc ?beta Ap An Bn?")
        if kind == "PlasticDamageConcrete":
            material.type = "PlasticDamageConcrete3d"
        material.E = number(interp, w, 3)
        material.nu = number(interp, w, 4)
        material.ft = number(interp, w, 5)
        material.has_ft = True
        material.concrete_damage = PlasticDamageConcrete(
            material.E,
            material.nu,
            material.ft,
            number(interp, w, 6),
            optional_number(interp, w, n, 7, 0.6),
            optional_number(interp, w, n, 8, 0.5),
            optional_number(interp, w, n, 9, 2.0),
            optional_number(interp, w, n, 10, 0.75),
        )
    elif kind in ["ElasticOrthotropic", "ElasticOrthotropic3D"]:
        expect(n in [12, 13], kind + " expects nine elastic constants and optional density")
        material.type = "ElasticOrthotropic"
        for i in range(9):
            material.orthotropic[i] = number(interp, w, 3 + i)
        material.rho = optional_number(interp, w, n, 12, 0.0)
    elif kind == "PressureDependentElastic3D":
        expect(n >= 6, kind + " expects tag E nu rho ?exponent pressure cutoff?")
        require(n <= 9, kind + " trailing arguments")
        material.E = number(interp, w, 3)
        material.nu = number(interp, w, 4)
        material.rho = number(interp, w, 5)
        material.pressure_dependent_elastic = PressureDependentElasticDef(
            material.E,
            material.nu,
            material.rho,
            optional_number(interp, w, n, 6, 0.6),
            optional_number(interp, w, n, 7, 100.0),
            optional_number(interp, w, n, 8, 0.5),
        )
    elif kind == "FluidSolidPorous":
        expect(n in [6, 7], kind + " expects tag nd soilMaterial bulkModulus ?atmPressure?")
        material.soil_dimensions = integer(interp, w, 3)
        material.base_material = integer(interp, w, 4)
        material.porous_bulk = max(0.0, number(interp, w, 5))
        material.porous_atmospheric = optional_number(interp, w, n, 6, 101.0)
        add_fluid_solid_porous(builder, material)
        return
    elif kind == "DruckerPrager":
        expect(14 <= n <= 16, "DruckerPrager expects 11 to 13 material parameters")
        var p = doubles(interp, w, 3, n)
        material.drucker_prager = DruckerPragerDefinition(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]
        )
        if n >= 15:
            material.rho = p[11]
    elif kind == "FSAM":
        expect(n == 11, "FSAM expects tag rho steelX steelY concrete rhoX rhoY nu dowel")
        material.fsam = FSAMInput(
            number(interp, w, 3),
            integer(interp, w, 4),
            integer(interp, w, 5),
            integer(interp, w, 6),
            number(interp, w, 7),
            number(interp, w, 8),
            number(interp, w, 9),
            number(interp, w, 10),
        )
    elif kind == "ConcreteS":
        expect(n == 8, "ConcreteS expects tag E nu fc ft Es")
        material.E = number(interp, w, 3)
        material.nu = number(interp, w, 4)
        material.fc = number(interp, w, 5)
        material.ft = number(interp, w, 6)
        material.Es = number(interp, w, 7)
    elif kind in ["PlateFiber", "PlaneStress", "BeamFiber", "BeamFiber2d"]:
        expect(n == 4, kind + " material expects tag matTag")
        material.base_material = integer(interp, w, 3)
    elif kind in ["PlateFromPlaneStress", "PlateFromPlaneStressMaterial"]:
        expect(n == 5, "PlateFromPlaneStress expects tag matTag gmod")
        material.type = "PlateFromPlaneStress"
        material.base_material = integer(interp, w, 3)
        material.gmod = number(interp, w, 4)
    elif kind in ["PlateRebar", "PlateRebarMaterial"]:
        expect(n == 5, "PlateRebar expects tag matTag angle")
        material.type = "PlateRebar"
        material.base_material = integer(interp, w, 3)
        material.angle = number(interp, w, 4)
    elif kind == "InitialStateAnalysisWrapper":
        expect(n == 5, "InitialStateAnalysisWrapper expects tag materialTag nd")
        add_initial_state_wrapper(
            builder, material.id, integer(interp, w, 3), integer(interp, w, 4)
        )
        return
    elif kind == "PressureDependMultiYield03":
        add_soil_03(builder, material, interp, n, w)
        return
    elif kind in [
        "PressureIndependMultiYield",
        "MultiYieldSurfaceClay",
        "PressureDependMultiYield",
        "PressureDependMultiYield02",
    ]:
        add_soil(builder, material, interp, n, w)
        return
    else:
        require(False, "nDMaterial " + kind)
    add_nd_material(builder, material)


def handle_soil_parameter(mut builder: CaseBuilder, interp: Raw, n: Int, w: Words) raises -> Bool:
    if n < 4 or word(w, 1) not in ["-val", "-value"]:
        return False
    var tagged = word(w, n - 2) in [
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
    var name = word(w, n - 2 if tagged else n - 1)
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
    ]:
        return False
    var tag: Optional[Int] = None
    if tagged:
        tag = integer(interp, w, n - 1)
    var point = 0
    var end = n - 2 if tagged else n - 1
    if end >= 7 and word(w, end - 2) == "material":
        point = integer(interp, w, end - 1)
        end -= 2
    var ids: List[Int] = []
    if end == 3:
        for element in builder.input.elements:
            ids.append(element.id)
    elif word(w, 3) == "-eleRange":
        require(end == 6, "soil parameter element range")
        var first = integer(interp, w, 4)
        var last = integer(interp, w, 5)
        for element in builder.input.elements:
            if min(first, last) <= element.id <= max(first, last):
                ids.append(element.id)
    else:
        require(word(w, 3) in ["-ele", "-eles", "-element"], "soil parameter element selection")
        for i in range(4, end):
            ids.append(integer(interp, w, i))
    result(interp, set_soil_parameter(builder, ids, point, tag, name, number(interp, w, 2)))
    return True
