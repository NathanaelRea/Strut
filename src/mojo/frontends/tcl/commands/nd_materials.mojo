from engine_api.case_builder import CaseBuilder
from engine_api.builder.nd_materials import (
    add_nd_material,
    add_initial_state_wrapper,
    add_pressure_independent_material,
    add_pressure_dependent_material,
)
from materials.drucker_prager import DruckerPragerDefinition
from materials.fsam import FSAMInput
from materials.pressure_depend_multi_yield import PressureDependMultiYieldDef
from materials.pressure_depend_multi_yield_02 import PressureDependMultiYield02Parameters
from materials.pressure_independ_multi_yield import PressureIndependMultiYieldDef
from solver.run_case.input_types import MaterialInput
from ..arguments import (
    Raw,
    Words,
    doubles,
    expect,
    integer,
    number,
    optional_integer,
    optional_number,
    require,
    word,
)


def add_soil(
    mut builder: CaseBuilder, var material: MaterialInput, interp: Raw, n: Int, w: Words
) raises:
    var independent = material.type == "PressureIndependMultiYield"
    var variant_02 = material.type == "PressureDependMultiYield02"
    var required_end = 9 if independent else 16 if variant_02 else 18
    expect(n >= required_end, "incomplete " + material.type + " parameters")
    material.soil_dimensions = integer(interp, w, 3)
    material.rho = number(interp, w, 4)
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
    elif kind == "ElasticCrossAnisotropic":
        expect(n == 8 or n == 9, "ElasticCrossAnisotropic expects tag Eh Ev nuhv nuhh Ghv ?rho?")
        for i in range(5):
            material.cross_anisotropic[i] = number(interp, w, i + 3)
        material.rho = optional_number(interp, w, n, 8, 0.0)
    elif kind == "ContactMaterial2D":
        expect(n == 7, "ContactMaterial2D expects tag mu G c t")
        for i in range(4):
            material.contact_parameters[i] = number(interp, w, i + 3)
        expect(
            material.contact_parameters[1] > 0.0,
            "ContactMaterial2D requires positive tangential stiffness",
        )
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
    elif kind == "PlaneStressUserMaterial":
        expect(n >= 6, "PlaneStressUserMaterial expects tag nstatevs nprops and properties")
        _ = integer(interp, w, 3)
        expect(
            n - 5 == max(integer(interp, w, 4), 1),
            "PlaneStressUserMaterial property count does not match nprops",
        )
        _ = doubles(interp, w, 5, n)
    elif kind == "PlateFiber":
        expect(n == 4, "PlateFiber material expects tag matTag")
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
    elif kind in [
        "PressureIndependMultiYield",
        "PressureDependMultiYield",
        "PressureDependMultiYield02",
    ]:
        add_soil(builder, material, interp, n, w)
        return
    else:
        require(False, "nDMaterial " + kind)
    add_nd_material(builder, material)
