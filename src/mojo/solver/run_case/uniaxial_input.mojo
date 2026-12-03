from materials.uniaxial.catalogue import lower_concrete, lower_steel01
from materials.uniaxial.core import UniMaterialDef
from solver.run_case.input_types import MaterialInput


def lower_steel01_input[
    validate: Bool, allow_softening: Bool = False
](material: MaterialInput) -> UniMaterialDef:
    return lower_steel01[validate, allow_softening](
        material.type == "Steel01Thermal",
        material.Fy,
        material.E0,
        material.b,
        material.a1,
        Optional(material.a2) if material.has_a2 else None,
        material.a3,
        Optional(material.a4) if material.has_a4 else None,
    )


def lower_concrete02_input[
    validate: Bool, compare_harness: Bool = False
](material: MaterialInput) -> UniMaterialDef:
    return lower_concrete[True, validate, compare_harness](
        material.fpc,
        material.epsc0,
        material.fpcu,
        material.epscu,
        Optional((material.rat, material.ft, material.Ets)) if material.has_rat else None,
        material.has_rat != material.has_ft or material.has_rat != material.has_ets,
    )
