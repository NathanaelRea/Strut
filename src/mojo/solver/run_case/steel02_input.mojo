from std.os import abort

from materials.uniaxial.catalogue import lower_steel02, validate_steel02_base
from materials.uniaxial.core import UniMaterialDef
from solver.run_case.input_types import MaterialInput


def lower_steel02_input[
    validate_base: Bool, validate_options: Bool
](mat: MaterialInput) -> UniMaterialDef:
    # Each runner historically validates a different subset of the typed input.
    comptime if validate_base:
        validate_steel02_base(mat.Fy, mat.E0, mat.b)
    comptime if validate_options:
        if mat.has_r0 != mat.has_cr1 or mat.has_r0 != mat.has_cr2:
            abort("Steel02 requires R0, cR1, cR2 together")
        if mat.has_a1 != mat.has_a2 or mat.has_a1 != mat.has_a3 or mat.has_a1 != mat.has_a4:
            abort("Steel02 requires a1, a2, a3, a4 together")
        if mat.has_a1 and not mat.has_r0:
            abort("Steel02 a1-a4 require R0, cR1, cR2")
        if mat.has_siginit and not mat.has_a1:
            abort("Steel02 sigInit requires a1-a4 and R0/cR1/cR2")
    return lower_steel02[validate_options](
        mat.Fy,
        mat.E0,
        mat.b,
        Optional((mat.R0, mat.cR1, mat.cR2)) if mat.has_r0 else None,
        Optional((mat.a1, mat.a2, mat.a3, mat.a4)) if mat.has_a1 else None,
        Optional(mat.sigInit) if mat.has_siginit else None,
    )
