from elements.friction_model import FrictionModel, FrictionModelTag
from engine_api.case_builder import CaseBuilder
from engine_api.builder.friction import add_friction_model
from frontends.tcl.arguments import Raw, Words, expect, require, word, integer, number, doubles


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    expect(n >= 3, "frictionModel expects type and tag")
    var kind = word(w, 1)
    var tag = integer(interp, w, 2)
    var model = FrictionModel()
    var count = 0
    if kind in ["Coulomb", "Constant"]:
        model.kind = FrictionModelTag.Coulomb
        count = 1
    elif kind in ["VelDependent", "VDependent"]:
        model.kind = FrictionModelTag.VelDependent
        count = 3
    elif kind in ["VelPressureDep", "VPDependent"]:
        model.kind = FrictionModelTag.VelPressureDep
        count = 6
    elif kind in ["VelNormalFrcDep", "VNDependent"]:
        model.kind = FrictionModelTag.VelNormalFrcDep
        count = 8
    elif kind in ["VelDepMultiLinear", "VDependentMultiLinear"]:
        model.kind = FrictionModelTag.VelDepMultiLinear
        var pairs = (n - 5) // 2
        expect(
            2 <= pairs <= 64
            and n == 5 + 2 * pairs
            and word(w, 3) == "-vel"
            and word(w, 4 + pairs) == "-frn",
            kind + " expects -vel velocities -frn coefficients with 2 to 64 pairs",
        )
        model.velocities = doubles(interp, w, 4, 4 + pairs)
        model.coefficients = doubles(interp, w, 5 + pairs, n)
        add_friction_model(s, tag, model^)
        return
    else:
        require(False, "frictionModel type " + kind)
    expect(n == 3 + count, kind + " expects " + String(count) + " parameters")
    for i in range(count):
        model.parameters[i] = number(interp, w, i + 3)
    add_friction_model(s, tag, model^)
