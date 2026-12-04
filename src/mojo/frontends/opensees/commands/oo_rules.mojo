from materials.uniaxial.oo_hysteretic_rules import (
    OORuleDef,
    OORuleFamily,
    oo_rule_kind,
    oo_rule_count,
)
from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, doubles, expect
from ..reply import Reply


def define_oo_rule[
    A: CommandArgs
](mut builder: CaseBuilder, command: String, args: A) raises -> Reply:
    expect(args.count() >= 3, command + " expects type and tag")
    var family = OORuleFamily.Unloading
    if command == "stiffnessDegradation":
        family = OORuleFamily.Stiffness
    elif command == "strengthDegradation":
        family = OORuleFamily.Strength
    var name = args.word(1)
    var kind = oo_rule_kind(family, name)
    expect(kind != 0, "unknown " + command + " type " + name)
    var key = (family, args.integer(2))
    expect(key not in builder.materials_state.oo_rules, "duplicate " + command + " tag")
    var end = 3 + oo_rule_count(kind)
    expect(args.count() >= end, "missing " + command + " properties")
    builder.materials_state.oo_rules[key] = OORuleDef(kind, doubles(args, 3, end))
    return Reply()
