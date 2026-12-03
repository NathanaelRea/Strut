from engine_api.case_builder import CaseBuilder
from engine_api.builder.materials import add_direct_uniaxial
from materials.uniaxial.core import (
    limit_state_definition,
    pinching_limit_state_definition,
    calibrated_pinching_limit_state_definition,
)
from ..args import CommandArgs, doubles, expect
from ..reply import Reply


def define_limit_curve[A: CommandArgs](mut builder: CaseBuilder, args: A) raises -> Reply:
    var n = args.count()
    expect(n >= 3, "limitCurve expects type and tag")
    var kind = args.word(1)
    expect(
        kind in ["ThreePoint", "Shear", "Axial", "RotationShearCurve"],
        "unsupported limitCurve type " + kind,
    )
    if kind == "RotationShearCurve":
        return _define_rotation_shear_curve(builder, args, n)
    if kind == "Axial":
        return _define_axial_limit_curve(builder, args, n)
    expect(
        n >= 14 and n <= 19, "limitCurve expects element, capacity data, slope, residual and modes"
    )
    var deformation = args.integer(12)
    expect(deformation in [1, 2], "ThreePoint deformation type must be 1 or 2")
    expect(deformation == 1 or n >= 18, "limitCurve drift needs two nodes, a DOF and a length axis")
    expect(n <= 18 or kind == "Shear", "only Shear accepts the optional drift shift")
    var tag = args.integer(2)
    expect(tag not in builder.materials_state.limit_curves, "duplicate limit curve tag")
    var values = doubles(args, 4, 12)
    for i in [3, 12, 13]:
        values.append(Float64(args.integer(i)))
    for i in range(14, 18):
        values.append(Float64(args.integer(i)) if deformation == 2 else 0.0)
    if kind == "Shear":
        values.append(args.number(18) if n == 19 else 0.0)
    builder.materials_state.limit_curves[tag] = values^
    return Reply()


def _define_rotation_shear_curve[
    A: CommandArgs
](mut builder: CaseBuilder, args: A, n: Int) raises -> Reply:
    expect(n in [11, 25], "RotationShearCurve expects 9 or 23 arguments")
    var tag = args.integer(2)
    var column = args.integer(3)
    var first = args.integer(4)
    var second = args.integer(5)
    var axis = args.integer(6)
    expect(tag not in builder.materials_state.limit_curves, "duplicate limit curve tag")
    expect(column in builder.elements_state.element_tags, "unknown RotationShearCurve column")
    expect(first in builder.nodes and second in builder.nodes, "unknown RotationShearCurve node")
    expect(axis >= 3 and axis <= 6, "invalid RotationShearCurve rotation axis")
    var shear = args.number(7)
    var residual = args.number(8)
    var slope = args.number(9)
    var direct = n == 11
    expect(shear == -1.0 or shear > 0.0 or (not direct and shear == 0.0), "invalid shear limit")
    expect(residual >= -1.0, "invalid residual shear strength")
    expect(slope < 0.0 or (not direct and slope == 0.0), "invalid shear degrading slope")
    var rotation = args.number(10) if direct else 0.0
    var mode = 0 if direct else args.integer(10)
    expect(rotation > 0.0 if direct else mode in [1, 2, 3, 4, 5], "invalid rotation limit")
    var values: List[Float64] = [
        shear,
        rotation,
        Float64(mode),
        0.0,
        0.0,
        0.0,
        slope,
        residual,
        Float64(column),
        2.0,
        0.0,
        Float64(first),
        Float64(second),
        Float64(axis),
        1.0,
    ]
    for i in range(11, 24):
        values.append(0.0 if direct else abs(args.number(i)))
    values.append(0.0 if direct else args.number(24))
    builder.materials_state.limit_curves[tag] = values^
    return Reply()


def _define_axial_limit_curve[
    A: CommandArgs
](mut builder: CaseBuilder, args: A, n: Int,) raises -> Reply:
    expect(n in [9, 14, 15], "Axial expects a column, Fsw, Kdeg, Fres and response modes")
    var tag = args.integer(2)
    expect(tag not in builder.materials_state.limit_curves, "duplicate limit curve tag")
    var deformation = args.integer(7)
    expect(deformation in [1, 2], "Axial deformation type must be 1 or 2")
    expect(deformation == 1 or n >= 14, "Axial drift needs two nodes, a DOF and a length axis")
    expect(n != 15 or args.integer(14) == 0, "Axial element removal is unsupported")
    var values: List[Float64] = [
        args.number(4),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        args.number(5),
        args.number(6),
    ]
    values.append(Float64(args.integer(3)))
    values.append(Float64(deformation))
    values.append(Float64(args.integer(8)))
    for i in range(9, 13):
        values.append(Float64(args.integer(i)) if deformation == 2 else 0.0)
    values.append(args.number(13) if n >= 14 else 0.0)
    values.append(0.0)
    builder.materials_state.limit_curves[tag] = values^
    return Reply()


def add_limit_state[A: CommandArgs](mut builder: CaseBuilder, tag: Int, args: A, n: Int) raises:
    expect(n in [22, 23], "LimitState requires three backbone points and a limit curve")
    var curve = args.integer(20)
    expect(curve in builder.materials_state.limit_curves, "unknown limit curve tag")
    var curve_type = args.integer(21)
    var axial = len(builder.materials_state.limit_curves[curve]) == 17
    expect(
        curve_type == (1 if axial else 2), "LimitState curve type does not match its limit curve"
    )
    var degrade = n == 23 and args.integer(22) == 1
    var parameters = doubles(args, 3, 20)
    add_direct_uniaxial(
        builder,
        tag,
        "LimitState",
        limit_state_definition(parameters, builder.materials_state.limit_curves[curve], degrade),
    )


def add_pinching_limit_state[
    A: CommandArgs
](mut builder: CaseBuilder, tag: Int, args: A, n: Int) raises:
    expect(n in [23, 34], "PinchingLimitState expects 21 or 32 arguments")
    expect(args.integer(7) == 2, "PinchingLimitState requires a non-axial curve type 2")
    var curve = args.integer(8)
    expect(curve in builder.materials_state.limit_curves, "unknown limit curve tag")
    if n == 23:
        var column = args.integer(9)
        expect(column in builder.elements_state.element_tags, "unknown calibration element")
        add_direct_uniaxial(
            builder,
            tag,
            "PinchingLimitState",
            calibrated_pinching_limit_state_definition(
                args.number(6),
                args.integer(3),
                args.integer(4),
                args.integer(5),
                column,
                doubles(args, 10, n),
                builder.materials_state.limit_curves[curve],
            ),
        )
        return
    add_direct_uniaxial(
        builder,
        tag,
        "PinchingLimitState",
        pinching_limit_state_definition(
            args.number(6),
            args.integer(3),
            args.integer(4),
            args.integer(5),
            doubles(args, 9, n),
            builder.materials_state.limit_curves[curve],
        ),
    )
