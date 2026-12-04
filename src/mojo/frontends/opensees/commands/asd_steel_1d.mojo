from materials.uniaxial.core import UniMaterialDef, asd_steel_1d_definition
from ..args import CommandArgs, expect


def parse_asd_steel_1d[A: CommandArgs](args: A, n: Int) raises -> Tuple[UniMaterialDef, Int]:
    expect(n >= 7, "ASDSteel1D expects tag E sy su eu")
    var values: List[Float64] = [
        args.number(4),
        args.number(5),
        args.number(6),
        0.5,
        0.0,
        0.0,
        0.05,
        0.01,
        0.0,
        0.0,
        0.0,
    ]
    var i = 7
    var slip_material = -1
    values.extend([0.0, 100.0, 1.0e-6, 1.0e-6])
    while i < n:
        var option = args.token(i)
        i += 1
        if option == "-implex":
            values[4] = 1.0
        elif option == "-implexControl":
            expect(i + 2 <= n, "ASDSteel1D -implexControl expects tolerance and limit")
            values[5] = 1.0
            values[6] = args.number(i)
            values[7] = args.number(i + 1)
            i += 2
        elif option == "-auto_regularization":
            values[8] = 1.0
        elif option in ["-fracture", "-slip", "-buckling"]:
            if option == "-buckling":
                expect(i < n, "ASDSteel1D -buckling expects a length")
                values[11] = args.number(i)
                expect(values[11] > 0.0, "ASDSteel1D buckling length must be positive")
                i += 1
            elif option == "-slip":
                expect(i < n, "ASDSteel1D -slip expects a material tag")
                slip_material = args.integer(i)
                i += 1
            else:
                values[9] = 1.0
            if i < n:
                var radius: Optional[Float64] = None
                try:
                    radius = args.number(i)
                except:
                    pass
                if radius:
                    var value = radius.value()
                    expect(value > 0.0, "ASDSteel1D requires a positive radius")
                    expect(values[10] == 0.0 or values[10] == value, "conflicting ASDSteel1D radii")
                    values[10] = value
                    i += 1
        elif option in ["-K_alpha", "-max_iter", "-tolU", "-tolR"]:
            expect(i < n, "ASDSteel1D missing " + option + " value")
            var value = args.number(i)
            if option == "-K_alpha":
                values[3] = value
            elif option == "-max_iter":
                values[12] = value
            elif option == "-tolU":
                values[13] = value
            else:
                values[14] = value
            i += 1
        else:
            raise Error("unsupported ASDSteel1D option " + option)
    if slip_material >= 0:
        expect(values[10] > 0.0, "ASDSteel1D slip requires a positive bar radius")
    if values[11] > 0.0:
        expect(values[10] > 0.0, "ASDSteel1D buckling requires a positive bar radius")
    return (asd_steel_1d_definition(args.number(3), values^), slip_material)
