from std.collections import Dict
from materials.uniaxial.asd_concrete_1d import (
    ASDConcrete1DOptions,
    asd_concrete_1d_curves,
    asd_concrete_1d_tables,
    asd_concrete_1d_check_table,
)
from materials.uniaxial.core import UniMaterialDef, asd_concrete_1d_definition
from .nd_materials import asd_curve
from ..args import CommandArgs, expect


def parse_asd_concrete_1d[A: CommandArgs](args: A, n: Int) raises -> UniMaterialDef:
    expect(n >= 4, "ASDConcrete1D expects tag and E")
    var modulus = args.number(3)
    expect(modulus > 0.0, "ASDConcrete1D requires positive E")
    var options = ASDConcrete1DOptions()
    var fc: Optional[Float64] = None
    var ft: Optional[Float64] = None
    var curves: Dict[String, List[Float64]] = {}
    var i = 4
    while i < n:
        var option = args.token(i)
        i += 1
        if option == "-implex":
            options.implex = True
        elif option == "-tangent":
            options.tangent = True
        elif option == "-implexControl":
            expect(i + 2 <= n, "ASDConcrete1D -implexControl expects two values")
            options.control = True
            options.tolerance = args.number(i)
            options.minimum_step = args.number(i + 1)
            i += 2
        elif option in ["-Te", "-Ts", "-Td", "-Ce", "-Cs", "-Cd"]:
            curves[option] = asd_curve(args, i, n)
        elif option in ["-fc", "-ft", "-eta", "-implexAlpha", "-autoRegularization"]:
            expect(i < n, "ASDConcrete1D missing " + option + " value")
            var value = args.number(i)
            i += 1
            if option == "-fc":
                fc = value
            elif option == "-ft":
                ft = value
            elif option == "-eta":
                options.viscosity = value
            elif option == "-implexAlpha":
                options.extrapolation = value
            else:
                options.regularize = True
                options.reference_length = value
    if fc:
        var compression = fc.value()
        var tension = ft.or_else(0.1 * compression)
        expect(compression > 0.0 and tension > 0.0, "ASDConcrete1D requires positive fc and ft")
        return asd_concrete_1d_definition(
            modulus, asd_concrete_1d_curves(options, compression, tension)
        )
    expect(
        "-Te" in curves and "-Ts" in curves and "-Ce" in curves and "-Cs" in curves,
        "ASDConcrete1D requires both hardening tables or -fc",
    )
    var te = curves.pop("-Te")
    var ts = curves.pop("-Ts")
    var ce = curves.pop("-Ce")
    var cs = curves.pop("-Cs")
    var td = curves.pop("-Td") if "-Td" in curves else List[Float64]()
    var cd = curves.pop("-Cd") if "-Cd" in curves else List[Float64]()
    asd_concrete_1d_check_table(te, ts, td)
    asd_concrete_1d_check_table(ce, cs, cd)
    return asd_concrete_1d_definition(
        modulus, asd_concrete_1d_tables(options, te, ts, td, ce, cs, cd)
    )
