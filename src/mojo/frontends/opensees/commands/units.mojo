"""Engineering unit variables set by the OpenSees defaultUnits command."""

from std.ffi import external_call
from ..args import CommandArgs, expect
from ..reply import Reply


def default_units[A: CommandArgs](args: A, python: Bool) raises -> Reply:
    var pounds: Dict[String, Float64] = {
        "lb": 1,
        "lbs": 1,
        "kip": 0.001,
        "kips": 0.001,
        "N": 4.4482216152605,
        "kN": 0.0044482216152605,
        "KN": 0.0044482216152605,
        "kn": 0.0044482216152605,
        "MN": 0.0000044482216152605,
        "mN": 0.0000044482216152605,
        "mn": 0.0000044482216152605,
        "kgf": Float64(4.4482216152605) / Float64(9.80665),
        "tonf": Float64(4.4482216152605) / Float64(9.80665) / 1000,
    }
    var inches: Dict[String, Float64] = {
        "in": 1,
        "inch": 1,
        "ft": 1.0 / 12,
        "feet": 1.0 / 12,
        "m": 0.0254,
        "mm": 25.4,
        "cm": 2.54,
    }
    var seconds: Dict[String, Float64] = {"sec": 1, "Sec": 1, "msec": 1000, "mSec": 1000}
    var force = String()
    var length = String()
    var time = String()
    expect(
        args.count() >= 7 and args.count() % 2 == 1,
        "defaultUnits expects force, length and time units",
    )
    for i in range(1, args.count(), 2):
        var flag = args.word(i)
        var value = args.word(i + 1)
        if flag in ["-force", "-Force", "-FORCE"]:
            force = value^
        elif flag in ["-length", "-Length", "-LENGTH"]:
            length = value^
        elif flag in ["-time", "-Time", "-TIME"]:
            time = value^
        elif flag not in [
            "-temperature",
            "-Temperature",
            "-TEMPERATURE",
            "-temp",
            "-Temp",
            "-TEMP",
        ]:
            raise Error("unknown defaultUnits option " + flag)
    expect(force in pounds and length in inches and time in seconds, "invalid defaultUnits unit")
    var lb = pounds[force]
    var inch = inches[length]
    var sec = seconds[time]
    var kip = lb / 0.001
    var newton = lb / pounds["N"]
    var ft = 12 * inch
    var m = inch / 0.0254
    var mm = inch / 25.4
    var cm = inch / 2.54
    var units: Dict[String, Float64] = {
        "lb": lb,
        "lbf": lb,
        "kip": kip,
        "N": newton,
        "Newton": newton,
        "kN": lb / pounds["kN"],
        "kNewton": lb / pounds["kN"],
        "MN": lb / pounds["MN"],
        "kgf": lb / pounds["kgf"],
        "tonf": lb / pounds["tonf"],
        "inch": inch,
        "ft": ft,
        "mm": mm,
        "cm": cm,
        "m": m,
        "meter": m,
        "sec": sec,
        "msec": sec * 0.001,
        "g": 32.174049 * ft / (sec * sec),
        "kg": newton * sec * sec / m,
        "Mg": 1e3 * newton * sec * sec / m,
        "slug": lb * sec * sec / ft,
        "Pa": newton / (m * m),
        "kPa": 1e3 * newton / (m * m),
        "MPa": 1e6 * newton / (m * m),
        "psi": lb / (inch * inch),
        "ksi": kip / (inch * inch),
        "psf": lb / (ft * ft),
        "ksf": kip / (ft * ft),
        "pcf": lb / (ft * ft * ft),
        "in2": inch * inch,
        "ft2": ft * ft,
        "mm2": mm * mm,
        "cm2": cm * cm,
        "m2": m * m,
        "in4": inch * inch * inch * inch,
        "ft4": ft * ft * ft * ft,
        "mm4": mm * mm * mm * mm,
        "cm4": cm * cm * cm * cm,
        "m4": m * m * m * m,
        "pi": 3.141592653589793,
        "PI": 3.141592653589793,
    }
    if not python:
        units["in"] = inch
    var fields = List[String]()
    for name in units.keys():
        var buffer = Array[Byte, 64](fill=0)
        var n = external_call["strfromd", Int32](
            buffer.unsafe_ptr(), UInt(64), "%.18e".as_c_string_span().ptr(), units[name]
        )
        fields.append(name.copy())
        fields.append(
            String(
                StringSlice(unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=Int(n)))
            )
        )
    return Reply(fields^)
