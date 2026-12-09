"""Native reply formatting against Tcl's own `format` command.

Replies used to format each number with `format <spec> <number>` and a
round-trip check through Tcl's number parser. The replies now format with
strfromd and strtod. This suite runs both on the same values and requires the
same bytes. It needs the Tcl-linked test binary (`ci_solver.mojo`).
"""

from std.ffi import external_call
from std.math import inf, nan, pow
from std.memory import bitcast
from std.testing import assert_equal

from frontends.tcl.arguments import Raw, create_interpreter, eval, result_string
from frontends.tcl.reply import FIXED, FIXED_35_20, NumberText, value_list


def _tcl_value_list(
    interp: Raw,
    values: List[Float64],
    format_spec: String,
    separator: String,
    round_trip_width: Int,
    suffix: String,
) raises -> String:
    # The former reply path, kept here as the reference.
    var text = String()
    for i in range(len(values)):
        if i > 0:
            text += separator
        var number = values[i]
        if number != number or number == inf[DType.float64]() or number == -inf[DType.float64]():
            if bitcast[DType.int64](number) < 0:
                text += "-"
            text += "nan" if number != number else "inf"
            text += suffix
            continue
        if eval(interp, "format " + format_spec + " " + String(number)) != 0:
            raise Error(result_string(interp))
        var field = result_string(interp)
        if round_trip_width > 0:
            var parsed = Float64(0)
            var obj = external_call["Tcl_GetObjResult", Raw](interp)
            if (
                external_call["Tcl_GetDoubleFromObj", Int32](interp, obj, Pointer(to=parsed)) != 0
                or parsed != number
            ):
                field = String(number)
                while field.byte_length() < round_trip_width:
                    field = " " + field
            if i > 0 and separator == "" and suffix == "" and not field.startswith(" "):
                text += " "
        text += field
        text += suffix
    return text^


struct _Random:
    # xorshift64*, so every run checks the same values.
    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed

    def next(mut self) -> UInt64:
        self.state ^= self.state >> 12
        self.state ^= self.state << 25
        self.state ^= self.state >> 27
        return self.state * 2685821657736338717

    def unit(mut self) -> Float64:
        return Float64(self.next() >> 11) / 9007199254740992.0


def _values() -> List[Float64]:
    var values: List[Float64] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.5,
        0.1,
        0.15,
        4.35,
        1.0 / 3.0,
        -2.0 / 3.0,
        1e-3,
        -1e-3,
        9.999999999999999e-4,
        1.0000000000000002e-3,
        1e-4,
        1e-20,
        5e-21,
        -4e-21,
        1e-21,
        5e-324,
        -5e-324,
        2.2250738585072014e-308,
        1e15,
        1e16,
        1e17,
        123456789.123456789,
        9007199254740993.0,
        1.7976931348623157e308,
        -1.7976931348623157e308,
        inf[DType.float64](),
        -inf[DType.float64](),
        nan[DType.float64](),
        -nan[DType.float64](),
    ]
    var random = _Random(0x5DEECE66D)
    for i in range(2000):
        if i % 4 == 3:
            # Any finite bit pattern, subnormals included.
            var bits = random.next()
            var number = bitcast[DType.float64](bits)
            if number == number and abs(number) != inf[DType.float64]():
                values.append(number)
            continue
        # Magnitudes nodal responses and times take, with every digit set.
        var exponent = Int(random.next() % 51) - 25
        var number = (1.0 + 9.0 * random.unit()) * pow(10.0, Float64(exponent))
        values.append(-number if random.next() % 2 == 1 else number)
    return values^


@fieldwise_init
struct _Form(ImplicitlyCopyable, Movable):
    var spec: StaticString
    var separator: StaticString
    var round_trip_width: Int
    var suffix: StaticString


def _forms() -> List[_Form]:
    # Every spec, width and suffix Tcl replies use.
    return [
        _Form("%35.20f", "", 35, ""),
        _Form("%35.20f", "", 35, "  "),
        _Form("%35.20f", "", 35, " "),
        _Form("%35.20f", "", 0, ""),
        _Form("%12.8f", "", 12, " "),
        _Form("%12.8g", "", 12, ""),
        _Form("%35.20e", "", 35, ""),
        _Form("%35.8f", "", 35, ""),
        _Form("%f", "", 1, ""),
        _Form("%f", " ", 0, ""),
        _Form("%.10e", " ", 0, ""),
        _Form("%g", " ", 0, ""),
        _Form("%.17g", " ", 0, ""),
        _Form("%.15g", " ", 0, ""),
        _Form("%.6g", " ", 0, ""),
        _Form("%.0g", " ", 0, ""),
    ]


def main() raises:
    var interp = create_interpreter()
    try:
        var values = _values()
        var forms = _forms()
        var cases = 0
        for form in forms:
            var spec = String(form.spec)
            var separator = String(form.separator)
            var suffix = String(form.suffix)
            for i in range(len(values)):
                var one: List[Float64] = [values[i]]
                var native = value_list(
                    interp, one, 0, 1, spec, separator, form.round_trip_width, suffix
                )
                var expected = _tcl_value_list(
                    interp, one, spec, separator, form.round_trip_width, suffix
                )
                assert_equal(native, expected, spec + " " + String(values[i]))
                cases += 1
            # Lists check the separators between values of every length.
            for i in range(0, len(values) - 3, 3):
                var three: List[Float64] = [values[i], values[i + 1], values[i + 2]]
                var native = value_list(
                    interp, three, 0, 3, spec, separator, form.round_trip_width, suffix
                )
                var expected = _tcl_value_list(
                    interp, three, spec, separator, form.round_trip_width, suffix
                )
                assert_equal(native, expected, spec + " list at " + String(i))
                cases += 1
        # The live-loop fast paths format without building a string.
        for number in values:
            var one: List[Float64] = [number]
            var node = NumberText(FIXED_35_20, number, round_trip_width=35)
            var text = String()
            node.append_to(text)
            assert_equal(text, _tcl_value_list(interp, one, "%35.20f", "", 35, ""))
            var time = NumberText(FIXED, number)
            text = String()
            time.append_to(text)
            assert_equal(text, _tcl_value_list(interp, one, "%f", " ", 0, ""))
            cases += 2
        assert_equal(cases > 40000, True, "too few format cases")
    finally:
        external_call["Tcl_DeleteInterp", NoneType](interp)
