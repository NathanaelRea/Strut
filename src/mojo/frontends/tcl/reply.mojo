from std.ffi import external_call
from frontends.opensees.args import CommandArgs, require
from frontends.opensees.command_table import CommandSpec, ReplyFormat, command_spec
from frontends.opensees.commands.units import default_units
from std.math import isinf, isnan
from std.memory import bitcast

from frontends.opensees.reply import Reply, EmptyReply, ModalDictionary
from .arguments import Raw, TclArgs, eval, result, result_string

# Replies format numbers as Tcl's `format` command would. Tcl formats a double
# with the C library's snprintf, so the replies call glibc's strfromd, which
# takes the same conversion without a field width, and pad the text to the
# width themselves. That matches `format` byte for byte (see
# tests/mojo/test_tcl_reply_format.mojo). strfromd uses the decimal point of
# the C locale, as Tcl's `format` does: Strut never sets LC_NUMERIC and Tcl
# leaves it alone, so both write ".".


comptime _TEXT_BYTES = 512
# Formatted text starts here, so the width padding fits in front of it.
comptime _TEXT_START = 64


@fieldwise_init
struct NumberFormat(ImplicitlyCopyable, Movable):
    """A `%[width][.precision]conversion` spec that strfromd can format."""

    var width: Int
    # -1 when the spec gives none.
    var precision: Int
    # f, e, E, g or G, or 0 for a spec that only Tcl's `format` handles.
    var conversion: UInt8

    @staticmethod
    def parse(spec: StringSlice) -> Self:
        var unsupported = Self(0, -1, 0)
        var bytes = spec.as_bytes()
        var n = len(bytes)
        # A leading 0 would be the zero-padding flag, not part of the width.
        if n < 2 or bytes[0] != UInt8(ord("%")) or bytes[1] == UInt8(ord("0")):
            return unsupported
        var i = 1
        var width = 0
        while i < n and _is_digit(bytes[i]) and width < _TEXT_START:
            width = width * 10 + Int(bytes[i] - UInt8(ord("0")))
            i += 1
        var precision = -1
        if i < n and bytes[i] == UInt8(ord(".")):
            i += 1
            precision = 0
            var digits = 0
            while i < n and _is_digit(bytes[i]) and digits < 2:
                precision = precision * 10 + Int(bytes[i] - UInt8(ord("0")))
                digits += 1
                i += 1
            if digits == 0:
                return unsupported
        if i != n - 1 or width >= _TEXT_START:
            return unsupported
        var conversion = bytes[i]
        if (
            conversion != UInt8(ord("f"))
            and conversion != UInt8(ord("e"))
            and conversion != UInt8(ord("E"))
            and conversion != UInt8(ord("g"))
            and conversion != UInt8(ord("G"))
        ):
            return unsupported
        return Self(width, precision, conversion)

    def native(self) -> Bool:
        return self.conversion != 0

    def c_spec(self) -> Array[UInt8, 8]:
        # strfromd accepts only "%[.precision]conversion".
        var spec = Array[UInt8, 8](fill=0)
        spec[0] = UInt8(ord("%"))
        var i = 1
        if self.precision >= 0:
            spec[1] = UInt8(ord("."))
            i = 2
            if self.precision >= 10:
                spec[i] = UInt8(ord("0") + self.precision // 10)
                i += 1
            spec[i] = UInt8(ord("0") + self.precision % 10)
            i += 1
        spec[i] = self.conversion
        return spec^

    def round_trips_without_check(self, number: Float64) -> Bool:
        # Below 2**53, 17 correctly rounded significant digits always read
        # back as the same double. %.17e and longer print 18, and %.20f prints
        # at least 18 when |x| >= 1e-3.
        if self.conversion == UInt8(ord("e")) or self.conversion == UInt8(ord("E")):
            return self.precision >= 17
        if self.conversion == UInt8(ord("f")) and self.precision >= 20:
            return number == 0.0 or abs(number) >= 1e-3
        return False


comptime FIXED_35_20 = NumberFormat(35, 20, UInt8(ord("f")))
comptime FIXED = NumberFormat(0, -1, UInt8(ord("f")))


def _is_digit(byte: UInt8) -> Bool:
    return byte >= UInt8(ord("0")) and byte <= UInt8(ord("9"))


struct NumberText(Movable):
    """One formatted number, held in `bytes[start:end]` without a heap string."""

    var bytes: Array[UInt8, _TEXT_BYTES]
    var start: Int
    var end: Int

    def __init__(out self, format: NumberFormat, number: Float64, round_trip_width: Int = 0) raises:
        """Formats a finite or non-finite number like `value_list` does."""
        self.bytes = Array[UInt8, _TEXT_BYTES](uninitialized=True)
        self.start = _TEXT_START
        self.end = _TEXT_START
        if isnan(number) or isinf(number):
            if bitcast[DType.int64](number) < 0:
                self._push(UInt8(ord("-")))
            var word = "nan" if isnan(number) else "inf"
            for byte in word.as_bytes():
                self._push(byte)
            return
        # Replies used to hand `String(number)` to Tcl's `format`. Below 2**53
        # that repr reads back as `number`. At or above it, the repr can be a
        # decimal exactly halfway to the next double, which reads back as the
        # even neighbour, and `format` printed that neighbour. Print it too.
        var exact = abs(number) < 9007199254740992.0
        var shown = number
        if not exact:
            var repr = String(number)
            if (
                external_call["Tcl_GetDouble", Int32](
                    Int(0), repr.as_c_string_span().ptr(), Pointer(to=shown)
                )
                != 0
            ):
                raise Error("cannot format " + repr)
        var spec = format.c_spec()
        var capacity = _TEXT_BYTES - _TEXT_START - 1
        var count = Int(
            external_call["strfromd", Int32](
                self.bytes.unsafe_ptr().unsafe_offset(_TEXT_START),
                UInt(capacity),
                spec.unsafe_ptr(),
                shown,
            )
        )
        if count < 0 or count >= capacity:
            raise Error("cannot format " + String(number))
        self.end = _TEXT_START + count
        if (
            round_trip_width > 0
            and not (exact and format.round_trips_without_check(number))
            and not self._reads_back(number)
        ):
            # Tcl's reply falls back to the shortest repr of the value.
            var text = String(number)
            self.end = _TEXT_START
            for byte in text.as_bytes():
                self._push(byte)
            self._pad(round_trip_width)
            return
        self._pad(format.width)

    def _push(mut self, byte: UInt8):
        self.bytes[self.end] = byte
        self.end += 1

    def _pad(mut self, width: Int):
        while self.end - self.start < width and self.start > 0:
            self.start -= 1
            self.bytes[self.start] = UInt8(ord(" "))

    def _reads_back(self, number: Float64) -> Bool:
        # Tcl's parser, as the replies used before: it reads a decimal just
        # above DBL_MAX as Inf, where strtod would give DBL_MAX. The text ends
        # at the NUL strfromd wrote.
        var parsed = Float64(0)
        var code = external_call["Tcl_GetDouble", Int32](
            Int(0), self.bytes.unsafe_ptr().unsafe_offset(self.start), Pointer(to=parsed)
        )
        return code == 0 and parsed == number

    def padded(self) -> Bool:
        return self.end > self.start and self.bytes[self.start] == UInt8(ord(" "))

    def append_to(self, mut text: String):
        text += StringSlice(
            unsafe_from_utf8=Span(
                unsafe_ptr=self.bytes.unsafe_ptr().unsafe_offset(self.start),
                length=self.end - self.start,
            )
        )

    def append_line(self, mut log: String):
        self.append_to(log)
        log += "\n"

    def set_result(self, interp: Raw):
        var obj = external_call["Tcl_NewStringObj", Raw](
            self.bytes.unsafe_ptr().unsafe_offset(self.start), self.end - self.start
        )
        external_call["Tcl_SetObjResult", NoneType](interp, obj)


def _append_nonfinite(mut text: String, number: Float64):
    if bitcast[DType.int64](number) < 0:
        text += "-"
    text += "nan" if isnan(number) else "inf"


def value_list(
    interp: Raw,
    values: List[Float64],
    start: Int,
    count: Int,
    format_spec: String,
    separator: String = " ",
    round_trip_width: Int = 0,
    suffix: String = "",
) raises -> String:
    var format = NumberFormat.parse(format_spec)
    var text = String()
    for i in range(count):
        if i > 0:
            text += separator
        var number = values[start + i]
        if isnan(number) or isinf(number):
            _append_nonfinite(text, number)
            text += suffix
            continue
        if format.native():
            var field = NumberText(format, number, round_trip_width)
            if (
                round_trip_width > 0
                and i > 0
                and separator == ""
                and suffix == ""
                and not field.padded()
            ):
                text += " "
            field.append_to(text)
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


def render_reply(
    interp: Raw,
    reply: Reply,
    format_spec: String = "",
    separator: String = " ",
    round_trip_width: Int = 0,
    suffix: String = "",
) raises:
    ref value = reply.value
    if value.isa[EmptyReply]():
        if value[EmptyReply].clear:
            result(interp, "")
        return
    if value.isa[Int]():
        result(interp, String(value[Int]))
    elif value.isa[String]():
        result(interp, value[String].copy())
    elif value.isa[Float64]():
        var number = value[Float64]
        if format_spec == "":
            var obj = external_call["Tcl_NewDoubleObj", Raw](number)
            external_call["Tcl_SetObjResult", NoneType](interp, obj)
            return
        var format = NumberFormat.parse(format_spec)
        if format.native() and suffix == "":
            NumberText(format, number, round_trip_width).set_result(interp)
            return
        var values: List[Float64] = [number]
        result(
            interp,
            value_list(interp, values, 0, 1, format_spec, separator, round_trip_width, suffix),
        )
    elif value.isa[ModalDictionary]():
        var fields: List[String] = []
        for i in range(len(value[ModalDictionary].entries)):
            ref entry = value[ModalDictionary].entries[i]
            fields.append(entry[0].copy())
            var numbers: List[String] = []
            for number in entry[1]:
                numbers.append(String(number))
            var column = String(" ").join(numbers)
            fields.append(column if len(numbers) == 1 else "{" + column + "}")
        result(interp, String(" ").join(fields))
    elif value.isa[List[Float64]]():
        ref numbers = value[List[Float64]]
        if format_spec == "":
            var fields: List[String] = []
            for number in numbers:
                fields.append(String(number))
            result(interp, String(" ").join(fields))
        else:
            result(
                interp,
                value_list(
                    interp,
                    numbers,
                    0,
                    len(numbers),
                    format_spec,
                    separator,
                    round_trip_width,
                    suffix,
                ),
            )
    elif value.isa[List[Int]]():
        var fields: List[String] = []
        for number in value[List[Int]]:
            fields.append(String(number))
        result(interp, String(" ").join(fields))
    else:
        result(interp, String(" ").join(value[List[String]]))


def time_result_format(args: TclArgs) raises -> String:
    require(args.count() <= 2, "getTime argument count")
    var spec = "%f" if args.count() == 1 else args.word(1)
    require(spec in ["%f", "%g", "%.17g", "%.15g"], "getTime format " + spec)
    return spec^


def render_query_reply(interp: Raw, command: String, reply: Reply) raises:
    render_query_reply(interp, command_spec(command), reply)


def render_query_reply(interp: Raw, command: CommandSpec, reply: Reply) raises:
    if not reply.value.isa[Float64]() and not reply.value.isa[List[Float64]]():
        render_reply(interp, reply)
        return
    var format = command.reply
    if format == ReplyFormat.Fixed35_20:
        render_reply(interp, reply, "%35.20f", "", round_trip_width=35)
    elif format == ReplyFormat.Eigen35_20:
        render_reply(interp, reply, "%35.20f", "", round_trip_width=35, suffix="  ")
    elif format == ReplyFormat.Matrix12_8f and reply.value.isa[List[Float64]]():
        render_reply(interp, reply, "%12.8f", "", round_trip_width=12, suffix=" ")
    elif format == ReplyFormat.General12_8g:
        render_reply(interp, reply, "%12.8g", "", round_trip_width=12)
    elif format == ReplyFormat.Sci35_20e:
        render_reply(interp, reply, "%35.20e", "", round_trip_width=35)
    elif format == ReplyFormat.Cpu:
        render_reply(interp, reply, "%f", "", round_trip_width=1)
    elif format == ReplyFormat.LoadData and reply.value.isa[List[Float64]]():
        render_load_data(interp, reply)
    else:
        render_reply(interp, reply)


def render_load_data(interp: Raw, reply: Reply) raises:
    ref values = reply.value[List[Float64]]
    result(
        interp,
        value_list(interp, values, 0, len(values), "%35.20f", "", round_trip_width=35, suffix=" "),
    )


def render_tester_result(interp: Raw, reply: Reply) raises:
    if reply.value.isa[List[Float64]]():
        ref numbers = reply.value[List[Float64]]
        result(interp, value_list(interp, numbers, 0, len(numbers), "%.10e") + " ")
    else:
        render_reply(interp, reply, "%.10e")


def set_default_units[A: CommandArgs](interp: Raw, args: A) raises:
    var units = default_units(args, False)
    ref fields = units.value[List[String]]
    for i in range(0, len(fields), 2):
        if eval(interp, "set " + fields[i] + " " + fields[i + 1]) != 0:
            raise Error(result_string(interp))
    if eval(interp, "set PI") != 0:
        raise Error(result_string(interp))
