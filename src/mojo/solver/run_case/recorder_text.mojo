from std.builtin._format_float import _to_decimal
from std.collections import Array
from std.format import Writer
from std.memory import bitcast, unsafe_memcpy


struct RecorderRow(Writer):
    comptime CAPACITY = 256
    # The Float64 formatter emits at most 17 significant digits, with either
    # a decimal point and up to five exponent characters or the fixed-point
    # prefix 0.000, plus the sign. Leave room for a field or row separator.
    comptime FIELD_CAPACITY = 32

    var bytes: Array[Byte, Self.CAPACITY]
    var size: Int

    def __init__(out self):
        self.bytes = Array[Byte, Self.CAPACITY](uninitialized=True)
        self.size = 0

    def write_string(mut self, string: StringSlice):
        var length = string.byte_length()
        debug_assert(self.size + length <= Self.CAPACITY, "recorder row buffer overflow")
        unsafe_memcpy(
            dest=self.bytes.unsafe_ptr().unsafe_offset(self.size),
            src=string.unsafe_ptr(),
            count=length,
        )
        self.size += length

    # Keep the standard formatter's binary-to-decimal rounding. Only the
    # emission of finite, nonzero values is specialized for recorder rows.
    def write_finite(mut self, bits: UInt64, biased_exponent: Int):
        var significand = bits & 0x000FFFFFFFFFFFFF
        var exponent = biased_exponent
        _to_decimal[DType.float64](significand, exponent)

        # Extract two decimal digits per division. Keep them in forward
        # order so each side of the decimal point can be copied in bulk.
        var digits = Array[Byte, 18](uninitialized=True)
        var first = 18
        while significand >= 100:
            var quotient = significand // 100
            var pair = Byte(significand - quotient * 100)
            first -= 2
            digits[first] = pair // 10 + 48
            digits[first + 1] = pair % 10 + 48
            significand = quotient
        if significand >= 10:
            first -= 2
            digits[first] = Byte(significand // 10) + 48
            digits[first + 1] = Byte(significand % 10) + 48
        else:
            first -= 1
            digits[first] = Byte(significand) + 48

        if (bits >> 63) != 0:
            self.write_string("-")
        var count = 18 - first
        var point = count + exponent
        var start = digits.unsafe_ptr().unsafe_offset(first)
        if point < -3 or point > 16:
            self.write_digits(start, 1)
            if count > 1:
                self.write_string(".")
                self.write_digits(start.unsafe_offset(1), count - 1)
            var scientific_exponent = point - 1
            self.write_string("e-" if scientific_exponent < 0 else "e+")
            var magnitude = abs(scientific_exponent)
            if magnitude >= 100:
                self.write_digit(Byte(magnitude // 100))
                magnitude %= 100
            self.write_digit(Byte(magnitude // 10))
            self.write_digit(Byte(magnitude % 10))
        elif point <= 0:
            self.write_string("0.")
            for _ in range(-point):
                self.write_digit(0)
            self.write_digits(start, count)
        elif point < count:
            self.write_digits(start, point)
            self.write_string(".")
            self.write_digits(start.unsafe_offset(point), count - point)
        else:
            self.write_digits(start, count)
            for _ in range(point - count):
                self.write_digit(0)
            self.write_string(".0")

    @always_inline
    def write_digit(mut self, digit: Byte):
        self.bytes[self.size] = digit + 48
        self.size += 1

    @always_inline
    def write_digits(mut self, digits: Pointer[Byte, _], count: Int):
        debug_assert(self.size + count <= Self.CAPACITY, "recorder row buffer overflow")
        unsafe_memcpy(
            dest=self.bytes.unsafe_ptr().unsafe_offset(self.size), src=digits, count=count
        )
        self.size += count

    def append_to(mut self, mut output: String):
        output.write_string(
            StringSlice(unsafe_from_utf8=Span(unsafe_ptr=self.bytes.unsafe_ptr(), length=self.size))
        )
        self.size = 0

    def append_value(mut self, mut output: String, value: Float64, separated: Bool):
        if self.size > Self.CAPACITY - Self.FIELD_CAPACITY:
            self.append_to(output)
        if separated:
            self.write_string(" ")
        var bits = bitcast[DType.uint64](value)
        var biased_exponent = Int((bits >> 52) & 0x7FF)
        if (bits << 1) == 0 or biased_exponent == 0x7FF:
            value.write_to(self)
        else:
            self.write_finite(bits, biased_exponent)

    def finish(mut self, mut output: String):
        self.write_string("\n")
        self.append_to(output)


def append_recorder_row(mut output: String, values: List[Float64]):
    var row = RecorderRow()
    for i in range(len(values)):
        row.append_value(output, values[i], i > 0)
    row.finish(output)


def append_recorder_row(mut output: String, value: Float64):
    var row = RecorderRow()
    row.append_value(output, value, False)
    row.finish(output)


def append_selected_recorder_row(
    mut output: String, values: Span[Float64, _], dofs: List[Int], offset: Int, count: Int
):
    var row = RecorderRow()
    if count <= 0:
        for i in range(len(values)):
            row.append_value(output, values[i], i > 0)
    else:
        for i in range(count):
            var index = dofs[offset + i] - 1
            var value = values[index] if 0 <= index and index < len(values) else 0.0
            row.append_value(output, value, i > 0)
    row.finish(output)


def append_recorder_row(
    mut output: String, values: List[Float64], dofs: List[Int], offset: Int, count: Int
):
    append_selected_recorder_row(
        output, Span(unsafe_ptr=values.unsafe_ptr(), length=len(values)), dofs, offset, count
    )
