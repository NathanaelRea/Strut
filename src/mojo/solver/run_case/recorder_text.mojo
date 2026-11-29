from std.collections import Array
from std.format import Writer
from std.memory import unsafe_memcpy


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

    def write(mut self, digit: Byte):
        if digit <= 9:
            self.bytes[self.size] = digit + 48
            self.size += 1
        else:
            digit.write_to(self)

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
        value.write_to(self)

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
