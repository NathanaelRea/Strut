from std.ffi import external_call
from std.sys._libc import FILE_ptr, fclose

from solver.run_case.recorder_format import fast_precision, format_recorder_value


def append_recorder_field(
    mut text: String, value: Float64, mut format: String, precision: Int = 0
) raises:
    """Appends `value` formatted as `format`; see `format_recorder_value`."""
    var buffer = Array[Byte, 96](uninitialized=True)
    var count = format_recorder_value(value, format, precision, buffer)
    text += StringSlice(unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=count))


def _write(file: FILE_ptr, data: Span[Byte, _]) raises:
    if external_call["fwrite", UInt](data.unsafe_ptr(), UInt(1), UInt(len(data)), file) != UInt(
        len(data)
    ):
        raise Error("could not write recorder row")


def _open(var path: String, var mode: String = "wb") raises -> FILE_ptr:
    var file = external_call["fopen", FILE_ptr](path.as_c_string_span(), mode.as_c_string_span())
    if not file:
        raise Error("could not open recorder file: " + path)
    return file


comptime RecorderStageContext = Pointer[UInt8, MutUntrackedOrigin]


@fieldwise_init
struct RecorderStageCallback(ImplicitlyCopyable, Movable):
    var context: RecorderStageContext
    var activate: def(RecorderStageContext, Int) thin raises


struct RecorderSink(Movable):
    var file: Optional[FILE_ptr]
    var xml_body: Optional[FILE_ptr]
    var path: String
    var xml_header: String
    var format: String
    var precision: Int
    var fast_precision: Int
    var row: String
    var latest: List[Float64]
    var retain_latest: Bool
    var include_time: Bool
    var envelope: Bool
    var envelope_rows: List[List[Float64]]
    var envelope_reset: Bool
    var close_on_write: Bool

    def __init__(
        out self,
        var path: String,
        precision: Int,
        retain_latest: Bool,
        include_time: Bool,
        envelope: Bool = False,
        var xml_header: String = "",
        close_on_write: Bool = False,
        defer_open: Bool = False,
    ) raises:
        self.file = None
        self.xml_body = None
        self.path = path^
        self.xml_header = xml_header^
        self.format = "%." + String(precision) + "g"
        self.precision = precision
        self.fast_precision = fast_precision(precision)
        self.row = ""
        self.latest = []
        self.retain_latest = retain_latest
        self.include_time = include_time
        self.envelope = envelope
        self.envelope_rows = List[List[Float64]](length=3, fill=[])
        self.envelope_reset = False
        # DataFileStream with -closeOnWrite closes after every row and reopens
        # the pathname in append mode, so a replaced or truncated file gets the
        # next row. Envelope and XML recorders keep a single handle.
        self.close_on_write = close_on_write and not envelope and self.xml_header == ""
        if self.xml_header == "" and not defer_open:
            self.open_for_write()

    def open_for_write(mut self) raises:
        self.file = _open(self.path)

    def __deinit__(deinit self):
        if self.xml_body:
            _ = fclose(self.xml_body.value())
        if self.file:
            _ = fclose(self.file.value())

    def begin(mut self):
        # Recheck per row: scripts may change the locale or rounding mode.
        self.fast_precision = fast_precision(self.precision)
        self.row = ""
        self.latest.clear()

    def field(mut self, value: Float64) raises:
        if self.retain_latest or self.envelope:
            self.latest.append(value)
        if self.envelope:
            return
        if self.row.byte_length() > 0:
            self.row += " "
        elif self.xml_header != "":
            self.row += "        "
        append_recorder_field(self.row, value, self.format, self.fast_precision)

    def fields(
        mut self, values: Span[Float64, _], dofs: List[Int], offset: Int, count: Int, stride: Int
    ) raises:
        if count > 0:
            for column in range(0, count, stride):
                var index = dofs[offset + column] - 1
                self.field(values[index] if 0 <= index < len(values) else 0.0)
        else:
            for index in range(0, len(values), stride):
                self.field(values[index])

    def commit(mut self) raises:
        if self.envelope:
            self.reduce_envelope()
            return
        if self.xml_header != "":
            if not self.xml_body:
                var body = external_call["tmpfile", FILE_ptr]()
                if not body:
                    raise Error("could not buffer XML recorder rows")
                self.xml_body = body
                self.file = _open(self.path)
            if self.row == "":
                self.row = "        "
            self.row += " \n"
            _write(self.xml_body.value(), self.row.as_bytes())
        elif self.row != "":
            # DataFileStream emits no bytes for a zero-column response.
            self.row += "\n"
            if not self.file:
                self.file = _open(self.path, "ab")
            _write(self.file.value(), self.row.as_bytes())
            if self.close_on_write and fclose(self.file.take()) != 0:
                raise Error("could not close recorder file")
        self.row = ""

    def reduce_envelope(mut self):
        var start = Int(self.include_time)
        var first = not len(self.envelope_rows[0]) or self.envelope_reset
        if first:
            for row in range(3):
                self.envelope_rows[row].clear()
        for column in range(start, len(self.latest)):
            var value = self.latest[column]
            var index = (column - start) * (1 + start) + start
            for row in range(3):
                var candidate = abs(value) if row == 2 else value
                ref extrema = self.envelope_rows[row]
                if first:
                    if self.include_time:
                        extrema.append(self.latest[0])
                    extrema.append(candidate)
                elif candidate < extrema[index] if row == 0 else candidate > extrema[index]:
                    extrema[index] = candidate
                    if self.include_time:
                        extrema[index - 1] = self.latest[0]
        self.envelope_reset = False

    def flush(mut self) raises:
        if not self.file or self.xml_header != "":
            return
        var file = self.file.value()
        if self.envelope and len(self.envelope_rows[0]):
            var precision = fast_precision(self.precision)
            if external_call["fseek", Int32](file, Int(0), Int32(0)) != 0:
                raise Error("could not rewind recorder envelope")
            for row in self.envelope_rows:
                var text = String()
                for i in range(len(row)):
                    if i:
                        text += " "
                    append_recorder_field(text, row[i], self.format, precision)
                text += "\n"
                _write(file, text.as_bytes())
        if external_call["fflush", Int32](file) != 0:
            raise Error("could not flush recorder file")
        if self.envelope:
            var size = external_call["ftell", Int](file)
            var fd = external_call["fileno", Int32](file)
            if size < 0 or external_call["ftruncate", Int32](fd, size) != 0:
                raise Error("could not truncate recorder envelope")

    def close(mut self) raises:
        self.finalize()
        if self.xml_body:
            _ = fclose(self.xml_body.take())
        if self.file:
            if fclose(self.file.take()) != 0:
                raise Error("could not close recorder file")

    def finalize(mut self) raises:
        self.flush()
        if not self.xml_body:
            return
        var file = self.file.value()
        var body = self.xml_body.value()
        _write(file, self.xml_header.as_bytes())
        if external_call["fseek", Int32](body, Int(0), Int32(0)) != 0:
            raise Error("could not rewind XML recorder")
        var block = Array[Byte, 8192](uninitialized=True)
        while True:
            var count = external_call["fread", UInt](
                block.unsafe_ptr(), UInt(1), UInt(len(block)), body
            )
            if count == 0:
                break
            _write(file, Span(unsafe_ptr=block.unsafe_ptr(), length=Int(count)))
        if external_call["ferror", Int32](body) != 0:
            raise Error("could not read XML recorder rows")
        var footer = String("        </Data>\n</OpenSees>\n")
        _write(file, footer.as_bytes())
        if external_call["fflush", Int32](file) != 0:
            raise Error("could not flush XML recorder")


def copy_recorder_rows(source: String, destination: String, drop_time: Bool) raises:
    var input = _open(source, "rb")
    try:
        var output = _open(destination)
        var line: Optional[Pointer[Byte, MutUntrackedOrigin]] = None
        var capacity = 0
        try:
            while True:
                var size = external_call["getline", Int](
                    Pointer(to=line), Pointer(to=capacity), input
                )
                if size < 0:
                    break
                var bytes = Span(unsafe_ptr=line.value(), length=size)
                var start = 0
                if drop_time:
                    while start < size and bytes[start] != 32 and bytes[start] != 10:
                        start += 1
                    if start < size and bytes[start] == 32:
                        start += 1
                _write(output, bytes[start:])
            if external_call["ferror", Int32](input) != 0:
                raise Error("could not read recorder rows")
            if external_call["fflush", Int32](output) != 0:
                raise Error("could not flush recorder output")
        finally:
            if line:
                external_call["free", NoneType](line.value())
            _ = fclose(output)
    finally:
        _ = fclose(input)
