"""OpenSees BinaryFileStream recorder file conversions."""

from std.ffi import external_call
from std.sys._libc import fclose, FILE_ptr


def _text_to_binary(source: FILE_ptr, target: FILE_ptr):
    var token = List[UInt8]()
    var row_has_values = False
    while True:
        var ch = external_call["fgetc", Int32](source)
        if ch >= 0 and ch != 32 and ch != 10:
            token.append(UInt8(ch))
            continue
        if len(token):
            token.append(0)
            var number = external_call["atof", Float64](token.unsafe_ptr())
            _ = external_call["fwrite", UInt](Pointer(to=number), UInt(8), UInt(1), target)
            token.clear()
            row_has_values = True
        if ch != 32 and row_has_values:
            _ = external_call["fputc", Int32](Int32(10), target)
            row_has_values = False
        if ch < 0:
            return


def _binary_to_text(source: FILE_ptr, target: FILE_ptr) raises:
    var length = 0
    var interval = 0
    var separators = 0
    var mean_interval = 0.0
    var ch: Int32 = 0
    # The reference counts its final failed read using the previous byte.
    while True:
        var byte = external_call["fgetc", Int32](source)
        if byte >= 0:
            ch = byte
        length += 1
        if ch == 10 and interval % 8 == 0:
            mean_interval = (mean_interval * Float64(separators) + Float64(interval)) / Float64(
                separators + 1
            )
            separators += 1
            interval = 0
        else:
            interval += 1
        if byte < 0:
            break
    var columns = Int(mean_interval / 8.0 + 0.5)
    var rows = Int(Float64(length) / Float64(8 * columns + 1) + 0.5)
    external_call["rewind", NoneType](source)
    var number: Float64 = 0
    var data = Pointer(to=number).unsafe_bitcast[UInt8]()
    var text = Array[UInt8, 64](fill=0)
    for _ in range(rows):
        for col in range(columns):
            _ = external_call["fread", UInt](data, UInt(1), UInt(8), source)
            var size = external_call["strfromd", Int32](
                text.unsafe_ptr(), UInt(len(text)), "%.6g".as_c_string_span(), number
            )
            if size < 0 or Int(size) >= len(text):
                raise Error("could not format recorder value")
            if col > 0:
                _ = external_call["fputc", Int32](Int32(32), target)
            _ = external_call["fwrite", UInt](text.unsafe_ptr(), UInt(1), UInt(size), target)
        _ = external_call["fread", UInt](data, UInt(1), UInt(1), source)
        _ = external_call["fputc", Int32](Int32(10), target)


def convert_recorder_file(
    var input_path: String, var output_path: String, binary_input: Bool
) raises:
    var source = external_call["fopen", FILE_ptr](
        input_path.as_c_string_span(), "rb".as_c_string_span()
    )
    if not source:
        raise Error("could not open " + input_path)
    try:
        var target = external_call["fopen", FILE_ptr](
            output_path.as_c_string_span(), "wb".as_c_string_span()
        )
        if not target:
            raise Error("could not open " + output_path)
        try:
            if binary_input:
                _binary_to_text(source, target)
            else:
                _text_to_binary(source, target)
            if (
                external_call["ferror", Int32](source) != 0
                or external_call["fflush", Int32](target) != 0
                or external_call["ferror", Int32](target) != 0
            ):
                raise Error("recorder file conversion failed")
        finally:
            _ = fclose(target)
    finally:
        _ = fclose(source)


def strip_recorder_xml(
    var input_path: String, var data_path: String, var description_path: String
) raises:
    var source = external_call["fopen", FILE_ptr](
        input_path.as_c_string_span(), "rb".as_c_string_span()
    )
    if not source:
        raise Error("stripXML could not open " + input_path)
    _ = fclose(source)
    # In 3.8.0 both stream insertions inside the Data scanner are commented out.
    # Opening the destinations truncates any previous contents.
    for name in [data_path, description_path]:
        var path = name.copy()
        if path != "":
            var output = external_call["fopen", FILE_ptr](
                path.as_c_string_span(), "wb".as_c_string_span()
            )
            if output:
                _ = fclose(output)
