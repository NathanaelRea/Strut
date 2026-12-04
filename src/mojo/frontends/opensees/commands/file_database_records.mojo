from std.ffi import external_call
from std.sys._libc import FILE_ptr, fclose


def _path(prefix: String, table: String, width: Int, commit: Int) -> String:
    return prefix + "." + table + "." + String(width) + "." + String(commit)


def _read[T: Copyable & Deinitable](file: FILE_ptr, mut value: T, size: UInt) -> Bool:
    return external_call["fread", UInt](Pointer(to=value), size, UInt(1), file) == 1


def _write[T: Copyable & Deinitable](file: FILE_ptr, value: T, size: UInt) raises:
    if external_call["fwrite", UInt](Pointer(to=value), size, UInt(1), file) != 1:
        raise Error("FileDatastore write failed")


def _seek(file: FILE_ptr, offset: Int) raises:
    if external_call["fseek", Int32](file, offset, Int32(0)) != 0:
        raise Error("FileDatastore seek failed")


def _record_offset(file: FILE_ptr, db_tag: Int, stride: Int) raises -> Tuple[Int, Bool]:
    var offset = 4
    var tag = Int32(0)
    _seek(file, offset)
    while _read(file, tag, UInt(4)):
        if Int(tag) == db_tag:
            return (offset, True)
        offset += stride
        _seek(file, offset)
    return (offset, False)


def _send[
    T: Copyable & Deinitable
](var path: String, db_tag: Int, values: List[T], size: UInt,) raises:
    if db_tag < 0 or db_tag > 2147483647:
        raise Error("FileDatastore database tag out of range")
    var file = external_call["fopen", FILE_ptr](path.as_c_string_span(), "r+b".as_c_string_span())
    if not file:
        file = external_call["fopen", FILE_ptr](path.as_c_string_span(), "w+b".as_c_string_span())
    if not file:
        raise Error("could not open FileDatastore " + path)
    try:
        var maximum = Int32(-1)
        _ = _read(file, maximum, UInt(4))
        var (offset, _) = _record_offset(file, db_tag, 4 + len(values) * Int(size))
        _seek(file, offset)
        _write(file, Int32(db_tag), UInt(4))
        for value in values:
            _write(file, value, size)
        if db_tag > Int(maximum):
            _seek(file, 0)
            _write(file, Int32(db_tag), UInt(4))
        if external_call["fflush", Int32](file) != 0:
            raise Error("FileDatastore flush failed")
    finally:
        _ = fclose(file)


def _receive[
    T: Copyable & Deinitable
](var path: String, db_tag: Int, width: Int, size: UInt, zero: T,) raises -> List[T]:
    if not 0 < width <= 10_000_000:
        raise Error("invalid FileDatastore record width")
    var file = external_call["fopen", FILE_ptr](path.as_c_string_span(), "rb".as_c_string_span())
    if not file:
        # FileDatastore opens missing tables on receive and persists their empty header.
        var empty = external_call["fopen", FILE_ptr](
            path.as_c_string_span(), "wbx".as_c_string_span()
        )
        if empty:
            try:
                _write(empty, Int32(-1), UInt(4))
            finally:
                _ = fclose(empty)
        raise Error("FileDatastore::recvID() - failed to find " + path)
    try:
        var (_, found) = _record_offset(file, db_tag, 4 + width * Int(size))
        if not found:
            raise Error("FileDatastore record missing from " + path)
        var result = List[T](capacity=width)
        for _ in range(width):
            var value = zero.copy()
            if not _read(file, value, size):
                raise Error("truncated FileDatastore record in " + path)
            result.append(value^)
        return result^
    finally:
        _ = fclose(file)


def send_ids(prefix: String, tag: Int, commit: Int, values: List[Int]) raises:
    var payload = List[Int32](capacity=len(values))
    for value in values:
        if not -2147483648 <= value <= 2147483647:
            raise Error("FileDatastore ID out of range")
        payload.append(Int32(value))
    _send(_path(prefix, "IDs", len(values), commit), tag, payload, UInt(4))


def receive_ids(prefix: String, tag: Int, commit: Int, width: Int) raises -> List[Int]:
    var payload = _receive(_path(prefix, "IDs", width, commit), tag, width, UInt(4), Int32(0))
    var result = List[Int](capacity=width)
    for value in payload:
        result.append(Int(value))
    return result^


def send_vector(
    prefix: String, tag: Int, commit: Int, values: List[Float64], table: String = "VECs"
) raises:
    _send(_path(prefix, table, len(values), commit), tag, values, UInt(8))


def receive_vector(
    prefix: String, tag: Int, commit: Int, width: Int, table: String = "VECs"
) raises -> List[Float64]:
    return _receive(_path(prefix, table, width, commit), tag, width, UInt(8), 0.0)
