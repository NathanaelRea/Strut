"""Read the little-endian sparse linear trace written by Strut."""

from std.collections import List
from std.ffi import external_call
from std.sys import argv
from std.sys._libc import fclose, FILE_ptr


struct TraceFile(Movable):
    var handle: FILE_ptr

    def __init__(out self, var path: String) raises:
        var file = external_call["fopen", FILE_ptr](
            path.as_c_string_span(), "rb".as_c_string_span()
        )
        if not file:
            raise Error("could not open sparse linear trace")
        self.handle = file

    def __deinit__(deinit self):
        _ = fclose(self.handle)

    def next_tag(self) raises -> Optional[UInt64]:
        var tag = UInt64(0)
        var count = external_call["fread", UInt](Pointer(to=tag), UInt(1), UInt(8), self.handle)
        if count == 0 and external_call["feof", Int32](self.handle) != 0:
            return None
        if count != 8:
            raise Error("incomplete sparse linear trace tag")
        return tag


def _read_exact(file: FILE_ptr, output: MutPointer[UInt8, _], count: Int) raises:
    if external_call["fread", UInt](output, UInt(8), UInt(count), file) != UInt(count):
        raise Error("truncated sparse linear trace")


def read_ints(file: FILE_ptr, count: Int) raises -> List[Int]:
    var data = List[Int](length=count, fill=0)
    _read_exact(file, data.unsafe_ptr().unsafe_bitcast[UInt8](), count)
    return data^


def read_vector(file: FILE_ptr, mut data: List[Float64]) raises:
    _read_exact(file, data.unsafe_ptr().unsafe_bitcast[UInt8](), len(data))


def main() raises:
    var args = argv()
    if len(args) != 2:
        raise Error("usage: trace_io TRACE")
    var trace = TraceFile(String(args[1]))
    var tag = trace.next_tag()
    if not tag or tag.value() != 1:
        raise Error("sparse linear trace must start with a CSC pattern")
    var dimensions = read_ints(trace.handle, 2)
    print("initial CSC pattern:", dimensions[0], "rows,", dimensions[1], "entries")
