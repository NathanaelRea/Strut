"""Opt-in binary replay capture for the sparse solver benchmarks."""

from std.collections import List
from std.ffi import external_call
from std.os import abort, getenv
from std.sys._libc import fclose, FILE_ptr


struct LinearTrace(Movable):
    var path: String

    def __init__(out self):
        self.path = getenv("STRUT_LINEAR_TRACE")

    def open_record(self, kind: UInt64) -> FILE_ptr:
        var path = self.path.copy()
        var file = external_call["fopen", FILE_ptr](
            path.as_c_string_span(), "ab".as_c_string_span()
        )
        if not file:
            abort("could not open sparse linear trace")
        var tag = kind
        self.write(file, Pointer(to=tag).unsafe_bitcast[UInt8](), 1)
        return file

    def write[origin: Origin](self, file: FILE_ptr, data: Pointer[UInt8, origin], count: Int):
        if external_call["fwrite", UInt](data, UInt(8), UInt(count), file) != UInt(count):
            abort("could not write sparse linear trace")

    def close_record(self, file: FILE_ptr):
        if fclose(file) != 0:
            abort("could not close sparse linear trace")

    def pattern(self, n: Int, columns: List[Int], rows: List[Int]):
        if self.path == "":
            return
        var file = self.open_record(1)
        var dimensions: Array[Int, 2] = [n, len(rows)]
        self.write(file, Pointer(to=dimensions).unsafe_bitcast[UInt8](), 2)
        self.write(file, columns.unsafe_ptr().unsafe_bitcast[UInt8](), len(columns))
        self.write(file, rows.unsafe_ptr().unsafe_bitcast[UInt8](), len(rows))
        self.close_record(file)

    def tangent(self, values: List[Float64]):
        if self.path == "":
            return
        var file = self.open_record(2)
        self.write(file, values.unsafe_ptr().unsafe_bitcast[UInt8](), len(values))
        self.close_record(file)

    def solution(self, rhs: List[Float64], solution: List[Float64]):
        if self.path == "":
            return
        var file = self.open_record(3)
        self.write(file, rhs.unsafe_ptr().unsafe_bitcast[UInt8](), len(rhs))
        self.write(file, solution.unsafe_ptr().unsafe_bitcast[UInt8](), len(solution))
        self.close_record(file)

    def solutions(
        self,
        rhs: List[Float64],
        solution: List[Float64],
        n: Int,
        count: Int,
        rhs_offset: Int,
        solution_offset: Int,
    ):
        """Write one solve record per column of a column-major block.

        Column `r` starts at `rhs_offset + r * n` in `rhs` and at
        `solution_offset + r * n` in `solution`. The records match those of
        `count` calls to `solution`, one per column in order.
        """
        if self.path == "":
            return
        for r in range(count):
            var file = self.open_record(3)
            var b = rhs.unsafe_ptr().unsafe_offset(rhs_offset + r * n)
            var x = solution.unsafe_ptr().unsafe_offset(solution_offset + r * n)
            self.write(file, b.unsafe_bitcast[UInt8](), n)
            self.write(file, x.unsafe_bitcast[UInt8](), n)
            self.close_record(file)
