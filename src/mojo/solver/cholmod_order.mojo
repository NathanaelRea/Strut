"""Optional CHOLMOD NESDIS ordering for the sparse factorization benchmark."""

from std.collections import List
from std.ffi import OwnedDLHandle
from std.memory import unsafe_memcpy
from std.sys import size_of

comptime _Raw = Pointer[UInt8, MutUntrackedOrigin]
comptime _Opaque = Optional[_Raw]

# CHOLMOD 5.3.4 LP64 public struct layout from CHOLMOD/Include/cholmod.h.
# Check the library's version before allocating its common workspace.
comptime _COMMON_WORDS = 335
comptime _SUPERNODAL = 48
comptime _NMETHODS = 168
comptime _METHOD_0_ORDERING = 316
comptime _POSTORDER = 1864
comptime _SPARSE_COLUMNS = 24
comptime _SPARSE_ROWS = 32
comptime _FACTOR_PERMUTATION = 16


def nested_dissection_order(
    path: String, n: Int, columns: List[Int], rows: List[Int]
) raises -> List[Int]:
    """Return the NESDIS permutation without CHOLMOD's postordering."""
    var lib = OwnedDLHandle(path)
    return _order(lib, n, columns, rows)


def _field[T: AnyType](base: _Raw, offset: Int) -> Pointer[T, MutUntrackedOrigin]:
    return base.unsafe_offset(offset).unsafe_bitcast[T]()


def _order(lib: OwnedDLHandle, n: Int, columns: List[Int], rows: List[Int]) raises -> List[Int]:
    var number: Array[Int32, 3] = [0, 0, 0]
    _ = lib.call["cholmod_version", Int32](Pointer(to=number))
    if size_of[Int]() != 8 or number[0] != 5 or number[1] != 3 or number[2] != 4:
        raise Error("Strut's optional NESDIS binding requires 64-bit CHOLMOD 5.3.4")

    var workspace = Array[UInt64, _COMMON_WORDS](fill=0)
    var common = _Raw(unsafe_from_address=Int(Pointer(to=workspace)))
    if lib.call["cholmod_l_start", Int32](common) == 0:
        raise Error("CHOLMOD initialization failed")
    _field[Int32](common, _SUPERNODAL)[] = 0  # CHOLMOD_SIMPLICIAL
    _field[Int32](common, _NMETHODS)[] = 1
    _field[Int32](common, _METHOD_0_ORDERING)[] = 4  # CHOLMOD_NESDIS
    _field[Int32](common, _POSTORDER)[] = 0
    # Sorted, packed, lower triangle, pattern only.
    var matrix = lib.call["cholmod_l_allocate_sparse", _Opaque](
        UInt(n), UInt(n), UInt(len(rows)), Int32(1), Int32(1), Int32(-1), Int32(0), common
    )
    if not matrix:
        _ = lib.call["cholmod_l_finish", Int32](common)
        raise Error("CHOLMOD sparse pattern allocation failed")
    var p = _field[_Raw](matrix.value(), _SPARSE_COLUMNS)[]
    var i = _field[_Raw](matrix.value(), _SPARSE_ROWS)[]
    unsafe_memcpy(dest=p.unsafe_bitcast[Int](), src=columns.unsafe_ptr(), count=n + 1)
    unsafe_memcpy(dest=i.unsafe_bitcast[Int](), src=rows.unsafe_ptr(), count=len(rows))

    var factor = lib.call["cholmod_l_analyze", _Opaque](matrix, common)
    var order = List[Int](length=n, fill=0)
    var success = Bool(factor)
    if success:
        var permutation = _field[_Opaque](factor.value(), _FACTOR_PERMUTATION)[]
        success = Bool(permutation)
        if success:
            unsafe_memcpy(
                dest=order.unsafe_ptr(), src=permutation.value().unsafe_bitcast[Int](), count=n
            )
        _ = lib.call["cholmod_l_free_factor", Int32](Pointer(to=factor), common)
    _ = lib.call["cholmod_l_free_sparse", Int32](Pointer(to=matrix), common)
    _ = lib.call["cholmod_l_finish", Int32](common)
    if not success:
        raise Error("CHOLMOD NESDIS ordering failed")
    return order^
