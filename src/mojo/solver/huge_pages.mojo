"""Transparent huge page hints for large persistent solver buffers on Linux.

Linux transparent huge pages often run in `madvise` mode, so multi-hundred-MiB
solver arrays are backed by 4 KiB pages unless explicitly advised. Calling
`madvise(..., MADV_HUGEPAGE)` on the 2 MiB-aligned interior before first touch
lets the kernel fault in 2 MiB pages immediately, reducing dTLB misses and page
faults without altering arithmetic or layout.

All helpers are no-ops below the 4 MiB threshold and on non-Linux targets.
"""

from std.collections import List
from std.ffi import c_int, external_call
from std.memory import Pointer
from std.sys import CompilationTarget, size_of


comptime HUGE_PAGE_SIZE = 2 * 1024 * 1024
comptime HUGE_PAGE_THRESHOLD_BYTES = 4 * 1024 * 1024
comptime _MADV_HUGEPAGE = 14


def huge_page_interior(
    base: UInt, byte_len: Int, threshold: Int = HUGE_PAGE_THRESHOLD_BYTES
) -> Tuple[UInt, Int]:
    """Return `(aligned_start, aligned_len)` for the 2 MiB interior, or `(0, 0)`."""
    if base == 0 or threshold <= 0 or byte_len < threshold:
        return (UInt(0), 0)
    var page = UInt(HUGE_PAGE_SIZE)
    var mask = ~(page - UInt(1))
    var aligned_start = (base + page - UInt(1)) & mask
    var aligned_end = (base + UInt(byte_len)) & mask
    if aligned_end <= aligned_start:
        return (UInt(0), 0)
    return (aligned_start, Int(aligned_end - aligned_start))


@always_inline
def advise_huge_pages_range(base: UInt, byte_len: Int, threshold: Int = HUGE_PAGE_THRESHOLD_BYTES):
    """Advise the 2 MiB-aligned interior of `[base, base + byte_len)` on Linux."""
    comptime if CompilationTarget.is_linux():
        var start, length = huge_page_interior(base, byte_len, threshold)
        if length > 0:
            _ = external_call["madvise", c_int](
                Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(start)),
                UInt(length),
                c_int(_MADV_HUGEPAGE),
            )


@always_inline
def advise_huge_pages[T: Movable](list: List[T]):
    """Advise the 2 MiB-aligned interior of `list`'s backing buffer on Linux."""
    comptime if CompilationTarget.is_linux():
        var byte_len = list.capacity() * size_of[T]()
        if byte_len >= HUGE_PAGE_THRESHOLD_BYTES:
            advise_huge_pages_range(UInt(Int(list.unsafe_ptr())), byte_len)


@always_inline
def reserve_huge[T: Movable](mut list: List[T], capacity: Int):
    """Reserve `capacity` elements and advise any newly grown backing buffer."""
    comptime if CompilationTarget.is_linux():
        var old_capacity = list.capacity()
        list.reserve(capacity)
        if list.capacity() > old_capacity:
            advise_huge_pages(list)
    else:
        list.reserve(capacity)


@always_inline
def reserve_huge_growth[T: Movable](mut list: List[T], needed: Int):
    """Grow `list` geometrically when needed and advise any newly grown buffer."""
    var cap = list.capacity()
    if needed > cap:
        reserve_huge(list, max(needed, 2 * cap))


@always_inline
def resize_huge[T: Copyable & Deinitable](mut list: List[T], length: Int, value: T):
    """Resize `list` to `length`, advising a freshly allocated buffer before first touch.

    Grows geometrically like `List.resize`, so repeated small growth stays amortized.
    """
    comptime if CompilationTarget.is_linux():
        reserve_huge_growth(list, length)
    list.resize(length, value)


@always_inline
def make_huge_list[T: Copyable & Deinitable](length: Int, value: T) -> List[T]:
    """Allocate a `List[T]` of `length` copies of `value`, advising before first touch."""
    var result: List[T] = []
    resize_huge(result, length, value)
    return result^


def copy_huge[T: Copyable](src: List[T]) -> List[T]:
    """Copy `src` into an exact-capacity buffer advised before first touch."""
    var n = len(src)
    var dst = List[T](capacity=n)
    advise_huge_pages(dst)
    for i in range(n):
        dst.append(src[i].copy())
    return dst^
