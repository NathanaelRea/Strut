"""Optional sequential SuperLU for SparseGeneral with transformed constraints."""

from std.ffi import _Global, OwnedDLHandle
from solver.rocking_numeric import find_library


def _open_superlu() -> Optional[OwnedDLHandle]:
    # The sequential, 32-bit-index ABI. Never load SuperLU_DIST or an ILP64 build.
    # Keep SuperLU's internal BLAS symbols out of later LAPACK calls.
    return find_library(
        ["libsuperlu.so.6", "libsuperlu.so.5", "libsuperlu.6.dylib", "libsuperlu.5.dylib"],
        local=True,
    )


comptime _library = _Global[
    StorageType=Optional[OwnedDLHandle], name="StrutSuperLU", init_fn=_open_superlu
]


def has_superlu() -> Bool:
    try:
        return Bool(_library.get_or_create_ptr()[])
    except:
        return False


# SuperLU 5 and 6 use five C ints and an aligned Store pointer for SuperMatrix.
# Store owns the factors but only borrows our CSC indices, values and RHS.
comptime _Matrix = Array[UInt64, 4]
comptime _Stats = Array[UInt64, 5]
comptime _SLU_NC = Int32(0)
comptime _SLU_DN = Int32(6)
comptime _SLU_D = Int32(1)
comptime _SLU_GE = Int32(0)
comptime _SLU_DOFACT = Int32(0)
comptime _SLU_SAME_PATTERN = Int32(1)


struct SuperLUFactors(Movable):
    var row: List[Int32]
    var col: List[Int32]
    var lower: _Matrix
    var upper: _Matrix
    var perm_c: List[Int32]
    var perm_r: List[Int32]
    var elimination_tree: List[Int32]
    var retain_elimination_tree: Bool

    def __init__(out self):
        self.row = []
        self.col = []
        self.lower = _Matrix(fill=0)
        self.upper = _Matrix(fill=0)
        self.perm_c = []
        self.perm_r = []
        self.elimination_tree = []
        self.retain_elimination_tree = False

    def _release(mut self) raises:
        if self.lower[3] or self.upper[3]:
            ref lib = _library.get_or_create_ptr()[].value()
            if self.lower[3]:
                lib.call["Destroy_SuperNode_Matrix", NoneType](self.lower.unsafe_ptr())
                self.lower[3] = 0
            if self.upper[3]:
                lib.call["Destroy_CompCol_Matrix", NoneType](self.upper.unsafe_ptr())
                self.upper[3] = 0

    def __deinit__(deinit self):
        try:
            self._release()
        except:
            pass

    def _can_retain_elimination_tree(self, n: Int) -> Bool:
        if not self.retain_elimination_tree or len(self.elimination_tree) <= n:
            return False
        # SuperLU treats n as the root sentinel and visits parents in ascending order.
        for i in range(n):
            var parent = Int(self.elimination_tree[i])
            if parent <= i or parent > n:
                return False
        return True

    def factorize(
        mut self, n: Int, columns: List[Int], rows: List[Int], values: List[Float64], perm_spec: Int
    ) raises -> Bool:
        self._release()
        if n <= 0 or n > 2147483647 or len(rows) > 2147483647:
            return False
        ref lib = _library.get_or_create_ptr()[].value()
        self.col.resize(len(columns), 0)
        self.row.resize(len(rows), 0)
        for i in range(len(columns)):
            self.col[i] = Int32(columns[i])
        for i in range(len(rows)):
            self.row[i] = Int32(rows[i])
        self.perm_c.resize(n, 0)
        self.perm_r.resize(n, 0)
        var a = _Matrix(fill=0)
        var ordered = _Matrix(fill=0)
        var stats = _Stats(fill=0)
        # Keep the C options and GlobalLU work records opaque and aligned.
        # Both fit in 256 bytes in the sequential SuperLU 5 and 6 ABIs.
        var options = Array[UInt64, 32](fill=0)
        var work = Array[UInt64, 32](fill=0)
        lib.call["set_default_options", NoneType](options.unsafe_ptr())
        lib.call["StatInit", NoneType](stats.unsafe_ptr())
        lib.call["dCreate_CompCol_Matrix", NoneType](
            a.unsafe_ptr(),
            Int32(n),
            Int32(n),
            Int32(len(rows)),
            values.unsafe_ptr(),
            self.row.unsafe_ptr(),
            self.col.unsafe_ptr(),
            _SLU_NC,
            _SLU_D,
            _SLU_GE,
        )
        var retained_tree = self._can_retain_elimination_tree(n)
        if not retained_tree:
            self.elimination_tree.resize(n, 0)
        if retained_tree:
            # On a shrink, OpenSees keeps SamePattern through sp_preorder,
            # then sets DOFACT for the numeric factorization.
            options.unsafe_ptr().unsafe_bitcast[Int32]()[unsafe_offset=0] = _SLU_SAME_PATTERN
        lib.call["get_perm_c", NoneType](
            Int32(max(0, perm_spec)), a.unsafe_ptr(), self.perm_c.unsafe_ptr()
        )
        lib.call["sp_preorder", NoneType](
            options.unsafe_ptr(),
            a.unsafe_ptr(),
            self.perm_c.unsafe_ptr(),
            self.elimination_tree.unsafe_ptr(),
            ordered.unsafe_ptr(),
        )
        options.unsafe_ptr().unsafe_bitcast[Int32]()[unsafe_offset=0] = _SLU_DOFACT
        # OpenSees sets both the supernode relaxation and panel width to 6.
        # dgssv uses the library defaults instead, changing pivot arithmetic.
        var info = Int32(0)
        lib.call["dgstrf", NoneType](
            options.unsafe_ptr(),
            ordered.unsafe_ptr(),
            Int32(6),
            Int32(6),
            self.elimination_tree.unsafe_ptr(),
            Int(0),
            Int32(0),
            self.perm_c.unsafe_ptr(),
            self.perm_r.unsafe_ptr(),
            self.lower.unsafe_ptr(),
            self.upper.unsafe_ptr(),
            work.unsafe_ptr(),
            stats.unsafe_ptr(),
            Pointer(to=info),
        )
        lib.call["Destroy_CompCol_Permuted", NoneType](ordered.unsafe_ptr())
        lib.call["Destroy_SuperMatrix_Store", NoneType](a.unsafe_ptr())
        lib.call["StatFree", NoneType](stats.unsafe_ptr())
        return info == 0

    def solve(mut self, rhs: List[Float64], mut x: List[Float64]) raises -> Bool:
        ref lib = _library.get_or_create_ptr()[].value()
        var b = _Matrix(fill=0)
        var stats = _Stats(fill=0)
        var n = Int32(len(rhs))
        for i in range(len(rhs)):
            x[i] = rhs[i]
        lib.call["StatInit", NoneType](stats.unsafe_ptr())
        lib.call["dCreate_Dense_Matrix", NoneType](
            b.unsafe_ptr(), n, Int32(1), x.unsafe_ptr(), n, _SLU_DN, _SLU_D, _SLU_GE
        )
        var info = Int32(0)
        lib.call["dgstrs", NoneType](
            Int32(0),
            self.lower.unsafe_ptr(),
            self.upper.unsafe_ptr(),
            self.perm_c.unsafe_ptr(),
            self.perm_r.unsafe_ptr(),
            b.unsafe_ptr(),
            stats.unsafe_ptr(),
            Pointer(to=info),
        )
        lib.call["Destroy_SuperMatrix_Store", NoneType](b.unsafe_ptr())
        lib.call["StatFree", NoneType](stats.unsafe_ptr())
        return info == 0
