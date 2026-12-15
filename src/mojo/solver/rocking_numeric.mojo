from std.ffi import _Global, OwnedDLHandle, RTLD
from std.os import getenv


def find_library(names: List[String], *, local: Bool = False) -> Optional[OwnedDLHandle]:
    for name in names:
        try:
            if local:
                return Optional(OwnedDLHandle(name, flags=RTLD.NOW | RTLD.LOCAL))
            return Optional(OwnedDLHandle(name))
        except:
            continue
    return None


def lapack_handle() -> Optional[OwnedDLHandle]:
    var library = getenv("STRUT_LAPACK_LIBRARY")
    if library != "":
        return find_library([library])
    return find_library(
        ["libopenblas.so.0", "libopenblaso.so.0", "libopenblas.so", "libopenblas.dylib"]
    )


def umfpack_handle() -> Optional[OwnedDLHandle]:
    return find_library(["libumfpack.so.6", "libumfpack.so.5", "libumfpack.so", "libumfpack.dylib"])


comptime _lapack = _Global[
    StorageType=Optional[OwnedDLHandle],
    name="StrutRockingLAPACK",
    init_fn=lapack_handle,
]
comptime _umfpack = _Global[
    StorageType=Optional[OwnedDLHandle],
    name="StrutRockingUMFPACK",
    init_fn=umfpack_handle,
]
comptime _Raw = Pointer[UInt8, MutUntrackedOrigin]


def has_rocking_lapack() -> Bool:
    try:
        return Bool(_lapack.get_or_create_ptr()[])
    except:
        return False


def _select_frame_lapack() -> Bool:
    # Installing an unrelated system BLAS must not change frame arithmetic.
    # Select LAPACK and ordered fiber summation together, once per process.
    return getenv("STRUT_LAPACK_LIBRARY") != "" and has_rocking_lapack()


comptime _frame_lapack = _Global[
    StorageType=Bool, name="StrutFrameLAPACK", init_fn=_select_frame_lapack
]


def use_frame_lapack() -> Bool:
    try:
        return _frame_lapack.get_or_create_ptr()[]
    except:
        return False


def has_rocking_umfpack() -> Bool:
    try:
        return Bool(_umfpack.get_or_create_ptr()[])
    except:
        return False


def solve_condensed_lapack(
    matrix: List[List[Float64]],
    cols: Int32,
    mut right: List[Float64],
    mut data: List[Float64],
    mut pivots: List[Int32],
) raises:
    var n = Int32(len(matrix))
    var nrhs = cols
    var lda = n
    var ldb = n
    var status = Int32(0)
    data.resize(Int(n * n), 0.0)
    pivots.resize(Int(n), 0)
    for j in range(Int(n)):
        for i in range(Int(n)):
            data[j * Int(n) + i] = matrix[i][j]
    ref library = _lapack.get_or_create_ptr()[].value()
    library.call["dgesv_", NoneType](
        Pointer(to=n),
        Pointer(to=nrhs),
        data.unsafe_ptr(),
        Pointer(to=lda),
        pivots.unsafe_ptr(),
        right.unsafe_ptr(),
        Pointer(to=ldb),
        Pointer(to=status),
    )


def solve_small_lapack[
    order: Int
](
    mut matrix: Array[Float64, order * order], mut right: Array[Float64, order * order]
) raises -> Bool:
    var n = Int32(order)
    var status = Int32(0)
    var pivots = Array[Int32, order](fill=0)
    if not has_rocking_lapack():
        raise Error("LAPACK unavailable")
    ref library = _lapack.get_or_create_ptr()[].value()
    library.call["dgesv_", NoneType](
        Pointer(to=n).as_imm(),
        Pointer(to=n).as_imm(),
        matrix.unsafe_ptr(),
        Pointer(to=n).as_imm(),
        pivots.unsafe_ptr(),
        right.unsafe_ptr(),
        Pointer(to=n).as_imm(),
        Pointer(to=status),
    )
    return status == 0


def invert_small_lapack[order: Int](mut matrix: Array[Float64, order * order]) raises -> Bool:
    var n = Int32(order)
    var status = Int32(0)
    var pivots = Array[Int32, order](fill=0)
    if not has_rocking_lapack():
        raise Error("LAPACK unavailable")
    ref library = _lapack.get_or_create_ptr()[].value()
    library.call["dgetrf_", NoneType](
        Pointer(to=n).as_imm(),
        Pointer(to=n).as_imm(),
        matrix.unsafe_ptr(),
        Pointer(to=n).as_imm(),
        pivots.unsafe_ptr(),
        Pointer(to=status),
    )
    if status != 0:
        return False
    var work_length = Int32(order * order)
    var work = Array[Float64, order * order](uninitialized=True)
    library.call["dgetri_", NoneType](
        Pointer(to=n).as_imm(),
        matrix.unsafe_ptr(),
        Pointer(to=n).as_imm(),
        pivots.unsafe_ptr(),
        work.unsafe_ptr(),
        Pointer(to=work_length).as_imm(),
        Pointer(to=status),
    )
    return status == 0


# OpenSees's UmfPack system specifies symmetric ordering and maximal pivots.
comptime _INFO = 90
comptime _CONTROL = 20
comptime _PIVOT_TOLERANCE = 3
comptime _STRATEGY = 5
comptime _STRATEGY_SYMMETRIC = 3.0
comptime _DIRECT_SYSTEM = Int32(0)


struct RockingUMFPACK(Movable):
    var columns: List[Int32]
    var rows: List[Int32]
    var values: List[Float64]
    var numeric: Optional[_Raw]
    var control: Array[Float64, _CONTROL]

    def __init__(out self):
        self.columns = []
        self.rows = []
        self.values = []
        self.numeric = None
        self.control = Array[Float64, _CONTROL](fill=0.0)

    def __deinit__(deinit self):
        if self.numeric:
            try:
                ref library = _umfpack.get_or_create_ptr()[].value()
                library.call["umfpack_di_free_numeric", NoneType](Pointer(to=self.numeric))
            except:
                pass

    def factorize(
        mut self, n: Int, columns: List[Int], rows: List[Int], values: List[Float64]
    ) raises -> Bool:
        ref library = _umfpack.get_or_create_ptr()[].value()
        if self.numeric:
            library.call["umfpack_di_free_numeric", NoneType](Pointer(to=self.numeric))
        self.columns.resize(len(columns), 0)
        self.rows.resize(len(rows), 0)
        for i in range(len(columns)):
            self.columns[i] = Int32(columns[i])
        for i in range(len(rows)):
            self.rows[i] = Int32(rows[i])
        self.values = values.copy()
        var info = Array[Float64, _INFO](fill=0.0)
        library.call["umfpack_di_defaults", NoneType](self.control.unsafe_ptr())
        self.control[_PIVOT_TOLERANCE] = 1.0
        self.control[_STRATEGY] = _STRATEGY_SYMMETRIC
        var symbolic: Optional[_Raw] = None
        var status = library.call["umfpack_di_symbolic", Int32](
            Int32(n),
            Int32(n),
            self.columns.unsafe_ptr(),
            self.rows.unsafe_ptr(),
            self.values.unsafe_ptr(),
            Pointer(to=symbolic),
            self.control.unsafe_ptr(),
            info.unsafe_ptr(),
        )
        if status == 0:
            status = library.call["umfpack_di_numeric", Int32](
                self.columns.unsafe_ptr(),
                self.rows.unsafe_ptr(),
                self.values.unsafe_ptr(),
                symbolic,
                Pointer(to=self.numeric),
                self.control.unsafe_ptr(),
                info.unsafe_ptr(),
            )
        if symbolic:
            library.call["umfpack_di_free_symbolic", NoneType](Pointer(to=symbolic))
        return status == 0

    def solve(self, rhs: List[Float64], mut x: List[Float64]) raises -> Bool:
        ref library = _umfpack.get_or_create_ptr()[].value()
        var info = Array[Float64, _INFO](fill=0.0)
        var status = library.call["umfpack_di_solve", Int32](
            _DIRECT_SYSTEM,
            self.columns.unsafe_ptr(),
            self.rows.unsafe_ptr(),
            self.values.unsafe_ptr(),
            x.unsafe_ptr(),
            rhs.unsafe_ptr(),
            self.numeric,
            self.control.unsafe_ptr(),
            info.unsafe_ptr(),
        )
        return status == 0
