from std.atomic import Atomic, Ordering
from std.ffi import _Global, OwnedDLHandle
from solver.band_lapack import BandLAPACK, has_band_lapack
from solver.rocking_numeric import find_library, has_rocking_umfpack, RockingUMFPACK


def _arpack_handle() -> Optional[OwnedDLHandle]:
    return find_library(["libarpack.so.2", "libarpack.so", "libarpack.2.dylib", "libarpack.dylib"])


comptime _arpack = _Global[
    StorageType=Optional[OwnedDLHandle],
    name="StrutRockingARPACK",
    init_fn=_arpack_handle,
]


def has_rocking_arpack() -> Bool:
    try:
        return Bool(_arpack.get_or_create_ptr()[]) and has_rocking_umfpack()
    except:
        return False


def has_band_arpack() -> Bool:
    try:
        return Bool(_arpack.get_or_create_ptr()[]) and has_band_lapack()
    except:
        return False


def _init_arpack_lock() -> Int32:
    return 0


comptime _arpack_lock = _Global[
    StorageType=Int32,
    name="StrutRockingARPACKLock",
    init_fn=_init_arpack_lock,
]


def solve_rocking_arpack[
    banded: Bool = False
](
    stiffness: List[List[Float64]],
    mass: List[List[Float64]],
    modes: Int,
    half_bandwidth: Int = 0,
    mass_is_diagonal: Bool = False,
) raises -> Tuple[List[Float64], List[List[Float64]]]:
    """Smallest generalized eigenvalues and mass-normalized vectors by mode."""
    # ARPACK keeps iteration state between calls to dsaupd and dseupd.
    var lock = _arpack_lock.get_or_create_ptr()
    while True:
        var unlocked = Int32(0)
        if Atomic[Int32].compare_exchange(lock, unlocked, Int32(1)):
            break
    try:
        var result = _solve_rocking_arpack[banded](
            stiffness, mass, modes, half_bandwidth, mass_is_diagonal
        )
        Atomic[Int32].store[ordering=Ordering.RELEASE](lock, Int32(0))
        return result^
    except error:
        Atomic[Int32].store[ordering=Ordering.RELEASE](lock, Int32(0))
        raise error^


def _solve_rocking_arpack[
    banded: Bool
](
    stiffness: List[List[Float64]],
    mass: List[List[Float64]],
    modes: Int,
    half_bandwidth: Int,
    mass_is_diagonal: Bool,
) raises -> Tuple[List[Float64], List[List[Float64]]]:
    var size = len(stiffness)
    if modes < 1 or modes >= size or len(mass) != size:
        raise Error("invalid generalized ARPACK eigenproblem")
    for row in range(size):
        if len(stiffness[row]) != size or len(mass[row]) != size:
            raise Error("invalid generalized ARPACK matrix dimensions")

    var band_factor = BandLAPACK()
    var sparse_factor = RockingUMFPACK()
    comptime if banded:
        var stride = 2 * half_bandwidth + 1
        var band = List[Float64](length=size * stride, fill=0.0)
        for row in range(size):
            for col in range(max(0, row - half_bandwidth), min(size, row + half_bandwidth + 1)):
                band[row * stride + half_bandwidth + col - row] = stiffness[row][col]
        if band_factor.factorize(band, size, half_bandwidth) != 0:
            raise Error("ARPACK shift-invert band factorization failed")
    else:
        var columns: List[Int] = [0]
        var rows: List[Int] = []
        var entries: List[Float64] = []
        for col in range(size):
            for row in range(size):
                rows.append(row)
                entries.append(stiffness[row][col])
            columns.append(len(rows))
        if not sparse_factor.factorize(size, columns, rows, entries):
            raise Error("ARPACK shift-invert stiffness factorization failed")

    # OpenSees ArpackSolver uses generalized shift-invert at zero, with
    # exact shifts, the machine default tolerance, and this basis dimension.
    var n = Int32(size)
    var wanted = Int32(modes)
    var basis_size = min(size, 2 * modes, modes + 8)
    var ncv = Int32(basis_size)
    var work_size = basis_size * (basis_size + 8)
    var ido = Int32(0)
    var status = Int32(0)
    var parameters = Array[Int32, 11](fill=0)
    var pointers = Array[Int32, 11](fill=0)
    parameters[0] = 1
    parameters[2] = 1000
    parameters[6] = 3
    var residual = List[Float64](length=size, fill=0.0)
    var basis = List[Float64](length=size * basis_size, fill=0.0)
    var work = List[Float64](length=3 * size + 1, fill=0.0)
    var private_work = List[Float64](length=work_size + 1, fill=0.0)
    var generalized = String("G")
    var largest_transformed = String("LM")
    var bmat = generalized.as_c_string_span().ptr()
    var which = largest_transformed.as_c_string_span().ptr()
    var right = List[Float64](length=size, fill=0.0)
    var solved = right.copy()
    ref library = _arpack.get_or_create_ptr()[].value()
    var tolerance = 0.0
    var work_length = Int32(work_size)
    while True:
        comptime if banded:
            # dsaupd resolves zero tolerance on the first call. The resulting
            # value is reused on later reverse-communication calls in OpenSees.
            library.call["dsaupd_", NoneType](
                Pointer(to=ido),
                bmat,
                Pointer(to=n).as_imm(),
                which,
                Pointer(to=wanted),
                Pointer(to=tolerance),
                residual.unsafe_ptr(),
                Pointer(to=ncv),
                basis.unsafe_ptr(),
                Pointer(to=n).as_imm(),
                parameters.unsafe_ptr(),
                pointers.unsafe_ptr(),
                work.unsafe_ptr(),
                private_work.unsafe_ptr(),
                Pointer(to=work_length),
                Pointer(to=status),
                Int(1),
                Int(2),
            )
        else:
            library.call["dsaupd_c", NoneType](
                Pointer(to=ido),
                bmat,
                n,
                which,
                wanted,
                0.0,
                residual.unsafe_ptr(),
                ncv,
                basis.unsafe_ptr(),
                n,
                parameters.unsafe_ptr(),
                pointers.unsafe_ptr(),
                work.unsafe_ptr(),
                private_work.unsafe_ptr(),
                Int32(work_size),
                Pointer(to=status),
            )
        if ido == 99:
            break
        var target = Int(pointers[1]) - 1
        if ido == 1:
            # ARPACK already holds B*x for the mode 3 solve.
            var source = Int(pointers[2]) - 1
            for i in range(size):
                right[i] = work[source + i]
        elif ido == -1 or ido == 2:
            var source = Int(pointers[0]) - 1
            if mass_is_diagonal:
                for row in range(size):
                    right[row] = mass[row][row] * work[source + row]
            else:
                for row in range(size):
                    var value = 0.0
                    for col in range(size):
                        value += mass[row][col] * work[source + col]
                    right[row] = value
        else:
            raise Error("unexpected ARPACK reverse communication request")
        if ido == 2:
            for i in range(size):
                work[target + i] = right[i]
        else:
            comptime if banded:
                if not band_factor.solve(right, solved):
                    raise Error("ARPACK shift-invert band solve failed")
            else:
                if not sparse_factor.solve(right, solved):
                    raise Error("ARPACK shift-invert stiffness solve failed")
            for i in range(size):
                work[target + i] = solved[i]

    if status != 0 or parameters[4] < wanted:
        raise Error("ARPACK eigen solve did not converge")
    var select = List[Int32](length=basis_size, fill=0)
    var values = List[Float64](length=modes, fill=0.0)
    var vectors = List[Float64](length=size * modes, fill=0.0)
    var all_vectors = String("A")
    comptime if banded:
        var compute_vectors = Int32(1)
        var shift = 0.0
        library.call["dseupd_", NoneType](
            Pointer(to=compute_vectors),
            all_vectors.as_c_string_span().ptr(),
            select.unsafe_ptr(),
            values.unsafe_ptr(),
            vectors.unsafe_ptr(),
            Pointer(to=n).as_imm(),
            Pointer(to=shift),
            bmat,
            Pointer(to=n).as_imm(),
            which,
            Pointer(to=wanted),
            Pointer(to=tolerance),
            residual.unsafe_ptr(),
            Pointer(to=ncv),
            basis.unsafe_ptr(),
            Pointer(to=n).as_imm(),
            parameters.unsafe_ptr(),
            pointers.unsafe_ptr(),
            work.unsafe_ptr(),
            private_work.unsafe_ptr(),
            Pointer(to=work_length),
            Pointer(to=status),
            Int(1),
            Int(1),
            Int(2),
        )
    else:
        library.call["dseupd_c", NoneType](
            Int32(1),
            all_vectors.as_c_string_span().ptr(),
            select.unsafe_ptr(),
            values.unsafe_ptr(),
            vectors.unsafe_ptr(),
            n,
            0.0,
            bmat,
            n,
            which,
            wanted,
            0.0,
            residual.unsafe_ptr(),
            ncv,
            basis.unsafe_ptr(),
            n,
            parameters.unsafe_ptr(),
            pointers.unsafe_ptr(),
            work.unsafe_ptr(),
            private_work.unsafe_ptr(),
            Int32(work_size),
            Pointer(to=status),
        )
    if status != 0:
        raise Error("ARPACK eigenvector extraction failed")
    var result: List[List[Float64]] = []
    for mode in range(modes):
        var vector: List[Float64] = []
        for i in range(size):
            vector.append(vectors[mode * size + i])
        result.append(vector^)
    return (values^, result^)
