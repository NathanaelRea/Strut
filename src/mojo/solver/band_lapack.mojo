from std.collections import List
from std.ffi import OwnedDLHandle, _Global

from solver.rocking_numeric import lapack_handle


comptime _lapack = _Global[
    StorageType=Optional[OwnedDLHandle], name="StrutBandLAPACK", init_fn=lapack_handle
]


def has_band_lapack() -> Bool:
    try:
        return Bool(_lapack.get_or_create_ptr()[])
    except:
        return False


struct BandLAPACK(Movable):
    var factors: List[Float64]
    var pivots: List[Int32]
    var bandwidth: Int32

    def __init__(out self):
        self.factors = []
        self.pivots = []
        self.bandwidth = 0

    def factorize(
        mut self, values: List[Float64], equations: Int, half_bandwidth: Int
    ) raises -> Int:
        var n = Int32(equations)
        var bandwidth = Int32(half_bandwidth)
        var leading = 3 * half_bandwidth + 1
        var stride = 2 * half_bandwidth + 1
        self.bandwidth = bandwidth
        self.factors.resize(equations * leading, 0.0)
        self.pivots.resize(equations, 0)
        for j in range(equations):
            for i in range(max(0, j - half_bandwidth), min(equations, j + half_bandwidth + 1)):
                self.factors[j * leading + 2 * half_bandwidth + i - j] = values[
                    i * stride + half_bandwidth + j - i
                ]
        var ld = Int32(leading)
        var info = Int32(0)
        ref library = _lapack.get_or_create_ptr()[].value()
        library.call["dgbtrf_", NoneType](
            Pointer(to=n).as_imm(),
            Pointer(to=n).as_imm(),
            Pointer(to=bandwidth).as_imm(),
            Pointer(to=bandwidth).as_imm(),
            self.factors.unsafe_ptr(),
            Pointer(to=ld),
            self.pivots.unsafe_ptr(),
            Pointer(to=info),
        )
        return Int(info)

    def solve(self, rhs: List[Float64], mut solution: List[Float64]) raises -> Bool:
        var n = Int32(len(rhs))
        var width = self.bandwidth
        var count = Int32(1)
        var leading = 3 * width + 1
        var info = Int32(0)
        solution.resize(len(rhs), 0.0)
        for i in range(len(rhs)):
            solution[i] = rhs[i]
        ref library = _lapack.get_or_create_ptr()[].value()
        library.call["dgbtrs_", NoneType](
            "N".as_c_string_span(),
            Pointer(to=n).as_imm(),
            Pointer(to=width).as_imm(),
            Pointer(to=width).as_imm(),
            Pointer(to=count),
            self.factors.unsafe_ptr(),
            Pointer(to=leading),
            self.pivots.unsafe_ptr(),
            solution.unsafe_ptr(),
            Pointer(to=n).as_imm(),
            Pointer(to=info),
        )
        return info == 0
