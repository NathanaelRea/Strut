"""Differential test: the fast recorder formatter against glibc strfromd."""

from std.ffi import external_call
from std.math import inf, nan
from std.memory import bitcast

from solver.run_case.recorder_format import (
    FAST_PRECISION_LIMIT,
    fast_precision,
    format_general,
    format_recorder_value,
)


def _libc(value: Float64, mut format: String, mut output: Array[Byte, 96]) -> Int:
    return Int(
        external_call["strfromd", Int32](
            output.unsafe_ptr(), UInt(len(output)), format.as_c_string_span().ptr(), value
        )
    )


struct Counts:
    var checked: Int
    var fast: Int

    def __init__(out self):
        self.checked = 0
        self.fast = 0


def _check(value: Float64, precision: Int, mut format: String, mut counts: Counts) raises:
    var expected = Array[Byte, 96](uninitialized=True)
    var actual = Array[Byte, 96](uninitialized=True)
    var size = _libc(value, format, expected)
    var got = format_general(
        value, precision, actual.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    )
    counts.checked += 1
    if got == 0:
        got = format_recorder_value(value, format, 0, actual)
    else:
        counts.fast += 1
    var same = got == size
    if same:
        for i in range(size):
            if expected[i] != actual[i]:
                same = False
                break
    if not same:
        var want = String(
            StringSlice(unsafe_from_utf8=Span(unsafe_ptr=expected.unsafe_ptr(), length=size))
        )
        var have = String(
            StringSlice(unsafe_from_utf8=Span(unsafe_ptr=actual.unsafe_ptr(), length=got))
        )
        raise Error(
            String(
                "mismatch for bits ",
                bitcast[DType.uint64](value),
                " precision ",
                precision,
                ": strfromd '",
                want,
                "' fast '",
                have,
                "'",
            )
        )


def _next_up(value: Float64) -> Float64:
    return bitcast[DType.float64](bitcast[DType.uint64](value) + 1)


def _next_down(value: Float64) -> Float64:
    return bitcast[DType.float64](bitcast[DType.uint64](value) - 1)


def main() raises:
    var counts = Counts()
    var state: UInt64 = 0x9E3779B97F4A7C15
    for precision in range(1, FAST_PRECISION_LIMIT + 3):
        var format = "%." + String(precision) + "g"

        # Values whose decimal form sits on a boundary or a rounding tie.
        var specials: List[Float64] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            1.5,
            2.5,
            0.125,
            0.375,
            9.5,
            99.5,
            999.5,
            9999.5,
            99999.5,
            999999.5,
            9999999.5,
            1234565.0,
            123456.5,
            12345.25,
            0.15,
            0.25,
            0.35,
            1e-11,
            1e13,
            1e300,
            5e-324,
            2.2250738585072014e-308,
            1.7976931348623157e308,
            Float64.MAX_FINITE,
            Float64(inf[DType.float64]()),
            Float64(-inf[DType.float64]()),
            Float64(nan[DType.float64]()),
        ]
        for value in specials:
            _check(value, precision, format, counts)
            _check(-value, precision, format, counts)
            _check(_next_up(abs(value)), precision, format, counts)
            if abs(value) > 0:
                _check(_next_down(abs(value)), precision, format, counts)

        # Powers of ten, their neighbours and half-steps at every digit count.
        var power = 1e-14
        for _ in range(30):
            for scale in [1.0, 5.0, 9.5, 9.95, 9.999999, 0.9999995]:
                var value = power * scale
                _check(value, precision, format, counts)
                _check(_next_up(value), precision, format, counts)
                _check(_next_down(value), precision, format, counts)
            power *= 10.0

        # Integers and decimal fractions near ties at this precision.
        for n in range(20000):
            _check(Float64(n * 10 + 5), precision, format, counts)
            _check(Float64(n) / 1000.0, precision, format, counts)
            _check(Float64(n) * 0.001 + 0.0005, precision, format, counts)

        # Random bit patterns: half over every exponent, half inside the
        # fast-path magnitude range.
        for i in range(400000):
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            var bits = state
            if i % 2 == 0:
                bits = (state & 0x800FFFFFFFFFFFFF) | (UInt64(984 + Int((state >> 52) % 84)) << 52)
            _check(bitcast[DType.float64](bits), precision, format, counts)

    if counts.fast < counts.checked // 4:
        raise Error(String("fast path used for only ", counts.fast, " of ", counts.checked))
    if fast_precision(6) != 6 or fast_precision(17) != 17 or fast_precision(18) != 0:
        raise Error("fast_precision gate")
    print("recorder format: checked", counts.checked, "values, fast path", counts.fast)
