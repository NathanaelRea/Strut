"""Byte-exact `%.{precision}g` formatting for recorder values.

OpenSees writes recorder values through `std::ostream` with a fixed precision,
which Strut reproduces with glibc `strfromd`. `format_general` produces the
same bytes for the common case in a fraction of the time and returns 0
whenever it cannot prove the result matches, so callers fall back to
`strfromd`.
"""

from std.ffi import external_call
from std.math import floor, fma
from std.memory import bitcast

# Binary64 represents the integral powers of ten exactly through 10^22.
# SIMD constants index from read-only data; a StaticTuple is rebuilt on the
# stack at every runtime index.
comptime _POWERS = SIMD[DType.float64, 32](
    1e0,
    1e1,
    1e2,
    1e3,
    1e4,
    1e5,
    1e6,
    1e7,
    1e8,
    1e9,
    1e10,
    1e11,
    1e12,
    1e13,
    1e14,
    1e15,
    1e16,
    1e17,
    1e18,
    1e19,
    1e20,
    1e21,
    1e22,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
)
# Correctly rounded 10^-k, which equals the correctly rounded 1 / 10^k.
comptime _NEGATIVE_POWERS = SIMD[DType.float64, 32](
    1e-0,
    1e-1,
    1e-2,
    1e-3,
    1e-4,
    1e-5,
    1e-6,
    1e-7,
    1e-8,
    1e-9,
    1e-10,
    1e-11,
    1e-12,
    1e-13,
    1e-14,
    1e-15,
    1e-16,
    1e-17,
    1e-18,
    1e-19,
    1e-20,
    1e-21,
    1e-22,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
)
comptime FAST_PRECISION_LIMIT = 17


@always_inline
def _power(exponent: Int) -> Float64:
    # Negative powers are within half an ulp of exact.
    return _POWERS[exponent] if exponent >= 0 else _NEGATIVE_POWERS[-exponent]


@always_inline
def _near(magnitude: Float64, boundary: Float64) -> Bool:
    # The inexact negative powers are within 2^-53 relative of the true power,
    # so outside this band a comparison against them matches the exact one.
    return abs(magnitude - boundary) <= boundary * 1e-15


def format_general(
    value: Float64, precision: Int, output: Pointer[Byte, MutUntrackedOrigin]
) -> Int:
    """Writes `value` as `%.{precision}g` would and returns the byte count.

    Returns 0 when the value or precision is outside the proven fast path:
    precision above 17, magnitudes outside [1e-11, 1e13), values within
    1e-15 relative of a power of ten, and scaled values too close to a
    rounding tie. Callers must then use `strfromd`.
    """
    if not 1 <= precision <= FAST_PRECISION_LIMIT:
        return 0
    var bits = bitcast[DType.uint64](value)
    var size = Int(bits >> 63)
    if size:
        output[unsafe_offset=0] = 45  # '-', including negative zero.
    var magnitude = abs(value)
    if magnitude == 0:
        output[unsafe_offset=size] = 48
        return size + 1
    if not (1e-11 <= magnitude < 1e13):
        return 0  # Also rejects NaN and infinities.

    # floor(log10(magnitude)), estimated from the binary exponent and then
    # corrected in both directions against the decimal boundaries.
    var binary_exponent = Int((bits >> 52) & 0x7FF) - 1023
    var exponent = (binary_exponent * 1233) >> 12
    while magnitude >= _power(exponent + 1):
        exponent += 1
    while magnitude < _power(exponent):
        exponent -= 1
    if _near(magnitude, _power(exponent)) or _near(magnitude, _power(exponent + 1)):
        return 0

    var scale = precision - 1 - exponent
    var integer: UInt64
    if precision <= 12:
        # The result is below 2^40. The scaling error is at most 2^-14.
        var scaled = magnitude * _POWERS[scale] if scale >= 0 else magnitude / _POWERS[-scale]
        integer = UInt64(scaled)
        var fraction = scaled - Float64(integer)
        if abs(fraction - 0.5) <= 0.0001220703125:
            return 0
        if fraction > 0.5:
            integer += 1
    else:
        # Recover the scaling error with FMA. The two-product case splits
        # powers above 22 into two exactly representable factors.
        var scaled: Float64
        var correction: Float64
        # Here the precision is at least 13 and the exponent is at most 12.
        if scale <= 22:
            var factor = _POWERS[scale]
            scaled = magnitude * factor
            correction = fma(magnitude, factor, -scaled)
        else:
            var first = magnitude * 1e22
            var factor = _POWERS[scale - 22]
            scaled = first * factor
            correction = fma(magnitude, 1e22, -first) * factor + fma(first, factor, -scaled)
        # Keep the integral and fractional parts separate so a rounded
        # 17-digit product cannot discard the low digits of its correction.
        integer = UInt64(scaled)
        var remainder = scaled - Float64(integer) + correction
        var whole = floor(remainder)
        var fraction = remainder - whole
        # The corrections are at most tens of units. This margin exceeds
        # the rounding error from combining them and forming the fraction.
        if abs(fraction - 0.5) <= 2.2737367544323206e-13:
            return 0
        integer = UInt64(Int64(integer) + Int64(whole) + Int64(fraction > 0.5))
    if integer == UInt64(_POWERS[precision]):
        integer //= 10
        exponent += 1

    # %g strips trailing zeros and the decimal point when nothing follows it.
    while integer % 10 == 0:
        integer //= 10
    var count = 1
    while count < precision and integer >= UInt64(_POWERS[count]):
        count += 1

    var scientific = exponent < -4 or exponent >= precision
    var point = 1 if scientific else exponent + 1
    if point <= 0:
        output[unsafe_offset=size] = 48
        output[unsafe_offset=size + 1] = 46
        size += 2
        for _ in range(-point):
            output[unsafe_offset=size] = 48
            size += 1
    # Write the digits back to front straight into the output; a separate
    # digit buffer costs a store-forwarding stall when copied out.
    var dot = point if 0 < point < count else 0
    var end = size + count + (1 if dot else 0)
    var cursor = end
    for index in range(count - 1, -1, -1):
        cursor -= 1
        output[unsafe_offset=cursor] = Byte(integer % 10) + 48
        integer //= 10
        if index == dot and dot:
            cursor -= 1
            output[unsafe_offset=cursor] = 46
    size = end
    if scientific:
        var absolute_exponent = abs(exponent)
        output[unsafe_offset=size] = 101
        output[unsafe_offset=size + 1] = 45 if exponent < 0 else 43
        output[unsafe_offset=size + 2] = Byte(absolute_exponent // 10) + 48
        output[unsafe_offset=size + 3] = Byte(absolute_exponent % 10) + 48
        size += 4
    else:
        for _ in range(count, point):
            output[unsafe_offset=size] = 48
            size += 1
    return size


def fast_precision(precision: Int) -> Int:
    """Returns `precision` when `format_general` may stand in for `strfromd`.

    `strfromd` follows the floating-point rounding mode and the decimal point
    of LC_NUMERIC; the fast path assumes round-to-nearest and '.'.
    """
    if not 1 <= precision <= FAST_PRECISION_LIMIT:
        return 0
    if external_call["fegetround", Int32]() != 0:
        return 0
    # decimal_point is the first field of struct lconv.
    var conventions = external_call[
        "localeconv", Pointer[Pointer[Byte, ImmUntrackedOrigin], ImmUntrackedOrigin]
    ]()
    var point = conventions[]
    return precision if point[unsafe_offset=0] == 46 and point[unsafe_offset=1] == 0 else 0


def format_recorder_value(
    value: Float64, mut format: String, precision: Int, mut output: Array[Byte, 96]
) raises -> Int:
    """Formats `value` with `format` (`%.{p}g`) into `output`.

    `precision` is the result of `fast_precision`, or 0 to force `strfromd`.
    """
    if precision:
        var count = format_general(
            value, precision, output.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        )
        if count:
            return count
    var count = external_call["strfromd", Int32](
        output.unsafe_ptr(), UInt(len(output)), format.as_c_string_span().ptr(), value
    )
    if count < 0 or Int(count) >= len(output):
        raise Error("could not format recorder value")
    return Int(count)
