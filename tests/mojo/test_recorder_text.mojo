from std.math import pow
from std.memory import bitcast
from std.testing import assert_equal

from solver.run_case.recorder_text import append_recorder_row


def check_row(values: List[Float64]) raises:
    var expected = String("prefix\n")
    for i in range(len(values)):
        if i > 0:
            expected += " "
        expected += String(values[i])
    expected += "\n"
    var actual = String("prefix\n")
    append_recorder_row(actual, values)
    assert_equal(actual, expected)


def main() raises:
    check_row([])
    check_row([-0.0])
    var selected = String()
    append_recorder_row(selected, [0.0, -0.0], [1, 2, 1, 2, 3, 0], 1, 5)
    assert_equal(selected, "-0.0 0.0 -0.0 0.0 0.0\n")
    check_row(
        [
            0.0,
            -0.0,
            0.0001,
            0.00009999999999999999,
            0.00001,
            9999999999999999.0,
            1.0e16,
            -1.0e16,
            1.0e9,
            1.0e-9,
            1.2345678901234567,
            1.2345678901234567e-123,
        ]
    )

    # Exercise both signs at every binary exponent, with fractions on the
    # boundaries and in the interior. This includes zeros, subnormals,
    # normal extrema, infinities and signaling and quiet NaNs with payloads.
    var fractions: List[UInt64] = [
        0,
        1,
        2,
        0x0007FFFFFFFFFFFF,
        0x0008000000000000,
        0x000FFFFFFFFFFFFE,
        0x000FFFFFFFFFFFFF,
    ]
    for exponent in range(2048):
        var values: List[Float64] = []
        for sign in range(2):
            for fraction in fractions:
                var bits = (UInt64(sign) << 63) | (UInt64(exponent) << 52) | fraction
                values.append(bitcast[DType.float64](bits))
        check_row(values)

    # Sample an additional 1,048,576 bit patterns in rows of varying length,
    # including rows that span multiple stack chunks.
    var state = UInt64(0x82A2B175229D6A5B)
    for _ in range(1024):
        var values: List[Float64] = []
        for _ in range(1024):
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            values.append(bitcast[DType.float64](state))
        check_row(values)

    # Decimal notation transitions and the closest doubles on either side
    # of powers of ten and decimal halfway points.
    for exponent in range(-323, 309):
        check_neighbours(pow(10.0, Float64(exponent)))
    for precision in range(1, 18):
        var mantissa = pow(10.0, Float64(precision - 1)) + 0.5
        for exponent in range(-308, 309 - precision):
            check_neighbours(mantissa * pow(10.0, Float64(exponent)))


def check_neighbours(value: Float64) raises:
    var bits = bitcast[DType.uint64](value)
    check_row(
        [
            bitcast[DType.float64](bits - 1),
            value,
            bitcast[DType.float64](bits + 1),
            -bitcast[DType.float64](bits - 1),
            -value,
            -bitcast[DType.float64](bits + 1),
        ]
    )
