from std.memory import bitcast
from std.testing import assert_equal

from solver.run_case.analysis.transient_state import TransientRecorderPlan, TransientState
from solver.run_case.input_types import RecorderInput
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


def check_cadence() raises:
    var recorders: List[RecorderInput] = []
    for i in range(4):
        var rec = RecorderInput()
        rec.delta_t = 0.1 if i % 2 == 0 else 0.25
        rec.start_stage = i
        rec.end_stage = i + 2
        recorders.append(rec)
    var planned = TransientState(0, len(recorders))
    var ordinary = TransientState(0, len(recorders))
    for stage in range(5):
        planned.stage = stage
        ordinary.stage = stage
        var plan = TransientRecorderPlan(recorders, planned)
        for step in range(120):
            var time = Float64(step) * 0.005 - 0.000001
            var expected: List[Int] = []
            for i in range(len(recorders)):
                if ordinary.should_sample(recorders[i], i, time):
                    expected.append(i)
            var actual: List[Int] = []
            if plan.begin_step(time):
                for i in plan.indices:
                    if plan.should_sample(planned, recorders[i].delta_t, i, time):
                        actual.append(i)
            assert_equal(len(actual), len(expected))
            for j in range(len(actual)):
                assert_equal(actual[j], expected[j])


def main() raises:
    check_row([])
    check_row([-0.0])
    var selected = String()
    append_recorder_row(selected, [0.0, -0.0], [1, 2, 1, 2, 3, 0], 1, 5)
    assert_equal(selected, "-0.0 0.0 -0.0 0.0 0.0\n")
    check_cadence()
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
