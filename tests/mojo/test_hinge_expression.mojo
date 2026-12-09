"""ASDCoupledHinge3D expressions in a reused interpreter against new interpreters.

`HingeExpressionEvaluator` keeps one Tcl interpreter for the expressions that
`reuses_interpreter` accepts. This suite runs expressions that try to change
interpreter state, or fail, through one evaluator, and through a new evaluator for
each expression, and requires the same value or the same error from both. It needs
the Tcl-linked test binary (`ci_solver.mojo`).
"""

from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true

from sections.hinge_expression import (
    HingeExpressionEvaluator,
    hinge_text,
    hinge_value,
    reuses_interpreter,
)
from sections.nd_fiber import SectionVector


def _outcome(mut evaluator: HingeExpressionEvaluator, expression: String) -> String:
    try:
        return String(bitcast[DType.uint64](evaluator.value(expression)))
    except error:
        return "error: " + String(error)


def _new_interpreter_outcome(expression: String) -> String:
    var evaluator = HingeExpressionEvaluator()
    return _outcome(evaluator, expression)


def _expressions() -> List[String]:
    return [
        # Placeholders as ASDCoupledHinge3D substitutes them.
        "600+abs(-1.500000e+01)*2+3.000000e+00",
        "7/2",
        "7.0/2",
        "-7/2",
        "2**10",
        "2**-1",
        "10%3",
        "int(3.7)",
        "round(2.5)",
        "fmod(7.5,2)",
        "hypot(3,4)",
        "max(1,2.5,2)",
        "sqrt(2)",
        "log10(1e-3)",
        "0x10+0o17+0b101",
        "1e300*1e10",
        "isqrt(17)",
        "wide(7)/2",
        "1 ? 2 : 3",
        '"a" eq "a"',
        "{4}+1",
        # Command substitution can change the interpreter, so each runs in a new one.
        # A shared interpreter would answer the reads that follow instead of failing.
        "[set ::x 5]+1",
        "$::x",
        "[proc ::tcl::mathfunc::twice {v} {expr {2*$v}}; expr 1]",
        "twice(3)",
        "[rename ::tcl::mathfunc::abs {}; expr 1]",
        "abs(-4)",
        "[interp create section; expr 2]",
        "1.5*2",
        # A failure sets errorInfo and errorCode in the interpreter that failed.
        "1/0",
        '$::errorInfo eq ""',
        "$::errorCode",
        "nosuchfunction(1)",
        '"text"',
        "$::errorInfo",
        "srand(7)",
        "1+1",
    ]


def main() raises:
    assert_true(reuses_interpreter("600+abs(-1.5)*2"))
    assert_false(reuses_interpreter("[set x 1]"))
    assert_false(reuses_interpreter("rand()"))
    assert_false(reuses_interpreter("srand(3)+1"))

    var force = SectionVector(fill=0.0)
    for i in range(6):
        force[i] = Float64(i + 1) * 1.5
    assert_equal(
        hinge_text("__N__+__M__+__V__+__My__+__Mz__+__Vy__+__Vz__", force, 1),
        "1.500000e+00+4.500000e+00+6.000000e+00+3.000000e+00+4.500000e+00+6.000000e+00+7.500000e+00",
    )
    assert_equal(hinge_value("__N__*2", force, 0), 3.0)

    var expressions = _expressions()
    var shared = HingeExpressionEvaluator()
    var failures = 0
    # The second pass reuses an interpreter that has seen every expression once.
    for _ in range(2):
        for expression in expressions:
            var reused = _outcome(shared, expression)
            var expected = _new_interpreter_outcome(expression)
            assert_equal(reused, expected, expression)
            if reused.startswith("error: "):
                failures += 1
    # The reads after each state change must fail, as they do in a new interpreter.
    assert_true(failures >= 12, "too few failing expressions: " + String(failures))
