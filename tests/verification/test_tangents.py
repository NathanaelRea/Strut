import json

import pytest

from .tangents import check_tangent


def test_smooth_nonlinear_curve_shows_second_order_taylor_residual():
    def evaluate(point):
        (x,) = point
        return [2 * x + x**2], [[2 + 2 * x]]

    result = check_tangent(evaluate, [0.5], [1], [1])
    assert result["verdict"] == "pass"
    assert result["force"] == [1.25]
    assert result["tangent"] == [[3]]
    sweep = result["columns"][0]["sweeps"]
    assert sweep[0]["forward_taylor_residual"][0] == pytest.approx(
        16 * sweep[1]["forward_taylor_residual"][0]
    )
    json.dumps(result, allow_nan=False)


def test_wrong_sign_is_contradicted_with_same_force_selected_window():
    def check(tangent_sign):
        def evaluate(point):
            (x,) = point
            return [x**2], [[tangent_sign * 2 * x]]

        return check_tangent(evaluate, [1], [1], [1])

    correct, incorrect = check(1), check(-1)
    assert correct["verdict"] == "pass"
    assert incorrect["verdict"] == "contradicted"
    passing = correct["columns"][0]["components"][0]
    failing = incorrect["columns"][0]["components"][0]
    assert passing["window"] == failing["window"]
    assert failing["estimate"] == pytest.approx(2)
    assert failing["error"] == pytest.approx(4)


@pytest.mark.parametrize("transpose", [False, True])
def test_scaled_nonsymmetric_matrix_detects_transpose(transpose):
    def evaluate(point):
        x, y = point
        tangent = [[1e12, 3], [2, 1e-12]]
        reported = list(zip(*tangent)) if transpose else tangent
        return [1e12 * x + 3 * y, 2 * x + 1e-12 * y], reported

    result = check_tangent(evaluate, [0, 0], [1e-6, 1e6], [1e6, 1e-6])
    assert result["verdict"] == ("contradicted" if transpose else "pass")
    verdicts = [
        [item["verdict"] for item in col["components"]] for col in result["columns"]
    ]
    assert verdicts == (
        [["pass", "contradicted"], ["contradicted", "pass"]]
        if transpose
        else [["pass", "pass"], ["pass", "pass"]]
    )


@pytest.mark.parametrize("reported, verdict", [(1e-8, "pass"), (1e-4, "contradicted")])
def test_zero_derivative_uses_absolute_tolerance(reported, verdict):
    result = check_tangent(lambda x: ([0.0], [[reported]]), [0.0], [1], [1])
    assert result["verdict"] == verdict


@pytest.mark.parametrize(
    "force",
    [
        lambda x: max(0, x),
        lambda x: x + 1e-5 * max(0, x),
        lambda x: float(x > 0),
        lambda x: (x > 0) - (x < 0),
    ],
)
def test_corner_and_jumps_are_inconclusive(force):
    result = check_tangent(lambda p: ([force(p[0])], [[3]]), [0], [1], [1])
    assert result["verdict"] == "inconclusive"


def test_coarse_branch_crossing_can_leave_a_smooth_fine_window():
    def evaluate(point):
        (x,) = point
        return [max(0, x)], [[float(x > 0)]]

    result = check_tangent(evaluate, [0.002], [1], [1])
    assert result["verdict"] == "pass"
    assert min(result["columns"][0]["components"][0]["window"]) >= 2


def test_limited_precision_cannot_certify_a_matching_report():
    def evaluate(point):
        force = float(f"{1e9 + point[0]:.9g}")
        return [force], [[1]]

    result = check_tangent(evaluate, [0], [1], [1], digits=9)
    assert result["verdict"] == "inconclusive"
    comparison = result["columns"][0]["components"][0]
    assert comparison["uncertainty"] > comparison["tolerance"]


def test_noisy_baseline_and_fresh_calls():
    points = []

    def evaluate(point):
        assert isinstance(point, tuple)
        points.append(point)
        return [1 + len(points) * 1e-5], [[1]]

    result = check_tangent(evaluate, [0], [1], [1])
    assert result["verdict"] == "inconclusive"
    assert points == [(0.0,), (0.0,)]
    assert result["repeat_force"] == [1.00002]


@pytest.mark.parametrize("bad_force", [[], [float("nan")]])
def test_bad_endpoint_prevents_pass(bad_force):
    def evaluate(point):
        (x,) = point
        return (bad_force if x > 0.01 else [x]), [[1]]

    result = check_tangent(evaluate, [0], [1], [1])
    assert result["verdict"] == "inconclusive"
    json.dumps(result, allow_nan=False)


def test_callback_exceptions_are_preserved():
    def evaluate(_):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        check_tangent(evaluate, [0], [1], [1])


def test_bad_baseline_tangent_prevents_pass():
    result = check_tangent(lambda p: ([p[0]], [[1, 0]]), [0], [1], [1])
    assert result["verdict"] == "inconclusive"
    json.dumps(result, allow_nan=False)


def test_unrepresentable_probe_steps_stay_json_safe():
    result = check_tangent(
        lambda p: ([p[0]], [[1]]), [1e308], [1e308], [1e308], steps=[8, 4, 1]
    )
    assert result["verdict"] == "inconclusive"
    json.dumps(result, allow_nan=False)


def test_large_baseline_uses_actual_asymmetric_and_collapsed_steps():
    baseline = 2.0**53

    def evaluate(point):
        return [point[0] - baseline], [[1]]

    result = check_tangent(evaluate, [baseline], [107], [107])
    assert result["verdict"] == "inconclusive"
    sweeps = result["columns"][0]["sweeps"]
    assert sweeps[0]["forward_step"] == pytest.approx(2 / 107)
    assert "reason" in sweeps[-1]
