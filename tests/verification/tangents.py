"""Finite differences of a freshly replayed force response."""

import itertools
import math

import numpy as np

DEFAULT_STEPS = (0.02, 0.005, 0.00125, 0.0003125, 0.000078125, 0.00001953125)


def _resolution(value, digits):
    """A half unit in the last significant digit, plus binary rounding."""
    magnitude = np.abs(value)
    exponent = np.floor(np.log10(np.where(magnitude > 0, magnitude, 1))) - digits + 1
    decimal = np.where(magnitude > 0, 0.5 * np.power(10.0, exponent), 0)
    return np.maximum(decimal, magnitude * np.finfo(float).eps)


def _response(evaluate, point, rows):
    response = evaluate(tuple(point.tolist()))
    try:
        force, tangent = (np.array(item, dtype=float, copy=True) for item in response)
    except (ValueError, TypeError, OverflowError):
        return None
    if force.shape != (rows,) or tangent.shape != (rows, point.size):
        return None
    if not (np.isfinite(force).all() and np.isfinite(tangent).all()):
        return None
    return force, tangent


def _sweep(evaluate, point, j, h, input_scale, output_scale, force, tangent, digits):
    plus, minus = point.copy(), point.copy()
    plus[j] += h * input_scale
    minus[j] -= h * input_scale
    forward_step = (plus[j] - point[j]) / input_scale
    backward_step = (point[j] - minus[j]) / input_scale
    result = {
        "step": h,
        "forward_step": float(forward_step) if np.isfinite(forward_step) else None,
        "backward_step": float(backward_step) if np.isfinite(backward_step) else None,
    }
    if not (
        np.isfinite(forward_step + backward_step)
        and min(forward_step, backward_step) > 0
    ):
        result["reason"] = "The perturbation is outside representable input resolution."
        return result

    positive = _response(evaluate, plus, force.size)
    negative = _response(evaluate, minus, force.size)
    if positive is None or negative is None:
        result["reason"] = "An endpoint returned a malformed or nonfinite response."
        return result

    f_plus, f_minus = positive[0], negative[0]
    result.update(
        x_plus=float(plus[j]),
        x_minus=float(minus[j]),
        force_plus=f_plus.tolist(),
        force_minus=f_minus.tolist(),
    )
    plus_delta = (f_plus - force) / output_scale
    minus_delta = (force - f_minus) / output_scale
    forward, backward = plus_delta / forward_step, minus_delta / backward_step
    total = forward_step + backward_step
    right_weight = backward_step / total
    left_weight = forward_step / total
    # The unequal-step quadratic stencil gives the derivative at the baseline.
    centered = right_weight * forward + left_weight * backward

    base_error = _resolution(force, digits)
    plus_error = _resolution(f_plus, digits)
    minus_error = _resolution(f_minus, digits)
    centered_noise = (
        right_weight * plus_error / forward_step
        + left_weight * minus_error / backward_step
        + abs(left_weight / backward_step - right_weight / forward_step) * base_error
    ) / output_scale
    gap_noise = (
        (plus_error + base_error) / forward_step
        + (minus_error + base_error) / backward_step
    ) / output_scale
    data = {
        "forward_slope": forward,
        "backward_slope": backward,
        "centered_slope": centered,
        "slope_resolution": centered_noise,
        "one_sided_gap_resolution": gap_noise,
        "forward_taylor_residual": np.abs(plus_delta - forward_step * tangent),
        "backward_taylor_residual": np.abs(minus_delta - backward_step * tangent),
    }
    if not all(np.isfinite(values).all() for values in data.values()):
        result["reason"] = "The scaled endpoint calculation exceeded numerical range."
        return result
    result.update({key: value.tolist() for key, value in data.items()})
    return result


def _gap_limit(coarse, fine, row):
    """Extrapolate the signed one-sided slope difference to zero step."""
    coarse_width = coarse["forward_step"] + coarse["backward_step"]
    fine_width = fine["forward_step"] + fine["backward_step"]
    ratio = fine_width / coarse_width
    if not 0 < ratio < 0.9:
        return None

    def gap(sample):
        return sample["forward_slope"][row] - sample["backward_slope"][row]

    limit = (gap(fine) - ratio * gap(coarse)) / (1 - ratio)
    noise = (
        fine["one_sided_gap_resolution"][row]
        + ratio * coarse["one_sided_gap_resolution"][row]
    )
    return limit, noise / (1 - ratio)


def _classify_component(sweeps, row, reported, reported_resolution, rtol, atol):
    candidates = []
    branch_conflict = False
    for end in range(2, len(sweeps)):
        window = sweeps[end - 2 : end + 1]
        if any("reason" in sample for sample in window):
            continue
        coarse, medium, fine = window
        slopes = [sample["centered_slope"][row] for sample in window]
        measured = slopes[-1]
        spread = max(abs(slope - measured) for slope in slopes)
        noise = max(sample["slope_resolution"][row] for sample in window)
        slope_tolerance = atol + rtol * max(abs(slope) for slope in slopes)
        previous_gap, latest_gap = (
            _gap_limit(coarse, medium, row),
            _gap_limit(medium, fine, row),
        )
        if previous_gap is None or latest_gap is None:
            continue
        limit, gap_noise = latest_gap
        gap_uncertainty = abs(limit - previous_gap[0]) + max(gap_noise, previous_gap[1])
        # A persistent gap is evidence against a classical derivative. A centered
        # stencil can be perfectly stable across a corner or a one-sided jump.
        if abs(limit) > 2 * gap_uncertainty:
            branch_conflict = True
        elif abs(limit) + gap_uncertainty <= slope_tolerance:
            branch_conflict = False
        if branch_conflict or spread > noise + 4 * slope_tolerance:
            continue
        uncertainty = spread + noise + (abs(limit) + gap_uncertainty) / 2
        if math.isfinite(uncertainty):
            candidates.append((uncertainty, end, measured))

    result = {"output": row, "reported": float(reported)}
    if branch_conflict or not candidates:
        reason = (
            "One-sided slopes do not approach a common derivative."
            if branch_conflict
            else "The force sweep has no stable three-step window."
        )
        return {**result, "verdict": "inconclusive", "reason": reason}

    uncertainty, end, measured = min(candidates)
    uncertainty += reported_resolution
    error = abs(measured - reported)
    tolerance = atol + rtol * max(abs(reported), abs(measured))
    if not all(map(math.isfinite, (uncertainty, error, tolerance))):
        return {
            **result,
            "verdict": "inconclusive",
            "reason": "The comparison exceeded numerical range.",
        }
    if error + uncertainty <= tolerance:
        verdict = "pass"
        reason = "The reported entry agrees with the force derivative."
    elif all(
        abs(reported - sample["centered_slope"][row]) - uncertainty
        > atol + rtol * max(abs(reported), abs(sample["centered_slope"][row]))
        for sample in sweeps[end - 2 : end + 1]
    ):
        verdict = "contradicted"
        reason = "The reported entry differs reproducibly from the force derivative."
    else:
        verdict = "inconclusive"
        reason = "Numerical uncertainty overlaps the comparison tolerance."

    return {
        **result,
        "verdict": verdict,
        "reason": reason,
        "window": [end - 2, end - 1, end],
        "estimate": measured,
        "uncertainty": float(uncertainty),
        "error": float(error),
        "tolerance": float(tolerance),
    }


def check_tangent(
    evaluate,
    x,
    input_scale,
    output_scale,
    *,
    steps=DEFAULT_STEPS,
    rtol=2e-4,
    atol=2e-6,
    digits=11,
):
    """Check the signed Jacobian. The caller rebuilds the trial history on each evaluation."""
    point, inputs, outputs = (
        np.asarray(value, dtype=float) for value in (x, input_scale, output_scale)
    )
    steps = tuple(float(h) for h in steps)
    if (
        point.ndim != 1
        or point.size == 0
        or inputs.shape != point.shape
        or outputs.ndim != 1
        or outputs.size == 0
        or not np.isfinite(point).all()
        or not (np.isfinite(inputs).all() and (inputs > 0).all())
        or not (np.isfinite(outputs).all() and (outputs > 0).all())
    ):
        raise ValueError(
            "The point and response scales must be finite vectors with positive scales."
        )
    if (
        len(steps) < 3
        or any(not math.isfinite(h) or h <= 0 for h in steps)
        or any(a <= b for a, b in itertools.pairwise(steps))
    ):
        raise ValueError(
            "At least three strictly descending, positive steps are required."
        )
    if not (math.isfinite(rtol) and rtol >= 0 and math.isfinite(atol) and atol >= 0):
        raise ValueError("Both tolerances must be finite and nonnegative.")
    if not isinstance(digits, int) or digits < 1:
        raise ValueError(
            "Printing precision must be a positive integer number of digits."
        )

    result = {
        "verdict": "inconclusive",
        "reason": "",
        "force": [],
        "tangent": [],
        "columns": [],
    }
    digits = min(digits, 17)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        baseline = _response(evaluate, point, outputs.size)
        repeat = _response(evaluate, point, outputs.size)
        if baseline is not None:
            force, tangent = baseline
            result.update(force=force.tolist(), tangent=tangent.tolist())
        if baseline is None or repeat is None:
            result["reason"] = (
                "A baseline call returned a malformed or nonfinite response."
            )
            return result
        if any(
            (
                np.abs(first - second)
                > _resolution(first, digits) + _resolution(second, digits)
            ).any()
            for first, second in zip(baseline, repeat)
        ):
            result["reason"] = (
                "Fresh baseline evaluations disagree beyond their print resolution."
            )
            result["repeat_force"], result["repeat_tangent"] = (
                value.tolist() for value in repeat
            )
            return result

        normalized_tangent = tangent * inputs / outputs[:, None]
        tangent_resolution = _resolution(tangent, digits) * inputs / outputs[:, None]
        if not (
            np.isfinite(normalized_tangent).all()
            and np.isfinite(tangent_resolution).all()
        ):
            result["reason"] = "The scaled tangent exceeds numerical range."
            return result

        for j, scale in enumerate(inputs):
            sweeps = [
                _sweep(
                    evaluate,
                    point,
                    j,
                    h,
                    scale,
                    outputs,
                    force,
                    normalized_tangent[:, j],
                    digits,
                )
                for h in steps
            ]
            components = [
                _classify_component(
                    sweeps, i, entry, tangent_resolution[i, j], rtol, atol
                )
                for i, entry in enumerate(normalized_tangent[:, j])
            ]
            if any(
                "malformed or nonfinite" in sample.get("reason", "")
                for sample in sweeps
            ):
                for component in components:
                    component.update(
                        verdict="inconclusive",
                        reason="An endpoint returned a malformed or nonfinite response.",
                    )
            result["columns"].append(
                {"input": j, "sweeps": sweeps, "components": components}
            )

    entries = [
        (col["input"], item) for col in result["columns"] for item in col["components"]
    ]
    compared = [(j, item) for j, item in entries if "error" in item]
    if compared:
        j, worst = max(compared, key=lambda pair: pair[1]["error"])
        result["worst_entry"] = {
            "input": j,
            "output": worst["output"],
            "error": worst["error"],
        }
        norm = math.hypot(*(item["error"] for _, item in compared))
        result["scaled_error_norm"] = norm if math.isfinite(norm) else None
    verdicts = {item["verdict"] for _, item in entries}
    if verdicts == {"pass"}:
        result.update(
            verdict="pass",
            reason="All scaled tangent entries agree with the force slopes.",
        )
    elif "contradicted" in verdicts:
        result.update(
            verdict="contradicted",
            reason="At least one scaled entry disagrees with the force slopes.",
        )
    else:
        result["reason"] = next(
            item["reason"] for _, item in entries if item["verdict"] == "inconclusive"
        )
    return result
