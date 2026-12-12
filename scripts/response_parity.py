"""Engineering comparisons for aligned, committed recorder histories."""

import numpy as np

RESPONSE_TOLERANCE = 1e-3
REPLAY_TOLERANCE = 3e-10


def reversal_rows(load):
    """Return the last row of each plateau followed by a change of direction."""
    increments = np.diff(load)
    moving = np.flatnonzero(increments)
    turns = np.sign(increments[moving[:-1]]) != np.sign(increments[moving[1:]])
    return moving[1:][turns]


def normalized_error(reference, actual, scale):
    difference = np.abs(reference - actual)
    return np.divide(
        difference,
        scale,
        out=np.where(difference == 0, 0.0, np.inf),
        where=scale != 0,
    )


def response_errors(
    reference, actual, prefix, load=None, *, scale_floor=0, scale_groups=()
):
    reference = np.asarray(reference, dtype=float)
    actual = np.asarray(actual, dtype=float)
    peaks = np.max(np.abs(reference), axis=0)
    if len(scale_groups) == len(peaks):
        group_peaks = {}
        for group, peak in zip(scale_groups, peaks):
            group_peaks[group] = max(group_peaks.get(group, 0.0), peak)
        peaks = np.asarray([group_peaks[group] for group in scale_groups])
    scale = np.maximum(peaks, scale_floor)
    tail = slice(prefix, None)
    errors = {
        "running minimum": normalized_error(
            np.minimum.accumulate(reference, axis=0)[tail],
            np.minimum.accumulate(actual, axis=0)[tail],
            scale,
        ),
        "running maximum": normalized_error(
            np.maximum.accumulate(reference, axis=0)[tail],
            np.maximum.accumulate(actual, axis=0)[tail],
            scale,
        ),
        "peak absolute": normalized_error(
            np.max(np.abs(reference), axis=0), np.max(np.abs(actual), axis=0), scale
        ),
        "residual": normalized_error(reference[-1], actual[-1], scale),
    }
    backbone = np.zeros_like(reference)
    for column in range(reference.shape[1]):
        rows = reversal_rows(reference[:, column] if load is None else load)
        rows = rows[rows >= prefix]
        backbone[rows, column] = normalized_error(
            reference[rows, column], actual[rows, column], scale[column]
        )
    errors["backbone"] = backbone[tail]
    # An interior sample can move without changing extrema, reversals or work.
    errors["pointwise"] = normalized_error(reference[tail], actual[tail], scale)
    return errors


def hysteretic_energy_error(ref_u, got_u, ref_f, got_f):
    """Compare trapezoidal signed work against reference absolute work."""

    def increments(u, f):
        return 0.5 * (f[1:] + f[:-1]) * np.diff(u)

    ref = increments(ref_u, ref_f)
    got = increments(got_u, got_f)
    return float(normalized_error(ref.sum(), got.sum(), np.abs(ref).sum()))
