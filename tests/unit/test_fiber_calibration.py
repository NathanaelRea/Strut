import pytest
from strut import _fiber_calibration as calibration


def _trial(size, first, second=None):
    return {
        "state_bytes": size,
        "samples_ns": [[first] * 3, [second or first] * 3],
    }


def test_fiber_history_crossover_requires_sustained_wins():
    banks = _trial(10, (80, 100))
    defer = _trial(20, (120, 100))
    confirmation = _trial(30, (110, 100))
    assert calibration._crossover([banks, defer, confirmation]) == 20
    assert calibration._crossover([banks, defer]) is None
    assert calibration._crossover([defer, confirmation, confirmation]) is None
    assert calibration._crossover([banks, defer, _trial(30, (103, 100))]) is None
    assert (
        calibration._crossover([banks, defer, _trial(30, (120, 100), (80, 100))])
        is None
    )


def test_fiber_history_requires_complete_positive_timings():
    rows = ["fiber-history 980 0 125 80"] * 3 + ["fiber-history 980 1 123 81"] * 3
    assert calibration._parse("\n".join(rows), 1000) == {
        "state_bytes": 980,
        "samples_ns": [[(125, 80)] * 3, [(123, 81)] * 3],
    }
    with pytest.raises(ValueError, match="Incomplete"):
        calibration._parse("\n".join(rows[:-1]), 1000)
    with pytest.raises(ValueError, match="Invalid"):
        calibration._parse("\n".join([*rows[:-1], "fiber-history 980 1 0 81"]), 1000)


def test_fiber_history_override_skips_probe(tmp_path):
    host = tmp_path / "strut"
    for env in (
        {"STRUT_FIBER_DEFER_HISTORY": "0"},
        {"STRUT_FIBER_HISTORY_MIN_BYTES": "2"},
    ):
        assert calibration.measure(host, env, 32 * 1024**2) == (None, [])
