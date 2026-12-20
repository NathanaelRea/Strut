"""Geometry and loading invariants for the embankment deck generator."""

import re

import pytest

from scripts import earthquake_embankment
from scripts.earthquake_embankment import PRESETS, generate


@pytest.fixture(autouse=True)
def synthetic_velocity(monkeypatch):
    monkeypatch.setattr(
        earthquake_embankment,
        "velocity",
        lambda steps, dt: [i * dt for i in range(steps + 1)],
    )


@pytest.mark.parametrize("size", PRESETS)
def test_earthquake_embankment_mesh(size):
    lines = generate(size, steps=20).splitlines()
    coordinates = {}
    elements = []
    for line in lines:
        parts = line.split()
        if parts[0] == "node":
            tag, x, y = parts[1:]
            coordinates[int(tag)] = float(x), float(y)
        if parts[:2] == ["element", "quadUP"]:
            elements.append(parts)
    preset = PRESETS[size]
    assert len(elements) == preset.columns * (
        preset.foundation_rows + preset.fill_rows / 2
    )
    assert {int(parts[8]) for parts in elements} == {1, 2, 3}
    # Counterclockwise corners give a positive Jacobian on these trapezoids.
    for parts in elements:
        a, b, c, d = [coordinates[int(tag)] for tag in parts[3:7]]
        assert a[0] < b[0] and d[0] < c[0]
        assert a[1] == b[1] < c[1] == d[1]


def test_earthquake_embankment_motion_and_output():
    deck = generate("small", steps=20)
    motion = re.search(r"-values \{([^}]+)\}", deck)
    assert motion is not None
    samples = [float(value) for value in motion[1].split()]
    assert len(samples) == 22
    assert samples[0] == 0
    assert any(samples[1:])
    assert (
        deck.index("elastic gravity")
        < deck.index("plastic gravity")
        < deck.index("setTime")
    )
    assert "\nrecord\n" in deck
    assert "[analyze 20 0.01]" in deck
    assert deck == generate("small", steps=20)
