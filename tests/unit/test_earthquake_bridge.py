import re

import pytest

from scripts import earthquake_bridge


@pytest.mark.parametrize(
    "size,spans", [("small", 3), ("medium", 10), ("large", 24), ("xl", 36)]
)
def test_bridge_generation_embeds_both_motion_components(monkeypatch, size, spans):
    def sample(steps, dt, component):
        return [component + i * dt for i in range(steps + 1)]

    monkeypatch.setattr(earthquake_bridge, "acceleration", sample)
    text = earthquake_bridge.generate(size, steps=4)
    assert f"set spans {spans}\n" in text
    assert "set steps 4\n" in text
    dt = float(re.search(r"(?m)^set dt (.*)$", text)[1])
    paths = re.findall(r"timeSeries Path (\d+) -dt \$dt -values \{([^}]+)\}", text)
    assert [tag for tag, _ in paths] == ["2", "3"]
    for component, (_, values) in enumerate(paths):
        assert list(map(float, values.split())) == pytest.approx(
            sample(5, dt, component)
        )
    assert "pattern UniformExcitation 2 1 -accel 2" in text
    assert "pattern UniformExcitation 3 2 -accel 3" in text


@pytest.mark.parametrize("size,steps", [("invalid", 1), ("small", 0), ("xl", 100000)])
def test_bridge_rejects_unknown_size_or_out_of_range_step_count(size, steps):
    with pytest.raises(ValueError):
        earthquake_bridge.generate(size, steps)
