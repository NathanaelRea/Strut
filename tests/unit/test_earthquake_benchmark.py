import json
from pathlib import Path

import pytest

from scripts import build_earthquake_benchmark as builder
from scripts import earthquake_motion as motion


@pytest.fixture
def records(monkeypatch, tmp_path):
    directory = tmp_path / "OpenSeesPyDoc-test/pyExamples/GM"
    directory.mkdir(parents=True)
    monkeypatch.setattr(motion, "_RECORDS", tmp_path)
    for name, sign in (("GM11.AT2", 1), ("GM21.AT2", -1)):
        (directory / name).write_text(
            "PEER\nFerndale City Hall\nG\nNPTS=  8000, DT= .0050\n"
            + f"0\n{sign}\n"
            + "0\n" * 7998
        )


def test_motion_units_resampling_and_integration(records):
    g = 9.80665
    assert motion.acceleration(2, 0.0025) == pytest.approx([0, g / 2, g])
    assert motion.acceleration(2, 0.005, 1) == pytest.approx([0, -g, 0])
    assert motion.velocity(2, 0.01) == pytest.approx([0, g * 0.005, g * 0.005])
    with pytest.raises(ValueError):
        motion.acceleration(8000, 0.005)


@pytest.mark.parametrize("model", builder.MODELS)
def test_pilot_keeps_full_case_intact(records, tmp_path, model):
    full = builder.build(model, "small", None, tmp_path)
    full_script = Path(json.loads(full.read_text())["entry_tcl"])
    source = full_script.read_text()
    pilot = builder.build(model, "small", 4, tmp_path)
    data = json.loads(pilot.read_text())
    assert data["name"] == f"earthquake_{model}_small_4steps"
    assert pilot.name == "direct_tcl_case.json"
    assert data["benchmark_opt_in"]
    assert data["benchmark_timeout_s"] == 1000
    assert Path(data["entry_tcl"]).read_text() != source
    assert full_script.read_text() == source
    with pytest.raises(ValueError):
        builder.build(model, "small", 0, tmp_path)


def test_long_slope_preserves_original_case():
    root = Path(__file__).resolve().parents[2]
    capped = json.loads(
        (
            root
            / "tests/validation/opensees_example_effective_stress_slope/direct_tcl_case.json"
        ).read_text()
    )
    full = json.loads(
        (root / "benchmark/earthquakes/slope/direct_tcl_case.json").read_text()
    )
    assert capped["entry_tcl"] == full["entry_tcl"]
    assert capped["transient_step_cap"]["max_steps"] == 200
    assert full["transient_step_cap"]["max_steps"] == 2200
    assert full["benchmark_timeout_s"] == 1000
