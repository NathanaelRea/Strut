import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from json_to_tcl import emit_case
from simulation.domains import DOMAINS, INCHES_PER_METRE, generate
from simulation.excitation import motion


@pytest.mark.parametrize("domain", DOMAINS)
def test_generated_domain_exports_earthquake_case(domain, tmp_path):
    seed = 17
    steps = 40
    case = generate(domain, seed, "small", steps)
    assert case == generate(domain, seed, "small", steps)
    assert case != generate(domain, seed + 1, "small", steps)
    large = generate(domain, seed, "large", steps)
    assert len(case["elements"]) < len(large["elements"])
    assert len(case["nodes"]) < len(large["nodes"])

    tcl_file = tmp_path / "case.tcl"
    json_file = tmp_path / "case.json"
    json_file.write_text(json.dumps(case))
    emit_case(json_file, tcl_file)
    tcl = tcl_file.read_text()
    assert "pattern UniformExcitation" in tcl
    assert "integrator Newmark" in tcl
    path = next(series for series in case["time_series"] if series["type"] == "Path")
    assert path["values"] == [
        sample * INCHES_PER_METRE for sample in motion(seed, steps)
    ]
    assert path["dt"] == 0.01
    assert len(path["values"]) == steps + 1
    assert path["values"][0] == 0.0
    assert any(path["values"])


def _fiber_count(section):
    params = section["params"]
    return sum(
        patch["num_subdiv_y"] * patch["num_subdiv_z"] for patch in params["patches"]
    ) + sum(layer["num_bars"] for layer in params["layers"])


@pytest.mark.parametrize("seed", range(3))
def test_boundary_cases_cover_adjacent_fiber_counts_and_mixed_population(seed):
    rc = generate("rc-frame", seed, "small", 40, boundary=True)
    assert [_fiber_count(section) for section in rc["sections"]] == [
        63 + seed,
        47 + seed,
    ]
    steel = generate("steel-frame", seed, "small", 40, boundary=True)
    assert _fiber_count(steel["sections"][-1]) == 31 + seed
    mixed = generate("mixed", seed, "medium", 40, boundary=True)
    steel_tag = mixed["sections"][-1]["id"]
    assert sum(element["section"] == steel_tag for element in mixed["elements"]) == 1


def test_mixed_frame_uses_generic_concrete_cover_on_selected_seed(tmp_path):
    case = generate("mixed", 2, "small", 40)
    cover = next(mat for mat in case["materials"] if mat["type"] == "Concrete04")
    assert cover["params"]["epscu"] < cover["params"]["epsc0"] < 0.0
    assert cover["params"]["Ec"] > 0.0
    assert any(
        patch["material"] == cover["id"]
        for section in case["sections"]
        for patch in section["params"]["patches"]
    )
    json_file = tmp_path / "case.json"
    tcl_file = tmp_path / "case.tcl"
    json_file.write_text(json.dumps(case))
    emit_case(json_file, tcl_file)
    assert f"uniaxialMaterial Concrete04 {cover['id']}" in tcl_file.read_text()


@pytest.mark.parametrize(("seed", "integration"), [(17, "Legendre"), (24, "Lobatto")])
def test_seeded_displacement_beam_quadrature(seed, integration, tmp_path):
    case = generate("rc-frame", seed, "small", 40)
    assert {element["type"] for element in case["elements"]} == {"dispBeamColumn2d"}
    assert {element["integration"] for element in case["elements"]} == {integration}
    json_file = tmp_path / "case.json"
    tcl_file = tmp_path / "case.tcl"
    json_file.write_text(json.dumps(case))
    emit_case(json_file, tcl_file)
    tcl = tcl_file.read_text()
    assert f"beamIntegration {integration}" in tcl
    assert "element dispBeamColumn" in tcl
