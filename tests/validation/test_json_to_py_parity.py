"""Run representative solver JSON cases through both generated script formats."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from build_megatall_benchmark_case import GROUND_MOTION
from validate_json_to_py import require_reference_backend, validate_case

VALIDATION = ROOT / "tests" / "validation"


@pytest.fixture(scope="module", autouse=True)
def backends():
    pytest.importorskip("strut.opensees")
    require_reference_backend()


@pytest.mark.parametrize(
    "name",
    [
        "elastic_transient_newmark_path",
        "force_beam_column2d_quad_patch_cantilever",
        "relative_disp_incr_transient_retry",
    ],
)
def test_generated_json_parity(name, tmp_path):
    failures = validate_case(VALIDATION / name / f"{name}.json", tmp_path)
    assert not any(failures.values()), failures


def test_generated_staged_drift_and_reaction_parity(tmp_path):
    source = (
        VALIDATION / "opensees_megatall_building_model1_dynamiccpu/megatall_smoke.json"
    )
    data = json.loads(source.read_text())
    # A gravity load on a fixed DOF is absent from the reduced system.
    # Its contribution still belongs in the recorded reaction after loadConst.
    reaction = next(rec for rec in data["recorders"] if rec["type"] == "node_reaction")
    data["analysis"]["stages"][0]["loads"].append(
        {"node": reaction["nodes"][0], "dof": reaction["dofs"][0], "value": -1234.0}
    )
    for stage in data["analysis"]["stages"]:
        for series in stage.get("time_series", []):
            if series["type"] == "Path":
                series["values_path"] = str(GROUND_MOTION)
    case = tmp_path / "megatall_smoke.json"
    case.write_text(json.dumps(data))
    failures = validate_case(case, tmp_path)
    assert not any(failures.values()), failures
