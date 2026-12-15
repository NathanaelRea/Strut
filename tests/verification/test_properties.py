"""Engine-free tests for the mechanics registry and its independent controls."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_verification as cli

from . import catalogue, materials, rotation, sections, suites
from .coverage import property_matrix
from .properties import check
from .runner import Runner


def test_comparison_rejects_broadcasts_and_invalid_values():
    for a, b in [([1, 2], 1), ([], []), ([np.nan], [1]), (1, np.inf)]:
        with pytest.raises(ValueError):
            check(a, b)
    with pytest.raises(ValueError):
        check(1, 2, atol=-1)
    assert check(np.eye(2), np.eye(2))["shape"] == [2, 2]


def test_passivity_requires_closed_state_and_positive_work():
    x, normalized = materials._cycle(0.01, 3)
    stress = 10 * normalized
    claims = materials.plastic_claims(x, stress, 1000, 0.01)
    assert all(c["verdict"] == "pass" for c in claims.values())
    assert claims["dissipation"]["work"] == pytest.approx(0.8)
    negative = materials.plastic_claims(x, -stress, 1000, 0.01)
    assert negative["state_closure"]["verdict"] == "pass"
    assert negative["dissipation"]["verdict"] == "contradicted"
    stress[-1] -= 1
    opened = materials.plastic_claims(x, stress, 1000, 0.01)
    assert opened["state_closure"]["verdict"] == "contradicted"
    assert opened["dissipation"]["verdict"] == "inconclusive"


def test_yield_admissibility_does_not_guarantee_plastic_consistency():
    x, _ = materials._cycle(0.01, 2)
    claims = materials.plastic_claims(x, np.zeros_like(x), 1000, 0.01)
    assert claims["yield_admissibility"]["verdict"] == "pass"
    assert claims["plastic_consistency"]["verdict"] == "contradicted"
    assert claims["loop_area"]["verdict"] == "contradicted"


def test_fiber_work_and_integration_are_independent_of_order():
    # Fibers have different moduli. The area centroid is at y = 0.
    base = [0.000625, 0.000875, 1, 2, 3000, -1000, -1000, 3000]
    rows = iter([base, base, [*base[:4], 1500, -500, -500, 1500]])
    claims = sections.fiber_checks(
        SimpleNamespace(tcl=lambda _: next(rows)), [[-1, 1, 1000], [1, 1, 2000]], [1, 2]
    )
    assert [k for k, v in claims.items() if v["verdict"] != "pass"] == [
        "fiber_subdivision"
    ]


def test_projected_rebar_force_can_be_right_with_wrong_tangent():
    # Horizontal rebar sees du/dx = y u_3, integral of y² = 1/3.
    rows = iter([[-0.01, 120, -1], [0.01, 120, 1]])
    claims = sections.rebar_checks(SimpleNamespace(tcl=lambda _: next(rows)), 300, 0)
    assert claims["stress_projection"]["verdict"] == "pass"
    assert claims["projected_tangent"]["verdict"] == "contradicted"
    assert claims["force_derivative"]["verdict"] == "contradicted"


def test_angular_momentum_alone_cannot_certify_the_radial_force():
    # Radius 1 and constant speed imply a centripetal force. An unstretched
    # spring cannot supply it, even though physical angular momentum is exact.
    row = [-1, 1, -1, 0, 0, -1]
    imbalance, _, drift = rotation.measures(row, 1, 2, 1, 80)
    assert drift == 0
    assert imbalance == 2


def test_registry_and_sampling_are_reproducible_per_suite():
    assert len(suites.FIXED) == sum(map(len, suites.SUITES.values()))
    cases = list(suites.experiments(suites.SUITES, [], 42, 4, True))
    assert len(cases) == len(suites.FIXED) + 4 * len(suites.DRIVERS)
    names = [cli.input_record(c)["name"] for c in cases]
    assert len(names) == len(set(names))
    for suite, module in suites.DRIVERS.items():
        draws = list(suites.experiments([suite], [], 42, 4, False))
        assert all(c in cases for c in draws)
        assert draws != list(suites.experiments([suite], [], 24, 4, False))
        for c in draws:
            assert any(
                (f.kind, f.family, f.properties) == (c.kind, c.family, c.properties)
                for f in module.CASES
            )
            json.dumps(cli.input_record(c), allow_nan=False)


def test_wall_constituents_require_their_parent_model():
    assert {"ConcreteZ01", "ConcreteL01"}.isdisjoint(catalogue.AMPLITUDES)


def test_catalogue_constructors_and_cold_first_trial(tmp_path, monkeypatch):
    path = tmp_path / "tests/fixtures/strut_parity"
    path.mkdir(parents=True)
    (path / "seed.tcl").write_text("""uniaxialMaterial Elastic 1 $variable
uniaxialMaterial Elastic 1 Inf
uniaxialMaterial Elastic 1 20;exit
uniaxialMaterial Elastic 1 50
uniaxialMaterial Elastic2 2 40
""")
    monkeypatch.setattr(catalogue, "ROOT", tmp_path)
    inventory = {
        "uniaxialMaterial": [
            {"names": ["Alias", "Elastic"]},
            {"names": ["Elastic2"], "excluded_reason": "withdrawn"},
        ]
    }
    [case] = catalogue.generate(42, inventory)
    assert case.parameters["args"] == [50]
    assert case.parameters["prefix"][:2] == [0, 0]

    def run(script):
        strains = [
            float(line.split()[1])
            for line in script.splitlines()
            if line.startswith("strainUniaxialTest")
        ]
        assert strains[:2] == [0, 0]
        return [50 * strains[-1] + (min(strains[:-1:2]) < -0.002), 50]

    claim = catalogue.audit(case, SimpleNamespace(tcl=run, observations=[]))[
        "trial_replacement"
    ]
    assert claim["verdict"] == "contradicted"
    assert len(claim["reduced"]["case"]["prefix"]) == 4


def test_matrix_preserves_mixed_evidence_and_namespace():
    inventory = {
        "uniaxialMaterial": [{"names": ["Elastic", "alias"]}],
        "section": [{"names": ["Elastic"]}],
    }
    records = [
        {
            "case": {"kind": "uniaxialMaterial", "family": name},
            "claims": {"derivative": {"verdict": verdict}},
        }
        for name, verdict in [("Elastic", "pass"), ("alias", "contradicted")]
    ]
    matrix = property_matrix(records, inventory)
    assert matrix["section"]["Elastic"] == {}
    assert matrix["uniaxialMaterial"]["Elastic"]["derivative"] == {
        "pass": 1,
        "contradicted": 1,
    }


def test_new_suite_cli_detects_malformed_rows_and_writes_matrix(tmp_path, monkeypatch):
    monkeypatch.setattr(Runner, "tcl", lambda *_: [0.0])
    assert (
        cli.main(
            ["--suite", "sections", "--engine", "strut", "--output", str(tmp_path)]
        )
        == 2
    )
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["totals"] == {"execution_error": 3}
    assert (
        "Fiber | execution | 1 execution_error"
        in (tmp_path / "coverage.md").read_text()
    )
    assert "coverage.md" in (tmp_path / "summary.md").read_text()
    with pytest.raises(SystemExit):
        cli.main(["--catalogue"])
