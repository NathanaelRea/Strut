"""Controls for the verifier. None require a solver or a parity reference."""

import hashlib
import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_verification as cli

from . import nd, recipes, runner
from .audit import CASES, audit_case, audit_mass
from .search import audit_sample, control, generate, reduce_pairs


@pytest.mark.parametrize("name", ["impact", "bwbn", "bidirectional", "parallel-flat"])
def test_reference_gradient_independent_of_solver(name):
    case = CASES[name]
    exact = recipes.expected(case)
    n = len(case.x)
    h = 1e-7
    for j in range(n):

        def shifted(delta, j=j):
            point = list(case.x)
            point[j] += delta
            return np.array(recipes.expected(replace(case, x=tuple(point)))["force"])

        np.testing.assert_allclose(
            (shifted(h) - shifted(-h)) / (2 * h), exact["tangent"][j::n], rtol=2e-8
        )


def test_branch_and_superseded_history_contracts():
    assert recipes.expected(CASES["yield"]) == {"force": (10,)}
    assert recipes.expected(CASES["hardening-replaced"]) == recipes.expected(
        CASES["hardening-clean"]
    )
    assert recipes.expected(CASES["bwbn"])["tangent"][0] == pytest.approx(11661.061)
    assert recipes.expected(CASES["impact"])["tangent"] == (300,)
    with pytest.raises(ValueError, match="complete"):
        replace(CASES["elastic"], prefix=(0.001,))


def test_regrouping_can_violate_additivity_with_consistent_derivative():
    def tcl(script):
        x = float(script.split("DisplacementControl 2 1 ")[1].splitlines()[0])
        k = 900 if "Parallel 4 3 1 2" in script else 600
        f = k * x
        return [x, -f, 0, f, 0, k, f, -f, 0]

    claims = audit_case(CASES["parallel-nested"], SimpleNamespace(tcl=tcl))
    assert claims["derivative"]["verdict"] == "pass"
    assert claims["analytical_force"]["verdict"] == "contradicted"
    assert claims["invariance"]["verdict"] == "contradicted"
    case = CASES["parallel-flat"]
    with pytest.raises(ValueError, match="balance"):
        recipes.observe(case, case.x, lambda _: [0.01, -6, 0, 6, 0, 600, 6, -3, 0])
    with pytest.raises(ValueError, match="achieved"):
        recipes.observe(case, case.x, lambda _: [0.1, -6, 0, 6, 0, 600, 6, -6, 0])


def test_mass_verdict_uses_geometry_even_if_engines_disagree():
    for engine, observed, verdict in [
        ("strut", 100, "contradicted"),
        ("opensees", 50, "pass"),
    ]:

        def tcl(script, observed=observed):
            return [100 if "1 2 3 0 0" in script else observed]

        result = audit_mass(SimpleNamespace(engine=engine, tcl=tcl))
        assert result["eigenvalue_rho_3"]["verdict"] == verdict
        assert result["eigenvalue_rho_0"]["verdict"] == "pass"


def test_ndtest_trial_commit_order_and_diagnostic_operator():
    case = CASES["pimy"]
    script = nd.script(case, case.x)
    assert script.index('"GetStress"') < script.index('"CommitState"')
    assert script.rindex('"SetStrain"') > script.rindex('"CommitState"')
    results = audit_case(
        case, SimpleNamespace(python=lambda _: [0.0] * 6 + list(np.eye(6).flat))
    )
    assert results["derivative"]["verdict"] == "inconclusive"
    assert results["derivative"]["slope_comparison"] == "contradicted"
    assert nd.expected(case) == {}
    for name in ("elastic-3d", "pimy-elastic"):
        elastic = CASES[name]
        target = nd.expected(elastic)
        d = np.array(target["tangent"]).reshape(6, 6)
        np.testing.assert_allclose(d @ elastic.x, target["force"])


def test_seed_and_pair_reduction_preserve_accepted_path():
    samples = list(generate(42, 9))
    assert samples == list(generate(42, 9))
    assert samples != list(generate(43, 9))
    for sample in samples:
        assert sample.prefix[1::2] == control(sample).prefix[1::2]
    case = replace(samples[0], prefix=(1, 2, 3, 4, 5, 6, 7, 8))
    reduced = reduce_pairs(case, lambda c: {3, 7}.issubset(c.prefix))
    assert reduced.prefix == (3, 4, 7, 8)


def test_detect_and_reduce_synthetic_hidden_state():
    def tcl(script):
        path = [
            float(line.split()[1])
            for line in script.splitlines()
            if line.startswith("strainUniaxialTest ")
        ]
        leak = 3 in path[:-1:2]
        return [1000 * path[-1] + leak, 1000]

    case = replace(CASES["elastic"], name="sample-0", prefix=(1, 2, 3, 4, 5, 6))
    claims = audit_sample(case, SimpleNamespace(tcl=tcl, observations=[]))
    assert claims["derivative"]["verdict"] == "pass"
    check = claims["trial_replacement"]
    assert check["verdict"] == "contradicted"
    assert check["reduced"]["case"]["prefix"] == (3, 4)
    assert check["reduced"]["comparison"]["verdict"] == "contradicted"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "ROW ",
        "ROW nan",
        "ROW inf",
        "ROW one",
        "ROW 3\nROW 4",
        "ROW 1\nWARNING local solve",
    ],
)
def test_missing_or_corrupt_observations_are_never_passes(bad):
    with pytest.raises(runner.ProbeError):
        runner.parse_row("", bad)


def test_runner_records_evidence_on_process_failure(tmp_path, monkeypatch):
    def fail(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, "ROW 1 2", "failed")

    monkeypatch.setattr(runner.subprocess, "run", fail)
    monkeypatch.setattr(runner, "tcl_binary", lambda _: runner.ROOT / "README.md")
    record = cli.run_one(runner.Runner("strut", tmp_path), CASES["elastic"])
    assert record["claims"]["execution"]["verdict"] == "execution_error"
    (observation,) = record["observations"]
    assert observation["returncode"] == 1 and observation["stderr"] == "failed"
    deck = tmp_path / observation["deck"]
    assert deck.stem == hashlib.sha256(deck.read_bytes()).hexdigest()


def test_cli_isolation_reporting_and_exit_status(tmp_path, monkeypatch):
    def synthetic(self, script):
        assert self.engine == "strut"
        x = float(script.split("strainUniaxialTest ")[1].splitlines()[0])
        return [x * 1000, -1000]

    monkeypatch.setattr(runner.Runner, "tcl", synthetic)
    args = ["--case", "elastic", "--engine", "strut", "--output"]
    assert cli.main([*args, str(tmp_path / "pilot")]) == 0
    assert cli.main(["--strict", *args, str(tmp_path / "strict")]) == 1
    report = json.loads((tmp_path / "pilot/report.json").read_text())
    assert list(report["engines"]) == ["strut"]
    assert "K[0,0] -1000 vs 1000" in (tmp_path / "pilot/summary.md").read_text()
    assert report["totals"] == {"contradicted": 2, "pass": 1}
    with pytest.raises(SystemExit):
        cli.main([*args, str(tmp_path / "pilot")])


def test_coverage_joins_only_in_namespace_and_ignores_exclusions():
    inventory = {
        "section": [{"names": ["Elastic"]}],
        "uniaxialMaterial": [
            {"names": ["alias", "Elastic"]},
            {"names": ["X"], "excluded_reason": "withdrawn"},
            {"names": ["Hardening"]},
        ],
    }
    rows = [
        {"case": cli.input_record(CASES["elastic"]), "claims": {}},
        {
            "case": cli.input_record(CASES["hardening-clean"]),
            "claims": {"execution": {}},
        },
    ]
    gaps = cli.inventory_gaps(inventory, rows)
    assert gaps["section"]["probed"] == 0
    assert gaps["uniaxialMaterial"] == {
        "eligible": 2,
        "probed": 1,
        "unprobed": [["Hardening"]],
    }
