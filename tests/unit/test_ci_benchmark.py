from __future__ import annotations

import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci_benchmark.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "strut_ci_benchmark_test_module", SCRIPT_PATH
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up in sys.modules while it loads.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ci_benchmark = _load_module()


def _fake_solver(
    path: Path,
    analysis_us: int,
    value: float = 1.0,
    fail: bool = False,
    phases: dict | None = None,
):
    """A stand-in solver: writes one recorder file and a fixed analysis time."""
    body = (
        "import sys\n"
        "from pathlib import Path\n"
        f"if {fail!r}:\n"
        "    print('ABORT: boom')\n"
        "    sys.exit(3)\n"
        "out = Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        f"(out / 'disp.out').write_text('0.0 {value!r}\\n')\n"
        f"(out / 'analysis_time_us.txt').write_text('{analysis_us}\\n')\n"
    )
    if phases is not None:
        body += f"(out / 'phase_times_us.json').write_text({json.dumps(phases)!r})\n"
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _suite(tmp_path: Path) -> Path:
    suite = tmp_path / "suite"
    suite.mkdir()
    input_json = suite / "input.json"
    input_json.write_text("{}", encoding="utf-8")
    cases = [
        {
            "name": "timed_case",
            "args": ["--input", str(input_json)],
            "covers": "test",
            "threads": 1,
            "timed": True,
        },
        {
            "name": "short_case",
            "args": ["--input", str(input_json)],
            "covers": "",
            "threads": 1,
            "timed": False,
        },
    ]
    (suite / ci_benchmark.MANIFEST_NAME).write_text(
        json.dumps({"cases": cases, "skipped": []}), encoding="utf-8"
    )
    return suite


def _compare(monkeypatch, suite: Path, base: Path, cand: Path, *extra: str) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ci_benchmark.py",
            "compare",
            "--baseline",
            str(base),
            "--candidate",
            str(cand),
            "--suite",
            str(suite),
            "--repeat",
            "2",
            "--json-out",
            str(suite / "results.json"),
            *extra,
        ],
    )
    return ci_benchmark.main()


def _results(suite: Path) -> dict[str, dict]:
    rows = json.loads((suite / "results.json").read_text(encoding="utf-8"))
    return {row["case"]: row for row in rows["cases"]}


def test_equal_builds_pass(tmp_path, monkeypatch):
    suite = _suite(tmp_path)
    base = _fake_solver(tmp_path / "base", 100_000)
    cand = _fake_solver(tmp_path / "cand", 100_000)

    assert _compare(monkeypatch, suite, base, cand) == 0
    rows = _results(suite)
    assert rows["timed_case"]["status"] == "OK"
    assert rows["timed_case"]["delta_pct"] == pytest.approx(0.0)
    assert rows["short_case"]["candidate_us"] == [100_000]


def test_confirmed_slowdown_fails(tmp_path, monkeypatch, capsys):
    suite = _suite(tmp_path)
    base = _fake_solver(tmp_path / "base", 100_000)
    cand = _fake_solver(tmp_path / "cand", 130_000)

    assert _compare(monkeypatch, suite, base, cand) == 1
    rows = _results(suite)
    assert rows["timed_case"]["regressed"] is True
    # Untimed cases never gate.
    assert rows["short_case"]["regressed"] is False
    assert "+30.0%" in capsys.readouterr().out


def test_short_baseline_is_output_only(tmp_path, monkeypatch):
    suite = _suite(tmp_path)
    base = _fake_solver(tmp_path / "base", 1_000)
    cand = _fake_solver(tmp_path / "cand", 2_000)

    assert _compare(monkeypatch, suite, base, cand) == 0
    row = _results(suite)["timed_case"]
    assert not row["timed"]
    assert row["delta_pct"] is None
    assert row["ci_low"] is None


def test_candidate_crash_fails(tmp_path, monkeypatch):
    suite = _suite(tmp_path)
    base = _fake_solver(tmp_path / "base", 100_000)
    cand = _fake_solver(tmp_path / "cand", 100_000, fail=True)

    assert _compare(monkeypatch, suite, base, cand) == 1
    rows = _results(suite)
    assert rows["timed_case"]["status"] == "CAND-FAIL"
    assert "ABORT: boom" in rows["timed_case"]["detail"]


def test_output_difference_fails_only_when_asked(tmp_path, monkeypatch):
    suite = _suite(tmp_path)
    base = _fake_solver(tmp_path / "base", 100_000, value=1.0)
    cand = _fake_solver(tmp_path / "cand", 100_000, value=1.5)

    assert _compare(monkeypatch, suite, base, cand) == 0
    assert _results(suite)["timed_case"]["status"] == "DIFF"
    assert _compare(monkeypatch, suite, base, cand, "--fail-on-diff") == 1


def test_new_case_the_baseline_cannot_run_passes(tmp_path, monkeypatch):
    suite = _suite(tmp_path)
    base = _fake_solver(tmp_path / "base", 100_000, fail=True)
    cand = _fake_solver(tmp_path / "cand", 100_000)

    assert _compare(monkeypatch, suite, base, cand) == 0
    assert _results(suite)["timed_case"]["status"] == "NEW"


def test_missing_pinned_records_get_synthetic_stand_ins(tmp_path: Path):
    (tmp_path / "GM").mkdir()
    (tmp_path / "GM" / "present.at2").write_text("real\n", encoding="ascii")
    lock = {
        "files": [
            {"path": "GM/present.at2"},
            {"path": "GM/H-e12140.dt2"},
            {"path": "Ex/BM68elc.acc"},
            {"path": "Ex/tabasFN.txt"},
            {"path": "Ex/A10000.tcl"},
            {"path": "Ex/yerbaNSvelocity.out"},
            {"path": "Ex/velocityHistory.out"},
            {"path": "Ex/stress.out"},
            {"path": "Ex/Model.tcl"},
            {"path": "Ex/run.m"},
        ]
    }
    lock_path = tmp_path / "reference-data.lock.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    written = ci_benchmark.write_missing_synthetic_records(lock_path)
    names = sorted(path.name for path in written)
    assert names == [
        "A10000.tcl",
        "BM68elc.acc",
        "H-e12140.dt2",
        "tabasFN.txt",
        "velocityHistory.out",
        "yerbaNSvelocity.out",
    ]
    assert (tmp_path / "GM" / "present.at2").read_text(encoding="ascii") == "real\n"
    assert "NPTS=" in (tmp_path / "GM" / "H-e12140.dt2").read_text(encoding="ascii")
    values = (tmp_path / "Ex" / "tabasFN.txt").read_text(encoding="ascii").split()
    assert len(values) == 3000 and all(float(v) == float(v) for v in values)
    velocity = [
        float(line)
        for line in (tmp_path / "Ex" / "yerbaNSvelocity.out").read_text().splitlines()
    ]
    assert len(velocity) == 7990 and velocity[0] == 0
    assert max(map(abs, velocity)) > 0
    assert abs(velocity[-1]) < 1e-6
    # Seeded: a second run writes the same bytes.
    first = (tmp_path / "Ex" / "BM68elc.acc").read_bytes()
    (tmp_path / "Ex" / "BM68elc.acc").unlink()
    ci_benchmark.write_missing_synthetic_records(lock_path)
    assert (tmp_path / "Ex" / "BM68elc.acc").read_bytes() == first


@pytest.mark.parametrize(
    ("candidate", "crash", "significant", "marker"),
    [
        ([100_000] * 5, False, False, "~ (+0.0%)"),
        ([90_000] * 5, False, True, "🟢"),
        ([130_000] * 5, False, True, "🔴"),
        ([80_000, 85_000, 130_000, 135_000, 140_000], False, False, "~ (+30.0%)"),
        ([], True, False, "❌ boom"),
    ],
)
def test_benchmark_markdown(candidate, crash, significant, marker):
    args = Namespace(
        title="### Benchmark",
        repeat=5,
        max_regression_pct=15,
        min_effect_pct=3,
        time_min_ms=50,
        no_regression_gate=False,
    )
    result = ci_benchmark.Result(
        entry={"name": "case", "timed": True, "covers": "test", "threads": 1},
        base=ci_benchmark.Side(times_us=[100_000] * 5),
        cand=ci_benchmark.Side(times_us=candidate),
        status="CAND-FAIL" if crash else "OK",
        detail="boom" if crash else "",
    )
    ci_benchmark._timing_stats(result, args.time_min_ms)
    result.regressed = ci_benchmark._is_regression(result, args)
    markdown = ci_benchmark._markdown([result], [], args)
    top, full = markdown.split("<details><summary>All timed cases</summary>")
    assert ("| `case` |" in top) == significant
    assert marker in full
    assert result.regressed == (marker == "🔴")
    if not significant:
        assert "🔴" not in markdown and "🟢" not in markdown
    if crash:
        assert "❌ failing" in top


def test_bootstrap_preserves_pairs():
    pairs = [(60_000, 66_000), (100_000, 110_000), (200_000, 220_000)]
    low, high = ci_benchmark._bootstrap_ci(pairs, ci_benchmark._paired_median_ratio)
    assert (low, high) == pytest.approx((1.1, 1.1))


def test_history_comparison_skips_regression_gate_but_fails_on_crash(
    tmp_path, monkeypatch
):
    suite = _suite(tmp_path)
    base = _fake_solver(tmp_path / "base", 100_000)
    cand = _fake_solver(tmp_path / "cand", 130_000)
    assert _compare(monkeypatch, suite, base, cand, "--no-regression-gate") == 0
    row = _results(suite)["timed_case"]
    assert row["significant"] and not row["regressed"]
    assert row["candidate_us"] == [130_000] * 2

    broken = _fake_solver(tmp_path / "broken", 100_000, fail=True)
    assert _compare(monkeypatch, suite, broken, broken, "--no-regression-gate") == 1


def _phases(analysis_us: int, iterations: int, solver: str = "SparseSYM") -> dict:
    return {
        "analysis_us": analysis_us,
        "total_case_us": analysis_us + 5_000,
        "output_write_us": 1_000,
        "global_nonlinear_iterations": iterations,
        "linear_solver": solver,
        "element_type_timing_us": {"forceBeamColumn2d": analysis_us // 2},
        "element_type_call_counts": {"forceBeamColumn2d": 10 * iterations},
    }


def test_phase_and_count_changes_reach_markdown_and_json(tmp_path, monkeypatch):
    suite = _suite(tmp_path)
    base = _fake_solver(tmp_path / "base", 100_000, phases=_phases(100_000, 40))
    cand = _fake_solver(
        tmp_path / "cand", 100_000, phases=_phases(80_000, 50, "UmfPack")
    )
    markdown_path = tmp_path / "out.md"
    assert (
        _compare(monkeypatch, suite, base, cand, "--markdown-out", str(markdown_path))
        == 0
    )
    markdown = markdown_path.read_text(encoding="utf-8")
    section = markdown.split("<summary>Phase, count and resource changes")[1]
    timed, short = section.split("`short_case`")
    assert "`timed_case`" in timed
    assert "| global_nonlinear_iterations | 40 | 50 | +10 (+25.0%) |" in timed
    assert "| analysis_us ms | 100 | 80.0 | -20.0% |" in timed
    assert "| element_type_timing_us.forceBeamColumn2d ms |" in timed
    # 1 ms is under the absolute floor.
    assert "output_write_us" not in section
    assert "| linear_solver | SparseSYM | UmfPack | changed |" in timed
    # An output-only case lists counts, not times.
    assert "global_nonlinear_iterations" in short
    assert "analysis_us" not in short

    row = _results(suite)["timed_case"]
    phases = row["phases"]
    assert phases["baseline"]["medians"]["analysis_us"] == 100_000
    assert phases["baseline"]["runs"] == 2
    assert phases["candidate"]["labels"] == {"linear_solver": "UmfPack"}
    material = {item["key"]: item for item in phases["material"]}
    assert material["global_nonlinear_iterations"]["delta"] == 10
    assert "output_write_us" not in material
    assert phases["label_changes"] == {"linear_solver": ["SparseSYM", "UmfPack"]}
    usage = row["resource_usage"]
    assert len(usage["baseline_runs"]) == 2
    assert usage["baseline"]["peak_rss_mib"] > 0
    assert set(usage["diff"]) >= {"peak_rss_mib", "minor_page_faults"}


def test_unchanged_phases_add_no_markdown_section(tmp_path, monkeypatch):
    suite = _suite(tmp_path)
    base = _fake_solver(tmp_path / "base", 100_000, phases=_phases(100_000, 40))
    cand = _fake_solver(tmp_path / "cand", 100_000, phases=_phases(100_000, 40))
    markdown_path = tmp_path / "out.md"
    _compare(monkeypatch, suite, base, cand, "--markdown-out", str(markdown_path))
    assert "Phase, count and resource" not in markdown_path.read_text(encoding="utf-8")


def test_missing_phase_file_is_tolerated(tmp_path, monkeypatch):
    suite = _suite(tmp_path)
    base = _fake_solver(tmp_path / "base", 100_000)
    cand = _fake_solver(tmp_path / "cand", 100_000, phases=_phases(100_000, 40))
    assert _compare(monkeypatch, suite, base, cand) == 0
    phases = _results(suite)["timed_case"]["phases"]
    assert phases["baseline"]["medians"] == {}
    assert phases["material"] == []


@pytest.mark.parametrize(
    ("legacy", "candidate_steps", "value", "expected_exit"),
    [(False, 5, 1.0, 0), (True, 5, 1.0, 0), (False, 4, 1.0, 1), (False, 5, 2.0, 1)],
)
def test_seeded_comparison(
    monkeypatch, tmp_path, legacy, candidate_steps, value, expected_exit
):
    from simulation import suites

    def solver(name, elapsed_ns, steps, recorder):
        path = _fake_solver(tmp_path / name, analysis_us=900, value=recorder)
        if elapsed_ns is not None:
            text = path.read_text()
            window = {
                "elapsed_ns": elapsed_ns,
                "warmup_steps": 2,
                "steps": steps,
                "iterations": 7,
            }
            path.write_text(
                text + "import os\n"
                "assert os.environ['STRUT_TRANSIENT_WARMUP_STEPS'] == '2'\n"
                f"(out / 'transient_window.json').write_text({json.dumps(window)!r})\n"
            )
        return path

    baseline = solver("base", None if legacy else 10_000, 5, 1.0)
    candidate = solver("cand", 20_000, candidate_steps, value)
    generated = []
    selections = []
    scenario = suites.Scenario(90, "rc-frame", warmup=2, steps=5)

    def select(suite, seed):
        selections.append((suite, seed))
        return [scenario]

    def generate(self):
        generated.append(self)
        return {"model": "once"}

    monkeypatch.setattr(suites, "select", select)
    monkeypatch.setattr(suites.Scenario, "generate", generate)
    monkeypatch.setattr(suites.Scenario, "coverage", lambda self, data: data)
    out = tmp_path / "artifact"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ci_benchmark.py",
            "seeded",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--seed",
            "42",
            "--repeat",
            "2",
            "--out-dir",
            str(out),
            *(["--legacy-baseline"] if legacy else []),
        ],
    )
    assert ci_benchmark.main() == expected_exit
    assert selections == [("pr", 42)]
    assert generated == [scenario]
    report = json.loads((out / "report.json").read_text())
    assert [row["threads"] for row in report["cases"]] == [1, 4]
    for row in report["cases"]:
        assert json.loads((out / row["input"]).read_text()) == {"model": "once"}
        if expected_exit:
            assert row["error"]
            assert "ratio" not in row
            continue
        assert row["candidate_median_ns_per_step"] == 4000
        assert row["candidate_median_iterations"] == 7
        assert len(row["candidate_windows"]) == 2
        assert row.get("ratio") == (None if legacy else 2.0)


@pytest.mark.parametrize(
    "contents",
    [
        None,
        "invalid JSON",
        "{}",
        '{"elapsed_ns": true, "warmup_steps": 0, "steps": 3, "iterations": 0}',
        '{"elapsed_ns": 0, "warmup_steps": 0, "steps": 3, "iterations": 0}',
    ],
)
def test_read_window_rejects_invalid_data(tmp_path, contents):
    if contents is not None:
        (tmp_path / "transient_window.json").write_text(contents)
    with pytest.raises(ValueError):
        ci_benchmark.read_window(tmp_path, warmup=0, steps=3)


def test_seeded_generation_failure_is_replayable(monkeypatch, tmp_path):
    from simulation import suites

    case = suites.Scenario(123, "tower")
    monkeypatch.setattr(suites, "select", lambda *_: [case])

    def fail(self):
        raise ValueError("bad section")

    monkeypatch.setattr(suites.Scenario, "generate", fail)
    binary = _fake_solver(tmp_path / "binary", 100)
    out = tmp_path / "artifact"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ci_benchmark.py",
            "seeded",
            "--baseline",
            str(binary),
            "--candidate",
            str(binary),
            "--seed",
            "123",
            "--out-dir",
            str(out),
        ],
    )
    assert ci_benchmark.main() == 1
    row = json.loads((out / "report.json").read_text())["cases"][0]
    assert "bad section" in row["error"]
    assert case.reproduce in (out / "report.md").read_text()


def test_seeded_aggregate_weights_domains_equally():
    domains = [
        {"domain": "rc-frame", "threads": 1, "cases": 6, "ratio": 0.5},
        {"domain": "shell", "threads": 1, "cases": 1, "ratio": 2.0},
        {"domain": "shell", "threads": 4, "cases": 1, "ratio": 0.75},
    ]
    assert ci_benchmark._domain_means(domains) == pytest.approx({1: 1.0, 4: 0.75})
