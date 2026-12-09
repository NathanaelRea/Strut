from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ab_compare


def _fake_solver(path: Path, analysis_us: int, iterations: int) -> Path:
    phases = {
        "analysis_us": analysis_us,
        "total_case_us": analysis_us,
        "global_nonlinear_iterations": iterations,
    }
    body = (
        "import sys\n"
        "from pathlib import Path\n"
        "out = Path(sys.argv[sys.argv.index('--output') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'disp.out').write_text('0.0 1.0\\n')\n"
        f"(out / 'analysis_time_us.txt').write_text('{analysis_us}\\n')\n"
        f"(out / 'phase_times_us.json').write_text({json.dumps(phases)!r})\n"
    )
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _main(monkeypatch, tmp_path, *extra: str) -> tuple[int, list]:
    base = _fake_solver(tmp_path / "base", 100_000, 40)
    cand = _fake_solver(tmp_path / "cand", 50_000, 45)
    case = tmp_path / "case.json"
    case.write_text("{}", encoding="utf-8")
    out = tmp_path / "results.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ab_compare.py",
            "--baseline",
            str(base),
            "--candidate",
            str(cand),
            "--no-validation-cases",
            "--extra-json",
            str(case),
            "--repeat",
            "2",
            "--json-out",
            str(out),
            *extra,
        ],
    )
    code = ab_compare.main()
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_count_changes_print_by_default_and_times_with_phases(
    tmp_path, monkeypatch, capsys
):
    code, results = _main(monkeypatch, tmp_path)
    assert code == 0
    printed = capsys.readouterr().out
    assert "Count changes (baseline, candidate):" in printed
    assert "global_nonlinear_iterations" in printed
    assert "analysis_us ms" not in printed

    (entry,) = results
    changes = entry["phase_changes"]
    material = {row["key"]: row for row in changes["material"]}
    assert material["global_nonlinear_iterations"]["delta"] == 5
    assert material["analysis_us"]["delta_pct"] == -50.0
    assert entry["baseline"]["phases"]["runs"] == 2
    assert entry["candidate"]["resource_usage"]["peak_rss_mib"] > 0
    assert changes["resource_usage"]["peak_rss_mib"]["baseline"] > 0

    _main(monkeypatch, tmp_path, "--phases")
    printed = capsys.readouterr().out
    assert "Phase, count and resource changes" in printed
    assert "analysis_us ms" in printed
    assert "-50.0%" in printed
