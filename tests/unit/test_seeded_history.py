import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from simulation import history, nightly
from simulation.investigate import locate, phases
from simulation.suites import select


def sample(ratio=1.25):
    return {
        "name": "rotating_mixed_12",
        "domain": "mixed",
        "coverage": {"materials": ["Concrete04"], "elements": ["forceBeamColumn2d"]},
        "threads": 1,
        "ratio": ratio,
        "ci": [ratio - 0.04, ratio + 0.04],
        "baseline_median_ns_per_step": 500_000,
        "steps": 40,
        "baseline_windows": [],
        "candidate_windows": [],
        "error": "",
        "reproduce": "run 12",
    }


def test_confirmation_and_dedup():
    row = sample()
    history.confirm(row, sample)
    assert row["confirmed"]
    report = {"candidate_sha": "abc", "baseline_sha": "123", "cases": [row, row]}
    body = nightly.issue(report, [], "url")
    assert body.count("<!-- signal") == 1
    issue = {"state": "closed", "body": body}
    assert nightly.issue(report, [issue], "url") is None
    report["candidate_sha"] = "def"
    row["name"] = "rotating_mixed_99"
    issue["state"] = "open"
    assert nightly.issue(report, [issue], "url") is None
    row["coverage"]["materials"] = ["Concrete02"]
    assert nightly.issue(report, [issue], "url")
    history.confirm(row, lambda: sample(1.02))
    assert not row["confirmed"]
    assert not history.large(sample(1.13))
    assert not history.large({**sample(), "ci": [1.01, 1.26]})
    assert not history.large({**sample(), "steps": 1})


def test_publish_retry_after_issue(monkeypatch):
    row = sample()
    history.confirm(row, sample)
    report = {"candidate_sha": "abc", "baseline_sha": "123", "cases": [row]}
    for key in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"):
        monkeypatch.setenv(key, "test")
    issues = []
    calls = []

    def api(path, payload=None):
        if path.startswith("issues?"):
            return [issues]
        if path == "issues":
            issues.append({"state": "open", **payload})
        else:
            calls.append(path)
            if len(calls) == 1:
                raise RuntimeError("branch advanced")
        return {}

    monkeypatch.setattr(nightly, "api", api)
    with pytest.raises(RuntimeError):
        nightly.publish(report)
    nightly.publish(report)
    assert len(issues) == 1
    assert calls == ["contents/seeded/abc.json"] * 2


def test_check_completed_head(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-b", "bench-data")
    git("remote", "add", "origin", str(tmp_path))
    (tmp_path / "seeded").mkdir()
    (tmp_path / "seeded/abcdef.json").write_text("{}")
    git("add", "seeded")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "-m",
        "result",
    )
    for head in ("abcdef", "fedcba"):
        out = tmp_path / head
        subprocess.run(
            [ROOT / ".github/scripts/benchmark/check_seeded.sh"],
            cwd=tmp_path,
            env=dict(os.environ, GITHUB_SHA=head, GITHUB_OUTPUT=str(out)),
            check=True,
        )
        assert out.read_text().strip() == (
            "skip=true" if head == "abcdef" else f"seed={int(head, 16)}"
        )


def test_replay_rejects_changed_bytes(tmp_path):
    file = tmp_path / "input.json"
    file.write_bytes(b"{}")
    case = {
        **sample(),
        "size": "medium",
        "seed": 12,
        "warmup_steps": 10,
        "input": "input.json",
        "sha256": hashlib.sha256(b"{}").hexdigest(),
    }
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"cases": [case]}))
    assert next(history.replay_rows(report))["args"] == ["--input", str(file)]
    file.write_bytes(b"{ }")
    with pytest.raises(ValueError, match="modified"):
        list(history.replay_rows(report))


def test_controls_hold_geometry_and_shaking_fixed():
    cases = select("controls", 0)
    assert len(cases) == 17
    frames = [case.generate() for case in cases if case.domain == "rc-frame"]
    assert len(frames) == 12
    for model in frames:
        assert model["nodes"] == frames[0]["nodes"]
        assert model["time_series"] == frames[0]["time_series"]
    assert (
        len(
            {
                (
                    m["materials"][0]["type"],
                    m["materials"][2]["type"],
                    m["elements"][0]["type"],
                )
                for m in frames
            }
        )
        == 12
    )


def test_bisect_and_ambiguous_midpoint():
    assert locate(list(range(64)), lambda i: sample(1.3 if i >= 25 else 1)) == (24, 25)
    with pytest.raises(ValueError, match="midpoint"):
        locate([0, 1, 2], lambda i: sample(1.3 if i == 2 else 1.15))
    with pytest.raises(ValueError, match="endpoint"):
        locate([0, 1], lambda i: sample(1.01))


def test_profile_uses_only_measured_steps():
    events = [
        {"frame": i, "type": t, "at": at}
        for i, t, at in [
            (0, "O", 0),
            (0, "C", 50),
            (0, "O", 60),
            (1, "O", 61),
            (1, "C", 66),
            (0, "C", 68),
        ]
    ]
    trace = {
        "shared": {"frames": [{"name": "transient_step"}, {"name": "assembly"}]},
        "profiles": [{"events": events}],
    }
    assert phases(trace, 1, 1) == {"transient_step": 3, "assembly": 5}
    with pytest.raises(ValueError):
        phases(trace, 1, 2)
