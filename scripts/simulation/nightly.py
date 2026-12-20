"""Publish a compact nightly history and at most one issue for newly confirmed regressions."""

import base64
import hashlib
import json
import os
import subprocess
from pathlib import Path


def signature(row):
    # Rotating seeds change every night. Group by recipe, material and element families.
    coverage = row["coverage"]
    family = (
        row["name"]
        if row["name"].startswith(("control_", "reference_"))
        else row["name"].split("_")[0]
    )
    key = [
        family,
        row["domain"],
        row["threads"],
        coverage["materials"],
        coverage["elements"],
    ]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]


def issue(report, issues, url):
    sha = report["candidate_sha"]
    marker = f"<!-- seeded-regression {sha} -->"
    if any(marker in (issue["body"] or "") for issue in issues):
        return None
    existing = "\n".join(i["body"] or "" for i in issues if i["state"] == "open")
    lines = []
    seen = set()
    for row in report["cases"]:
        if not row.get("confirmed"):
            continue
        key = signature(row)
        if key in seen or f"<!-- signal {key} -->" in existing:
            continue
        seen.add(key)
        lines.extend(
            [
                f"<!-- signal {key} -->",
                f"- `{row['name']}` at {row['threads']} threads slowed by {row['ratio'] - 1:.1%}, confirmed at {row['confirmation']['ratio'] - 1:.1%}.",
                f"  `{row['reproduce']}`",
            ]
        )
    if not lines:
        return None
    return "\n".join(
        [
            marker,
            f"[Nightly comparison]({url}) of `{sha}` with anchor `{report['baseline_sha']}`.",
            "Both batches measured at least 15% slowdown with a lower confidence bound above 10%. This comparison does not identify the introducing commit.",
            "",
            *lines,
            "",
            "Download the seeded-history artifact and replay the affected input with the bisect tool documented in benchmark/README.md.",
        ]
    )


def api(path, payload=None):
    command = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    if payload is None:
        command.extend(["--paginate", "--slurp"])
    else:
        command.extend(
            [
                "--method",
                "PUT" if path.startswith("contents/") else "POST",
                "--input",
                "-",
            ]
        )
    result = subprocess.run(
        command,
        input=json.dumps(payload) if payload else None,
        text=True,
        check=True,
        capture_output=True,
    )
    return json.loads(result.stdout)


def publish(report):
    sha = report["candidate_sha"]
    url = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    if any(r.get("confirmed") for r in report["cases"]):
        issues = [
            i
            for page in api(
                "issues?state=all&creator=github-actions%5Bbot%5D&per_page=100"
            )
            for i in page
            if "pull_request" not in i
        ]
        body = issue(report, issues, url)
        if body:
            api(
                "issues",
                {
                    "title": f"Investigate confirmed earthquake slowdowns at {sha[:12]}",
                    "body": body,
                },
            )
    # Write last. A failed publication remains retryable, even if the issue already exists.
    fields = [
        "name",
        "domain",
        "threads",
        "seed",
        "sha256",
        "coverage",
        "baseline_median_ns_per_step",
        "candidate_median_ns_per_step",
        "ratio",
        "ci",
        "confirmed",
        "error",
    ]
    record = {
        **report,
        "url": url,
        "cases": [{k: r.get(k) for k in fields} for r in report["cases"]],
    }
    api(
        f"contents/seeded/{sha}.json",
        {
            "branch": "bench-data",
            "message": f"Record seeded comparisons for {sha[:12]}",
            "content": base64.b64encode(json.dumps(record).encode()).decode(),
        },
    )


if __name__ == "__main__":
    publish(json.loads(Path("seeded-history/report.json").read_text()))
