#!/usr/bin/env python3
"""Check mathematical claims independently for each engine. See docs/verification.md."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT)]

from verification.audit import CASES, MASS, audit_case, audit_mass
from verification.runner import MODULES, ProbeError, Runner, sha256
from verification.search import audit_sample, generate
from verification.summary import markdown


def inventory_gaps(inventory, records):
    """Only credit the primary family actually probed, never constituent objects."""
    observed = {
        (r["case"]["kind"], r["case"]["family"])
        for r in records
        if "execution" not in r["claims"]
    }
    gaps = {}
    for kind, groups in inventory.items():
        eligible = [row["names"] for row in groups if "excluded_reason" not in row]
        missing = [
            names for names in eligible if not any((kind, n) in observed for n in names)
        ]
        gaps[kind] = {
            "eligible": len(eligible),
            "probed": len(eligible) - len(missing),
            "unprobed": missing,
        }
    return gaps


def input_record(case):
    if case is None:
        return {
            "name": MASS,
            "family": "TriSurfaceLoad",
            "kind": "element",
            "densities": [0, 3],
            "issue": "trisurfaceload-evaluates-its-mass-before-initializing-the-area-vector",
        }
    return asdict(case)


def run_one(runner, case):
    description = input_record(case)
    runner.observations = []
    try:
        if case is None:
            claims = audit_mass(runner)
        elif case.name.startswith("sample-"):
            claims = audit_sample(case, runner)
        else:
            claims = audit_case(case, runner)
    except (ProbeError, OSError, ValueError, metadata.PackageNotFoundError) as exc:
        claims = {"execution": {"verdict": "execution_error", "reason": str(exc)}}
    canonical = json.dumps(description, sort_keys=True, allow_nan=False).encode()
    return {
        "case": description,
        "case_sha256": hashlib.sha256(canonical).hexdigest(),
        "claims": claims,
        "observations": runner.observations,
    }


def report_case(engine, record):
    name = record["case"]["name"]
    claims = record["claims"]
    summary = "  ".join(f"{k}={v['verdict']}" for k, v in claims.items())
    print(f"{engine:9} {name:21} {summary}", flush=True)
    if "execution" in claims:
        print(f"  {claims['execution']['reason']}", file=sys.stderr)
    for label, check in claims.items():
        if check["verdict"] == "contradicted" and "actual" in check:
            print(f"  {label} observed {check['actual']} versus {check['expected']}")
    if "reduced" in claims.get("trial_replacement", {}):
        original = len(record["case"]["prefix"]) // 2
        reduced = len(claims["trial_replacement"]["reduced"]["case"]["prefix"]) // 2
        print(f"  Reproduced with {reduced} of {original} trial/commit pairs")


def provenance():
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    files = [
        Path(__file__).resolve(),
        *sorted((ROOT / "tests/verification").glob("*.py")),
    ]
    return {
        "schema": 1,
        "strut_revision": head,
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": metadata.version("numpy"),
        "sources": {str(p.relative_to(ROOT)): sha256(p) for p in files},
        "environment": {
            k: os.environ[k]
            for k in ("STRUT_LAPACK_LIBRARY", "STRUT_MOJO_ASSERT")
            if k in os.environ
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=[*MODULES, "both"], default="both")
    parser.add_argument(
        "--case",
        choices=[*CASES, MASS],
        action="append",
        help="Repeat for multiple fixed cases. Defaults to all unless sampling.",
    )
    parser.add_argument(
        "--list", action="store_true", help="List fixed cases and exit."
    )
    parser.add_argument("--output", type=Path, help="New or empty evidence directory.")
    parser.add_argument(
        "--inventory", type=Path, help="Include gaps against command_coverage.py JSON."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--samples", type=int, default=0, help="Number of generated uniaxial histories."
    )
    parser.add_argument(
        "--strict", action="store_true", help="Exit 1 on any contradiction."
    )
    args = parser.parse_args(argv)
    if args.list:
        for case in [*CASES.values(), None]:
            info = input_record(case)
            print(f"{info['name']:21} {info['kind']:18} {info['family']}")
        return 0
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    inventory = None
    if args.inventory:
        try:
            inventory = json.loads(args.inventory.read_text())
            inventory_gaps(inventory, [])
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            parser.error(f"Invalid inventory: {exc}")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "build/verification" / stamp
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Evidence directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    names = args.case or ([] if args.samples else [*CASES, MASS])
    cases = [CASES.get(n) for n in dict.fromkeys(names)]
    cases.extend(generate(args.seed, args.samples))
    report = {**provenance(), "seed": args.seed, "samples": args.samples, "engines": {}}
    if args.inventory:
        report["inventory_sha256"] = sha256(args.inventory)
    engines = list(MODULES) if args.engine == "both" else [args.engine]
    totals = Counter()
    for engine in engines:
        runner = Runner(engine, output)
        rows = []
        for case in cases:
            record = run_one(runner, case)
            report_case(engine, record)
            rows.append(record)
            totals.update(c["verdict"] for c in record["claims"].values())
        result = {
            "binaries": runner.binaries,
            "environment": runner.environment,
            "cases": rows,
        }
        if inventory is not None:
            result["coverage"] = inventory_gaps(inventory, rows)
        report["engines"][engine] = result
    report["totals"] = dict(totals)
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "summary.md").write_text(markdown(report), encoding="utf-8")
    print("  ".join(f"{key}={value}" for key, value in sorted(totals.items())))
    print(f"Evidence in {path}")
    if totals["execution_error"]:
        return 2
    return int(args.strict and totals["contradicted"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
