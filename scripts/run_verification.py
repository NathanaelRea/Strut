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

from verification import catalogue
from verification.audit import MASS, audit_case, audit_mass
from verification.coverage import coverage_markdown, inventory_gaps, property_matrix
from verification.properties import Experiment
from verification.runner import MODULES, ProbeError, Runner, sha256
from verification.search import audit_sample, generate
from verification.suites import FIXED, SUITES, audit_experiment, experiments
from verification.summary import markdown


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
        elif isinstance(case, Experiment):
            claims = audit_experiment(case, runner)
        elif case.name.startswith("sample-"):
            claims = audit_sample(case, runner)
        else:
            claims = audit_case(case, runner)
    except (
        ProbeError,
        OSError,
        ValueError,
        ArithmeticError,
        metadata.PackageNotFoundError,
    ) as exc:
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
            index = max(
                range(len(check["actual"])),
                key=lambda i: abs(check["actual"][i] - check["expected"][i]),
            )
            print(
                f"  {label}[{index}] observed {check['actual'][index]:.9g} versus {check['expected'][index]:.9g}"
            )
    if "reduced" in claims.get("trial_replacement", {}):
        description = record["case"]
        history = description if "prefix" in description else description["parameters"]
        original = len(history["prefix"]) // 2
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
        "schema": 2,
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
        choices=list(FIXED),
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
    parser.add_argument(
        "--suite",
        choices=list(SUITES),
        action="append",
        help="Select a suite. Repeat to combine suites.",
    )
    parser.add_argument(
        "--random",
        type=int,
        default=0,
        metavar="N",
        help="Generate N random experiments per selected mechanics suite.",
    )
    parser.add_argument(
        "--with-fixed",
        action="store_true",
        help="Also include fixed cases when drawing generated samples.",
    )
    parser.add_argument(
        "--catalogue",
        action="store_true",
        help="Generate trial histories for eligible fixture-backed materials. Requires --inventory.",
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
        for suite in args.suite or SUITES:
            for case in SUITES[suite]:
                info = input_record(case)
                print(
                    f"{suite:12} {info['name']:40} {info['kind']:18} {info['family']}"
                )
        return 0
    if args.samples < 0 or args.random < 0:
        parser.error("Sample counts must be nonnegative")
    if args.random and args.suite and set(args.suite) == {"pilot"}:
        parser.error("Use --samples for the pilot history generator")
    if args.catalogue and not args.inventory:
        parser.error("--catalogue requires --inventory")
    inventory = None
    if args.inventory:
        try:
            inventory = json.loads(args.inventory.read_text())
            inventory_gaps(inventory, [])
            if args.catalogue and "uniaxialMaterial" not in inventory:
                raise ValueError("Missing uniaxialMaterial inventory")
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            parser.error(f"Invalid inventory: {exc}")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "build/verification" / stamp
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Evidence directory must be empty: {output}")
    generated = args.samples or args.random or args.catalogue
    suites = args.suite or (
        [] if args.case and not (args.random or args.with_fixed) else list(SUITES)
    )
    cases = list(
        experiments(
            suites,
            args.case or [],
            args.seed,
            args.random,
            include_fixed=args.with_fixed
            or not generated
            or bool(args.suite and not args.random),
        )
    )
    cases.extend(generate(args.seed, args.samples))
    if args.catalogue:
        selected = list(catalogue.generate(args.seed, inventory))
        if not selected:
            parser.error("Inventory has no eligible material seeds")
        cases.extend(selected)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        **provenance(),
        "seed": args.seed,
        "samples": args.samples,
        "random_per_suite": args.random,
        "catalogue": args.catalogue,
        "engines": {},
    }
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
            "property_matrix": property_matrix(rows, inventory),
        }
        if inventory is not None:
            result["coverage"] = inventory_gaps(inventory, rows)
        report["engines"][engine] = result
    report["totals"] = dict(totals)
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "coverage.md").write_text(
        coverage_markdown(report["engines"]), encoding="utf-8"
    )
    (output / "summary.md").write_text(markdown(report), encoding="utf-8")
    print("  ".join(f"{key}={value}" for key, value in sorted(totals.items())))
    print(f"Evidence in {path}")
    if totals["execution_error"]:
        return 2
    return int(args.strict and totals["contradicted"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
