#!/usr/bin/env python3
"""Generate, replay and compare seeded structural earthquake scenarios."""

import argparse
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from simulation.controls import CONTROLS, ELEMENTS
from simulation.domains import SIZES
from simulation.runner import run
from simulation.suites import DOMAINS, SUITES, select, single


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", type=int)
    source.add_argument("--input", type=Path)
    parser.add_argument("--control", choices=CONTROLS)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--bisect", action="store_true")
    parser.add_argument("--good")
    parser.add_argument("--bad")
    parser.add_argument(
        "--count", type=int, default=1, help="Consecutive individual seeds"
    )
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--domain", choices=DOMAINS)
    parser.add_argument("--size", choices=SIZES)
    parser.add_argument("--steps", type=int, help="Measured transient steps")
    parser.add_argument("--warmup", type=int, help="Unmeasured transient steps")
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare", choices=("opensees", "threads"))
    modes.add_argument("--generate-only", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("benchmark/.tmp/simulation")
    )
    args = parser.parse_args()
    if (
        args.count < 1
        or args.threads < 1
        or (args.steps is not None and args.steps < 1)
        or (args.warmup or 0) < 0
    ):
        parser.error(
            "positive count, threads and steps and nonnegative warmup required"
        )
    if args.suite and (args.count != 1 or args.domain or args.boundary):
        parser.error("choose a suite or individual seeds")
    if args.boundary and args.domain not in (
        "rc-frame",
        "steel-frame",
        "mixed",
        "elastic-frame",
    ):
        parser.error(
            "--boundary requires --domain rc-frame, steel-frame, mixed or elastic-frame"
        )
    if args.control:
        domain = args.control if args.control in ELEMENTS else "rc-frame"
        if args.suite or args.boundary or args.domain not in (None, domain):
            parser.error("control conflicts with suite, boundary or domain")
        args.domain = domain
    investigate_mode = any(
        (
            args.input,
            args.baseline,
            args.candidate,
            args.bisect,
            args.profile,
            args.good,
            args.bad,
        )
    )
    if investigate_mode:
        if args.suite or args.count != 1 or args.compare or args.generate_only:
            parser.error("investigate one scenario at a time")
        if args.input and (
            args.domain or args.size or args.steps or args.boundary or args.control
        ):
            parser.error("frozen input fixes the model and duration")
        if args.bisect:
            if (
                not (args.good and args.bad)
                or args.baseline
                or args.candidate
                or args.profile
            ):
                parser.error("use --bisect --good SHA --bad SHA")
        elif not (args.baseline and args.candidate) or args.good or args.bad:
            parser.error("provide --baseline and --candidate binaries")
    cases = (
        select(args.suite, args.seed)
        if args.suite
        else []
        if args.input
        else [single(n, args.domain) for n in range(args.seed, args.seed + args.count)]
    )
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k in ("steps", "warmup", "size") and v is not None
    }
    if args.boundary:
        overrides["group"] = "boundary"
    if args.control:
        overrides.update(group="control", control=args.control)
    if investigate_mode:
        from simulation.investigate import investigate

        try:
            investigate(args, replace(cases[0], **overrides) if cases else None)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            parser.exit(1, f"{exc}\n")
        return 0
    failed = 0
    for case in cases:
        try:
            run(
                replace(case, **overrides),
                args.output,
                args.threads,
                args.compare,
                args.generate_only,
            )
        except (ValueError, OSError, subprocess.SubprocessError, SystemExit) as exc:
            print(f"FAILED {case.name} {exc}", file=sys.stderr)
            failed += 1
    print(f"{len(cases)} scenarios, {failed} failed")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
