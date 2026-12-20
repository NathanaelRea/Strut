#!/usr/bin/env python3
"""Benchmark a pull request against main on the same machine.

Timings from different GitHub runners differ by tens of percent, so stored
numbers cannot serve as a baseline. This runs both solver builds on one
machine instead, alternating them run by run, and compares their medians.

`prepare` writes the suite: generated models sized to take about 0.1-2 s each
and chosen to cover the element, section, transformation, constraint, solver
and analysis paths, plus the validation cases. Runners download no reference
data, so `prepare --synthetic-records` writes a seeded synthetic stand-in for
every pinned ground-motion record that is missing. `compare` times the timed
cases on both binaries, checks that every case's outputs match, and writes a
markdown table.

`compare` fails when the candidate crashes on a case the baseline runs, or when
a timed case is slower than `--max-regression-pct` both times it is measured. A
flagged case is measured again with twice the repeats first, so one noisy batch
does not fail the build. Output differences are reported but fail only with
`--fail-on-diff`, because fixes change results on purpose; parity against
OpenSees is checked by the test suite.

Examples:
  uv run scripts/ci_benchmark.py prepare
  uv run scripts/ci_benchmark.py compare --baseline build/baseline/strut --candidate build/strut/strut
  uv run scripts/ci_benchmark.py compare --baseline A --candidate B --only megatall_slice_sparse_t4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ab_compare
import bench_metrics
import benchmark_policy
from simulation.seed import VERSION as SIMULATION_VERSION
from simulation.timing import check_recorders, expected_recorders, read_window

# Staged Tcl bundles must sit inside the repo, so the suite lives there.
DEFAULT_SUITE_DIR = REPO_ROOT / ".tmp" / "ci_benchmark" / "suite"
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class SyntheticCase:
    name: str
    covers: str
    args: tuple[str, ...]
    threads: int = 1


@dataclass(frozen=True)
class MegatallSliceCase:
    name: str
    covers: str
    z_min: float
    z_max: float
    transient_steps: int
    system: str
    threads: int = 1
    # Several cases can time one input at different thread counts.
    input_name: str = ""


@dataclass(frozen=True)
class ValidationCase:
    name: str
    covers: str
    threads: int = 1


SYNTHETIC_CASES = (
    SyntheticCase(
        "rc2d_force_fiber",
        "forceBeamColumn2d fiber, Linear, gravity + Newmark, Newton, BandGeneral",
        ("rc_frame2d", "--bays", "4", "--stories", "8", "--steps", "150"),
    ),
    SyntheticCase(
        "rc2d_force_corotational",
        "forceBeamColumn2d fiber, Corotational",
        (
            "rc_frame2d",
            "--bays",
            "4",
            "--stories",
            "8",
            "--steps",
            "100",
            "--geom-transf",
            "Corotational",
        ),
    ),
    SyntheticCase(
        "rc2d_disp_pdelta_modnewton",
        "dispBeamColumn2d fiber, PDelta, nodal gravity, ModifiedNewton",
        (
            "rc_frame2d",
            "--bays",
            "4",
            "--stories",
            "8",
            "--steps",
            "150",
            "--element",
            "dispBeamColumn2d",
            "--gravity",
            "nodal",
            "--geom-transf",
            "PDelta",
            "--algorithm",
            "ModifiedNewton",
        ),
    ),
    SyntheticCase(
        "rc3d_force_diaphragm",
        "forceBeamColumn3d biaxial fiber, rigidDiaphragm, Transformation",
        (
            "rc_frame3d",
            "--bays",
            "2",
            "--bays-z",
            "2",
            "--stories",
            "4",
            "--steps",
            "50",
            "--rigid-diaphragm",
        ),
    ),
    SyntheticCase(
        "rc3d_disp_fiber",
        "dispBeamColumn3d biaxial fiber, nodal gravity",
        (
            "rc_frame3d",
            "--bays",
            "2",
            "--bays-z",
            "2",
            "--stories",
            "4",
            "--steps",
            "50",
            "--element",
            "dispBeamColumn3d",
            "--gravity",
            "nodal",
        ),
    ),
    SyntheticCase(
        "elastic2d_transient_linear_band",
        "elasticBeamColumn2d, transient_linear, BandGeneral (assembly + banded solve)",
        ("elastic_frame2d", "--bays", "30", "--stories", "30", "--steps", "500"),
    ),
    SyntheticCase(
        "elastic2d_transient_nonlinear_sparse",
        "elasticBeamColumn2d, transient_nonlinear driver, SparseSYM",
        (
            "elastic_frame2d",
            "--bays",
            "40",
            "--stories",
            "40",
            "--steps",
            "200",
            "--nonlinear-driver",
            "--system",
            "SparseSYM",
        ),
    ),
    SyntheticCase(
        "shell_wall_sparse",
        "shell (ElasticMembranePlate), transient_linear, SparseSYM",
        (
            "shell_wall",
            "--bays",
            "40",
            "--stories",
            "40",
            "--steps",
            "100",
            "--system",
            "SparseSYM",
        ),
    ),
)

MEGATALL_CASES = (
    MegatallSliceCase(
        "megatall_slice_umfpack",
        "mega-tall stories: dispBeamColumn3d, LayeredShell ConcreteS, truss, "
        "rigidDiaphragm; static + transient nonlinear, UmfPack",
        z_min=0.0,
        z_max=12.0,
        transient_steps=20,
        system="UmfPack",
    ),
    MegatallSliceCase(
        "megatall_slice_sparse_t1",
        "mega-tall stories, SparseSYM, 1 thread",
        z_min=0.0,
        z_max=30.0,
        transient_steps=10,
        system="SparseSYM",
        input_name="megatall_slice_sparse",
    ),
    MegatallSliceCase(
        "megatall_slice_sparse_t4",
        "mega-tall stories, SparseSYM, 4 threads (threaded assembly + factorization)",
        z_min=0.0,
        z_max=30.0,
        transient_steps=10,
        system="SparseSYM",
        threads=4,
        input_name="megatall_slice_sparse",
    ),
)

TIMED_VALIDATION_CASES = (
    ValidationCase(
        "opensees_example_ex5_frame2d_analyze_dynamic_sine_uniform",
        "OpenSees Ex5 RC/W fiber frame, sine transient",
    ),
    ValidationCase(
        "opensees_example_ex6_genericframe2d_analyze_dynamic_eq_multiplesupport",
        "OpenSees Ex6 frame, multiple-support excitation",
    ),
)


FIXTURES_ROOT = REPO_ROOT / "tests" / "fixtures" / "opensees"
LOCK_PATH = FIXTURES_ROOT / "reference-data.lock.json"
# Ground-motion records among the pinned files. `.tcl` files are mostly models,
# so only the named value files count.
RECORD_SUFFIXES = {".at2", ".dt2", ".acc", ".txt", ".th"}
RECORD_TCL_NAMES = {"A10000.tcl"}
RECORD_VELOCITY_NAMES = {"velocityHistory.out", "yerbaNSvelocity.out"}


def _missing_records(lock_path: Path = LOCK_PATH) -> list[Path]:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    paths = []
    for entry in lock.get("files", []):
        rel = Path(entry["path"])
        if (
            rel.suffix.lower() in RECORD_SUFFIXES
            or rel.name in RECORD_TCL_NAMES | RECORD_VELOCITY_NAMES
        ):
            path = lock_path.parent / rel
            if not path.exists():
                paths.append(path)
    return paths


def _write_synthetic_record(path: Path) -> None:
    """A seeded synthetic record in the layout the scripts read from `path`.

    The length is only roughly the real record's: both binaries run the same
    input, so a benchmark needs a valid record, not the recorded motion.
    """
    import synthetic_ground_motion as sgm

    suffix = path.suffix.lower()
    seed = zlib.crc32(path.name.encode("utf-8"))
    if path.name in RECORD_VELOCITY_NAMES:
        params = sgm.MotionParams(seed=seed, dt=0.005, npts=7990)
        acceleration = sgm.generate_acceleration(params)
        velocity, _ = sgm.integrate(acceleration, params.dt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(f"{value * (sgm.G_CM_PER_S2 / 100):.7e}\n" for value in velocity),
            encoding="ascii",
        )
        return
    if suffix in {".txt", ".th"}:
        # One value per line, no header (tabasFN.txt, TakY.th, NR228.txt).
        params = sgm.MotionParams(seed=seed, dt=0.01, npts=3000)
        acc = sgm.generate_acceleration(params)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{value:.6f}\n" for value in acc), encoding="ascii")
        return
    dt = 0.005 if suffix in {".at2", ".dt2"} else 0.01
    sgm.write_motion(path, sgm.MotionParams(seed=seed, dt=dt, npts=4000), fmt=None)


def write_missing_synthetic_records(lock_path: Path = LOCK_PATH) -> list[Path]:
    written = _missing_records(lock_path)
    for path in written:
        _write_synthetic_record(path)
    return written


# ---------------------------------------------------------------- prepare


def _write_case(suite_dir: Path, name: str, data: dict) -> Path:
    path = suite_dir / name / "input.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _prepare_synthetic(case: SyntheticCase, suite_dir: Path) -> Path:
    path = suite_dir / case.name / "input.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "gen_synthetic_case.py"),
            *case.args,
            "--name",
            case.name,
            "--output",
            str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return path


def _megatall_source() -> dict:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "strut_setup_reference_data", SCRIPT_DIR / "setup_reference_data.py"
    )
    assert spec is not None and spec.loader is not None
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    # The mega-tall model is generated from tables in the repo, never downloaded.
    setup.megatall_bundle().ensure_bundle()
    import megatall_slice

    return megatall_slice.load_source(None)


def _prepare_megatall(
    case: MegatallSliceCase, suite_dir: Path, source: dict, written: dict[str, Path]
) -> Path:
    input_name = case.input_name or case.name
    if input_name in written:
        return written[input_name]
    import megatall_slice

    data = megatall_slice.build_slice(
        source,
        case.z_min,
        case.z_max,
        types=None,
        keep_diaphragms=True,
        lateral=0.05,
        load_scale=1.0,
        steps=4,
        name=input_name,
        record_every=50,
        transient_steps=case.transient_steps,
    )
    stages = data["analysis"].get("stages") or [{"analysis": data["analysis"]}]
    for stage in stages:
        stage["analysis"]["system"] = case.system
    path = _write_case(suite_dir, input_name, data)
    written[input_name] = path
    return path


def _validation_names() -> list[str]:
    names = []
    for path in ab_compare._validation_case_paths(include_disabled=False):
        data = json.loads(path.read_text(encoding="utf-8"))
        # The full mega-tall model needs far more time and memory than a runner has.
        if data.get("benchmark_size") == "large":
            continue
        names.append(path.parent.name)
    # Timed cases stay in the suite when strict parity disables them: timing
    # needs both engines to run the script, not to agree on every digit.
    names.extend(case.name for case in TIMED_VALIDATION_CASES if case.name not in names)
    return names


def cmd_prepare(args: argparse.Namespace) -> int:
    suite_dir: Path = args.suite.resolve()
    if suite_dir.exists():
        shutil.rmtree(suite_dir)
    suite_dir.mkdir(parents=True)
    entries = []
    if args.synthetic_records:
        for path in write_missing_synthetic_records():
            print(f"  synthetic record  {path.relative_to(FIXTURES_ROOT)}")

    for case in SYNTHETIC_CASES:
        path = _prepare_synthetic(case, suite_dir)
        entries.append(_entry(case.name, path, case.covers, case.threads, True))
        print(f"  synthetic   {case.name}")

    source = _megatall_source()
    written: dict[str, Path] = {}
    for case in MEGATALL_CASES:
        path = _prepare_megatall(case, suite_dir, source, written)
        entries.append(_entry(case.name, path, case.covers, case.threads, True))
        print(f"  megatall    {case.name}")

    timed = {case.name: case for case in TIMED_VALIDATION_CASES}
    skipped = []
    validation_dir = suite_dir / "_validation"
    names = _validation_names()
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(
            pool.map(
                lambda name: ab_compare._try_resolve_input(
                    ab_compare._resolve_named_case(name), validation_dir
                ),
                names,
            )
        )
    for name, outcome in zip(names, outcomes):
        if isinstance(outcome, str):
            reason = outcome
            # Name the missing file, not the scratch path it was looked up in.
            reason = re.sub(r'"[^"]*/([^"/]+)"', r'"\1"', reason).split(" at /")[0]
            skipped.append({"name": name, "reason": reason})
            continue
        _, input_args = outcome
        if input_args[0] == "--interactive-tcl":
            # Live sessions write no analysis timing to compare.
            skipped.append({"name": name, "reason": "interactive Tcl session"})
            continue
        spec = timed.get(name)
        entries.append(
            _entry(
                name,
                input_args,
                spec.covers if spec else "",
                spec.threads if spec else 1,
                spec is not None,
            )
        )
    missing = sorted(set(timed) - {entry["name"] for entry in entries})
    if missing:
        raise SystemExit(f"timed validation cases did not resolve: {missing}")
    print(f"  validation  {len(entries) - len(SYNTHETIC_CASES) - len(MEGATALL_CASES)}")

    manifest = {"cases": entries, "skipped": skipped}
    (suite_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {suite_dir / MANIFEST_NAME}")
    return 0


def _entry(
    name: str, source: Path | list[str], covers: str, threads: int, timed: bool
) -> dict:
    """`source` is a case JSON path or the solver's input arguments.

    Tcl cases run natively on both binaries; a baseline built before the native
    Tcl front end fails them, which compare reports as new in the PR.
    """
    args = source if isinstance(source, list) else ["--input", str(source)]
    return {
        "name": name,
        "args": args,
        "covers": covers,
        "threads": threads,
        "timed": timed,
    }


# ---------------------------------------------------------------- compare


@dataclass
class Side:
    times_us: list[int] = field(default_factory=list)
    instructions: list[int] = field(default_factory=list)
    # One `phase_times_us.json` and one rusage per timed run.
    phases: list[dict] = field(default_factory=list)
    usage: list[dict] = field(default_factory=list)
    error: str = ""

    @property
    def median_us(self) -> float | None:
        return statistics.median(self.times_us) if self.times_us else None

    def clear(self) -> None:
        self.times_us.clear()
        self.instructions.clear()
        self.phases.clear()
        self.usage.clear()


@dataclass
class Run:
    elapsed_us: int | None = None
    error: str = ""
    instructions: int | None = None
    phases: dict | None = None
    usage: dict | None = None


@dataclass
class Result:
    entry: dict
    base: Side = field(default_factory=Side)
    cand: Side = field(default_factory=Side)
    status: str = "OK"
    detail: str = ""
    max_rel_diff: float | None = None
    regressed: bool = False

    @property
    def ratio(self) -> float | None:
        if not self.entry["timed"] or self.status not in ("OK", "DIFF"):
            return None
        base, cand = self.base.median_us, self.cand.median_us
        return cand / base if base and cand else None

    @property
    def delta_pct(self) -> float | None:
        return _pct(self.ratio) if self.ratio is not None else None

    @property
    def instructions_ratio(self) -> float | None:
        base, cand = self.base.instructions, self.cand.instructions
        if (
            self.ratio is None
            or len(base) != len(self.base.times_us)
            or len(cand) != len(self.cand.times_us)
        ):
            return None
        return statistics.median(cand) / statistics.median(base)

    ci: tuple[float, float] | None = None

    def significant(self, minimum: float) -> bool:
        return (
            self.ci is not None
            and not (self.ci[0] <= 1 <= self.ci[1])
            and abs(self.delta_pct) >= minimum
        )

    @property
    def both_ran(self) -> bool:
        return self.status in ("OK", "DIFF")

    def phase_summaries(
        self,
    ) -> tuple[bench_metrics.PhaseSummary, bench_metrics.PhaseSummary]:
        return (
            bench_metrics.aggregate_phases(self.base.phases),
            bench_metrics.aggregate_phases(self.cand.phases),
        )

    def phase_changes(self, min_pct: float) -> tuple[list, dict]:
        """Material phase and count changes, and changed labels.

        Times count only on timed cases: an output-only case runs once per
        binary, too few runs to tell a phase change from noise. A count is
        deterministic, so its change counts on every case.
        """
        if not self.both_ran:
            return [], {}
        base, cand = self.phase_summaries()
        rows = bench_metrics.diff_phases(base, cand)
        if self.ratio is None:
            rows = [row for row in rows if row.kind == "count"]
        picked = bench_metrics.material_phases(
            rows, bench_metrics.phase_total_us(base), min_pct
        )
        return picked, bench_metrics.label_changes(base, cand)

    def usage_diff(self) -> dict | None:
        if not self.both_ran:
            return None
        return bench_metrics.diff_usage(
            bench_metrics.aggregate_usage(self.base.usage),
            bench_metrics.aggregate_usage(self.cand.usage),
        )


def _pct(ratio: float) -> float:
    return (ratio - 1) * 100


def _bootstrap_ci(samples, estimator) -> tuple[float, float]:
    rng = random.Random(0)
    estimates = [
        estimator(rng.choices(samples, k=len(samples)))
        for _ in range(benchmark_policy.CI_BOOTSTRAP_RESAMPLES)
    ]
    quantiles = statistics.quantiles(
        estimates, n=benchmark_policy.CI_BOOTSTRAP_QUANTILES, method="inclusive"
    )
    return quantiles[0], quantiles[-1]


def _paired_median_ratio(pairs) -> float:
    base, candidate = zip(*pairs)
    return statistics.median(candidate) / statistics.median(base)


def _geomean(results: list[Result]) -> dict | None:
    ratios = [r.ratio for r in results if r.ratio is not None]
    if not ratios:
        return None
    low, high = _bootstrap_ci(ratios, statistics.geometric_mean)
    return {"ratio": statistics.geometric_mean(ratios), "ci_low": low, "ci_high": high}


def _perf_command() -> list[str]:
    return ["perf", "stat", "-x,", "-e", "instructions:u"]


def _instruction_count(output: str) -> int | None:
    for row in output.splitlines():
        fields = row.split(",")
        if len(fields) >= 3 and fields[2].strip() == "instructions:u":
            count = fields[0].strip()
            return (
                int(count)
                if count.isascii() and count.isdecimal() and int(count) > 0
                else None
            )
    return None


def _probe_perf() -> str:
    try:
        proc = subprocess.run(
            [*_perf_command(), "--", "true"],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
            env=dict(os.environ, LC_ALL="C"),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)
    if proc.returncode == 0 and _instruction_count(proc.stderr) is not None:
        return ""
    return (
        " ".join(proc.stderr.split())[:200]
        or f"perf exited with status {proc.returncode}"
    )


def _run_once(
    binary: Path, entry: dict, out_dir: Path, timeout: float, perf: bool
) -> Run:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    env = dict(os.environ, STRUT_THREADS=str(entry["threads"]))
    if "warmup_steps" in entry:
        env["STRUT_TRANSIENT_WARMUP_STEPS"] = str(entry["warmup_steps"])
    command = [str(binary), *entry["args"], "--output", str(out_dir)]
    counter = out_dir.with_suffix(".perf")
    if perf:
        # perf opens its output file before the solver creates the work directory.
        counter.parent.mkdir(parents=True, exist_ok=True)
        counter.unlink(missing_ok=True)
        env["LC_ALL"] = "C"
        command = [*_perf_command(), "-o", str(counter), "--", *command]
    # The rusage covers perf too when it wraps the solver; see bench_metrics.
    proc = bench_metrics.run_child(
        command, timeout=timeout, env=env, stderr=subprocess.STDOUT
    )
    if proc.timed_out:
        return Run(error=f"timeout after {timeout:.0f}s")
    instructions = (
        _instruction_count(counter.read_text()) if perf and counter.exists() else None
    )
    if proc.returncode != 0:
        if perf and instructions is None:
            return _run_once(binary, entry, out_dir, timeout, False)
        lines = [line for line in proc.stdout.splitlines() if "ABORT" in line]
        lines = lines or proc.stdout.strip().splitlines()[-1:]
        return Run(error=(lines[0] if lines else f"exit {proc.returncode}")[:160])
    timing = out_dir / "analysis_time_us.txt"
    if not timing.exists():
        return Run(error="solver wrote no analysis_time_us.txt")
    return Run(
        elapsed_us=int(timing.read_text().strip()),
        instructions=instructions,
        phases=bench_metrics.load_phase_times(out_dir),
        usage=proc.usage,
    )


def _measure(
    result: Result,
    baseline: Path,
    candidate: Path,
    work: Path,
    repeat: int,
    warmup: int,
    timeout: float,
    perf: bool,
) -> None:
    """Alternate the two binaries so drift on the machine hits both alike."""
    sides = (
        (baseline, result.base, work / "base"),
        (candidate, result.cand, work / "cand"),
    )
    result.ci = None
    for _, side, _ in sides:
        side.clear()
    for index in range(warmup + repeat):
        order = sides if index % 2 == 0 else sides[::-1]
        for binary, side, out_dir in order:
            if side.error:
                continue
            run = _run_once(binary, result.entry, out_dir, timeout, perf)
            if run.error:
                side.error = run.error
            elif index >= warmup:
                side.times_us.append(run.elapsed_us)
                if run.instructions is not None:
                    side.instructions.append(run.instructions)
                if run.phases is not None:
                    side.phases.append(run.phases)
                if run.usage is not None:
                    side.usage.append(run.usage)


def _classify(
    result: Result,
    work: Path,
    baseline: Path,
    candidate: Path,
    args: argparse.Namespace,
) -> None:
    base_err, cand_err = result.base.error, result.cand.error
    if base_err and cand_err:
        result.status, result.detail = "SKIP", f"fails on both: {base_err}"
    elif cand_err:
        result.status, result.detail = "CAND-FAIL", cand_err
    elif base_err:
        result.status, result.detail = "NEW", f"baseline fails: {base_err}"
    else:
        ok, worst, detail = ab_compare._compare_solver_outputs(
            work / "base",
            work / "cand",
            args.rtol,
            args.atol,
            baseline=baseline,
            candidate=candidate,
            input_args=result.entry["args"],
            timeout=args.timeout,
            env=dict(os.environ, STRUT_THREADS=str(result.entry["threads"])),
        )
        result.max_rel_diff = worst
        result.status, result.detail = ("OK", "") if ok else ("DIFF", detail)


def _is_regression(result: Result, args: argparse.Namespace) -> bool:
    delta = result.delta_pct
    return (
        delta is not None
        and delta > args.max_regression_pct
        and result.ci is not None
        and result.ci[0] > 1
    )


def _timing_stats(result: Result, minimum_ms: float) -> None:
    base = result.base.median_us
    if base is not None and base < 1000 * minimum_ms:
        result.entry["timed"] = False
    if result.ratio is not None:
        pairs = list(zip(result.base.times_us, result.cand.times_us, strict=True))
        if all(base > 0 for base, _ in pairs):
            result.ci = _bootstrap_ci(pairs, _paired_median_ratio)


def _fmt_ms(value_us: float | None) -> str:
    if value_us is None:
        return "-"
    ms = value_us / 1000.0
    return f"{ms:.0f}" if ms >= 100 else f"{ms:.1f}" if ms >= 10 else f"{ms:.2f}"


def _fmt_ci(ci: tuple[float, float] | None) -> str:
    return f"[{_pct(ci[0]):+.1f}, {_pct(ci[1]):+.1f}]%" if ci else "-"


# Rows per case in the change details, so one noisy case cannot bury the rest.
MAX_CHANGE_ROWS = 12


def _fmt_change(row: bench_metrics.PhaseDelta) -> str:
    if row.base is None or row.cand is None:
        return "-"
    if row.kind == "count":
        text = f"{row.delta:+,.0f}"
        return f"{text} ({row.delta_pct:+.1f}%)" if row.delta_pct is not None else text
    return f"{row.delta_pct:+.1f}%" if row.delta_pct is not None else "new"


def _change_rows(result: Result, min_pct: float) -> list[str]:
    phases, labels = result.phase_changes(min_pct)
    # Counts first: a changed count usually explains the time changes below it.
    phases.sort(key=lambda row: (row.kind != "count", -abs(row.delta or 0)))
    rows = [
        f"| {bench_metrics.phase_label(row)} | {bench_metrics.fmt_phase(row.kind, row.base)} "
        f"| {bench_metrics.fmt_phase(row.kind, row.cand)} | {_fmt_change(row)} |"
        for row in phases[:MAX_CHANGE_ROWS]
    ]
    if len(phases) > MAX_CHANGE_ROWS:
        rows.append(f"| {len(phases) - MAX_CHANGE_ROWS} more in the JSON | | | |")
    for key, (base, cand) in labels.items():
        rows.append(f"| {key} | {base} | {cand} | changed |")
    # Resource figures are only as steady as the timed runs behind them.
    usage = bench_metrics.material_usage(result.usage_diff())
    if result.ratio is None:
        usage = {}
    for key, row in usage.items():
        rows.append(
            f"| {bench_metrics.USAGE_LABELS[key]} | {bench_metrics.fmt_usage(key, row['baseline'])} "
            f"| {bench_metrics.fmt_usage(key, row['candidate'])} | {bench_metrics.fmt_usage_change(row)} |"
        )
    return rows


def _change_details(results: list[Result], min_pct: float) -> list[str]:
    """One collapsed section with each case's material phase, count and resource changes."""
    blocks = []
    cases = 0
    for r in results:
        rows = _change_rows(r, min_pct)
        if rows:
            cases += 1
            blocks += [
                "",
                f"`{r.entry['name']}`",
                "",
                "| phase | base | candidate | Δ |",
                "|---|--:|--:|--:|",
                *rows,
            ]
    if not blocks:
        return []
    return [
        "",
        f"<details><summary>Phase, count and resource changes ({cases} case{'' if cases == 1 else 's'})</summary>",
        *blocks,
        "",
        (
            f"<sub>Medians from the solver's `phase_times_us.json`. Times are listed on timed cases when they move by at least {min_pct:g}%, "
            f"{benchmark_policy.PHASE_MIN_US / 1000:g} ms and {benchmark_policy.PHASE_MIN_SHARE:.0%} of the case total; counts whenever they change. "
            '"(varies)" marks a count that differed between runs of one binary. '
            "Resource rows are rusage medians, listed when they change materially; under perf they include perf's "
            "small overhead, and peak RSS reads no lower than perf's own, about 50 MiB.</sub>"
        ),
        "",
        "</details>",
    ]


def _cpu_fingerprint() -> str:
    try:
        flags = next(
            line
            for line in Path("/proc/cpuinfo").read_bytes().splitlines(keepends=True)
            if line.startswith(b"flags")
        )
    except (OSError, StopIteration):
        flags = _cpu_model().encode()
    return hashlib.sha256(flags).hexdigest()[:16]


def _cpu_simd() -> str:
    try:
        line = next(
            line
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("flags")
        )
    except (OSError, StopIteration):
        return "other"
    flags = set(line.split(":", 1)[-1].split())
    return "avx512" if "avx512f" in flags else "avx2" if "avx2" in flags else "other"


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def _markdown(
    results: list[Result],
    skipped: list[dict],
    args: argparse.Namespace,
    perf_reason: str = "not probed",
) -> str:
    timed = [r for r in results if r.entry["timed"]]
    checked = [r for r in results if not r.entry["timed"]]
    failing = [r for r in results if r.regressed or r.status == "CAND-FAIL"]
    diffs = [r for r in results if r.status == "DIFF"]

    significant = [r for r in timed if r.significant(args.min_effect_pct)]
    verdict = (
        "❌ failing"
        if failing
        else "Significant changes"
        if significant
        else "✅ no significant change"
    )
    summary = f"**{verdict}**"
    geomean = _geomean(timed)
    if geomean:
        summary += f" · geomean {_pct(geomean['ratio']):+.1f}% {_fmt_ci((geomean['ci_low'], geomean['ci_high']))}"

    def table(rows: list[Result]) -> list[str]:
        header = "| case | covers | threads | base ms | candidate ms | Δ | 95% CI | outputs |"
        separator = "|---|---|--:|--:|--:|--:|--:|---|"
        if not perf_reason:
            header += " Instructions Δ |"
            separator += "--:|"
        lines = [header, separator]
        for r in rows:
            outputs = {
                "OK": "same",
                "DIFF": "⚠️ differ",
                "CAND-FAIL": f"❌ {r.detail}",
                "NEW": "new in candidate",
                "SKIP": f"skipped: {r.detail}",
            }[r.status].replace("|", "\\|")
            delta = "-"
            if r.delta_pct is not None:
                delta = f"{r.delta_pct:+.1f}%"
                if r.significant(args.min_effect_pct):
                    delta += " 🔴" if r.delta_pct > 0 else " 🟢"
                else:
                    delta = f"~ ({delta})"
            row = (
                f"| `{r.entry['name']}` | {r.entry['covers']} | {r.entry['threads']} "
                f"| {_fmt_ms(r.base.median_us)} | {_fmt_ms(r.cand.median_us)} "
                f"| {delta} | {_fmt_ci(r.ci)} | {outputs} |"
            )
            if not perf_reason:
                ratio = r.instructions_ratio
                row += f" {_pct(ratio):+.1f}% |" if ratio is not None else " - |"
            lines.append(row)
        return lines

    lines = [args.title, "", summary, ""]
    lines += table(significant) if significant else ["No significant cases."]
    lines += ["", "<details><summary>All timed cases</summary>", ""]
    lines += table(timed)
    lines += ["", "</details>"]
    lines += _change_details(results, args.min_effect_pct)
    lines.append("")

    same = sum(1 for r in checked if r.status == "OK")
    lines.append(
        f"Outputs also compared on {len(checked)} output-only cases: {same} identical."
    )
    problem_rows = [r for r in checked if r.status != "OK"]
    skipped_rows = [r for r in problem_rows if r.status == "SKIP"]
    other_rows = [r for r in problem_rows if r.status not in ("SKIP", "DIFF")]
    for r in other_rows:
        lines.append(f"- `{r.entry['name']}`: **{r.status}** {r.detail}")
    if diffs:
        lines.append("")
        lines.append(
            "⚠️ Output differences are expected when a PR changes results on purpose; "
            "otherwise they are worth a look."
        )
        lines += ["", "<details><summary>Output differences</summary>", ""]
        for r in diffs:
            lines.append(f"- `{r.entry['name']}`: **DIFF** {r.detail}")
        lines += ["", "</details>"]
    if skipped_rows or skipped:
        lines.append("")
        lines.append("<details><summary>Skipped cases</summary>")
        lines.append("")
        for r in skipped_rows:
            lines.append(f"- `{r.entry['name']}`: {r.detail}")
        for item in skipped:
            lines.append(f"- `{item['name']}`: {item['reason']}")
        lines.append("")
        lines.append("</details>")
    gate = (
        "Regression gate disabled."
        if args.no_regression_gate
        else f"Fails when a case is more than {args.max_regression_pct:g}% slower and its CI is above zero in both batches. The confirmation batch doubles the repeats."
    )
    perf_note = (
        f"Hardware instruction counters unavailable on this runner ({perf_reason})."
        if perf_reason
        else "Instruction counts cover the whole solver process in userspace and sum across threads. They do not measure cache or memory effects, and SIMD can affect counts and elapsed time differently."
    )
    lines += [
        "",
        (
            f"<sub>Median analysis time from {args.repeat} alternating runs per binary on "
            f"{_cpu_model()} ({os.cpu_count()} CPUs). Output only below {args.time_min_ms:g} ms baseline median. "
            f"Significant cases have a paired 95% bootstrap CI excluding zero and an absolute delta of at least "
            f"{args.min_effect_pct:g}%. The geomean CI resamples timed cases. {gate} {perf_note}</sub>"
        ),
    ]
    return "\n".join(lines) + "\n"


def cmd_compare(args: argparse.Namespace) -> int:
    baseline = Path(args.baseline).resolve()
    candidate = Path(args.candidate).resolve()
    for binary in (baseline, candidate):
        if not binary.exists():
            raise SystemExit(f"solver binary not found: {binary}")
    manifest_path = args.suite.resolve() / MANIFEST_NAME
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} not found; run `prepare` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["cases"]
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        entries = [e for e in entries if e["name"] in wanted]

    perf_reason = _probe_perf()
    results: list[Result] = []
    scratch = REPO_ROOT / ".tmp" / "ci_benchmark"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="run_", dir=scratch) as tmp:
        work_root = Path(tmp)
        for entry in entries:
            result = Result(entry=entry)
            work = work_root / entry["name"]
            repeat = args.repeat if entry["timed"] else 1
            warmup = args.warmup if entry["timed"] else 0
            _measure(
                result,
                baseline,
                candidate,
                work,
                repeat,
                warmup,
                args.timeout,
                not perf_reason and entry["timed"],
            )
            _classify(result, work, baseline, candidate, args)
            _timing_stats(result, args.time_min_ms)
            if not args.no_regression_gate and _is_regression(result, args):
                first = result.delta_pct
                # Confirm with more runs before failing on a noisy batch.
                _measure(
                    result,
                    baseline,
                    candidate,
                    work,
                    benchmark_policy.CI_CONFIRM_REPEAT_MULTIPLIER * args.repeat,
                    benchmark_policy.CI_CONFIRM_WARMUP,
                    args.timeout,
                    not perf_reason,
                )
                _classify(result, work, baseline, candidate, args)
                _timing_stats(result, args.time_min_ms)
                result.regressed = _is_regression(result, args)
                confirmed = result.delta_pct
                confirmation = (
                    f"{confirmed:+.1f}%" if confirmed is not None else result.status
                )
                sys.stderr.write(
                    f"  recheck   {entry['name']}: {first:+.1f}% then {confirmation}\n"
                )
            results.append(result)
            if entry["timed"] or result.status != "OK":
                delta = result.delta_pct
                delta_text = f"{delta:+6.1f}%" if delta is not None else "      -"
                sys.stderr.write(
                    f"  {'SLOWER' if result.regressed else result.status:10s} {_fmt_ms(result.base.median_us):>8s} -> "
                    f"{_fmt_ms(result.cand.median_us):>8s} ms {delta_text}  {entry['name']}\n"
                )

    markdown = _markdown(results, manifest.get("skipped", []), args, perf_reason)
    print(markdown)
    if args.markdown_out:
        Path(args.markdown_out).write_text(markdown, encoding="utf-8")
    if args.json_out:
        cases = [
            {
                "case": r.entry["name"],
                "timed": r.entry["timed"],
                "threads": r.entry["threads"],
                "status": r.status,
                "regressed": r.regressed,
                "detail": r.detail,
                "baseline_us": r.base.times_us,
                "candidate_us": r.cand.times_us,
                "baseline_median_us": r.base.median_us,
                "candidate_median_us": r.cand.median_us,
                "delta_pct": r.delta_pct,
                "ratio": r.ratio,
                "ci_low": r.ci[0] if r.ci else None,
                "ci_high": r.ci[1] if r.ci else None,
                "significant": r.significant(args.min_effect_pct),
                "baseline_instructions": r.base.instructions,
                "candidate_instructions": r.cand.instructions,
                "instructions_ratio": r.instructions_ratio,
                "max_rel_diff": r.max_rel_diff,
                **_json_phases(r, args.min_effect_pct),
            }
            for r in results
        ]
        payload = {
            "cpu_model": _cpu_model(),
            "cpu_fingerprint": _cpu_fingerprint(),
            "cpu_simd": _cpu_simd(),
            "geomean": _geomean(results),
            "hardware_counters_unavailable_reason": perf_reason or None,
            "cases": cases,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    failing = {"CAND-FAIL"} | ({"DIFF"} if args.fail_on_diff else set())
    if args.no_regression_gate and any(r.cand.error for r in results):
        return 1
    return 1 if any(r.regressed or r.status in failing for r in results) else 0


def _json_phases(result: Result, min_pct: float) -> dict:
    base, cand = result.phase_summaries()
    material, labels = result.phase_changes(min_pct)
    base_usage = bench_metrics.aggregate_usage(result.base.usage)
    cand_usage = bench_metrics.aggregate_usage(result.cand.usage)
    usage_diff = result.usage_diff()
    return {
        "phases": {
            "baseline": base.to_json(),
            "candidate": cand.to_json(),
            # Every key is in the medians; the rows a reader should look at are here.
            "material": [row.to_json() for row in material],
            "label_changes": labels,
        },
        "resource_usage": {
            "baseline_runs": result.base.usage,
            "candidate_runs": result.cand.usage,
            "baseline": base_usage,
            "candidate": cand_usage,
            "diff": usage_diff,
            "material": sorted(bench_metrics.material_usage(usage_diff)),
        },
    }


def _seeded_samples(
    args: argparse.Namespace, entry: dict, work: Path, row: dict
) -> None:
    sides = (("baseline", args.baseline), ("candidate", args.candidate))
    for index in range(args.repeat):
        if index == 2 and getattr(args, "adaptive", False):
            pairs = list(zip(row["baseline_windows"], row["candidate_windows"]))
            if not pairs or all(
                abs(b["elapsed_ns"] / a["elapsed_ns"] - 1) < 0.05 for a, b in pairs
            ):
                break
        for side, binary in sides if index % 2 == 0 else sides[::-1]:
            legacy = side == "baseline" and args.legacy_baseline
            if legacy and index:
                continue
            out = work / side
            run = _run_once(binary, entry, out, args.timeout, False)
            if run.error:
                raise ValueError(f"{side} sample {index + 1}: {run.error}")
            try:
                if run.usage:
                    row[f"{side}_resource_samples"].append(run.usage)
                check_recorders(out, entry["expected_recorders"])
                if not legacy:
                    row[f"{side}_windows"].append(
                        read_window(
                            out, steps=entry["steps"], warmup=entry["warmup_steps"]
                        )
                    )
            except (OSError, ValueError) as exc:
                raise ValueError(f"{side} sample {index + 1}: {exc}") from exc
        ok, _, detail = ab_compare._compare_outputs(
            work / "baseline", work / "candidate", args.rtol, args.atol
        )
        if not ok:
            raise ValueError(f"sample {index + 1} output difference: {detail}")


def _seeded_case(args: argparse.Namespace, entry: dict, work: Path) -> dict:
    row = {
        **entry,
        "baseline_windows": [],
        "candidate_windows": [],
        "baseline_resource_samples": [],
        "candidate_resource_samples": [],
        "error": "",
    }
    try:
        _seeded_samples(args, entry, work, row)
    except (OSError, ValueError) as exc:
        row["error"] = str(exc)
        return row
    samples = {}
    for side in ("baseline", "candidate"):
        windows = row[f"{side}_windows"]
        if windows:
            per_step = [window["elapsed_ns"] / window["steps"] for window in windows]
            samples[side] = per_step
            row[f"{side}_iterations_per_step"] = statistics.median(
                w["iterations"] / w["steps"] for w in windows
            )
            if all(w["iterations"] for w in windows):
                row[f"{side}_median_ns_per_iteration"] = statistics.median(
                    w["elapsed_ns"] / w["iterations"] for w in windows
                )
            row[f"{side}_median_ns_per_step"] = statistics.median(per_step)
            row[f"{side}_median_iterations"] = statistics.median(
                window["iterations"] for window in windows
            )
    if "baseline" in samples:
        pairs = list(zip(samples["baseline"], samples["candidate"], strict=True))
        row["ratio"] = _paired_median_ratio(pairs)
        if len(pairs) > 2 or not getattr(args, "adaptive", False):
            row["ci"] = _bootstrap_ci(pairs, _paired_median_ratio)
    return row


def _seeded_markdown(
    args: argparse.Namespace, rows: list[dict], domains: list[dict]
) -> str:
    lines = [
        "### Seeded transient benchmarks",
        "",
        f"Suite `{args.suite}`, seed `{args.seed}`, up to {args.repeat} samples per timed binary.",
        (
            "Timings cover the measured transient steps after the in-process warmup. "
            "Performance changes are informational."
        ),
        "",
    ]
    if args.legacy_baseline:
        lines.extend(
            [
                "The baseline predates transient window timing. It runs once per input for the recorder comparison.",
                "",
            ]
        )
    lines += [
        "| Case | Domain | Size | Seed | Threads | Base µs/step | PR µs/step | Base iter/step | PR iter/step | Δ | 95% CI |",
        "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for row in rows:
        timing = [
            f"{row[f'{side}_median_ns_per_step'] / 1000:.3f}"
            if f"{side}_median_ns_per_step" in row
            else "–"
            for side in ("baseline", "candidate")
        ]
        iterations = [
            round(row[f"{side}_iterations_per_step"], 2)
            if f"{side}_iterations_per_step" in row
            else "–"
            for side in ("baseline", "candidate")
        ]
        delta = f"{_pct(row['ratio']):+.1f}%" if "ratio" in row else "–"
        lines.append(
            f"| `{row['name']}` | {row['domain']} | {row['size']} | {row['seed']} | "
            f"{row['threads']} | {' | '.join(timing)} | {iterations[0]} | "
            f"{iterations[1]} | {delta} | {_fmt_ci(row.get('ci'))} |"
        )
    if domains:
        lines += [
            "",
            "| Domain | Threads | Cases | Geometric mean Δ |",
            "|---|--:|--:|--:|",
        ]
        for domain in domains:
            lines.append(
                f"| {domain['domain']} | {domain['threads']} | {domain['cases']} | "
                f"{_pct(domain['ratio']):+.1f}% |"
            )
    for threads, ratio in _domain_means(domains).items():
        lines.append(f"| **All domains** | {threads} | | **{_pct(ratio):+.1f}%** |")
    for row in rows:
        if row["error"]:
            lines.extend(
                [
                    "",
                    f"- **Failed** `{row['name']}` ({row['threads']} threads) — {row['error']}",
                    f"  Run `{row['reproduce']}`",
                ]
            )
    return "\n".join(lines) + "\n"


def _domain_means(domains: list[dict]) -> dict[int, float]:
    return {
        threads: statistics.geometric_mean(
            d["ratio"] for d in domains if d["threads"] == threads
        )
        for threads in sorted({d["threads"] for d in domains})
    }


def cmd_seeded(args: argparse.Namespace) -> int:
    from simulation.history import confirm, replay_rows
    from simulation.suites import select

    try:
        scenarios = [] if args.replay_report else select(args.suite, args.seed)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        missing = wanted - {scenario.name for scenario in scenarios}
        if missing:
            raise SystemExit(f"unknown scenarios: {', '.join(sorted(missing))}")
        scenarios = [scenario for scenario in scenarios if scenario.name in wanted]
    if not scenarios and not args.replay_report:
        raise SystemExit("seeded suite selected no scenarios")
    for binary in (args.baseline, args.candidate):
        if not binary.is_file():
            raise SystemExit(f"solver binary not found: {binary}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    seen_domains = set()
    with tempfile.TemporaryDirectory(prefix="seeded_") as tmp:

        def measure(entry):
            row = _seeded_case(args, entry, Path(tmp))
            if args.confirm and not row["error"]:
                confirm(
                    row,
                    lambda: _seeded_case(
                        argparse.Namespace(
                            **{**vars(args), "adaptive": False, "repeat": 8}
                        ),
                        entry,
                        Path(tmp),
                    ),
                )
            del row["args"], row["expected_recorders"]
            rows.append(row)
            status = row["error"] or "OK"
            print(
                f"  {row['name']} ({row['threads']} threads)  {status}", file=sys.stderr
            )

        if args.replay_report:
            for entry in replay_rows(args.replay_report):
                measure(entry)
        for scenario in scenarios:
            entry = {
                "name": scenario.name,
                "domain": scenario.domain,
                "size": scenario.size,
                "seed": scenario.seed,
                "steps": scenario.steps,
                "warmup_steps": scenario.warmup,
                "reproduce": scenario.reproduce,
            }
            try:
                data = scenario.generate()
                path = _write_case(args.out_dir / "inputs", scenario.name, data)
                entry.update(
                    args=["--input", str(path.resolve())],
                    input=path.relative_to(args.out_dir).as_posix(),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    coverage=scenario.coverage(data),
                    expected_recorders=expected_recorders(data),
                )
            except (
                ValueError,
                OSError,
                KeyError,
                RuntimeError,
                subprocess.SubprocessError,
                SystemExit,
            ) as exc:
                rows.append(
                    {**entry, "threads": 0, "error": f"generation failed: {exc}"}
                )
                continue
            thread_counts = (
                (1, 4)
                if args.suite == "history" or scenario.domain not in seen_domains
                else (1,)
            )
            seen_domains.add(scenario.domain)
            for threads in thread_counts:
                measure(
                    {
                        **entry,
                        "threads": threads,
                        "reproduce": f"{scenario.reproduce} --threads {threads}",
                    }
                )

    ratios_by_domain: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        if "ratio" in row:
            key = (row["domain"], row["threads"])
            ratios_by_domain.setdefault(key, []).append(row["ratio"])
    domains = [
        {
            "domain": domain,
            "threads": threads,
            "cases": len(ratios),
            "ratio": statistics.geometric_mean(ratios),
        }
        for (domain, threads), ratios in sorted(ratios_by_domain.items())
    ]
    report = {
        "suite": args.suite,
        "generator_version": SIMULATION_VERSION,
        "geomean_by_threads": _domain_means(domains),
        "seed": args.seed,
        "repeat": args.repeat,
        "cpu_model": _cpu_model(),
        "cpu_fingerprint": _cpu_fingerprint(),
        "candidate_sha": os.getenv("GITHUB_SHA"),
        "baseline_sha": os.getenv("BASE_SHA"),
        "baseline_has_window_timer": not args.legacy_baseline,
        "cases": rows,
        "domains": domains,
    }
    (args.out_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    markdown = _seeded_markdown(args, rows, domains)
    (args.out_dir / "report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return int(any(row["error"] for row in rows))


def cmd_cpu_fingerprint(_args: argparse.Namespace) -> int:
    print(_cpu_fingerprint())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Write the benchmark suite inputs.")
    prepare.add_argument("--suite", type=Path, default=DEFAULT_SUITE_DIR)
    prepare.add_argument(
        "--synthetic-records",
        action="store_true",
        help=(
            "Write a seeded synthetic record for every pinned ground motion that is "
            "missing, into the fixtures tree. For CI runners, which download no "
            "reference data; `setup_reference_data.py install` replaces them."
        ),
    )
    prepare.set_defaults(func=cmd_prepare)

    compare = sub.add_parser("compare", help="Time a baseline and a candidate binary.")
    compare.add_argument("--baseline", required=True, help="Baseline solver binary.")
    compare.add_argument("--candidate", required=True, help="Candidate solver binary.")
    compare.add_argument("--suite", type=Path, default=DEFAULT_SUITE_DIR)
    compare.add_argument("--only", default="", help="Comma-separated case names.")
    compare.add_argument(
        "--repeat",
        type=int,
        default=benchmark_policy.CI_REPEAT,
        help="Timed runs per binary.",
    )
    compare.add_argument(
        "--warmup",
        type=int,
        default=benchmark_policy.CI_WARMUP,
        help="Untimed runs per binary.",
    )
    compare.add_argument(
        "--max-regression-pct",
        type=float,
        default=benchmark_policy.CI_MAX_REGRESSION_PCT,
    )
    compare.add_argument(
        "--time-min-ms",
        type=float,
        default=benchmark_policy.CI_TIME_MIN_MS,
        help=(
            "Report a timed case as output-only when its baseline median is below this. "
            "A safety net: short cases are marked untimed in the suite, and a cutoff near a "
            "real case's runtime would drop it in and out of the main history."
        ),
    )
    compare.add_argument(
        "--min-effect-pct", type=float, default=benchmark_policy.CI_MIN_EFFECT_PCT
    )
    compare.add_argument("--no-regression-gate", action="store_true")
    compare.add_argument("--fail-on-diff", action="store_true")
    compare.add_argument(
        "--rtol", type=float, default=benchmark_policy.SOLVER_OUTPUT_RTOL
    )
    compare.add_argument(
        "--atol", type=float, default=benchmark_policy.SOLVER_OUTPUT_ATOL
    )
    compare.add_argument(
        "--timeout", type=float, default=benchmark_policy.SOLVER_TIMEOUT_SECONDS
    )
    compare.add_argument("--title", default="### Benchmark: PR vs main")
    compare.add_argument("--markdown-out", default="")
    compare.add_argument("--json-out", default="")
    compare.set_defaults(func=cmd_compare)

    seeded = sub.add_parser("seeded", help="Compare seeded transient analysis windows.")
    seeded.add_argument(
        "--baseline", type=lambda path: Path(path).resolve(), required=True
    )
    seeded.add_argument(
        "--candidate", type=lambda path: Path(path).resolve(), required=True
    )
    seeded.add_argument("--suite", default="pr")
    seeded.add_argument("--seed", type=int, required=True)
    seeded.add_argument("--out-dir", type=Path, required=True)
    seeded.add_argument("--repeat", type=int, default=4)
    seeded.add_argument("--only", default="", help="Comma-separated scenario names.")
    seeded.add_argument("--legacy-baseline", action="store_true")
    seeded.add_argument("--adaptive", action="store_true")
    seeded.add_argument("--confirm", action="store_true")
    seeded.add_argument("--replay-report", type=Path)
    seeded.add_argument(
        "--rtol", type=float, default=benchmark_policy.SOLVER_OUTPUT_RTOL
    )
    seeded.add_argument(
        "--atol", type=float, default=benchmark_policy.SOLVER_OUTPUT_ATOL
    )
    seeded.add_argument(
        "--timeout", type=float, default=benchmark_policy.SOLVER_TIMEOUT_SECONDS
    )
    seeded.set_defaults(func=cmd_seeded)

    sub.add_parser("cpu-fingerprint").set_defaults(func=cmd_cpu_fingerprint)
    args = parser.parse_args()
    if args.command == "compare" and (args.repeat < 1 or args.warmup < 0):
        parser.error("compare requires at least one repeat and nonnegative warmup")
    if args.command == "seeded" and args.repeat < 2:
        parser.error("seeded requires at least two repeats")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
