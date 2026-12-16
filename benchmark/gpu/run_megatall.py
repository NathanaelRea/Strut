#!/usr/bin/env python3
"""Time and check the experimental Mojo hybrid solver on MegaTall Model1."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "benchmark/.tmp/megatall_model1_40steps/megatall_model1_40steps.json"
NUMERIC_TIMES = re.compile(r"LDLT numeric us:\s+(\d+)")
GPU_STEEL = re.compile(
    r"GPU Steel instances (\d+) beams (\d+) sections (\d+) slots (\d+)"
)
GPU_FIBERS = re.compile(
    r"GPU Fiber instances (\d+) beams (\d+) sections (\d+) slots (\d+) "
    r"Steel02 groups (\d+) Concrete02 groups (\d+) Concrete01 groups (\d+)"
)
GPU_SHELLS = re.compile(r"GPU ShellMITC4 points (\d+) sections (\d+)")
GPU_TRIAL = re.compile(r"GPU LDLT trial panels: (\d+) median ns: (\d+) workers: (\d+)")
GPU_PANEL_SPLIT = re.compile(r"GPU LDLT panels: (\d+) of (\d+) workers: (\d+)")
SYMBOLIC_FLOPS = re.compile(r"sparse LDLT analysis: .*flops=(\d+)")
GPU_TUNING_VARS = (
    "STRUT_GPU_WORKERS",
    "STRUT_GPU_TUNED_PREFIX",
    "STRUT_GPU_TREE_CACHE",
    "STRUT_GPU_TREE_WORKERS",
)


def guarded(command: list[str]) -> list[str]:
    """Run a GPU command through scripts/gpu_guard.py (the GPU may drive the display)."""
    guard = ROOT / "scripts/gpu_guard.py"
    return [sys.executable, str(guard), "--wait", "--", *command]


def prepare_gpu(threads: int | None) -> dict:
    """Resolve calibration once, before the first CPU or GPU sample."""
    env = os.environ.copy()
    if threads is not None:
        env["STRUT_THREADS"] = str(threads)
    for name in GPU_TUNING_VARS:
        env.pop(name, None)
    start = time.perf_counter()
    setup = json.loads(
        subprocess.check_output(
            guarded(
                [
                    sys.executable,
                    str(ROOT / "scripts/run_calibrated_gpu.py"),
                    "--prepare",
                    str(ROOT / "build/strut/strut_gpu"),
                ]
            ),
            env=env,
            cwd=ROOT,
        )
    )
    setup["wall_s"] = time.perf_counter() - start
    print(
        f"GPU preparation took {setup['wall_s']:.3f} s (calibration {setup['calibration']}, excluded from samples)",
        flush=True,
    )
    return setup


def run_case(
    output: Path,
    backend: str,
    *,
    compute_only: bool,
    threads: int | None = None,
    ordering: Path | None = None,
    baseline_cpu: Path | None = None,
    gpu_setup: dict | None = None,
    warmup: bool = False,
) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(STRUT_LDLT_TIMING="1", STRUT_VERBOSE="1")
    for name in GPU_TUNING_VARS:
        env.pop(name, None)
    if threads is not None:
        env["STRUT_THREADS"] = str(threads)
    env.pop("STRUT_LDLT_NESDIS", None)
    if ordering:
        env["STRUT_LDLT_NESDIS"] = str(ordering)
    solver = ROOT / "build/strut" / ("strut_gpu" if backend == "gpu" else "strut")
    if baseline_cpu is not None:
        if backend != "cpu":
            raise ValueError("the baseline executable must run on the CPU")
        solver = baseline_cpu
    command = [
        str(solver),
        "--input",
        str(CASE),
        "--output",
        str(output),
        "--backend",
        backend,
    ]
    if compute_only:
        command.append("--compute-only")
    if backend == "gpu":
        if gpu_setup is None:
            raise ValueError("prepare the GPU before timing")
        env = {k: v for k, v in env.items() if not k.startswith("STRUT_GPU_MIN_")}
        env.update(gpu_setup["thresholds"])
        env.update(gpu_setup["tuning"])
        command = guarded(command)

    label = backend.upper()
    print(f"{label} {'timing' if compute_only else 'recorders'} → {output}", flush=True)
    log_path = output / "solver.log"
    with log_path.open("w") as log:
        result = subprocess.run(
            command, check=False, env=env, cwd=ROOT, stdout=log, stderr=log
        )
    log_text = log_path.read_text()
    if result.returncode:
        print("\n".join(log_text.splitlines()[-20:]), file=sys.stderr)
        result.check_returncode()
    if not warmup and "Calibrating Strut GPU for this elimination tree" in log_text:
        raise RuntimeError(
            f"Tree calibration ran during a timed sample. Check the GPU cache and {log_path}"
        )
    analysis_us = int((output / "analysis_time_us.txt").read_text())
    factors = [int(match) for match in NUMERIC_TIMES.findall(log_text)]
    if len(factors) != 40:
        raise RuntimeError(
            f"expected 40 LDLT factorizations, saw {len(factors)} in {log_path}"
        )
    work = set(SYMBOLIC_FLOPS.findall(log_text))
    if len(work) != 1:
        raise RuntimeError(
            f"expected one symbolic flop count across both stages in {log_path}"
        )
    timing = {
        "analysis_s": analysis_us / 1e6,
        "numeric_ldlt_s": sum(factors) / 1e6,
        "symbolic_tflop": int(work.pop()) * len(factors) / 1e12,
    }

    phases = json.loads((output / "phase_times_us.json").read_text())
    timing["symbolic_s"] = phases["linear_symbolic_us"] / 1e6
    timing["solve_s"] = phases["linear_solve_us"] / 1e6
    if backend == "gpu":
        if shells := GPU_SHELLS.search(log_text):
            timing["shell_points"], timing["shell_sections"] = map(int, shells.groups())
        batches = GPU_FIBERS.findall(log_text)
        if batches:
            timing["fiber_batches"] = len(batches)
            fields = (
                "instances",
                "beams",
                "sections",
                "slots",
                "steel02_groups",
                "concrete02_groups",
                "concrete01_groups",
            )
            for field, counts in zip(fields, zip(*batches, strict=True), strict=True):
                timing[f"fiber_{field}"] = sum(map(int, counts))
        steel = GPU_STEEL.search(log_text)
        if steel:
            instances, beams, sections, slots = map(int, steel.groups())
            timing.update(
                steel_instances=instances,
                steel_beams=beams,
                steel_sections=sections,
                steel_slots=slots,
            )
        splits = set(GPU_PANEL_SPLIT.findall(log_text))
        if splits:
            if len(splits) != 1:
                raise RuntimeError(f"inconsistent GPU panel split in {log_path}")
            device, total, team = map(int, splits.pop())
            if not 0 <= device <= total or total <= 0 or team <= 0:
                raise RuntimeError(f"invalid GPU panel split in {log_path}")
            timing.update(
                gpu_panels=device, cpu_panels=total - device, factor_workers=team
            )
    tuned_cpu = len(factors) if timing.get("gpu_panels") == 0 else 0
    if phases.get("calibrated_cpu_factorizations", 0) != tuned_cpu:
        raise RuntimeError(
            f"Unexpected calibrated CPU factorization count in {log_path}"
        )
    if (
        backend == "gpu"
        and gpu_setup
        and "factor_workers" in gpu_setup
        and any(timing.get(k) != gpu_setup[k] for k in ("factor_workers", "gpu_panels"))
    ):
        raise RuntimeError(f"Factorization plan changed after warmup in {log_path}")
    expected = len(factors) - tuned_cpu if backend == "gpu" else 0
    if phases["gpu_factorizations"] != expected:
        raise RuntimeError(f"expected {expected} GPU factorizations. See {log_path}")

    print(json.dumps(timing), flush=True)
    return timing


def compare_recorders(cpu: Path, gpu: Path) -> dict:
    """Compare per-recorder columns relative to the largest response in each group."""
    names = {path.name for path in cpu.glob("*.out")}
    if not names or names != {path.name for path in gpu.glob("*.out")}:
        raise RuntimeError(
            "CPU and GPU must produce the same nonempty set of recorders"
        )
    peaks: dict[tuple[str, int], float] = {}
    errors: dict[tuple[str, int], float] = {}
    for name in sorted(names):
        expected = np.loadtxt(cpu / name, ndmin=2)
        actual = np.loadtxt(gpu / name, ndmin=2)
        if expected.shape != actual.shape or expected.shape[0] != 40:
            raise RuntimeError(
                f"{name} has CPU shape {expected.shape} and GPU shape {actual.shape}"
            )
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise RuntimeError(f"nonfinite recorder value in {name}")
        group = re.sub(r"_(node|ele|i)\d+.*$", "", Path(name).stem)
        for column in range(expected.shape[1]):
            key = group, column
            peak = float(np.max(np.abs(expected[:, column])))
            error = float(np.max(np.abs(expected[:, column] - actual[:, column])))
            peaks[key] = max(peaks.get(key, 0.0), peak)
            errors[key] = max(errors.get(key, 0.0), error)
    group_peaks: dict[tuple[str, int], float] = defaultdict(float)
    for (group, column), peak in peaks.items():
        key = group, column // 3
        group_peaks[key] = max(group_peaks[key], peak)
    # Roundoff can dominate physically zero response columns.
    worst = max(
        error / max(peak, 1e-6 * group_peaks[key[0], key[1] // 3])
        for key, error in errors.items()
        if (peak := peaks[key]) or group_peaks[key[0], key[1] // 3]
    )
    for key, error in errors.items():
        if not group_peaks[key[0], key[1] // 3] and error:
            raise RuntimeError(
                f"nonzero GPU response in an exactly zero CPU group: {key}"
            )
    return {"files": len(names), "worst_scaled_error": worst}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output_dir", type=Path, help="new directory for benchmark runs"
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--threads",
        type=int,
        default=os.getenv("STRUT_THREADS") or None,
        help="worker count for every solver, including the baseline (default STRUT_THREADS, calibrated count, or solver default)",
    )
    parser.add_argument(
        "--baseline-cpu",
        type=Path,
        help="include a saved CPU solver from before the changes in every trial",
    )
    parser.add_argument(
        "--timing-only", action="store_true", help="skip the paired recorder runs"
    )
    parser.add_argument(
        "--ordering-library",
        type=Path,
        help="use the CHOLMOD NESDIS ordering for both runs",
    )
    args = parser.parse_args()
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    output = args.output_dir.resolve()
    baseline = args.baseline_cpu.resolve(strict=True) if args.baseline_cpu else None
    if baseline == (ROOT / "build/strut/strut").resolve():
        parser.error("save the baseline outside the current CPU build path first")
    ordering = (
        args.ordering_library.resolve(strict=True) if args.ordering_library else None
    )
    output.mkdir(parents=True, exist_ok=False)

    for script, options in (
        ("setup_reference_data.py", ["install", "--fixtures-only"]),
        ("build_mojo_solver.py", []),
        ("build_megatall_benchmark_case.py", []),
        ("build_mojo_solver.py", ["--gpu"]),
    ):
        subprocess.run(
            ["uv", "run", "python", f"scripts/{script}", *options], cwd=ROOT, check=True
        )

    peak_probe = output / "fp64_peak"
    subprocess.run(
        guarded(
            [
                "uv",
                "run",
                "mojo",
                "build",
                "-I",
                str(ROOT / "src/mojo"),
                "-I",
                str(ROOT / "src/mojo/gpu_targets/device"),
                str(Path(__file__).with_name("fp64_peak.mojo").resolve()),
                "-o",
                str(peak_probe),
            ]
        ),
        cwd=ROOT,
        check=True,
    )

    gpu_setup = prepare_gpu(args.threads)
    threads = args.threads
    if threads is None and (workers := gpu_setup["tuning"].get("STRUT_GPU_WORKERS")):
        threads = int(workers)
    if threads is not None:
        print(f"Running benchmarks with {threads} CPU workers", flush=True)
    if "STRUT_GPU_TREE_CACHE" in gpu_setup["tuning"]:
        # The actual elimination tree only exists after symbolic analysis.
        # Run it once outside the sample set, even on a machine cache hit.
        warm = output / "gpu-warmup"
        start = time.perf_counter()
        plan = run_case(
            warm,
            "gpu",
            compute_only=True,
            ordering=ordering,
            threads=threads,
            gpu_setup=gpu_setup,
            warmup=True,
        )
        gpu_setup["model_warmup_s"] = time.perf_counter() - start
        gpu_setup["gpu_panels"] = plan.get("gpu_panels")
        gpu_setup["factor_workers"] = plan.get("factor_workers")
        gpu_setup["tree_trials"] = [
            {
                "gpu_panels": int(cut),
                "median_factor_s": int(ns) / 1e9,
                "workers": int(team),
            }
            for cut, ns, team in GPU_TRIAL.findall((warm / "solver.log").read_text())
        ]
    samples: dict[str, list[dict]] = {"cpu": [], "gpu": []}
    if baseline:
        samples["baseline"] = []
    for trial in range(1, args.repeat + 1):
        # Reverse each pair of runs. With a baseline, rotate through all six
        # orders so each solver takes every position twice per cycle.
        names = ["baseline", "cpu", "gpu"] if baseline else ["cpu", "gpu"]
        if trial % 2 == 0:
            names.reverse()
        offset = ((trial - 1) // 2) % 3 if baseline else 0
        for name in names[offset:] + names[:offset]:
            samples[name].append(
                run_case(
                    output / f"{name}-{trial}",
                    "cpu" if name == "baseline" else name,
                    compute_only=True,
                    threads=threads,
                    ordering=ordering,
                    gpu_setup=gpu_setup,
                    baseline_cpu=baseline if name == "baseline" else None,
                )
            )
    cpu_s = median(sample["analysis_s"] for sample in samples["cpu"])
    gpu_s = median(sample["analysis_s"] for sample in samples["gpu"])
    cpu_rest = median(
        sample["analysis_s"] - sample["numeric_ldlt_s"] for sample in samples["cpu"]
    )
    tflops = float(subprocess.check_output(guarded([str(peak_probe)])))
    ideal_compute_s = samples["cpu"][0]["symbolic_tflop"] / tflops
    report = {
        "threads": threads,
        "gpu_setup": gpu_setup,
        "ordering": "NESDIS" if ordering else "Strut default",
        "samples": samples,
        "median_analysis_s": {"cpu": cpu_s, "gpu": gpu_s},
        "gpu_speedup": cpu_s / gpu_s,
        "median_paired_savings_s": median(
            cpu["analysis_s"] - gpu["analysis_s"]
            for cpu, gpu in zip(samples["cpu"], samples["gpu"], strict=True)
        ),
        "median_solve_s": {
            name: median(sample["solve_s"] for sample in runs)
            for name, runs in samples.items()
        },
        "median_numeric_ldlt_s": {
            name: median(sample["numeric_ldlt_s"] for sample in runs)
            for name, runs in samples.items()
        },
        "gpu_faster_pairs": sum(
            gpu["analysis_s"] < cpu["analysis_s"]
            for cpu, gpu in zip(samples["cpu"], samples["gpu"], strict=True)
        ),
        "numeric_ldlt_only_speedup_ceiling": cpu_s / cpu_rest,
        "register_fp64_tflop_per_s": tflops,
        "idealized_fp64_analysis_s": cpu_rest + ideal_compute_s,
        "idealized_fp64_speedup": cpu_s / (cpu_rest + ideal_compute_s),
    }
    if baseline:
        base_s = median(sample["analysis_s"] for sample in samples["baseline"])
        report["median_analysis_s"]["baseline"] = base_s
        report["speedup_vs_baseline"] = {"cpu": base_s / cpu_s, "gpu": base_s / gpu_s}
    if not args.timing_only:
        cpu, gpu = output / "cpu-recorders", output / "gpu-recorders"
        run_case(cpu, "cpu", compute_only=False, ordering=ordering, threads=threads)
        run_case(
            gpu,
            "gpu",
            compute_only=False,
            ordering=ordering,
            threads=threads,
            gpu_setup=gpu_setup,
        )
        report["parity"] = compare_recorders(cpu, gpu)
        if baseline:
            original = output / "baseline-recorders"
            run_case(
                original,
                "cpu",
                compute_only=False,
                threads=threads,
                ordering=ordering,
                baseline_cpu=baseline,
            )
            report["baseline_parity"] = {
                "cpu": compare_recorders(original, cpu),
                "gpu": compare_recorders(original, gpu),
            }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not args.timing_only:
        comparisons = [report["parity"], *report.get("baseline_parity", {}).values()]
        if any(result["worst_scaled_error"] > 1e-5 for result in comparisons):
            raise SystemExit("MegaTall recorder parity exceeded 1e-5")


if __name__ == "__main__":
    main()
