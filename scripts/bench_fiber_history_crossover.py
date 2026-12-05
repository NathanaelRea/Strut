#!/usr/bin/env python3
"""Measure the fiber history crossover on generated RC frames."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from heavy_lock import heavy_job

ROOT = Path(__file__).resolve().parents[1]
SIZES = [
    (1, 1, 2000),
    (1, 2, 1200),
    (1, 4, 600),
    (2, 2, 400),
    (2, 3, 300),
    (2, 5, 200),
    (3, 4, 120),
    (3, 5, 250),
    (3, 6, 205),
    (4, 5, 150),
    (4, 6, 120),
    (4, 7, 104),
    (4, 8, 90),
    (5, 6, 80),
    (4, 10, 70),
    (5, 8, 60),
    (6, 10, 40),
    (8, 12, 40),
]
LAYOUTS = {"banks": "0", "defer": "1"}
# Match FLOAT64_REDUCTION_WIDTH and the banked slot sizes used by the loader.
GROUP_WIDTH = 8
BANKED_SLOT_BYTES = {
    "Concrete02": 64,
    "Steel02": 168,
    "Concrete01": 96,
    "Concrete04": 128,
    "SteelMPF": 464,
    "Hysteretic": 144,
    "Steel4": 304,
}


def cache_bytes() -> int:
    path = Path("/sys/devices/system/cpu/cpu0/cache/index3/size")
    try:
        size = path.read_text().strip()
        count = int(size[:-1])
        if count > 0:
            return count * {"K": 1024, "M": 1024**2}[size[-1]]
    except (OSError, ValueError, KeyError):
        pass
    return 32 * 1024**2


def generate_case(path: Path, bays: int, stories: int, steps: int) -> None:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/gen_synthetic_case.py"),
            "rc_frame3d",
            "--bays",
            str(bays),
            "--bays-z",
            str(bays),
            "--stories",
            str(stories),
            "--steps",
            str(steps),
            "--system",
            "SparseSYM",
            "--name",
            path.stem,
            "--output",
            str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def fiber_history_counts(path: Path) -> tuple[int, int]:
    case = json.loads(path.read_text())
    materials = {material["id"]: material for material in case["materials"]}
    slot_bytes = {}
    for tag, definition in materials.items():
        kind = definition["type"]
        size = BANKED_SLOT_BYTES.get(kind, 0)
        if kind == "Steel4" and definition["params"]["values"][23] != 0:
            size += 96  # Active origins, cursor and the growable curve list header.
        slot_bytes[tag] = size
    counts = {}
    for section in case["sections"]:
        groups = {}
        for patch in section["params"]["patches"]:
            material = patch["material"]
            count = patch["num_subdiv_y"] * patch["num_subdiv_z"]
            groups[material] = groups.get(material, 0) + count
        for layer in section["params"]["layers"]:
            material = layer["material"]
            groups[material] = groups.get(material, 0) + layer["num_bars"]
        counts[section["id"]] = (
            sum(groups.values()),
            sum(
                (
                    count
                    if materials[material]["type"]
                    in ("Concrete04", "SteelMPF", "Hysteretic", "Steel4")
                    else (count + GROUP_WIDTH - 1) // GROUP_WIDTH * GROUP_WIDTH
                )
                * slot_bytes[material]
                for material, count in groups.items()
            ),
        )
    fibers = state_bytes = 0
    for element in case["elements"]:
        section_fibers, section_bytes = counts[element["section"]]
        fibers += element["num_int_pts"] * section_fibers
        state_bytes += element["num_int_pts"] * section_bytes
    return fibers, state_bytes


def run(
    binary: Path, case: Path, threads: int, layout: str, parent: Path
) -> tuple[float, dict]:
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        output = Path(directory) / "out"
        env = dict(
            os.environ,
            STRUT_THREADS=str(threads),
            STRUT_FIBER_DEFER_HISTORY=LAYOUTS[layout],
        )
        subprocess.run(
            [str(binary), "--input", str(case), "--output", str(output)],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        seconds = int((output / "analysis_time_us.txt").read_text()) / 1e6
        recorders = {
            p.relative_to(output): p.read_bytes() for p in output.rglob("*.out")
        }
        if seconds <= 0 or not recorders:
            raise RuntimeError(
                f"{case.stem} produced no analysis time or recorder output"
            )
        return seconds, recorders


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "binary", nargs="?", type=Path, default=ROOT / "build/strut/strut"
    )
    parser.add_argument("--threads", default="1,4,8")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    threads = [int(value) for value in args.threads.split(",")]
    if args.repeat < 1 or min(threads) < 1:
        parser.error("repeat and thread counts must be positive")

    directory = ROOT / ".tmp/fiber_history_crossover"
    directory.mkdir(parents=True, exist_ok=True)
    cache = cache_bytes()
    slowdown = mismatch = False
    faster_sizes = {thread_count: [] for thread_count in threads}
    measured_sizes = []
    with heavy_job("fiber history crossover"):
        print(
            f"Last-level cache: {cache / 2**20:g} MiB. Best of {args.repeat}.",
            flush=True,
        )
        print(
            "frame     fibers     MiB  thr   banks s   defer s    ratio   auto  same bytes   load",
            flush=True,
        )
        for bays, stories, steps in SIZES:
            name = f"{bays}x{bays}x{stories}"
            case = directory / f"rc_{name}.json"
            generate_case(case, bays, stories, steps)
            fibers, state = fiber_history_counts(case)
            measured_sizes.append(state / 2**20)
            policy = "defer" if 3 * state >= 2 * cache else "banks"
            for thread_count in threads:
                best = dict.fromkeys(LAYOUTS, float("inf"))
                expected = None
                same = True
                for repetition in range(args.repeat):
                    layouts = list(LAYOUTS)
                    if repetition % 2:
                        layouts.reverse()
                    for layout in layouts:
                        seconds, recorders = run(
                            args.binary.resolve(), case, thread_count, layout, directory
                        )
                        best[layout] = min(best[layout], seconds)
                        if expected is None:
                            expected = recorders
                        same &= recorders == expected
                ratio = best["defer"] / best["banks"]
                if ratio < 1:
                    faster_sizes[thread_count].append(state / 2**20)
                slowdown |= best[policy] > 1.05 * min(best.values())
                mismatch |= not same
                print(
                    f"{name:8} {fibers:9} {state / 2**20:7.1f} {thread_count:4}"
                    f" {best['banks']:9.3f} {best['defer']:9.3f} {ratio:8.3f}"
                    f" {policy:>6} {same!s:>11} {os.getloadavg()[0]:6.2f}",
                    flush=True,
                )
    largest = state / 2**20
    for thread_count, sizes in faster_sizes.items():
        sustained = next(
            (
                size
                for size in sizes
                if all(
                    measured in sizes for measured in measured_sizes if measured >= size
                )
            ),
            None,
        )
        print(
            f"{thread_count} threads: first defer win "
            f"{f'{sizes[0]:.1f} MiB' if sizes else 'none'}, sustained crossover "
            f"{f'{sustained:.1f} MiB' if sustained is not None else f'above {largest:.1f} MiB or unobserved'}"
        )
    return int(mismatch or (args.check and slowdown))


if __name__ == "__main__":
    raise SystemExit(main())
