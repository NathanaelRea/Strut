#!/usr/bin/env python3
"""Profile generic fiber history on the generated RC frames (Linux, perf, GNU time).

Keep compact Steel02 bars in every frame and change only the two patch material
definitions. Run command_coverage.py --json first to check the pinned release.
Output includes raw flat perf histograms for auditing the symbol attribution.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from heavy_lock import heavy_job

ROOT = Path(__file__).resolve().parents[1]
FRAMES = {2: (6, 12, 200), 3: (5, 8, 60)}
CONTROL = "Concrete02+Steel02"


@dataclass(frozen=True)
class Material:
    kind: str
    params: dict
    symbols: tuple[str, ...]
    dims: tuple[int, ...] = (2, 3)
    base: str = ""


STEEL = {"Fy": 5.0, "E0": 4000.0, "b": 0.03, "R0": 18, "cR1": 0.925, "cR2": 0.15}
CALIBRATION = {
    "Concrete04": Material(
        "Concrete04",
        {"fpc": -5, "epsc0": -0.0025, "epscu": -0.02, "Ec": 4000},
        ("concrete04",),
    ),
    "Hysteretic": Material(
        "Hysteretic",
        {
            "values": [
                4,
                0.001,
                6,
                0.02,
                -4,
                -0.001,
                -6,
                -0.02,
                0.6,
                0.7,
                0.01,
                0.01,
                0.15,
            ]
        },
        ("hysteretic",),
    ),
    "SteelMPF": Material(
        "SteelMPF",
        {
            "fyp": 5,
            "fyn": 5,
            "E0": 4000,
            "bp": 0.03,
            "bn": 0.03,
            "R0": 18,
            "cR1": 0.925,
            "cR2": 0.15,
        },
        ("steel_mpf", "steelmpf"),
    ),
    "Steel4": Material(
        "Steel4",
        {
            "values": [
                5,
                4000,
                0.03,
                18,
                0.925,
                0.15,
                0.03,
                18,
                0.925,
                0.15,
                0,
                1,
                0,
                4,
                0.5,
                0,
                1,
                0,
                4,
                20,
                7,
                20,
                7,
                0,
                0,
            ]
        },
        ("steel4",),
    ),
}
CANDIDATES = {
    "ElasticPP": Material(
        "ElasticPP", {"E": 4000, "epsyP": 0.00025, "epsyN": -0.00025}, ("elastic_pp",)
    ),
    "ElasticPPGap": Material(
        "ElasticPPGap",
        {"E": 4000, "Fy": -5, "gap": 0.0001, "eta": 0.03},
        ("elastic_pp_gap",),
    ),
    "ElasticMultiLinear": Material(
        "ElasticMultiLinear",
        {
            "strains": [-0.02, -0.00022, 0, 0.00022, 0.02],
            "stresses": [-3, -0.88, 0, 0.88, 3],
        },
        ("multilinear",),
    ),
    "MultiLinear": Material(
        "MultiLinear",
        {"strains": [0.00022, 0.003, 0.02], "stresses": [0.88, 2, 3]},
        ("multilinear",),
    ),
    "Steel01 (iso)": Material(
        "Steel01",
        {"Fy": 5, "E0": 4000, "b": 0.03, "a1": 0.05, "a2": 1, "a3": 0.05, "a4": 1},
        ("steel01", "steel01_trial"),
        (2,),
    ),
    "Hardening": Material(
        "Hardening",
        {"E": 4000, "sigmaY": 5, "Hiso": 40, "Hkin": 85},
        ("hardening",),
        (2,),
    ),
    "Concrete06": Material(
        "Concrete06",
        {
            "fc": -5,
            "eo": -0.0025,
            "r": 2,
            "k": 1.2,
            "alphaC": 0.55,
            "fcr": 0.44,
            "ecr": 0.00015,
            "b": 0.45,
            "alphaT": 0.65,
        },
        ("concrete06",),
    ),
    "Concrete07": Material(
        "Concrete07",
        {
            "fpc": -5,
            "epsc0": -0.0025,
            "Ec": 4300,
            "fpt": 0.48,
            "epst0": 0.00013,
            "xcrp": 1.2,
            "xcrn": 2.4,
            "r": 3.5,
        },
        ("concrete07",),
    ),
    "ECC01": Material(
        "ECC01",
        {
            "values": [
                0.5,
                0.0002,
                0.74,
                0.015,
                0.03,
                -4.5,
                -0.0024,
                -0.007,
                1.4,
                1.8,
                1.4,
                1.7,
                0.45,
                0.4,
            ]
        },
        ("ecc01",),
    ),
    "Fatigue(Steel02)": Material(
        "Fatigue",
        {"E0": 0.191, "m": -0.458, "min": -0.1, "max": 0.1},
        ("fatigue", "steel02"),
        base="Steel02",
    ),
    "MinMax(Steel02)": Material(
        "MinMax", {"min": -0.025, "max": 0.025}, ("min_max", "steel02"), base="Steel02"
    ),
    "MinMax(Concrete02)": Material(
        "MinMax",
        {"min": -0.025, "max": 0.025},
        ("min_max", "concrete02"),
        base="Concrete02",
    ),
    "ConcreteCM": Material(
        "ConcreteCM",
        {
            "fpcc": -5,
            "epcc": -0.0025,
            "Ec": 4300,
            "rc": 5,
            "xcrn": 1.04,
            "ft": 0.42,
            "et": 0.00012,
            "rt": 1.5,
            "xcrp": 10000,
            # The standalone cyclic option fails to converge on these frames.
            "monotonic": 1,
            "gap_close": 0,
        },
        ("concrete_cm",),
    ),
    "ReinforcingSteel": Material(
        "ReinforcingSteel",
        {"values": [5, 8, 4000, 100, 0.012, 0.12]},
        ("reinforcing_steel",),
    ),
    "ConfinedConcrete01": Material(
        "ConfinedConcrete01",
        {
            "args": [
                "S1",
                5,
                4300,
                "-epscu",
                0.02,
                "-varub",
                12,
                0.4,
                3.5,
                60,
                29000,
                0.01,
                12,
                0.8,
            ]
        },
        ("confined_concrete01_trial",),
    ),
    "SteelMP": Material(
        "SteelMP",
        {
            "Fy": 5,
            "E0": 4000,
            "b": 0.03,
            "R0": 20,
            "cR1": 18.5,
            "cR2": 0.15,
            "a1": 0.012,
            "a2": 1.4,
        },
        ("steel_mp",),
    ),
    "Steel03": Material(
        "Steel03",
        {"values": [5, 4000, 0.03, 20, 0.925, 0.15, 0.03, 1, 0.04, 1]},
        ("steel03",),
    ),
    "SteelDRC": Material(
        "SteelDRC", {"values": [4000, 5, 0.12, 8, 0.015]}, ("steel_drc",)
    ),
    "ASDConcrete1D": Material(
        "ASDConcrete1D", {"E": 4300, "fc": 5, "ft": 0.48}, ("asd_concrete_1d",)
    ),
    "FRPConfinedConcrete02": Material(
        "FRPConfinedConcrete02",
        {"values": [-5, 4300, -0.0025, -7, -0.011, 0.52, 80, 1]},
        ("frp_confined_concrete02",),
    ),
    "ConcreteSakaiKawashima": Material(
        "ConcreteSakaiKawashima",
        {"values": [4300, -4.5, -0.002]},
        ("concrete_sakai_kawashima",),
    ),
    CONTROL: Material("Concrete02", {}, ("concrete02", "steel02")),
}
MATERIALS = CALIBRATION | CANDIDATES


def generate_frame(dim: int, args: argparse.Namespace, directory: Path) -> dict:
    bays, stories, steps = FRAMES[dim]
    if args.smoke:
        bays, stories, steps = 1, 2, 25
    path = directory / f"frame{dim}.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/gen_synthetic_case.py"),
            f"rc_frame{dim}d",
            "--bays",
            str(bays),
            "--bays-z",
            str(bays),
            "--stories",
            str(stories),
            "--steps",
            str(steps),
            "--fiber-subdiv",
            str(args.subdiv),
            "--system",
            "SparseSYM",
            "--peak-accel",
            str(args.peak_accel),
            "--output",
            str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return json.loads(path.read_text())


def material_model(frame: dict, name: str) -> dict:
    if name == CONTROL:
        return frame
    material = MATERIALS[name]
    definitions = [frame["materials"][2]]
    for original in frame["materials"][:2]:
        tag = original["id"]
        params = material.params.copy()
        if material.base:
            base = STEEL if material.base == "Steel02" else original["params"]
            definitions.append({"id": tag + 3, "type": material.base, "params": base})
            params["material"] = tag + 3
        definitions.append({"id": tag, "type": material.kind, "params": params})
    return {**frame, "materials": definitions}


def patch_fibers_by_section(frame: dict) -> dict[int, int]:
    """Count patch lanes, accounting for 2D coalescing by (material, y)."""
    patch_fibers = {}
    for section in frame["sections"]:
        patches = section["params"]["patches"]
        if frame["model"]["ndm"] == 3:
            count = sum(p["num_subdiv_y"] * p["num_subdiv_z"] for p in patches)
        else:
            rows = {
                (patch["material"], round(y, 9))
                for patch in patches
                for y in patch_centroids_y(patch)
            }
            count = len(rows)
        patch_fibers[section["id"]] = count
    return patch_fibers


def patch_centroids_y(patch: dict):
    vertices = [(patch[f"y_{key}"], patch[f"z_{key}"]) for key in "ijkl"]

    def point(u, v):
        weights = ((1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v)
        return tuple(
            sum(w * coord for w, coord in zip(weights, axis)) for axis in zip(*vertices)
        )

    ny, nz = patch["num_subdiv_y"], patch["num_subdiv_z"]
    for i in range(ny):
        u0, u1 = i / ny, (i + 1) / ny
        for j in range(nz):
            v0, v1 = j / nz, (j + 1) / nz
            points = [point(u0, v0), point(u1, v0), point(u1, v1), point(u0, v1)]
            twice_area = moment = 0.0
            for (y0, z0), (y1, z1) in zip(points, points[1:] + points[:1]):
                cross = y0 * z1 - y1 * z0
                twice_area += cross
                moment += (y0 + y1) * cross
            yield moment / (3 * twice_area)


def solver_args(binary: Path, model: Path, out: Path) -> list[str]:
    return [
        str(binary),
        "--backend",
        "cpu",
        "--input",
        str(model),
        "--output",
        str(out),
    ]


def solver_env(threads: int, generic: bool) -> dict[str, str]:
    env = dict(os.environ, STRUT_THREADS=str(threads), LC_ALL="C")
    for key in ("STRUT_FIBER_FLAT_HISTORY", "STRUT_FIBER_DEFER_HISTORY"):
        env.pop(key, None)
    if generic:
        env["STRUT_FIBER_FLAT_HISTORY"] = "0"
    return env


def run(
    binary: Path,
    model: Path,
    directory: Path,
    threads: int,
    generic: bool,
    timeout: int,
    profile: bool = False,
    counters: bool = False,
) -> dict:
    directory.mkdir(exist_ok=True)
    out = directory / "out"
    rss = directory / "rss.txt"
    perf_data = directory / "perf.data"
    stat_file = directory / "perf-stat.tsv"
    env = solver_env(threads, generic)
    solver = solver_args(binary, model, out)
    command = ["/usr/bin/time", "-f", "%M", "-o", str(rss), *solver]
    if counters:
        command = [
            "perf",
            "stat",
            "--no-big-num",
            "-x",
            "\t",
            "-o",
            str(stat_file),
            "-e",
            "cycles:u,instructions:u,cache-misses:u",
            "--",
            *command,
        ]
    if profile:
        command = [
            "perf",
            "record",
            "-q",
            "--clockid",
            "mono",
            "-e",
            "cpu-clock:u",
            "-F",
            "997",
            "-o",
            str(perf_data),
            "--",
            *solver,
        ]
    with (
        (directory / "run.log").open("w") as log,
        subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as proc,
    ):
        try:
            proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(proc.pid, signal.SIGKILL)
            raise
    if proc.returncode:
        log = (directory / "run.log").read_text().strip().splitlines()
        raise RuntimeError(f"exit {proc.returncode}: {' '.join(log[:5])}")
    phase = json.loads((out / "phase_times_us.json").read_text())
    progress = json.loads((out / "run_progress.json").read_text())
    if phase["analysis_us"] <= 0 or progress["status"] != "completed":
        raise RuntimeError(f"failed to complete analysis: {progress}")
    recorders = sorted(out.rglob("*roof_disp*"))
    if len(recorders) != 1:
        raise RuntimeError(f"expected one roof displacement recorder, got {recorders}")
    rows = recorders[0].read_text().splitlines()
    if not rows or any(
        re.search(r"\b(?:nan|inf)\b", row, re.IGNORECASE) for row in rows
    ):
        raise RuntimeError("roof recorder missing or nonfinite")
    return {
        "seconds": phase["analysis_us"] / 1e6,
        "rss_mib": None if profile else int(rss.read_text()) / 1024,
        "steps_recorded": len(rows),
        "roof": rows,
        "output_seconds": phase["output_write_us"] / 1e6,
        "load": os.getloadavg()[0],
        "perf_stat": read_perf_stat(stat_file) if counters else {},
    }


def read_perf_stat(path: Path) -> dict[str, int]:
    counts = {}
    for line in path.read_text().splitlines():
        columns = line.split("\t")
        if len(columns) > 2 and columns[0].isdigit():
            counts[columns[2]] = int(columns[0])
    return counts


# Count entries in a separate process to keep instrumentation out of timings
# and samples. In these frames both section definitions have the same patch
# count after planar coalescing. Count trial kernels, excluding deferred commit.
COUNT_SOURCE = """
const tally = Memory.alloc(4);
const native = new CModule(
    'extern volatile int count; void enter(void *ctx) { __atomic_fetch_add(&count, 1, __ATOMIC_RELAXED); }',
    {count: tally}, {toolchain: 'external'});
const matches = Process.mainModule.enumerateSymbols().filter(
    x => x.type === 'function' && x.name.startsWith(PREFIX)
         && !x.name.includes('commit_deferred=true'));
if (matches.length === 0)
    throw Error('No section kernel symbols in the Strut executable');
for (const address of new Set(matches.map(x => x.address.toString())))
    Interceptor.attach(ptr(address), native.enter);
let sent = false;
for (const name of ['open', 'fopen']) {
    Interceptor.attach(Module.getGlobalExportByName(name), {
        onEnter(args) {
            if (!sent && args[0].readUtf8String().endsWith('/analysis_time_us.txt')) {
                sent = true;
                send(tally.readU32());
            }
        }
    });
}
"""


def count_section_trials(
    binary: Path,
    case: Path,
    out: Path,
    dim: int,
    generic: bool,
    timeout: int,
    reference_roof: list[str],
    threads: int,
) -> int:
    import frida

    prefix = (
        "sections::fiber2d::_fiber_section2d_evaluate_trial"
        if dim == 2
        else "sections::fiber3d::_fiber_section3d_evaluate_indexed_trial"
    )
    device = frida.get_local_device()
    detached = threading.Event()
    messages = []
    pid = device.spawn(
        solver_args(binary, case, out), env=solver_env(threads, generic), stdio="pipe"
    )
    try:
        session = device.attach(pid)
        session.on("detached", lambda *_: detached.set())
        script = session.create_script(
            COUNT_SOURCE.replace("PREFIX", json.dumps(prefix))
        )
        script.on("message", lambda message, _: messages.append(message))
        script.load()
        device.resume(pid)
        if not detached.wait(timeout):
            raise RuntimeError(f"section trial count exceeded {timeout}s")
    finally:
        if not detached.is_set():
            device.kill(pid)
    counts = [msg["payload"] for msg in messages if msg["type"] == "send"]
    if len(counts) != 1 or counts[0] <= 0:
        raise RuntimeError(f"section counter did not complete: {messages}")
    roof_files = list(out.rglob("*roof_disp*"))
    if len(roof_files) != 1 or roof_files[0].read_text().splitlines() != reference_roof:
        raise RuntimeError(
            "section counter run did not reproduce the timed roof recorder"
        )
    return counts[0]


SAMPLE = re.compile(r"^\s*(\d+\.\d+):\s+(\d+)\s+[\da-f]+\s+(.*?)\s+\((.*)\)$")
EXIT = re.compile(r"^\s*(\d+\.\d+): PERF_RECORD_EXIT")
GENERIC_OPS = (
    "uniaxial_set_trial",
    "fiber_uniaxial_thermal_trial",
    "_commit_point",
    "_revert_point",
    "_commit_material_point",
    "_revert_material_point",
    "uniaxial_commit",
    "uniaxial_revert",
    "_apply_other_nonlinear_fallback",
)
MIXED_DISPATCH = ("_set_trial_component", "_set_trial_material")
SECTION_OPS = (
    "_evaluate_indexed_trial",
    "_evaluate_trial",
    "fiber_section2d_trial_resultants",
    "_fiber_section2d_commit_instances",
    "_fiber_section3d_store_runtime",
    "fiber_section2d_revert_trial",
    "fiber_section3d_revert_trial",
)
LIBM = ("pow", "log", "exp", "sinh", "cosh", "sqrt", "tanh", "cbrt", "hypot")


def bucket(symbol: str, dso: str, material: Material, banked: bool) -> str:
    # Signatures have template parameters and full argument names. Match only
    # the callee name, except for the owner of generated copy/destruct methods.
    name = symbol.split("[", 1)[0].split("(", 1)[0].lower()
    if "::materials::" in name:
        name = name[name.index("::materials::") + 2 :]
    if any(op in name for op in MIXED_DISPATCH):
        return "dispatch_mixed"
    if "unimaterialpointstate" in name or any(op in name for op in GENERIC_OPS):
        return "generic"
    if name.startswith("std::collections::list::list::"):
        if "#kgen.instref<materials::uniaxial::core::UniMaterialPointState" in symbol:
            return "generic"
        if any(
            f"#kgen.instref<materials::uniaxial::{token}::" in symbol
            for token in material.symbols
        ):
            return "history_copy"
    if name.startswith(("_int_mem", "__mem", "memcpy", "memmove", "memset")):
        return "copy_ambiguous"
    if "fiber_flat_history" in name:
        return "section"
    if "steel02" in name and "fiber" in name:
        return "section" if banked else "other_fiber"
    if any(op in name for op in SECTION_OPS):
        return "section"
    if any(
        f"::{token}::" in name or name.split("::")[-1].startswith(token)
        for token in material.symbols
    ):
        if any(op in name for op in ("__copyinit__", "__deinit__", "::reset_trial")):
            return "history_copy"
        return "arithmetic"
    if ("libm.so" in dso or name.startswith("std::math::")) and any(
        op in name for op in LIBM
    ):
        return "math_ambiguous"
    return "other"


def profile_summary(
    path: Path, run_result: dict, material: Material, banked: bool
) -> dict:
    report = subprocess.check_output(
        [
            "perf",
            "script",
            "--ns",
            "--show-task-events",
            "-F",
            "time,period,ip,sym,dso",
            "-i",
            str(path),
        ],
        text=True,
    ).splitlines()
    exits = [float(match[1]) for line in report if (match := EXIT.match(line))]
    if not exits:
        raise RuntimeError("perf did not capture the solver exit timestamp")
    stop = max(exits) - run_result["output_seconds"]
    start = stop - run_result["seconds"]
    symbols: dict[tuple[str, str], list[int]] = {}
    for line in report:
        match = SAMPLE.match(line)
        if match and start <= float(match[1]) <= stop:
            period = int(match[2])
            name = (match[3], match[4])
            counts = symbols.setdefault(name, [0, 0])
            counts[0] += period
            counts[1] += 1
    if not symbols:
        raise RuntimeError("no perf samples in the analysis window")
    histogram = []
    for (symbol, dso), (period, count) in sorted(
        symbols.items(), key=lambda entry: entry[1][0], reverse=True
    ):
        category = bucket(symbol, dso, material, banked)
        histogram.append(
            {
                "symbol": symbol,
                "dso": dso,
                "category": category,
                "period": period,
                "samples": count,
            }
        )

    return summarize_histogram(histogram)


def summarize_histogram(histogram: list[dict]) -> dict:
    buckets: dict[str, int] = {}
    for entry in histogram:
        category = entry["category"]
        buckets[category] = buckets.get(category, 0) + entry["period"]
    total = sum(buckets.values())
    arithmetic = buckets.get("arithmetic", 0) + buckets.get("math_ambiguous", 0)
    strict = buckets.get("generic", 0) + buckets.get("history_copy", 0)
    overhead = strict + sum(
        buckets.get(key, 0) for key in ("section", "copy_ambiguous", "dispatch_mixed")
    )
    target = overhead + arithmetic
    return {
        "samples": sum(entry["samples"] for entry in histogram),
        "buckets": buckets,
        "overhead_share": overhead / target if target else None,
        "strict_overhead_share": strict / target if target else None,
        "strict_ceiling": target / (target - strict) if target > strict else None,
        "ceiling": target / arithmetic if arithmetic else None,
        "analysis_overhead_share": overhead / total,
        "fiber_share": target / total,
        "symbols": histogram,
    }


def benchmark_case(
    args: argparse.Namespace, name: str, dim: int, frame: dict, directory: Path
) -> dict:
    directory.mkdir(exist_ok=True)
    case = directory / "case.json"
    case.write_text(json.dumps(material_model(frame, name)))
    layouts = ("generic", "default") if name in CALIBRATION else ("default",)
    patch_fibers = patch_fibers_by_section(frame)
    if args.count_evaluations and len(set(patch_fibers.values())) != 1:
        raise RuntimeError(
            "trial counts require the same patch lane count in each section"
        )
    result = {
        "material": name,
        "dim": dim,
        "elements": len(frame["elements"]),
        "patch_fibers": sum(
            patch_fibers[e["section"]] * e["num_int_pts"] for e in frame["elements"]
        ),
        "layouts": {},
    }
    expected = sum(stage["analysis"]["steps"] for stage in frame["analysis"]["stages"])
    reference_roof = None
    for layout in layouts:
        timings = {}
        for threads in (1, 8):
            runs = []
            for repeat in range(args.repeat):
                data = run(
                    args.binary,
                    case,
                    directory / f"{layout}-{threads}t-{repeat}",
                    threads,
                    layout == "generic",
                    args.timeout,
                    counters=args.perf_stat,
                )
                if data["steps_recorded"] != expected:
                    raise RuntimeError(
                        f"roof recorder has {data['steps_recorded']} rows, expected {expected}"
                    )
                roof = data.pop("roof")
                if reference_roof is None:
                    reference_roof = roof
                elif roof != reference_roof:
                    result["identical_roof"] = False
                runs.append(data)
            timings[str(threads)] = {
                "seconds": statistics.median(r["seconds"] for r in runs),
                "rss_mib": statistics.median(r["rss_mib"] for r in runs),
                "runs": runs,
            }
        result["layouts"][layout] = {"timings": timings}
        banked = (name in CALIBRATION and layout == "default") or name == CONTROL
        if not args.no_perf:
            profile_dir = directory / f"{layout}-perf"
            perf_run = run(
                args.binary,
                case,
                profile_dir,
                1,
                layout == "generic",
                args.timeout,
                profile=True,
            )
            if perf_run.pop("roof") != reference_roof:
                result["identical_roof"] = False
            result["layouts"][layout]["profile"] = profile_summary(
                profile_dir / "perf.data", perf_run, MATERIALS[name], banked
            )
        if args.count_evaluations:
            try:
                section_trials = count_section_trials(
                    args.binary,
                    case,
                    directory / f"{layout}-count",
                    dim,
                    layout == "generic",
                    args.timeout,
                    reference_roof,
                    args.count_threads,
                )
            except RuntimeError as error:
                result["layouts"][layout]["count_error"] = str(error)
                print(f"{name} {dim}D {layout}: {error}", file=sys.stderr, flush=True)
            else:
                evaluations = section_trials * next(iter(patch_fibers.values()))
                layout_result = result["layouts"][layout]
                analysis_ns = 1e9 * timings["1"]["seconds"] / evaluations
                layout_result.update(
                    count_threads=args.count_threads,
                    section_trials=section_trials,
                    patch_trial_evaluations=evaluations,
                    analysis_ns_per_patch_trial=analysis_ns,
                )
                if not banked and "profile" in layout_result:
                    profile = layout_result["profile"]
                    layout_result["attributed_fiber_ns_per_patch_trial"] = (
                        analysis_ns * profile["fiber_share"]
                    )
    result.setdefault("identical_roof", True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/strut/strut")
    parser.add_argument(
        "--coverage", type=Path, required=True, help="command_coverage.py JSON"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="write results JSON here"
    )
    parser.add_argument("--materials", nargs="+", choices=MATERIALS)
    parser.add_argument(
        "--dims", nargs="+", type=int, choices=FRAMES, default=list(FRAMES)
    )
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--subdiv", type=int, default=12)
    parser.add_argument("--peak-accel", type=float, default=0.4)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--smoke", action="store_true", help="use smaller frames to check convergence"
    )
    parser.add_argument(
        "--no-perf", action="store_true", help="time and validate frames only"
    )
    parser.add_argument(
        "--perf-stat",
        action="store_true",
        help="collect user-space cycles, instructions and cache misses in each timed run",
    )
    parser.add_argument(
        "--count-evaluations",
        action="store_true",
        help="count section kernel calls in a separate run (uv run --with frida)",
    )
    parser.add_argument(
        "--count-threads",
        type=int,
        choices=(1, 8),
        default=1,
        help="thread count for the counter run, 1 matches the ns/eval numerator",
    )
    args = parser.parse_args()
    if min(args.repeat, args.subdiv, args.timeout) < 1 or args.peak_accel <= 0:
        parser.error(
            "repeat, subdivisions, timeout and peak acceleration must be positive"
        )
    args.binary = args.binary.resolve()
    if args.count_evaluations and importlib.util.find_spec("frida") is None:
        parser.error("--count-evaluations requires uv run --with frida")
    coverage = json.loads(args.coverage.read_text())
    accepted = {
        name
        for entry in coverage["uniaxialMaterial"]
        if entry["supported"]
        for name in entry["names"]
        if name not in entry.get("unsupported_aliases", ())
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    payload = {
        "subdiv": args.subdiv,
        "peak_accel": args.peak_accel,
        "smoke": args.smoke,
        "results": rows,
    }
    with tempfile.TemporaryDirectory(
        prefix="fiber-material-triage-", dir=output.parent
    ) as temp:
        directory = Path(temp)
        checkpoint = directory / "results.json"

        def save_results() -> None:
            checkpoint.write_text(json.dumps(payload, indent=2) + "\n")
            checkpoint.replace(output)

        frames = {dim: generate_frame(dim, args, directory) for dim in args.dims}
        for index, name in enumerate(args.materials or MATERIALS):
            material = MATERIALS[name]
            missing = {material.kind, material.base} - accepted - {""}
            if missing:
                rows.append(
                    {
                        "material": name,
                        "skip": f"release/Strut coverage: {sorted(missing)}",
                    }
                )
                save_results()
                continue
            for dim in args.dims:
                if dim not in material.dims:
                    continue
                try:
                    row = benchmark_case(
                        args, name, dim, frames[dim], directory / f"{index}-{dim}"
                    )
                    for layout, data in row["layouts"].items():
                        timings = data["timings"]
                        print(
                            f"{name:24} {dim}D {layout:7} "
                            f"{timings['1']['seconds']:8.3f}s {timings['8']['seconds']:8.3f}s",
                            flush=True,
                        )
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    RuntimeError,
                    subprocess.SubprocessError,
                ) as error:
                    row = {"material": name, "dim": dim, "error": str(error)}
                    print(f"{name} {dim}D: {error}", file=sys.stderr, flush=True)
                rows.append(row)
                save_results()
        if not rows:
            save_results()
    return int(
        any(
            "error" in row
            or any("count_error" in v for v in row.get("layouts", {}).values())
            for row in rows
        )
    )


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with heavy_job("fiber_material_triage"):
        raise SystemExit(main())
