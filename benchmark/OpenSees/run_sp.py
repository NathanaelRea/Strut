#!/usr/bin/env python3
"""Measure an eight-rank OpenSeesSP run of the grouped MegaTall benchmark."""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASE = "megatall_model1_40steps_umfpack"
SERIAL = ROOT / "benchmark/results-umfpack"
DONE = "MEGATALL_SP_COMPLETE"
RECORDERS = {
    "reaction.txt": (116, True),
    "storyx.txt": (128, True),
    "drift1.txt": (127, False),
}


def node_tags(line, start, end):
    tokens = line.split()
    return list(map(int, tokens[tokens.index(start) + 1 : tokens.index(end)]))


def prepare_model(source, output):
    tcl = source.read_text()
    story = re.search(r"^recorder Node -file storyx\.txt .+$", tcl, re.MULTILINE)
    drift = re.search(r"^recorder Drift -file drift1\.txt .+$", tcl, re.MULTILINE)
    if not story or not drift:
        raise ValueError("Expected the grouped MegaTall Tcl input")
    transient = re.search(
        r"^for \{set strut_tr_step 0\} "
        r"\{\$strut_tr_step < ([1-9][0-9]*) && \$strut_tr_ok == 0\} "
        r"\{incr strut_tr_step\} \{\n"
        r"[ \t]+set strut_tr_ok \[analyze 1 0\.02\]$",
        tcl,
        re.MULTILINE,
    )
    if not transient:
        raise ValueError("Expected the generated MegaTall transient loop at 0.02 s")
    recorder_times = [i / 10 for i in range(1, 11)] + [
        i / 50 for i in range(1, int(transient[1]) + 1)
    ]
    i_nodes = node_tags(drift[0], "-iNode", "-jNode")
    j_nodes = node_tags(drift[0], "-jNode", "-dof")
    if not drift[0].endswith("-dof 1 -perpDirn 3"):
        raise ValueError("Expected horizontal drift divided by vertical separation")
    story_nodes = node_tags(story[0], "-node", "-dof")
    tags = sorted(set(i_nodes + j_nodes + story_nodes))
    indices = {tag: i + 1 for i, tag in enumerate(tags)}
    heights = {}
    for tag, _, _, z in re.findall(
        r"^node (\d+) (\S+) (\S+) (\S+)$", tcl, re.MULTILINE
    ):
        if int(tag) in indices:
            heights[int(tag)] = float(z)
    pairs = [
        (indices[i], indices[j], 1.0 / abs(heights[j] - heights[i]))
        for i, j in zip(i_nodes, j_nodes, strict=True)
    ]
    tcl = tcl.replace(story[0] + "\n", "").replace(
        drift[0],
        "recorder Node -file drift_nodes.txt -precision 17 -time -node "
        + " ".join(map(str, tags))
        + " -dof 1 disp",
    )
    tcl, systems = re.subn(r"^system UmfPack$", "system Mumps", tcl, flags=re.MULTILINE)
    tcl, numberers = re.subn(
        r"^numberer (?:Plain|RCM)$", "numberer RCM", tcl, flags=re.MULTILINE
    )
    if systems != 2 or numberers != 2 or 'error "analysis failed"' not in tcl:
        raise ValueError(
            "Expected the two MegaTall analysis stages and failure handling"
        )
    # Destroy the first MUMPS instance before configuring the transient solver.
    tcl = tcl.replace("loadConst -time 0.0\n", "loadConst -time 0.0\nwipeAnalysis\n", 1)
    output.write_text(tcl + f"\nputs {DONE}\n")
    return tags, [indices[tag] for tag in story_nodes], pairs, recorder_times


def read_rows(path, response_cols, with_time, recorder_times):
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines()]
    if len(rows) != len(recorder_times) or any(
        len(row) != response_cols + with_time for row in rows
    ):
        raise ValueError(f"Unexpected recorder dimensions in {path}")
    for expected_time, row in zip(recorder_times, rows, strict=True):
        if not all(map(math.isfinite, row)):
            raise ValueError(f"Nonfinite recorder value in {path}")
        if with_time and not math.isclose(row[0], expected_time, abs_tol=1e-10):
            raise ValueError(f"Unexpected recorder time {row[0]} in {path}")
    return rows


def reconstruct(trial, tags, story_indices, pairs, recorder_times):
    rows = read_rows(trial / "drift_nodes.txt", len(tags), True, recorder_times)
    with (
        (trial / "storyx.txt").open("w") as story,
        (trial / "drift1.txt").open("w") as drift,
    ):
        for row in rows:
            story.write(
                " ".join(f"{row[index]:.6g}" for index in (0, *story_indices)) + "\n"
            )
            drift.write(
                " ".join(
                    f"{(row[j] - row[i]) * inverse:.6g}" for i, j, inverse in pairs
                )
                + "\n"
            )


def compare(trial, reference, recorder_times):
    differences = {}
    for name, (columns, timed) in RECORDERS.items():
        actual = read_rows(trial / name, columns, timed, recorder_times)
        expected = reference[name]
        pairs = [
            (a, b)
            for row, ref in zip(actual, expected, strict=True)
            for a, b in zip(row[timed:], ref[timed:], strict=True)
        ]
        peak = max(abs(b) for _, b in pairs)
        error = max(abs(a - b) for a, b in pairs)
        differences[name] = {
            "responses": len(pairs),
            "peak_absolute_difference": error,
            "reference_peak": peak,
            "peak_normalized_difference": error / peak
            if peak
            else (None if error else 0.0),
        }
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--solver", required=True, type=Path, help="Rebuilt OpenSeesSP executable"
    )
    parser.add_argument(
        "--mpiexec",
        required=True,
        type=Path,
        help="mpiexec from the pinned OpenSees environment",
    )
    parser.add_argument(
        "--input", type=Path, default=SERIAL / "tcl" / CASE / "model.tcl"
    )
    parser.add_argument("--reference", type=Path, default=SERIAL / "opensees" / CASE)
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="New directory for trial logs and results",
    )
    parser.add_argument("--ranks", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--timeout", type=float, default=600, help="Timeout per MPI run in seconds"
    )
    args = parser.parse_args()
    if min(args.ranks, args.repeat, args.timeout) <= 0 or not math.isfinite(
        args.timeout
    ):
        parser.error("ranks, repeat and timeout must be positive")
    output = args.output_root.resolve()
    output.mkdir(parents=True)
    model = output / "model.tcl"
    tags, story_indices, pairs, recorder_times = prepare_model(args.input, model)
    reference = {
        name: read_rows(args.reference / name, columns, timed, recorder_times)
        for name, (columns, timed) in RECORDERS.items()
    }
    limits = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    env = {
        **os.environ,
        **limits,
        "OMPI_MCA_accelerator": "null",
        "OMPI_MCA_btl": "self,sm",
    }
    env.pop("OPENBLAS_CORETYPE", None)
    command = [
        str(args.mpiexec.resolve()),
        "-n",
        str(args.ranks),
        str(args.solver.resolve()),
        str(model),
    ]
    trials = []
    for index in range(1, args.repeat + 1):
        trial = output / f"run-{index}"
        trial.mkdir()
        log = trial / "solver.log"
        start = time.perf_counter()
        with log.open("w") as stream:
            subprocess.run(
                command,
                cwd=trial,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
                check=True,
                timeout=args.timeout,
            )
        if DONE not in log.read_text().splitlines():
            raise RuntimeError(f"MegaTall analysis did not complete. See {log}")
        reconstruction_start = time.perf_counter()
        reconstruct(trial, tags, story_indices, pairs, recorder_times)
        finish = time.perf_counter()
        trials.append(
            {
                "wall_s": finish - start,
                "reconstruction_s": finish - reconstruction_start,
                "comparison": compare(trial, reference, recorder_times),
            }
        )
        print(f"Trial {index} took {trials[-1]['wall_s']:.3f} s", flush=True)
    times = [trial["wall_s"] for trial in trials]
    matched = all(
        group["peak_absolute_difference"] <= 1e-5 * group["reference_peak"]
        for trial in trials
        for group in trial["comparison"].values()
    )
    summary = {
        "matches_reference": matched,
        "peak_relative_tolerance": 1e-5,
        "command": command,
        "thread_limits": limits,
        "ranks": args.ranks,
        "reference": str(args.reference.resolve()),
        "response_rows": len(recorder_times),
        "times_s": times,
        "median_s": statistics.median(times),
        "trials": trials,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )

    if not matched:
        raise SystemExit(f"Recorder mismatch. See {output / 'summary.json'}")


if __name__ == "__main__":
    main()
