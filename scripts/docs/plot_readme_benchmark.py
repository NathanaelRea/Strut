#!/usr/bin/env python3
r"""Update the README benchmark and its light and dark charts.

To update the README from wall-time benchmark summaries, run:

    uv run scripts/docs/plot_readme_benchmark.py --results validation/summary.json \
        --large-results megatall/summary.json --large-results frames/summary.json \
        --umfpack-results megatall-umfpack/summary.json \
        --umfpack-8-results megatall-umfpack-8/summary.json \
        --hybrid-times megatall/hybrid-times.json

Use --sp-results instead of --umfpack-8-results to plot a verified OpenSeesSP run.

Without those arguments, regenerate the SVGs from the README's first table row.
"""

import argparse
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import plot_markdown_benchmarks as benchmark

GRAVITY_STEPS = benchmark.MEGATALL_GRAVITY_STEPS
LEGACY_EARTHQUAKE_STEPS = 30
DURATION_SUFFIX = re.compile(r", (\d+) earthquake steps$")
HYBRID_LABEL = benchmark.HYBRID_LABEL
GENERIC_HYBRID_LABEL = benchmark.GENERIC_HYBRID_LABEL
UMFPACK_8_LABEL = "OpenSees (8 cores)"
SP_LABEL = benchmark.OPENSEESSP_LABEL
LEGACY_SP_LABELS = ("OpenSeesSP (8 cores)", "OpenSeesSP (patched + optimized)")
LEGACY_HYBRID_LABELS = (
    "Strut Hybrid",
    "Hybrid (experimental)",
    "Strut Hybrid (CPU + GPU, experimental)",
)

MODELS = {
    benchmark.MEGATALL_CASE: "Mega-tall building",
    "rc_frame3d_force_5x5x8": "3D fiber frame, force-based",
    "rc_frame3d_disp_pdelta_5x5x8": "3D fiber frame, displacement-based with P-Delta",
}
TOWER = benchmark.MEGATALL_CASE

# Series colors per theme, checked for color-vision-deficient separation and
# contrast against GitHub's page background. Order: OpenSees, Strut on one
# thread, Strut on all threads, experimental hybrid.
THEMES = {
    "light": {
        "surface": "#ffffff",
        "bars": ("#1f77b4", "#a8390f", "#FF5A1F", "#008578"),
        "ink": "#1f2328",
        "muted": "#59636e",
        "grid": "#e6e8eb",
    },
    "dark": {
        "surface": "#0d1117",
        "bars": ("#3a8bd2", "#a8390f", "#f5581e", "#40c9b1"),
        "ink": "#f0f6fc",
        "muted": "#9198a1",
        "grid": "#262c36",
    },
}


def _seconds(cell: str) -> float:
    match = re.match(r"\s*([\d.,]+)\s*(s|ms|µs|ns)\b", cell)
    if not match:
        raise ValueError(f"no time in table cell {cell!r}")
    value = float(match.group(1).replace(",", ""))
    return value * dict(benchmark.TIME_UNITS)[match.group(2)]


def read_headline(readme: Path) -> tuple[str, list[tuple[str, float, str]]]:
    """Model name and (engine label, seconds, speedup) from the first table row."""
    text = readme.read_text(encoding="utf-8")
    _, marker, section = text.partition("<!-- readme-benchmark-performance:start -->")
    lines = (section if marker else text).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| Model |"))
    header = [cell.strip() for cell in lines[start].strip("|").split("|")]
    row = [cell.strip() for cell in lines[start + 2].strip("|").split("|")]
    matched = any(
        label in header for label in (UMFPACK_8_LABEL, SP_LABEL, *LEGACY_SP_LABELS)
    )
    hybrid_label = HYBRID_LABEL if matched else GENERIC_HYBRID_LABEL
    engines = [
        hybrid_label
        if name in (*LEGACY_HYBRID_LABELS, HYBRID_LABEL)
        else SP_LABEL
        if name in LEGACY_SP_LABELS
        else "OpenSees"
        if name == "opensees"
        else name
        for name in header[1:]
    ]
    baseline = _seconds(row[1])
    multi = next(
        (
            _seconds(row[header.index(label)])
            for label in (UMFPACK_8_LABEL, SP_LABEL, *LEGACY_SP_LABELS)
            if label in header
        ),
        baseline,
    )
    results = []
    for name, cell in zip(engines, row[1 : 1 + len(engines)], strict=True):
        seconds = _seconds(cell)
        speedup = re.search(r"\*\*([\d.]+x)\*\*|\(([\d.]+x slower|same time)\)", cell)
        results.append(
            (
                name,
                seconds,
                (speedup.group(2) or f"{speedup.group(1)} faster")
                if speedup
                else ""
                if name.startswith("OpenSees")
                else _comparison(
                    baseline if name == "Strut (1 core)" else multi, seconds
                ),
            )
        )
    return row[0], results


def _comparison(baseline: float, seconds: float) -> str:
    if seconds == baseline:
        return "same time"
    if seconds < baseline:
        return f"{baseline / seconds:.1f}x faster"
    return f"{seconds / baseline:.1f}x slower"


def _one_core_headline(models: dict) -> str:
    """Round the best one-core speedup across the tower and both frames."""
    speedups = {
        name: Decimal(str(times["opensees"]))
        / Decimal(str(times[benchmark.SINGLE_THREAD_KEY]))
        for name, (_, times) in models.items()
    }
    best = max(speedups, key=speedups.get)
    speedup = speedups[best]
    rounded = speedup.quantize(Decimal(1), rounding=ROUND_HALF_UP)
    if rounded < 2:
        return "**Nonlinear structural analysis benchmarked against OpenSees on one core.**"
    title = f"**Up to {rounded:,}× faster than OpenSees on one core.**"
    if best == TOWER:
        return title
    frame = {
        "rc_frame3d_force_5x5x8": "force-based frame",
        "rc_frame3d_disp_pdelta_5x5x8": "displacement-based frame with P-Delta",
    }[best]
    return f"{title}\n\nThe one-core speedup was {speedup:.1f}× on the {models[best][0]:,}-DOF {frame}."


def _load_summary(path: Path) -> dict:
    summary = benchmark.plot_benchmarks.load_summary(path)
    if not isinstance(summary, dict) or summary.get("mode") != "wall_time":
        raise ValueError(f"{path} must be a wall-time benchmark summary")
    if summary.get("failures"):
        raise ValueError(f"{path} contains benchmark failures")
    cases = summary.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path} has no benchmark cases")
    names = [case.get("name") if isinstance(case, dict) else None for case in cases]
    if any(not isinstance(name, str) or not name for name in names) or len(
        set(names)
    ) != len(names):
        raise ValueError(f"{path} must contain unique, named benchmark cases")
    return summary


def _require_times(case: dict, times: dict[str, float], keys: list[str]) -> None:
    if missing := [key for key in keys if key not in times]:
        raise ValueError(
            f"{case['name']} is missing valid timings for {', '.join(missing)}"
        )


def _strut_run_settings(summary: dict, revision: str) -> tuple[int, int]:
    metadata = summary["metadata"]
    runner = metadata["runner"]
    actual_revision = summary.get("git_rev") or (metadata.get("git") or {}).get("rev")
    if actual_revision != revision:
        raise ValueError(f"expected Strut revision {revision}, found {actual_revision}")
    threads = runner.get("strut_threads")
    repeat = runner.get("repeat")
    if not str(threads).isdigit() or int(threads) < 2:
        raise ValueError("Strut benchmarks must specify their multi-thread count")
    if type(repeat) is not int or repeat < 1:
        raise ValueError("Strut benchmarks must specify a positive repeat count")
    if summary.get("repeat", repeat) != repeat:
        raise ValueError("Strut summary and runner repeat counts must match")
    return int(threads), repeat


def _replace_region(readme: str, name: str, content: str) -> str:
    start = f"<!-- readme-benchmark-{name}:start -->"
    end = f"<!-- readme-benchmark-{name}:end -->"
    before, _, rest = readme.partition(start)
    _, _, after = rest.partition(end)
    if readme.count(start) != 1 or readme.count(end) != 1 or end not in rest:
        raise ValueError(
            f"README must contain one ordered pair of benchmark {name} markers"
        )
    return f"{before}{start}\n{content.rstrip()}\n{end}{after}"


def _update_readme(
    readme: Path,
    validation_path: Path,
    large_paths: list[Path],
    umfpack_path: Path,
    umfpack_8_path: Path | None = None,
    hybrid_times_path: Path | None = None,
    sp_path: Path | None = None,
) -> tuple[str, list[tuple[str, float, str]]]:
    if umfpack_8_path is not None and sp_path is not None:
        raise ValueError("Choose either an eight-core UmfPack run or an OpenSeesSP run")
    matched = umfpack_8_path is not None or sp_path is not None
    baseline_name = "OpenSeesSP" if sp_path else "OpenSees"
    eight_core_label = SP_LABEL if sp_path else UMFPACK_8_LABEL
    validation = _load_summary(validation_path)
    revision = validation.get("git_rev")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{7,40}", revision):
        raise ValueError(f"{validation_path} needs a benchmarked Git revision")
    threads, repeat = _strut_run_settings(validation, revision)
    keys = ["opensees", benchmark.SINGLE_THREAD_KEY, "strut"]
    hybrid_label = HYBRID_LABEL if matched else GENERIC_HYBRID_LABEL
    models = {}
    frame_repeat = None
    large = benchmark.load_large_summaries(large_paths, hybrid_times_path)
    umfpack = _load_summary(umfpack_path)
    benchmark.pair_megatall_results(
        large,
        umfpack,
        _load_summary(umfpack_8_path) if umfpack_8_path else None,
        sp_results=benchmark.load_sp_summary(sp_path) if sp_path else None,
    )
    if matched and threads != 8:
        raise ValueError(
            "Matched eight-core results require Strut measured with eight threads"
        )
    tower_revision = revision
    tower_repeat = repeat
    earthquake_steps = LEGACY_EARTHQUAKE_STEPS
    for path, summary in zip(large_paths, large, strict=True):
        if summary.get("mode") != "wall_time" or summary.get("failures"):
            raise ValueError(f"{path} must contain successful wall-time results")
        measured_revision = revision
        tower_steps = next(
            (
                steps
                for case in summary["cases"]
                if (steps := benchmark.megatall_earthquake_steps(case["name"]))
                is not None
            ),
            None,
        )
        if matched and tower_steps is not None:
            measured_revision = summary.get("git_rev") or summary.get(
                "metadata", {}
            ).get("git", {}).get("rev")
            if not isinstance(measured_revision, str) or not re.fullmatch(
                r"[0-9a-f]{7,40}", measured_revision
            ):
                raise ValueError(f"{path} needs a benchmarked Git revision")
            tower_revision = measured_revision
        measured_threads, measured_repeat = _strut_run_settings(
            summary, measured_revision
        )
        if measured_threads != threads:
            raise ValueError(f"{path} must match the validation run's thread count")
        for case in summary["cases"]:
            name = case["name"]
            if (
                tower_steps is not None
                and benchmark.megatall_earthquake_steps(name) is not None
            ):
                name = TOWER
                tower_repeat = measured_repeat
                earthquake_steps = tower_steps
            else:
                if frame_repeat is not None and measured_repeat != frame_repeat:
                    raise ValueError("Use the same repeat count for both frame models")
                frame_repeat = measured_repeat
            dofs = case.get("dofs")
            if name not in MODELS or name in models:
                raise ValueError(
                    f"unexpected or duplicate large-model case {name} at {path}"
                )
            if type(dofs) is not int or dofs <= 0:
                raise ValueError(f"{name} must specify its free DOFs")
            times = benchmark._case_times(case)
            _require_times(case, times, keys)
            models[name] = (dofs, times)
    if missing := MODELS.keys() - models.keys():
        raise ValueError(f"missing large-model cases: {', '.join(sorted(missing))}")

    tower_dofs, tower_times = models[TOWER]
    if not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", umfpack.get("generated_at", "")
    ):
        raise ValueError(
            f"{umfpack_path} must specify when the OpenSees run was measured"
        )

    count, _, totals = benchmark.validation_totals(validation)
    if not count or not all(key in totals for key in keys):
        raise ValueError(
            f"{validation_path} needs comparable cases with all three timings"
        )

    hybrid = tower_times.get(benchmark.HYBRID_KEY)
    table_keys = list(keys)
    if matched:
        table_keys.insert(2, benchmark.OPENSEES_8_KEY)
    if hybrid:
        table_keys.append(benchmark.HYBRID_KEY)
    duration_marker = (
        f", {earthquake_steps} earthquake steps"
        if earthquake_steps != LEGACY_EARTHQUAKE_STEPS
        else ""
    )
    table = benchmark._table(
        [
            "Model",
            "OpenSees (1 core)" if matched else "opensees",
            "Strut (1 core)",
            *([eight_core_label] if matched else []),
            f"Strut ({threads} cores)",
            *([hybrid_label] if hybrid else []),
        ],
        [
            [
                f"{label}, {models[name][0]:,} DOFs"
                + (duration_marker if name == TOWER else ""),
                *_readme_time_cells(models[name][1], table_keys),
            ]
            for name, label in MODELS.items()
        ]
        + [
            [
                f"Validation suite, {count} cases taking at least {benchmark.MIN_PUBLISHED_SECONDS:g} s, total",
                *_readme_time_cells(totals, table_keys),
            ]
        ],
    )
    baseline, multi = tower_times["opensees"], tower_times["strut"]
    chart_title = f"{MODELS[TOWER]}, {tower_dofs:,} DOFs"
    multi_baseline = tower_times.get(benchmark.OPENSEES_8_KEY, baseline)
    core_note = f", both with {threads} CPU threads" if matched else ""
    strut_note = "" if matched else f" on {threads} threads"
    if sp_path:
        core_note = " on eight MPI ranks"
        strut_note = " on eight CPU threads"
    workload = (
        f" over {GRAVITY_STEPS} gravity and {earthquake_steps} earthquake steps"
        if duration_marker
        else ""
    )
    speedup = Decimal(str(multi_baseline)) / Decimal(str(multi))
    headline = speedup.quantize(Decimal(1), rounding=ROUND_HALF_UP)
    title = f"**Nonlinear structural analysis benchmarked against {baseline_name} on MegaTall.**"
    if headline >= 2:
        title = f"**Nonlinear structural analysis, about {headline:,}× faster than {baseline_name} on MegaTall.**"
    base_text, multi_text = (
        _seconds_in_words(value) for value in (multi_baseline, multi)
    )
    intro = f"""{title}

On a [{tower_dofs:,}-DOF tower benchmark](#performance){workload}, Strut took {multi_text}{strut_note} versus {base_text} in {baseline_name}{core_note}. Speedups vary by model."""
    if sp_path:
        single = tower_times[benchmark.SINGLE_THREAD_KEY]
        single_comparison = _comparison(baseline, single).replace("x", "×")
        multi_comparison = _comparison(multi_baseline, multi).replace("x", "×")
        single_clause = (
            "matched OpenSees on one core"
            if baseline == single
            else f"was {single_comparison} than OpenSees on one core"
        )
        multi_clause = (
            "matched patched OpenSeesSP on eight cores"
            if multi_baseline == multi
            else f"was {multi_comparison} than patched OpenSeesSP on eight cores"
        )
        if single_clause.startswith("was ") and multi_clause.startswith("was "):
            multi_clause = multi_clause.removeprefix("was ")
        intro = f"""{_one_core_headline(models)}

On the [MegaTall benchmark](#performance){workload}, Strut {single_clause} and {multi_clause}. Speedups vary by model."""
    chart_names = {
        "opensees": "OpenSees (1 core)" if matched else "OpenSees",
        benchmark.SINGLE_THREAD_KEY: "Strut (1 core)",
        benchmark.OPENSEES_8_KEY: eight_core_label,
        "strut": f"Strut ({threads} cores)",
        benchmark.HYBRID_KEY: hybrid_label,
    }
    descriptions = []
    for key in table_keys:
        seconds = tower_times[key]
        reference = benchmark.comparison_baseline(key, tower_times, matched=matched)
        label = f"{chart_names[key]} {_chart_time(seconds, baseline)}"
        if reference is not None:
            label += f" ({_comparison(reference, seconds)})"
        descriptions.append(label)
    alt = (
        f"{chart_title}, wall time with recorders for {GRAVITY_STEPS} gravity and {earthquake_steps} earthquake steps. "
        + ", ".join(descriptions)
    )
    date = umfpack["generated_at"][:10]

    def run_description(count: int) -> str:
        return (
            f"median wall time over {count} runs"
            if count > 1
            else "wall time from one run"
        )

    if frame_repeat == tower_repeat == repeat:
        runs = run_description(repeat).capitalize()
    elif tower_repeat == repeat:
        runs = (
            f"MegaTall and validation results use {run_description(repeat)} per configuration. "
            f"Each frame result uses {run_description(frame_repeat)}"
        )
    else:
        runs = (
            f"MegaTall used {run_description(tower_repeat)}. The frame benchmarks used "
            f"{run_description(frame_repeat)}. The validation suite used {run_description(repeat)}"
        )
    shaking = f"{earthquake_steps} earthquake steps ({earthquake_steps * 0.02:g} s of shaking)"
    revision_note = (
        f" MegaTall used benchmark revision [`{tower_revision[:8]}`](https://github.com/NathanaelRea/Strut/commit/{tower_revision})."
        if tower_revision != revision
        else ""
    )
    table_text = "\n".join(table)
    matched_note = ""
    if sp_path:
        matched_note = (
            " We used UmfPack + Plain in standard OpenSees 3.8.0 on one core and Mumps + RCM in"
            " [patched OpenSeesSP 3.8.0](benchmark/README.md#openseessp-on-megatall)."
            " SP timing includes reconstructing displacements and drifts."
        )
        if hybrid:
            matched_note += " [Hybrid](docs/gpu.md) uses eight-core SP as its baseline."
    elif matched:
        matched_note = f" {benchmark.MEGATALL_OPENSEES_SETUP} CPU speedups use the matching OpenSees core count."
        if hybrid:
            matched_note += " Hybrid is compared with eight-core OpenSees."
    setup = (
        "Strut kept SparseSYM and RCM."
        if sp_path
        else "The tower uses SparseSYM in Strut and [UmfPack in OpenSees](benchmark/README.md#large-models)."
    )
    performance = f"""On the {tower_dofs:,}-DOF MegaTall tower, Strut took **{multi_text}**{strut_note} and {baseline_name} took **{base_text}**{core_note} for {GRAVITY_STEPS} gravity steps and {shaking}. {setup}{matched_note}

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-benchmark-dark.svg">
  <img alt="{alt}" src="docs/images/readme-benchmark-light.svg">
</picture>

{table_text}
{runs}. Times include startup, model construction, analysis and recorder output. Benchmark checkout [`{revision[:8]}`](https://github.com/NathanaelRea/Strut/commit/{revision}), tower measured {date} UTC.{revision_note}"""
    original = readme.read_text(encoding="utf-8")
    updated = _replace_region(original, "intro", intro)
    updated = _replace_region(updated, "performance", performance)
    readme.write_text(updated, encoding="utf-8")
    return read_headline(readme)


def _chart_time(seconds: float, baseline: float) -> str:
    return benchmark._format_time(seconds, max(seconds, baseline))


def _seconds_in_words(seconds: float) -> str:
    number = benchmark._format_time(seconds, 1).removesuffix(" s")
    whole, dot, fraction = number.partition(".")
    return f"{int(whole):,}{dot}{fraction} seconds"


def _readme_time_cells(times: dict[str, float], keys: list[str]) -> list[str]:
    cells = benchmark._time_cells(times, keys, ratios=False)
    for i, key in enumerate(keys[1:], start=1):
        baseline = benchmark.comparison_baseline(
            key, times, matched=benchmark.OPENSEES_8_KEY in keys
        )
        if key not in times or baseline is None:
            continue
        comparison = _comparison(baseline, times[key])
        ratio = comparison.removesuffix(" faster")
        cells[i] += f" (**{ratio}**)" if ratio != comparison else f" ({comparison})"
    return cells


def _font() -> str:
    names = {font.name for font in font_manager.fontManager.ttflist}
    return "Inter" if "Inter" in names else "DejaVu Sans"


def draw(
    title: str, times: list[tuple[str, float, str]], theme: dict, output: Path
) -> None:
    duration = DURATION_SUFFIX.search(title)
    earthquake_steps = int(duration[1]) if duration else LEGACY_EARTHQUAKE_STEPS
    title = DURATION_SUFFIX.sub("", title)
    plt.rcParams.update(
        {
            "font.family": _font(),
            "svg.fonttype": "path",  # text as outlines: looks the same everywhere
            "svg.hashsalt": "strut",  # stable ids, so unchanged charts diff clean
        }
    )
    hybrid = any(name in (HYBRID_LABEL, GENERIC_HYBRID_LABEL) for name, _, _ in times)
    sp = any(name == SP_LABEL for name, _, _ in times)
    matched = sp or any(name == UMFPACK_8_LABEL for name, _, _ in times)
    fig, ax = plt.subplots(
        figsize=(9.0, 4.7 if sp else 4.4 if matched else 3.8 if hybrid else 3.0),
        dpi=100,
    )
    fig.patch.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])

    labels = [
        name.replace(" (", "\n(", 1)
        if name in (HYBRID_LABEL, GENERIC_HYBRID_LABEL, SP_LABEL)
        else name
        for name, _, _ in times
    ]
    values = [seconds for _, seconds, _ in times]
    baseline = values[0]
    rows = range(len(values))
    colors = theme["bars"]
    if matched:
        colors = (*colors[:2], colors[0], *colors[2:])
    ax.barh(rows, values, height=0.62, color=colors, zorder=2)
    ax.invert_yaxis()

    top = max(values)
    ax.set_xlim(0, top * 1.02)
    pad = top * 0.012
    style = {"va": "center", "ha": "left", "fontsize": 12, "color": theme["ink"]}
    if hybrid or matched:
        fig.subplots_adjust(
            left=0.36 if sp else 0.32 if hybrid else 0.24,
            right=0.985,
            top=0.75,
            bottom=0.16 if sp else 0.11,
        )
    else:
        fig.subplots_adjust(left=0.17, right=0.985, top=0.71, bottom=0.12)

    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    for row, (_, seconds, speedup) in enumerate(times):
        if not speedup and (row == 0 or seconds >= top * 0.9):
            ax.text(
                seconds - pad,
                row,
                _chart_time(seconds, baseline),
                **{**style, "ha": "right", "color": "#ffffff", "fontweight": "bold"},
            )
            continue
        time_label = ax.text(
            seconds + pad, row, _chart_time(seconds, baseline), **style
        )
        if speedup:
            right_edge = time_label.get_window_extent(renderer).x1
            x = to_data.transform((right_edge, 0))[0] + 1.6 * pad
            ax.text(x, row, speedup, fontweight="bold", **style)

    ax.set_yticks(list(rows), labels, fontsize=12, color=theme["ink"])
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(axis="x", colors=theme["muted"], labelsize=10, length=0, pad=6)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f} s")
    ax.grid(axis="x", color=theme["grid"], linewidth=1, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.text(
        0.012,
        0.94,
        title,
        fontsize=15,
        fontweight="bold",
        color=theme["ink"],
        va="top",
    )
    subtitle = f"Wall time with recorders for {GRAVITY_STEPS} gravity + {earthquake_steps} earthquake steps."
    if sp:
        subtitle += " OpenSeesSP uses eight MPI ranks."
    elif matched and hybrid:
        subtitle += " Hybrid is compared with eight-core OpenSees."
    fig.text(0.012, 0.83, subtitle, fontsize=11, color=theme["muted"], va="top")
    if sp:
        footnote = "OpenSees solver and equation numbering were tuned for MegaTall."
        if hybrid:
            footnote += " Hybrid calibration ran before timing."
        fig.text(0.012, 0.045, footnote, fontsize=10, color=theme["muted"], va="bottom")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor=theme["surface"], metadata={"Date": None})
    plt.close(fig)
    # Matplotlib leaves spaces before line breaks in SVG path data.
    svg = output.read_text(encoding="utf-8")
    output.write_text(
        "\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="Supply all three results options to update the README.",
    )
    parser.add_argument("--readme", type=Path, default=REPO_ROOT / "README.md")
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "docs" / "images"
    )
    parser.add_argument("--results", type=Path, help="Validation wall-time summary")
    parser.add_argument(
        "--large-results",
        action="append",
        default=[],
        type=Path,
        help="Wall-time summary for standard MegaTall or synthetic frames (repeatable)",
    )
    parser.add_argument(
        "--umfpack-results", type=Path, help="OpenSees-only MegaTall UmfPack summary"
    )
    parallel = parser.add_mutually_exclusive_group()
    parallel.add_argument(
        "--umfpack-8-results",
        type=Path,
        help="Eight-core OpenSees MegaTall UmfPack summary",
    )
    parallel.add_argument(
        "--sp-results",
        type=Path,
        help="Verified eight-rank OpenSeesSP MegaTall summary",
    )
    parser.add_argument(
        "--hybrid-times",
        type=Path,
        help="JSON array of separately measured MegaTall hybrid wall times",
    )
    args = parser.parse_args()
    inputs = (args.results, args.large_results, args.umfpack_results)
    if (
        any(inputs) or args.umfpack_8_results or args.sp_results or args.hybrid_times
    ) and not all(inputs):
        parser.error(
            "--results, --large-results and --umfpack-results are required together"
        )
    try:
        if all(inputs):
            title, times = _update_readme(
                args.readme,
                *inputs,
                args.umfpack_8_results,
                args.hybrid_times,
                args.sp_results,
            )
        else:
            title, times = read_headline(args.readme)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    for name, theme in THEMES.items():
        draw(title, times, theme, args.output_dir / f"readme-benchmark-{name}.svg")


if __name__ == "__main__":
    main()
