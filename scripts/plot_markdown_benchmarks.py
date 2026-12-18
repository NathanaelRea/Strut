#!/usr/bin/env python3
"""Write docs/benchmark-opensees-examples.md from benchmark summaries.

The page groups the validation suite by source and OpenSees wall time, with recorders enabled.
"""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

import plot_benchmarks
from plot_constants import (
    MOJO_ORANGE,
    MOJO_ORANGE_SINGLE_THREAD,
    OPENSEES_BLUE,
    OPENSEESMP_GREEN,
)

SINGLE_THREAD_KEY = "strut_single_thread"
HYBRID_KEY = "strut_hybrid"
GENERIC_HYBRID_LABEL = "Strut Hybrid (CPU + GPU, experimental)"
HYBRID_LABEL = "Strut Hybrid (8 cores + GPU, experimental)"
MEGATALL_OPENSEES_SETUP = (
    "The fastest OpenSees configuration tested on this tower used UmfPack, Plain equation"
    " numbering and the original grouping for the three retained recorders."
    " The original Model 1 input used SparseSYM and RCM."
)
OPENSEES_8_KEY = "opensees_8_cores"
OPENSEESSP_LABEL = "OpenSeesSP (8 cores, patched)"
ENGINE_KEYS = (
    "opensees",
    "openseesmp",
    SINGLE_THREAD_KEY,
    OPENSEES_8_KEY,
    "strut",
    HYBRID_KEY,
)
ENGINE_COLORS = {
    "opensees": OPENSEES_BLUE,
    OPENSEES_8_KEY: "#38689e",
    "openseesmp": OPENSEESMP_GREEN,
    SINGLE_THREAD_KEY: MOJO_ORANGE_SINGLE_THREAD,
    "strut": MOJO_ORANGE,
    HYBRID_KEY: "#008578",
}
EXAMPLE_PREFIX = "opensees_example_"
# Mermaid draws a short stub for a zero bar. A last, unnamed series in this
# color covers the stubs, and an unnamed series is left out of the legend.
MASK_COLOR = "#808080"
# Mermaid needs every x label to be unique. Bars that carry no label get a
# run of zero-width spaces: unique, and invisible in the chart.
HIDDEN_LABEL_CHAR = chr(0x200B)
# Cases where every engine finishes faster than this are left off the page:
# below it start-up and timer noise swamp the difference.
MIN_PUBLISHED_SECONDS = 1.0
WALL_TIME_DESCRIPTION = (
    "Wall time includes process startup, input processing, analysis and recorder output. "
    "Repeated runs are reported as medians."
)
MEGATALL_CASE = "megatall_model1_40steps"
MEGATALL_GRAVITY_STEPS = 10
MEGATALL_PYTHON_HEADING = "#### Solver JSON as Python"
# (heading, lower bound on the OpenSees time in seconds, has a chart). Every
# published case has some engine at or above MIN_PUBLISHED_SECONDS, so the
# last band takes the rest.
EXAMPLE_GROUPS = (
    ("Over one second", 1.0, True),
    ("Under one second", 0.0, True),
)


def _is_time(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _case_times(case: dict) -> dict[str, float]:
    """Median wall time in seconds per engine, for the engines this case was run on."""
    times = {}
    for key in ENGINE_KEYS:
        seconds = plot_benchmarks._case_time_seconds(case, key)
        if _is_time(seconds):
            times[key] = seconds
    return times


def _is_published(times: dict[str, float]) -> bool:
    """A case with no timings stays, so missing results are not hidden as fast."""
    return not times or max(times.values()) >= MIN_PUBLISHED_SECONDS


def _published(
    rows: list[tuple[dict, dict[str, float]]],
) -> tuple[list[tuple[dict, dict[str, float]]], int]:
    """The rows worth publishing, and how many were left out."""
    kept = [(case, times) for case, times in rows if _is_published(times)]
    return kept, len(rows) - len(kept)


def _omitted_sentence(omitted: int) -> str:
    if not omitted:
        return ""
    cases = "case" if omitted == 1 else "cases"
    unit, scale = _time_unit(MIN_PUBLISHED_SECONDS)
    return (
        f"{omitted} more {cases} ran under "
        f"{MIN_PUBLISHED_SECONDS / scale:g} {unit} on every engine and are left out."
    )


TIME_UNITS = (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9))


def _time_unit(seconds: float) -> tuple[str, float]:
    """The largest unit in which `seconds` is at least 1."""
    for unit, scale in TIME_UNITS:
        if seconds >= scale or math.isclose(seconds, scale, rel_tol=1e-12):
            return unit, scale
    return TIME_UNITS[-1]


def _format_time(seconds, unit_of=None) -> str:
    """About three significant figures, in the unit that suits `unit_of`
    (default: the value itself). A table row passes its largest time, so
    the whole row reads in one unit."""
    if not _is_time(seconds):
        return "n/a"
    unit, scale = _time_unit(unit_of if _is_time(unit_of) else seconds)
    value = seconds / scale
    if unit in ("µs", "ns"):
        decimals = 0
    elif value >= 100:
        decimals = 1 if unit == "s" else 0
    else:
        decimals = 1 if value >= 10 else 2 if value >= 1 else 3
    return f"{value:.{decimals}f} {unit}"


def _ratio(base, value) -> str:
    """`7.4x faster`, `1.6x slower`, or `same` within 5%: `value` against `base`."""
    if not (_is_time(base) and _is_time(value)):
        return "n/a"
    if max(base, value) / min(base, value) < 1.05:
        return "same"
    if value < base:
        return f"{base / value:.1f}x faster"
    return f"{value / base:.1f}x slower"


def _strut_threads(summary: dict) -> str:
    metadata = summary.get("metadata") or {}
    threads = (metadata.get("runner") or {}).get("strut_threads")
    if isinstance(threads, str) and threads.isdigit():
        return threads
    cores = (metadata.get("platform") or {}).get("physical_cores")
    return str(cores) if cores else ""


def _engine_names(summary: dict, keys: list[str]) -> dict[str, str]:
    """Chart and table names. The threaded pass is `strut-<threads>` when a
    single-thread pass was measured beside it, and plain `strut` otherwise."""
    names = {"opensees": "opensees", "openseesmp": "openseesmp", "strut": "strut"}
    if HYBRID_KEY in keys:
        names[HYBRID_KEY] = (
            HYBRID_LABEL if _strut_threads(summary) == "8" else GENERIC_HYBRID_LABEL
        )
    if SINGLE_THREAD_KEY in keys:
        names[SINGLE_THREAD_KEY] = "strut"
        names["strut"] = f"strut-{_strut_threads(summary) or 'mt'}"
    if OPENSEES_8_KEY in keys:
        names.update(
            {
                "opensees": "OpenSees (1 core)",
                SINGLE_THREAD_KEY: "Strut (1 core)",
                OPENSEES_8_KEY: (
                    OPENSEESSP_LABEL
                    if summary.get("megatall_openseessp")
                    else "OpenSees (8 cores)"
                ),
                "strut": "Strut (8 cores)",
            }
        )
    return names


def _engine_key_sentence(summary: dict, keys: list[str]) -> str:
    if SINGLE_THREAD_KEY not in keys:
        return ""
    threads = _strut_threads(summary)
    names = _engine_names(summary, keys)
    threaded = f"on {threads} threads" if threads else "on all cores"
    return (
        f"`opensees` is OpenSees, `strut` is Strut on one thread, and "
        f"`{names['strut']}` is Strut {threaded}."
    )


def _axis_setup(max_seconds: float) -> tuple[str, float, str]:
    """Unit label, seconds per unit, and the y-axis upper bound as text."""
    unit, scale = _time_unit(max_seconds)
    top = max_seconds / scale * 1.1
    digits = max(0, 2 - math.floor(math.log10(top))) if top > 0 else 0
    return unit, scale, f"{top:.{digits}f}"


def _mermaid_chart(
    *,
    title: str,
    x_labels: list[str],
    series: list[tuple[str, str, list[float]]],
    unit: str,
    axis_top: str,
    height: int,
) -> list[str]:
    """`series` is (legend name or "", color, values). The mask goes last."""
    palette = [color for _, color, _ in series] + [MASK_COLOR]
    lines = [
        "```mermaid",
        "---",
        "config:",
        "  xyChart:",
        f"    height: {height}",
        "  themeVariables:",
        "    xyChart:",
        f"      plotColorPalette: '{', '.join(palette)}'",
        "---",
        "xychart-beta",
        f"    title {json.dumps(title, ensure_ascii=False)}",
        "    x-axis ["
        + ", ".join(json.dumps(label, ensure_ascii=False) for label in x_labels)
        + "]",
        f'    y-axis "Wall time ({unit})" 0 --> {axis_top}',
    ]
    for name, _, values in series:
        title_part = f"{json.dumps(name)} " if name else ""
        formatted = ", ".join(f"{v:.3f}" if v else "0" for v in values)
        lines.append(f"    bar {title_part}[{formatted}]")
    lines.append(f"    bar [{', '.join('0' for _ in x_labels)}]")
    lines.append("```")
    return lines


def _single_case_chart(title: str, times: dict[str, float], names: dict) -> list[str]:
    """One bar per engine, labelled with the engine and its speedup."""
    keys = [key for key in ENGINE_KEYS if key in times]
    unit, scale, axis_top = _axis_setup(max(times.values()))
    x_labels = []
    for key in keys:
        label = names[key]
        baseline = comparison_baseline(key, times, matched=OPENSEES_8_KEY in times)
        if baseline is not None and (key != HYBRID_KEY or OPENSEES_8_KEY in times):
            label += f" ({_ratio(baseline, times[key])})"
        x_labels.append(label)
    series = [
        (
            "",
            ENGINE_COLORS[key],
            [times[key] / scale if other == key else 0.0 for other in keys],
        )
        for key in keys
    ]
    return _mermaid_chart(
        title=title,
        x_labels=x_labels,
        series=series,
        unit=unit,
        axis_top=axis_top,
        height=320,
    )


def _group_chart(
    title: str, rows: list[dict[str, float]], keys: list[str], names: dict
) -> list[str]:
    """Every case gets one slot per engine, then a gap. The case number sits
    under the middle slot. A legend names the engines."""
    peak = max(max(times.get(key, 0.0) for key in keys) for times in rows)
    unit, scale, axis_top = _axis_setup(peak)
    x_labels: list[str] = []
    values: dict[str, list[float]] = {key: [] for key in keys}
    hidden = 0
    label_slot = len(keys) // 2
    for index, times in enumerate(rows):
        slots = len(keys) + (1 if index < len(rows) - 1 else 0)
        for slot in range(slots):
            if slot == label_slot:
                x_labels.append(str(index + 1))
            else:
                hidden += 1
                x_labels.append(HIDDEN_LABEL_CHAR * hidden)
            for key in keys:
                on = slot < len(keys) and keys[slot] == key
                values[key].append(times.get(key, 0.0) / scale if on else 0.0)
    return _mermaid_chart(
        title=title,
        x_labels=x_labels,
        series=[(names[key], ENGINE_COLORS[key], values[key]) for key in keys],
        unit=unit,
        axis_top=axis_top,
        height=380,
    )


def _environment_lines(summary: dict) -> list[str]:
    metadata = summary.get("metadata") or {}
    platform = metadata.get("platform") or {}
    cpu = platform.get("cpu_model")
    if not cpu:
        return []
    build = metadata.get("build") or {}
    parts = [f"{cpu} ({platform.get('physical_cores')} cores)"]
    if build.get("opensees_version"):
        parts.append(f"OpenSees {build['opensees_version']}")
    if build.get("mojo_version"):
        parts.append(str(build["mojo_version"]))
    generated_at = summary.get("generated_at")
    date = generated_at[:10] if isinstance(generated_at, str) else ""
    return [
        f"Measured {date} on {', '.join(parts)}.",
        "",
    ]


def _opensees_thread_settings(summary: dict) -> str:
    runner = (summary.get("metadata") or {}).get("runner") or {}
    thread_env = runner.get("opensees_thread_env") or {}
    return " and ".join(f"`{name}={value}`" for name, value in thread_env.items())


def _runs_phrase(summary: dict) -> str:
    """How each time in this summary was taken, or "" when the run did not say."""
    repeat = ((summary.get("metadata") or {}).get("runner") or {}).get("repeat")
    if not isinstance(repeat, int):
        return ""
    return (
        f"Median of {repeat} runs per engine." if repeat > 1 else "One run per engine."
    )


def _table(headers: list[str], rows: list[list[str]], left: int = 1) -> list[str]:
    """Markdown table; the first `left` columns are left-aligned."""
    align = ["---" if i < left else "---:" for i in range(len(headers))]
    return [
        f"| {' | '.join(headers)} |",
        f"| {' | '.join(align)} |",
        *[f"| {' | '.join(row)} |" for row in rows],
        "",
    ]


def comparison_baseline(
    key: str, times: dict[str, float], *, matched: bool
) -> float | None:
    if key in ("opensees", OPENSEES_8_KEY):
        return None
    if matched and key in ("strut", HYBRID_KEY):
        return times.get(OPENSEES_8_KEY)
    return times.get("opensees")


def _time_cells(times: dict[str, float], keys: list[str], ratios: bool) -> list[str]:
    """One cell per engine, all in the unit of the row's largest time. With
    `ratios`, the Strut cells also carry their speedup over OpenSees."""
    cells = []
    row_max = max(times.values(), default=None)
    for key in keys:
        if key in (HYBRID_KEY, OPENSEES_8_KEY) and key not in times:
            cells.append("—")
            continue
        text = _format_time(times.get(key), row_max)
        baseline = comparison_baseline(key, times, matched=OPENSEES_8_KEY in keys)
        if (
            ratios
            and baseline is not None
            and key in (SINGLE_THREAD_KEY, "strut", HYBRID_KEY)
        ):
            ratio = _ratio(baseline, times.get(key))
            text += f" (**{ratio}**)" if ratio.endswith("faster") else f" ({ratio})"
        cells.append(text)
    return cells


def _large_cases(summary: dict) -> list[tuple[dict, dict[str, float]]]:
    return [
        (case, times)
        for case in summary.get("cases", [])
        if (times := _case_times(case))
    ]


def megatall_earthquake_steps(name: str) -> int | None:
    match = re.fullmatch(r"megatall_model1_(40|410)steps", name)
    return int(match[1]) - MEGATALL_GRAVITY_STEPS if match else None


def load_sp_summary(path: Path) -> dict:
    """Read verified wall times from the eight-rank MegaTall run."""
    summary = plot_benchmarks.load_summary(path)
    if (
        not isinstance(summary, dict)
        or summary.get("matches_reference") is not True
        or type(summary.get("ranks")) is not int
        or summary["ranks"] != 8
    ):
        raise ValueError(
            f"{path} must report an eight-rank OpenSeesSP run that matches the reference"
        )
    times = summary.get("times_s")
    if (
        not isinstance(times, list)
        or len(times) not in (1, 3)
        or any(isinstance(value, bool) or not _is_time(value) for value in times)
    ):
        raise ValueError(
            f"{path} must contain one or three positive OpenSeesSP wall times"
        )
    result = {"times_s": times, "median_s": median(times)}
    step_counts = []
    if "response_rows" in summary:
        step_counts.append(summary["response_rows"])
    for trial in summary.get("trials", []):
        responses = trial.get("comparison", {}).get("reaction.txt", {}).get("responses")
        if responses is not None:
            # The grouped MegaTall reaction recorder has 116 columns per row.
            if type(responses) is not int or responses % 116:
                raise ValueError(f"{path} reports an invalid MegaTall reaction count")
            step_counts.append(responses // 116)
    if step_counts:
        total = step_counts[0]
        if any(
            type(count) is not int or count <= 0 or count != total
            for count in step_counts
        ):
            raise ValueError(
                f"{path} reports invalid or conflicting MegaTall step counts"
            )
        result["total_steps"] = total
    return result


def pair_megatall_results(
    large_summaries: list[dict],
    umfpack: dict,
    umfpack_8: dict | None = None,
    *,
    sp_results: dict | None = None,
) -> None:
    """Pair the independently timed engines in memory, leaving raw summaries intact."""
    if umfpack_8 is not None and sp_results is not None:
        raise ValueError("Choose one eight-core OpenSees baseline")
    matched = umfpack_8 is not None or sp_results is not None
    towers = [
        (summary, case)
        for summary in large_summaries
        for case in summary["cases"]
        if megatall_earthquake_steps(case["name"]) is not None
    ]
    if len(towers) != 1:
        raise ValueError("Expected one standard MegaTall case")
    summary, tower = towers[0]
    earthquake_steps = megatall_earthquake_steps(tower["name"])

    def open_sees_result(source: dict, threads: int | None = None) -> dict:
        if len(source["cases"]) != 1:
            raise ValueError("Expected one MegaTall UmfPack case")
        reference = source["cases"][0]
        if (
            reference["name"] != tower["name"] + "_umfpack"
            or source.get("mode") != "wall_time"
            or source.get("failures")
            or set(_case_times(reference)) != {"opensees"}
            or reference.get("dofs") != tower["dofs"]
            or reference.get("group_tcl_recorders", False)
            != tower.get("group_tcl_recorders", False)
            or "strut" not in _case_times(tower)
            or source["repeat"] != summary["repeat"]
        ):
            raise ValueError(
                "Expected matching MegaTall wall times with OpenSees-only UmfPack results"
            )
        if threads is not None:
            settings = (
                source.get("metadata", {})
                .get("runner", {})
                .get("opensees_thread_env", {})
            )
            if any(
                settings.get(key) != str(threads)
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            ):
                raise ValueError(
                    f"Expected OpenSees summary measured with {threads} threads"
                )
        return reference["opensees"]

    single = open_sees_result(umfpack, 1 if matched else None)
    if matched:
        if _strut_threads(summary) != "8" or SINGLE_THREAD_KEY not in _case_times(
            tower
        ):
            raise ValueError(
                "Matched results require both one-core and eight-core Strut times"
            )
        if sp_results is not None:
            if summary["repeat"] != len(sp_results["times_s"]) or not tower.get(
                "group_tcl_recorders"
            ):
                raise ValueError(
                    "SP comparison requires a grouped Strut run and matching repeat count"
                )
            total_steps = earthquake_steps + MEGATALL_GRAVITY_STEPS
            # Only the original short benchmark predates step counts.
            if sp_results.get("total_steps", 40) != total_steps:
                raise ValueError(
                    "OpenSeesSP and Strut must run the same MegaTall step count"
                )
            tower[OPENSEES_8_KEY] = sp_results
            summary["megatall_openseessp"] = True
        elif umfpack_8 is not None:
            tower[OPENSEES_8_KEY] = open_sees_result(umfpack_8, 8)
    tower["opensees"] = single
    version = umfpack.get("metadata", {}).get("build", {}).get("opensees_version")
    if version:
        summary.setdefault("metadata", {}).setdefault("build", {})[
            "opensees_version"
        ] = version
    layout = (
        "the three original grouped Tcl recorders for base reactions, story displacements and drifts"
        if tower.get("group_tcl_recorders")
        else "recorders enabled"
    )
    tower["notes"] = (
        f"MegaTall Model 1 ran {MEGATALL_GRAVITY_STEPS} gravity and {earthquake_steps} earthquake steps with {layout}. "
        "OpenSees used UmfPack and Strut used SparseSYM."
    )
    if sp_results is not None:
        tower["notes"] = (
            f"MegaTall Model 1 ran {MEGATALL_GRAVITY_STEPS} gravity and {earthquake_steps} earthquake steps. We tuned the OpenSees input "
            "for the fastest matching runs we tested. Standard OpenSees used UmfPack and Plain "
            "on one core. Strut kept SparseSYM and RCM. Both used three grouped recorders."
            " The eight-core baseline uses patched OpenSeesSP with Mumps and RCM on eight MPI ranks. "
            "METIS partitioned the model automatically. Drift is reconstructed from nodal displacements. See the "
            "[OpenSeesSP setup](../benchmark/README.md#openseessp-on-megatall). "
            "Eight-core speedups use OpenSeesSP as the baseline."
        )
        if HYBRID_KEY in tower:
            tower["notes"] += (
                " Hybrid uses the same baseline. We calibrated Hybrid before timing."
            )
    elif umfpack_8 is not None:
        tower["notes"] += (
            f" {MEGATALL_OPENSEES_SETUP} OpenSees used the indicated OpenBLAS thread limits."
            " CPU speedups use the matching OpenSees core count."
        )
        if HYBRID_KEY in tower:
            tower["notes"] += " Strut Hybrid is compared with eight-core OpenSees."


def _megatall_python_lines(existing: str) -> list[str]:
    """Read the hand-maintained historical MegaTall subsection."""
    _, _, large_models = existing.partition("\n## Large models\n")
    large_models = large_models.split("\n## ", 1)[0]
    for section in large_models.split("\n### ")[1:]:
        name, _, body = section.partition("\n")
        if megatall_earthquake_steps(name.strip("`")) is None:
            continue
        _, heading, body = body.partition(f"\n{MEGATALL_PYTHON_HEADING}\n")
        if heading:
            subsection = body.split("\n#### ", 1)[0].rstrip("\n")
            return [MEGATALL_PYTHON_HEADING, *subsection.split("\n"), ""]
    return []


def _large_model_lines(summary: dict, megatall_python: list[str]) -> list[str]:
    """One chart per case: every large model has its own time scale."""
    runs = _runs_phrase(summary)
    lines: list[str] = []
    for case, times in _large_cases(summary):
        name = str(case.get("name"))
        names = _engine_names(summary, list(times))
        dofs = case.get("dofs")
        facts = [f"{dofs:,} free DOFs."] if isinstance(dofs, int) else []
        if runs:
            facts.append(runs)
        notes = case.get("notes")
        if isinstance(notes, str) and notes:
            facts.append(notes)
        lines.extend([f"### `{name}`", ""])
        if facts:
            lines.extend([" ".join(facts), ""])
        lines.extend([*_single_case_chart(name, times, names), ""])
        if megatall_python and megatall_earthquake_steps(name) is not None:
            historical_note = (
                "This historical comparison used 10 gravity and 30 earthquake steps."
            )
            if name != MEGATALL_CASE and historical_note not in megatall_python:
                lines.extend(
                    [megatall_python[0], "", historical_note, *megatall_python[1:]]
                )
            else:
                lines.extend(megatall_python)
    return lines


FAMILIES = (
    "OpenSees examples manual",
    "Practical and geotechnical examples",
    "OpenSees source examples and verification",
    "STAIRlab gallery",
    "Wall examples",
    "Strut validation cases",
)


def _case_family(case: dict) -> str:
    name = case["name"]
    source = case.get("tcl_source")
    manifest = Path(case.get("case_file") or "unknown")
    if not source and manifest.name == "direct_tcl_case.json" and manifest.is_file():
        source = json.loads(manifest.read_text(encoding="utf-8")).get("entry_tcl")
    path = Path(source or "")
    if "OpenSeesExamplesPractical" in path.parts or "StrutSoil" in path.parts:
        return FAMILIES[1]
    if name.startswith(EXAMPLE_PREFIX):
        return FAMILIES[0]
    if name.startswith("opensees_source_"):
        return FAMILIES[2]
    if name.startswith("gallery_"):
        return FAMILIES[3]
    if name.startswith(("opensees_wall_", "purr_wall_")):
        return FAMILIES[4]
    return FAMILIES[5]


def _benchmark_cases(
    summary: dict,
) -> tuple[list[tuple[dict, dict[str, float]]], int]:
    """Published cases, slowest OpenSees time first, and how many were omitted."""
    rows, omitted = _published(
        [(case, _case_times(case)) for case in summary.get("cases", [])]
    )
    rows.sort(key=lambda row: (-row[1].get("opensees", 0), row[0]["name"]))
    return rows, omitted


def _timing_keys(
    rows: list[tuple[dict, dict[str, float]]], include_mp: bool
) -> list[str]:
    return [
        key
        for key in ENGINE_KEYS
        if (include_mp or key != "openseesmp")
        and any(key in times for _, times in rows)
    ]


def _wall_time_lines(summary: dict, *, include_mp: bool) -> list[str]:
    rows, omitted = _benchmark_cases(summary)
    if not rows:
        return ["## Wall time", "", _omitted_sentence(omitted), ""] if omitted else []
    keys = _timing_keys(rows, include_mp)
    names = _engine_names(summary, keys)
    paired = sum("opensees" in times and "strut" in times for _, times in rows)
    lines = [
        "## Wall time",
        "",
        f"{paired} of {len(rows)} cases have timings for both engines. {_runs_phrase(summary)}".rstrip(),
        *([_omitted_sentence(omitted)] if omitted else []),
        "",
    ]
    headers = ["#", "Case", *[names[key] for key in keys], "Strut is"]
    families = {family: [] for family in FAMILIES}
    for case, times in rows:
        families[_case_family(case)].append((case, times))
    for family, family_rows in families.items():
        if not family_rows:
            continue
        lines.extend([f"### {family}", ""])
        upper = math.inf
        bands = []
        for heading, lower, has_chart in EXAMPLE_GROUPS:
            group = [
                (case, times)
                for case, times in family_rows
                if lower <= times.get("opensees", -1) < upper
            ]
            bands.append((heading, has_chart, group))
            upper = lower
        bands.append(
            (
                "OpenSees timing unavailable",
                False,
                [
                    (case, times)
                    for case, times in family_rows
                    if "opensees" not in times
                ],
            )
        )
        for heading, has_chart, group in bands:
            if not group:
                continue
            lines.extend([f"#### {heading}", ""])
            if has_chart:
                title = f"{family}: {heading[0].lower()}{heading[1:]}"
                lines.extend(
                    [
                        *_group_chart(
                            title, [times for _, times in group], keys, names
                        ),
                        "",
                    ]
                )
            lines.extend(
                _table(
                    headers,
                    [
                        [
                            str(index),
                            f"`{case['name'].removeprefix(EXAMPLE_PREFIX)}`",
                            *_time_cells(times, keys, False),
                            _ratio(times.get("opensees"), times.get("strut")),
                        ]
                        for index, (case, times) in enumerate(group, 1)
                    ],
                    left=2,
                )
            )

    slower = sorted(
        (
            (case, times)
            for case, times in rows
            if "opensees" in times and times.get("strut", 0) > times["opensees"]
        ),
        key=lambda row: -(row[1]["strut"] - row[1]["opensees"]),
    )
    lines.extend(["## Cases where Strut takes longer", ""])
    if slower:
        lines.extend(
            _table(
                ["Case", *[names[key] for key in keys], "Extra Strut time"],
                [
                    [
                        f"`{case['name']}`",
                        *_time_cells(times, keys, False),
                        _format_time(times["strut"] - times["opensees"]),
                    ]
                    for case, times in slower
                ],
            )
        )
    else:
        lines.extend(["No measured case took longer with Strut.", ""])
    return lines


def validation_totals(summary: dict) -> tuple[int, int | None, dict[str, float]]:
    """Count, peak DOFs and wall-time sums for the published paired cases."""
    examples = [
        (case, times)
        for case, times in _benchmark_cases(summary)[0]
        if "opensees" in times and "strut" in times
    ]
    if not examples:
        return 0, None, {}
    totals = {
        key: sum(times[key] for _, times in examples)
        for key in ENGINE_KEYS
        if all(key in times for _, times in examples)
    }
    sizes = [case.get("dofs") for case, _ in examples]
    peak = max(sizes) if all(isinstance(size, int) for size in sizes) else None
    return len(examples), peak, totals


def _summary_lines(
    summary: dict, large_summaries: list[dict], *, include_mp: bool
) -> list[str]:
    """Headline times for large models and the paired validation cases."""
    entries: list[tuple[str, str, dict[str, float]]] = []
    for large in large_summaries:
        for case, times in _large_cases(large):
            dofs = case.get("dofs")
            entries.append(
                (
                    f"`{case.get('name')}`",
                    f"{dofs:,}" if isinstance(dofs, int) else "",
                    times,
                )
            )
    count, peak, totals = validation_totals(summary)
    if count:
        entries.append(
            (
                f"Validation suite, {count} comparable cases",
                f"up to {peak:,}" if peak is not None else "",
                totals,
            )
        )
    if not entries:
        return []
    keys = [
        key
        for key in ENGINE_KEYS
        if any(key in times for _, _, times in entries)
        and (include_mp or key != "openseesmp")
    ]
    names = _engine_names(summary if count else large_summaries[0], keys)
    for source in large_summaries:
        if any(HYBRID_KEY in case for case in source["cases"]):
            names[HYBRID_KEY] = _engine_names(source, [HYBRID_KEY])[HYBRID_KEY]
            break
    if any(source.get("megatall_openseessp") for source in large_summaries):
        names[OPENSEES_8_KEY] = OPENSEESSP_LABEL
    return _table(
        ["Model", "Free DOFs", *[names[key] for key in keys]],
        [
            [model, dofs, *_time_cells(times, keys, True)]
            for model, dofs, times in entries
        ],
    )


def load_large_summaries(
    paths: list[Path], hybrid_times_path: Path | None = None
) -> list[dict]:
    """Attach separately timed GPU runs only to matching MegaTall wall times."""
    summaries = [plot_benchmarks.load_summary(path) for path in paths]
    if hybrid_times_path is None:
        return summaries
    towers = [
        (summary, case)
        for summary in summaries
        for case in summary["cases"]
        if megatall_earthquake_steps(case["name"]) is not None
    ]
    if len(towers) != 1:
        raise ValueError("--hybrid-times requires one MegaTall case")
    summary, tower = towers[0]
    times = json.loads(hybrid_times_path.read_text())
    if (
        summary.get("mode") != "wall_time"
        or not tower.get("group_tcl_recorders")
        or not isinstance(times, list)
        or not times
        or len(times) != summary.get("repeat")
        or any(isinstance(t, bool) or not _is_time(t) for t in times)
    ):
        raise ValueError(
            f"Expected one positive Hybrid wall time per grouped MegaTall run in {hybrid_times_path}"
        )
    tower[HYBRID_KEY] = {"times_s": times, "median_s": median(times)}
    return summaries


def write_opensees_examples_markdown(
    *,
    results_path: Path,
    output_path: Path,
    include_mp: bool = False,
    large_results_paths: tuple[Path, ...] = (),
    note: str = "",
    preserve_large_models: bool = False,
    umfpack_results_path: Path | None = None,
    umfpack_8_results_path: Path | None = None,
    hybrid_times_path: Path | None = None,
    sp_results_path: Path | None = None,
) -> Path:
    if not results_path.exists():
        raise SystemExit(f"Missing results summary: {results_path}")
    for path in large_results_paths:
        if not path.exists():
            raise SystemExit(f"Missing results summary: {path}")

    summary = plot_benchmarks.load_summary(results_path)
    large_summaries = load_large_summaries(large_results_paths, hybrid_times_path)
    for path, source in zip(
        (results_path, *large_results_paths), (summary, *large_summaries)
    ):
        if source.get("mode", "wall_time") != "wall_time":
            raise SystemExit(
                f"The published benchmark page uses wall time. "
                f"Expected a wall-time benchmark summary at {path}."
            )
    if (
        umfpack_8_results_path is not None or sp_results_path is not None
    ) and umfpack_results_path is None:
        raise ValueError("An eight-core result requires --umfpack-results")
    if umfpack_results_path is not None:
        pair_megatall_results(
            large_summaries,
            plot_benchmarks.load_summary(umfpack_results_path),
            plot_benchmarks.load_summary(umfpack_8_results_path)
            if umfpack_8_results_path
            else None,
            sp_results=load_sp_summary(sp_results_path) if sp_results_path else None,
        )
    existing = (
        output_path.read_text(encoding="utf-8")
        if preserve_large_models or (large_summaries and output_path.is_file())
        else ""
    )

    lines = [
        "# Benchmarks: Strut and OpenSees",
        "",
        "<!-- Auto-generated by scripts/plot_markdown_benchmarks.py -->",
        "",
    ]
    environment = _environment_lines(summary)
    lines.extend(environment)
    if summary.get("git_rev"):
        lines.extend([f"Benchmark checkout `{summary['git_rev'][:8]}`.", ""])
    lines.extend(
        [
            WALL_TIME_DESCRIPTION + " Grouped MegaTall cases use Tcl in both engines. "
            "Other JSON-authored cases use JSON in Strut and emitted Tcl in OpenSees.",
            "",
        ]
    )
    settings = _opensees_thread_settings(summary)
    if settings:
        lines.extend([f"OpenSees ran the validation suite with {settings}.", ""])
    # The engine names come from the first summary that timed both Strut passes.
    for source in (summary, *large_summaries):
        keys = {key for case in source.get("cases", []) for key in _case_times(case)}
        if key_sentence := _engine_key_sentence(source, sorted(keys)):
            lines.extend([key_sentence, ""])
            break
    if note:
        lines.extend([note, ""])
    headline = _summary_lines(summary, large_summaries, include_mp=include_mp)
    if preserve_large_models and existing:
        if (
            WALL_TIME_DESCRIPTION not in existing
            and "Times are median wall times from process startup" not in existing
        ):
            raise ValueError(
                "Use --large-results with fresh wall-time benchmarks to update this report"
            )
        before_large, marker, after_large = existing.partition("\n## Large models\n")
        if not marker:
            raise ValueError("Existing Markdown has no Large models section")
        large_section = after_large.split("\n## ", 1)[0]
        _, table_start, table_tail = before_large.partition("| Model | Free DOFs |")
        table = (table_start + table_tail).split("\n\n", 1)[0].splitlines()
        large_rows = [*table[:2], *(row for row in table[2:] if row.startswith("| `"))]
        if len(large_rows) > 2:
            if headline and large_rows[0] == headline[0]:
                headline = [*large_rows, *headline[2:]]
            elif headline and any(
                name in large_rows[0]
                for name in (
                    "OpenSees (8 cores)",
                    "OpenSeesSP (8 cores)",
                    "OpenSeesSP (patched + optimized)",
                    OPENSEESSP_LABEL,
                )
            ):
                # Preserve the published matched columns when updating validation only.
                keys = [
                    "opensees",
                    SINGLE_THREAD_KEY,
                    OPENSEES_8_KEY,
                    "strut",
                    HYBRID_KEY,
                ]
                names = _engine_names(summary, keys)
                headers = [cell.strip() for cell in large_rows[0].strip("|").split("|")]
                keys_by_name = {names[key]: key for key in keys}
                keys_by_name.update(
                    {
                        "Strut Hybrid": HYBRID_KEY,
                        "Hybrid (experimental)": HYBRID_KEY,
                        "OpenSeesSP (8 cores)": OPENSEES_8_KEY,
                        "OpenSeesSP (patched + optimized)": OPENSEES_8_KEY,
                        GENERIC_HYBRID_LABEL: HYBRID_KEY,
                        HYBRID_LABEL: HYBRID_KEY,
                        OPENSEESSP_LABEL: OPENSEES_8_KEY,
                    }
                )
                count, peak, totals = validation_totals(summary)
                row = [
                    f"Validation suite, {count} comparable cases",
                    f"up to {peak:,}" if peak is not None else "",
                    *_time_cells(
                        totals,
                        [keys_by_name.get(header, header) for header in headers[2:]],
                        ratios=True,
                    ),
                ]
                headline = [*large_rows, *(_table(headers, [row])[2:] if count else [])]
            else:
                headline = [*large_rows, "", *headline]
        lines.extend(headline)
        lines.extend(["## Large models", *large_section.split("\n")])
    else:
        lines.extend(headline)

    large_lines: list[str] = []
    megatall_python = _megatall_python_lines(existing) if large_summaries else []
    for large_summary in large_summaries:
        large_environment = _environment_lines(large_summary)
        # Only worth repeating when the large run used another machine or build.
        if large_environment[:1] != environment[:1]:
            large_lines.extend(large_environment)
        large_lines.extend(_large_model_lines(large_summary, megatall_python))
    if large_lines:
        lines.extend(["## Large models", "", *large_lines])

    lines.extend(_wall_time_lines(summary, include_mp=include_mp))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the Markdown benchmark page with Mermaid charts."
    )
    parser.add_argument(
        "--results",
        default=None,
        help="Path to benchmark/results/summary.json",
    )
    parser.add_argument(
        "--large-results",
        action="append",
        default=[],
        metavar="SUMMARY_JSON",
        help=(
            "Summary from a separate large-model run. Every case in it gets its own "
            "chart under 'Large models'. Repeatable."
        ),
    )
    parser.add_argument(
        "--umfpack-results",
        type=Path,
        help="Separate OpenSees UmfPack wall times for MegaTall.",
    )
    parser.add_argument(
        "--preserve-large-models",
        action="store_true",
        help="Keep existing Large models section and headline rows from the output file.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output Markdown path (default: docs/benchmark-opensees-examples.md)",
    )
    parser.add_argument(
        "--note",
        default="",
        help="A sentence to print under the header, such as what else the machine was doing.",
    )
    parser.add_argument(
        "--mp",
        action="store_true",
        help="Include OpenSeesMP bars and table columns.",
    )
    eight_core = parser.add_mutually_exclusive_group()
    eight_core.add_argument(
        "--umfpack-8-results",
        type=Path,
        help="Eight-core OpenSees MegaTall UmfPack summary",
    )
    eight_core.add_argument(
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
    if args.preserve_large_models and args.large_results:
        parser.error("choose --preserve-large-models or --large-results")

    repo_root = Path(__file__).resolve().parents[1]
    results_path = (
        Path(args.results)
        if args.results
        else repo_root / "benchmark" / "results" / "summary.json"
    )
    output_path = (
        Path(args.output)
        if args.output
        else repo_root / "docs" / "benchmark-opensees-examples.md"
    )

    write_opensees_examples_markdown(
        results_path=results_path,
        output_path=output_path,
        include_mp=args.mp,
        large_results_paths=tuple(Path(path) for path in args.large_results),
        note=args.note,
        preserve_large_models=args.preserve_large_models,
        umfpack_results_path=args.umfpack_results,
        umfpack_8_results_path=args.umfpack_8_results,
        hybrid_times_path=args.hybrid_times,
        sp_results_path=args.sp_results,
    )


if __name__ == "__main__":
    main()
