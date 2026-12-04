#!/usr/bin/env python3
"""Draw the headline benchmark chart at the top of README.md.

The numbers come from the first row of the README's benchmark table, so the
chart and the table cannot disagree. Edit the table, then run:

    uv run scripts/docs/plot_readme_benchmark.py

This writes a light and a dark SVG to docs/images/. The README shows the one
that matches the reader's GitHub theme.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBTITLE = "Analysis time for 10 gravity + 500 earthquake steps. Shorter is faster."

# Series colors per theme, checked for color-vision-deficient separation and
# contrast against GitHub's page background. Order: OpenSees, Strut on one
# thread, Strut on all threads.
THEMES = {
    "light": {
        "surface": "#ffffff",
        "bars": ("#1f77b4", "#a8390f", "#FF5A1F"),
        "ink": "#1f2328",
        "muted": "#59636e",
        "grid": "#e6e8eb",
    },
    "dark": {
        "surface": "#0d1117",
        "bars": ("#3a8bd2", "#a8390f", "#f5581e"),
        "ink": "#f0f6fc",
        "muted": "#9198a1",
        "grid": "#262c36",
    },
}


def _seconds(cell: str) -> float:
    match = re.match(r"\s*([\d.,]+)\s*(ms|s)\b", cell)
    if not match:
        raise ValueError(f"no time in table cell {cell!r}")
    value = float(match.group(1).replace(",", ""))
    return value / 1000 if match.group(2) == "ms" else value


def read_headline(readme: Path) -> tuple[str, list[tuple[str, float, str]]]:
    """Model name and (engine label, seconds, speedup) from the first table row."""
    lines = readme.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| Model |"))
    header = [cell.strip() for cell in lines[start].strip("|").split("|")]
    row = [cell.strip() for cell in lines[start + 2].strip("|").split("|")]
    threads = re.search(r"\((\d+) threads?\)", header[3])
    engines = [
        "OpenSees",
        "Strut, 1 thread",
        f"Strut, {threads.group(1)} threads" if threads else "Strut, all threads",
    ]
    baseline = _seconds(row[1])
    results = []
    for name, cell in zip(engines, row[1:4], strict=True):
        seconds = _seconds(cell)
        speedup = re.search(r"\*\*([\d.]+x)\*\*", cell)
        results.append(
            (
                name,
                seconds,
                speedup.group(1) if speedup else f"{baseline / seconds:.0f}x",
            )
        )
    return row[0], results


def _format_seconds(seconds: float) -> str:
    if seconds >= 100:
        return f"{seconds:,.0f} s"
    if seconds >= 10:
        return f"{seconds:.1f} s"
    return f"{seconds:.2f} s"


def _font() -> str:
    names = {font.name for font in font_manager.fontManager.ttflist}
    return "Inter" if "Inter" in names else "DejaVu Sans"


def draw(
    title: str, times: list[tuple[str, float, str]], theme: dict, output: Path
) -> None:
    plt.rcParams.update(
        {
            "font.family": _font(),
            "svg.fonttype": "path",  # text as outlines: looks the same everywhere
            "svg.hashsalt": "strut",  # stable ids, so unchanged charts diff clean
        }
    )
    fig, ax = plt.subplots(figsize=(9.0, 3.0), dpi=100)
    fig.patch.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])

    labels = [name for name, _, _ in times]
    values = [seconds for _, seconds, _ in times]
    baseline = values[0]
    rows = range(len(values))
    ax.barh(rows, values, height=0.62, color=theme["bars"], zorder=2)
    ax.invert_yaxis()

    top = max(values)
    ax.set_xlim(0, top * 1.02)
    pad = top * 0.012
    style = {"va": "center", "ha": "left", "fontsize": 12, "color": theme["ink"]}
    # The OpenSees bar fills the plot, so its time sits inside the bar end.
    ax.text(
        baseline - pad,
        0,
        _format_seconds(baseline),
        **{**style, "ha": "right", "color": "#ffffff", "fontweight": "bold"},
    )
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    for row, (_, seconds, speedup) in enumerate(times[1:], start=1):
        time_label = ax.text(seconds + pad, row, _format_seconds(seconds), **style)
        right_edge = time_label.get_window_extent(renderer).x1
        x = to_data.transform((right_edge, 0))[0] + pad
        ax.text(x, row, f"{speedup} faster", fontweight="bold", **style)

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
    fig.text(0.012, 0.83, SUBTITLE, fontsize=11, color=theme["muted"], va="top")
    fig.subplots_adjust(left=0.17, right=0.985, top=0.71, bottom=0.12)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor=theme["surface"], metadata={"Date": None})
    plt.close(fig)
    # Matplotlib leaves spaces before line breaks in SVG path data.
    svg = output.read_text(encoding="utf-8")
    output.write_text(
        "\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--readme", type=Path, default=REPO_ROOT / "README.md")
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "docs" / "images"
    )
    args = parser.parse_args()

    title, times = read_headline(args.readme)
    for name, theme in THEMES.items():
        draw(title, times, theme, args.output_dir / f"readme-benchmark-{name}.svg")


if __name__ == "__main__":
    main()
