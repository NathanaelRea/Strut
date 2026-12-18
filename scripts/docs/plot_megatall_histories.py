"""Regenerate the MegaTall report figures with uv run python -m scripts.docs.plot_megatall_histories."""

from pathlib import Path

import matplotlib
import numpy as np

from scripts.megatall_recon.bundle import GM_DT, ground_motion_text

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/research/megatall-data"
IMAGES = ROOT / "docs/images"
BLUE = "#14578c"
ORANGE = "#a54317"
GREEN = "#216a55"
INK = "#192b3a"


def load_history(name):
    return np.genfromtxt(DATA / name, delimiter=",", names=True, deletechars="")


def panels():
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), layout="constrained")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#8997a1")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce3e8")
    return fig, axes


def save(fig, name):
    path = IMAGES / f"megatall-{name}.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def plot_timing():
    fig, (motion, speedup) = panels()
    accel = 2.2 * np.array(ground_motion_text().split(), dtype=float)
    time = np.arange(len(accel)) * GM_DT
    peak = np.argmax(np.abs(accel))
    motion.plot(time, accel, color=BLUE, linewidth=0.9)
    motion.set(
        xlim=(0, 40),
        ylim=(-2.55, 3.55),
        xlabel="Simulated time (s)",
        ylabel="Acceleration (m/s²)",
    )
    motion.set_title(
        "Synthetic ground motion and timing cutoffs", loc="left", weight="bold"
    )
    for index, cutoff in enumerate((0.6, 3, 6, 8, 12, 20)):
        motion.axvline(cutoff, ymax=0.84, color=ORANGE, linestyle=":", linewidth=1)
        motion.text(
            cutoff,
            2.65 + 0.55 * (index % 2),
            f"{cutoff:g} s",
            ha="left" if index == 0 else "center",
            va="bottom",
            color=ORANGE,
        )
    motion.annotate(
        f"Peak at {time[peak]:.2f} s",
        (time[peak], accel[peak]),
        (21, 1.7),
        color=BLUE,
        arrowprops={"arrowstyle": "-", "color": BLUE},
    )

    data = load_history("step-times.csv")
    steps = data["eq_step"]
    speedup.set_title(
        "Speedup across 600 earthquake steps", loc="left", weight="bold", pad=26
    )
    for column, label, color, style in (
        ("from_tcl_start", "Cumulative from Tcl start", BLUE, "-"),
        ("eq_only", "Cumulative earthquake only", GREEN, "--"),
        ("last_25", "Last 25 steps", ORANGE, ":"),
    ):
        speedup.plot(
            steps,
            data[f"sp8_over_strut8_{column}"],
            label=label,
            color=color,
            linestyle=style,
        )
    speedup.axvline(400, color="#647784", linestyle=":", linewidth=1)
    speedup.text(405, 2.15, "Step 400", color=INK)
    speedup.set(
        xlim=(0, 600), xlabel="Earthquake step", ylabel="SP / Strut time (8 cores)"
    )
    speedup.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=3, frameon=False)
    save(fig, "timing")


def plot_accuracy():
    fig, (roof, drift) = panels()
    data = load_history("tower-history.csv")
    steps = data["step"]
    roof.plot(
        steps,
        data["reference_roof_mm"],
        color=BLUE,
        label="Tight UmfPack + Plain reference",
    )
    roof.plot(
        steps,
        data["sparse_rcm_0.05_roof_mm"],
        color=ORANGE,
        linestyle="--",
        label="OpenSees SparseSYM + RCM (0.05)",
    )
    roof.axvline(413, color="#647784", linestyle=":", linewidth=1)
    roof.text(423, 0.87, "Step 413", transform=roof.get_xaxis_transform())
    roof.set(xlim=(0, 1000), ylabel="Roof displacement (mm)")
    roof.set_title("Roof response through 20 s", loc="left", weight="bold", pad=26)
    roof.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False)
    for tol, color, style in (
        ("0.05", ORANGE, "-"),
        ("1e-5", GREEN, "--"),
        ("1e-6", BLUE, ":"),
    ):
        drift.plot(
            steps,
            data[f"umf_plain_{tol}_max_drift_diff_ppm"],
            color=color,
            linestyle=style,
            label=f"Tolerance {tol}",
        )
    drift.set(
        xlim=(0, 1000),
        yscale="log",
        xlabel="Earthquake step",
        ylabel="Max. drift difference (ppm)",
    )
    drift.set_title(
        "UmfPack + Plain drift error vs tight reference",
        loc="left",
        weight="bold",
        pad=26,
    )
    drift.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncols=4,
        frameon=False,
    )
    save(fig, "accuracy")


def main():
    with matplotlib.rc_context(
        {
            "svg.hashsalt": "strut-megatall",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "legend.fontsize": 9,
            "lines.linewidth": 1.5,
        }
    ):
        plot_timing()
        plot_accuracy()


if __name__ == "__main__":
    main()
