"""Draw the three recorder comparisons and print their full-resolution statistics."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from example_gallery import frame, pile, wall
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from plot_constants import MOJO_ORANGE_SINGLE_THREAD, OPENSEES_BLUE

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/images/examples"
INK = "#1d363c"
MUTED = "#536b70"
GRID = "#d8e1df"
FILL = "#e6efeb"
REF = {"color": OPENSEES_BLUE, "linewidth": 2.6, "label": "OpenSees"}
STRUT = {
    "color": MOJO_ORANGE_SINGLE_THREAD,
    "linewidth": 1.4,
    "linestyle": (0, (4, 3)),
    "label": "Strut",
}


def layout(title, subtitle):
    fig = plt.figure(figsize=(11, 4.45), facecolor="white")
    fig.text(0.045, 0.89, title, fontsize=21, fontweight="bold", color=INK)
    fig.text(0.046, 0.815, subtitle, fontsize=10, color=MUTED)
    fig.legend(
        handles=[Line2D([], [], **style) for style in (REF, STRUT)],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.975),
        frameon=False,
        ncol=2,
        handlelength=2.6,
    )
    gs = fig.add_gridspec(
        1,
        3,
        left=0.045,
        right=0.974,
        bottom=0.16,
        top=0.67,
        width_ratios=(0.95, 1.62, 1.28),
        wspace=0.37,
    )
    model, first, second = (fig.add_subplot(cell) for cell in gs)
    model.set_axis_off()
    model.set_aspect("equal")
    for ax in (first, second):
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=MUTED)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    return fig, model, first, second


def axis(ax, title, x, y):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11, color=INK, pad=12)
    ax.set_xlabel(x, color=MUTED)
    ax.set_ylabel(y, color=MUTED)


def label(ax, x, y, s, **kwargs):
    ax.text(x, y, s, fontsize=8.5, color=MUTED, **kwargs)


def footing(ax, x, y, half_width):
    ax.plot([x - half_width, x + half_width], [y, y], lw=1.6, color=INK)
    for start in np.linspace(x - half_width, x + half_width, 7):
        ax.plot(
            [start, start - half_width / 4],
            [y, y - half_width / 4],
            lw=0.8,
            color=MUTED,
        )


def arrow(ax, start, end):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": INK, "mutation_scale": 12},
    )


def compare(ax, a, b, x, y):
    for d, style in ((a, REF), (b, STRUT)):
        ax.plot(d[x], d[y], **style)


def stats(label, a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"{label} recorder shapes or finite values disagree")
    print(
        f"{label:24} OpenSees {np.max(np.abs(a)):.10g}   Strut {np.max(np.abs(b)):.10g}"
        f"   max |difference| {np.max(np.abs(a - b)):.6g}"
    )


def draw_frame(a, b):
    fig, model, drift, hinge = layout(
        "Two-story steel moment frame",
        "Concentrated plastic hinges  /  horizontal earthquake excitation",
    )
    x = np.array(frame.COLUMN_X_IN) / 12
    y = np.array(frame.FLOOR_Y_IN) / 12
    for pier in x:
        model.plot([pier, pier], [0, y[-1]], lw=2 if pier == x[-1] else 3, color=INK)
        footing(model, pier, 0, 3)
    for floor in y[1:]:
        model.plot(x[:2], [floor, floor], lw=3, color=INK)
        model.plot(x[1:], [floor, floor], lw=1.5, ls="--", color=MUTED)
    model.scatter(
        [2],
        [15],
        s=36,
        c="white",
        edgecolors=MOJO_ORANGE_SINGLE_THREAD,
        lw=1.8,
        zorder=3,
    )
    label(model, 4, 17.5, "Hinge 4121")
    label(model, 15, -6, "30 ft", ha="center")
    label(model, 45, -6, "30 ft", ha="center")
    label(model, 60, 31, "Leaning\ncolumn", ha="center")
    label(model, -1, 31, "Moment frame")
    model.set(xlim=(-5, 67), ylim=(-10, 42))
    axis(drift, "First-story drift", "Time (s)", "Drift (%)")
    drift.axvspan(frame.MOTION_DURATION_S, 34.95, color=FILL)
    compare(drift, a, b, "time_s", "story1_pct")
    drift.set_xlim(0, 35)
    drift.text(
        29.95,
        0.07,
        "Free decay",
        transform=drift.get_xaxis_transform(),
        ha="center",
        fontsize=8,
        color=MUTED,
    )
    axis(hinge, "Lower beam hinge", "Rotation (mrad)", "Moment (kip·ft)")
    for d, style in ((a, REF), (b, STRUT)):
        hinge.plot(d["hinge_rad"] * 1000, d["hinge_kip_ft"], **style)
    for k in (
        "story1_pct",
        "story2_pct",
        "roof_disp_in",
        "base_shear_kip",
        "hinge_kip_ft",
    ):
        stats(k, a[k], b[k])
    return fig


def draw_pile(a, b):
    fig, model, curve, profile = layout(
        "Laterally loaded pile in sand",
        "Beam on nonlinear soil springs  /  monotonic head load",
    )
    model.fill_between([-4, 5], 0, -20, color=FILL)
    model.plot([-4, 5], [0, 0], lw=1, color=MUTED)
    for z in np.arange(-1, -20, -2):
        model.plot(
            [-3, -2.6, -2.3, -2, -1.7, -1.4, -1.1, -0.5],
            [z, z, z + 0.23, z - 0.23, z + 0.23, z - 0.23, z, z],
            lw=0.9,
            color=MUTED,
        )
        model.plot([-3, -3], [z - 0.35, z + 0.35], lw=1, color=MUTED)
    model.add_patch(
        Rectangle((-0.5, -20), 1, 21, facecolor="white", edgecolor=INK, lw=1.7)
    )
    arrow(model, (-4.2, 1.2), (-0.55, 1.2))
    label(model, -4.6, 2.65, "3.5 MN")
    for d, style in ((a, REF), (b, STRUT)):
        model.plot(8 * d["final_disp_m"], -d["node_depth_m"], **style)
    label(model, 2.0, -5.0, "Deflection\n×8")
    label(model, 0.95, -11, "1 m Ø")
    label(model, 0.95, -16.5, "20 m\nembedded")
    model.set(xlim=(-5, 7.5), ylim=(-21, 4))
    axis(curve, "Pile-head response", "Lateral displacement (mm)", "Applied load (MN)")
    for d, style in ((a, REF), (b, STRUT)):
        curve.plot(d["head_disp_m"] * 1000, d["head_load_kn"] / 1000, **style)
    axis(
        profile,
        "Bending at full load",
        "Moment about global y (MN·m)",
        "Depth below grade (m)",
    )
    for d, style in ((a, REF), (b, STRUT)):
        profile.plot(
            d["element_i_moment_kn_m"][-1] / 1000, d["element_i_depth_m"], **style
        )
    profile.invert_yaxis()
    peak = np.argmax(np.abs(a["element_i_moment_kn_m"][-1]))
    depth = a["element_i_depth_m"][peak]
    point = (a["element_i_moment_kn_m"][-1, peak] / 1000, depth)
    profile.plot(*point, "o", color=INK, ms=3)
    profile.annotate(
        f"{depth:g} m",
        xy=point,
        xytext=(10, -4),
        textcoords="offset points",
        fontsize=8,
        color=INK,
    )
    stats("head displacement (m)", a["head_disp_m"], b["head_disp_m"])
    stats("pile moment (kN m)", a["element_i_moment_kn_m"], b["element_i_moment_kn_m"])
    return fig


def draw_wall(a, b):
    fig, model, loops, error = layout(
        "RW2 reinforced-concrete wall",
        "Displacement-controlled loading  /  two cycles at each of eight drift levels",
    )
    width = sum(wall.FIBER_WIDTHS_IN)
    model.add_patch(
        Rectangle((0, 0), width, wall.HEIGHT_IN, facecolor=FILL, edgecolor=INK, lw=1.4)
    )
    for x in np.cumsum(wall.FIBER_WIDTHS_IN)[:-1]:
        model.plot([x, x], [0, 144], lw=0.55, color=MUTED)
    for y in wall.NODE_Y_IN[1:-1]:
        model.plot([0, width], [y, y], lw=0.7, color=MUTED)
    footing(model, width / 2, 0, width * 0.61)
    arrow(model, (24, 167), (24, 145))
    label(model, 29, 159, "85 kip")
    model.annotate(
        "",
        xy=(70, 141),
        xytext=(-18, 141),
        arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.4},
    )
    label(model, 54, 70, "144 in")
    label(model, 24, -17, "48 in", ha="center")
    model.set(xlim=(-24, 97), ylim=(-21, 176))
    axis(loops, "Lateral resistance", "Top drift (%)", "Base shear (kip)")
    compare(loops, a, b, "drift_pct", "base_shear_kip")
    axis(
        error, "Force difference", "Recorder row (thousands)", "Strut − OpenSees (kip)"
    )
    diff = b["base_shear_kip"] - a["base_shear_kip"]
    error.axhline(0, linewidth=0.8, color=MUTED)
    error.plot(
        np.arange(1, len(diff) + 1) / 1000,
        diff,
        lw=0.8,
        color=MOJO_ORANGE_SINGLE_THREAD,
    )
    worst = np.argmax(np.abs(diff))
    print(
        f"RW2 largest shear difference at row {worst + 1:,}, drift {a['drift_pct'][worst]:.6g}%"
    )
    for engine, d in (("OpenSees", a), ("Strut", b)):
        displacement = d["drift_pct"] * wall.HEIGHT_IN / 100
        work = np.trapezoid(d["base_shear_kip"], displacement)
        print(f"{engine} RW2 lateral work: {work:.6f} kip·in")
    stats("top drift (%)", a["drift_pct"], b["drift_pct"])
    stats("base shear (kip)", a["base_shear_kip"], b["base_shear_kip"])
    return fig


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelpad": 6,
            "axes.unicode_minus": True,
        }
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    validation = ROOT / "tests/validation"
    for name, mod, case, draw in (
        ("frame", frame, "opensees_example_mrf_dynamic_concentrated", draw_frame),
        ("pile", pile, "opensees_example_laterally_loaded_pile_foundation", draw_pile),
    ):
        a, b = (
            mod.data(validation / case / engine) for engine in ("reference", "strut")
        )
        fig = draw(a, b)
        fig.savefig(OUTPUT / f"{name}.png", dpi=170)
        plt.close(fig)
    with (
        np.load(wall.RESULTS / "reference.npz") as a,
        np.load(wall.RESULTS / "strut.npz") as b,
    ):
        fig = draw_wall(a, b)
        fig.savefig(OUTPUT / "wall.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    main()
