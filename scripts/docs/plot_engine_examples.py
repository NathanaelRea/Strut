"""Draw the engine comparison figures and print their full-resolution statistics.

Each figure is written twice, for GitHub's light and dark themes, together with
a compact teaser for the README. Every number quoted in
docs/engine-comparisons.md comes from this script's printed output.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from example_gallery import consolidation, frame, frame3d, megatall, pile, shell, wall
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/images/examples"
VALIDATION = ROOT / "tests/validation"
GALLERY = ROOT / "build/example-gallery"
DPI = 240  # 2400 px across for a 10 in figure: sharp at 2x on GitHub.
WIDTH = 10.0


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    muted: str
    grid: str
    axis: str
    fill: str
    opensees: str
    strut: str


LIGHT = Theme(
    "light",
    surface="#ffffff",
    ink="#1f2328",
    muted="#59636e",
    grid="#e8eaed",
    axis="#c5cad1",
    fill="#eef1f4",
    opensees="#1f77b4",
    strut="#d9480f",
)
DARK = Theme(
    "dark",
    surface="#161b22",
    ink="#e6edf3",
    muted="#9198a1",
    grid="#262c35",
    axis="#3d444d",
    fill="#212833",
    opensees="#3987e5",
    strut="#e8602c",
)
T = LIGHT  # Current theme, set by render().


# Shared figure scaffolding ---------------------------------------------------


def figure(widths, height=3.3, top=0.86, bottom=0.15, wspace=0.32, left=0.02):
    """One row of panels. The first is the model drawing, without axes."""
    fig = plt.figure(figsize=(WIDTH, height), facecolor=T.surface)
    gs = fig.add_gridspec(
        1,
        len(widths),
        left=left,
        right=0.985,
        bottom=bottom,
        top=top,
        width_ratios=widths,
        wspace=wspace,
    )
    axes = [fig.add_subplot(cell) for cell in gs]
    sketch(axes[0])
    for ax in axes[1:]:
        chart(ax)
    return fig, axes


def sketch(ax):
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_facecolor(T.surface)


def chart(ax):
    ax.set_facecolor(T.surface)
    ax.grid(color=T.grid, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4, colors=T.muted, labelsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(T.axis)


def titles(ax, title, x, y):
    ax.set_title(title, loc="left", fontsize=10, fontweight="semibold", color=T.ink)
    ax.set_xlabel(x, color=T.muted, fontsize=8.5)
    ax.set_ylabel(y, color=T.muted, fontsize=8.5)


def legend(ax, theory=None, inside=None):
    """Engine key on the title line of the first chart, or inside at ``inside``."""
    handles = [
        Line2D([], [], **ref_line(), label="OpenSees"),
        Line2D([], [], **strut_line(), label="Strut"),
    ]
    if theory:
        handles.append(
            Line2D([], [], color=T.muted, lw=1, ls=(0, (2, 2)), label=theory)
        )
    place = (
        {"loc": inside, "ncol": 1}
        if inside
        else {"loc": "lower right", "bbox_to_anchor": (1.0, 1.0), "ncol": len(handles)}
    )
    ax.legend(
        handles=handles,
        **place,
        frameon=False,
        fontsize=8,
        labelcolor=T.ink,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.2,
        borderaxespad=0.3,
    )


def note(ax, x, y, s, color=None, **kwargs):
    kwargs.setdefault("fontsize", 8)
    ax.text(x, y, s, color=color or T.muted, **kwargs)


def ref_line(lw=1.2):
    """OpenSees as a wide translucent band that Strut's line runs inside."""
    return {
        "color": T.opensees,
        "lw": max(2.4, 3.0 * lw),
        "alpha": 0.38,
        "solid_capstyle": "round",
        "solid_joinstyle": "round",
    }


def strut_line(lw=1.2):
    return {
        "color": T.strut,
        "lw": max(0.7, 0.75 * lw),
        "solid_capstyle": "round",
        "solid_joinstyle": "round",
        "zorder": 3,
    }


def compare(ax, xa, ya, xb, yb, lw=1.1):
    """OpenSees as a translucent band, Strut as a thin line drawn inside it."""
    ax.plot(xa, ya, **ref_line(lw))
    ax.plot(xb, yb, **strut_line(lw))


def fixed_base(ax, x, y, half_width, ticks=7):
    ax.plot([x - half_width, x + half_width], [y, y], lw=1.4, color=T.ink)
    step = 2 * half_width / (ticks - 1)
    for start in np.linspace(x - half_width, x + half_width, ticks):
        ax.plot([start, start - step * 0.7], [y, y - step * 0.7], lw=0.7, color=T.muted)


def arrow(ax, start, end, color=None, lw=1.4, style="-|>"):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": style,
            "lw": lw,
            "color": color or T.ink,
            "mutation_scale": 10,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def project(xyz, azimuth=-50, elevation=24):
    """Orthographic view of z-up coordinates. Returns screen x, y and depth."""
    az, el = np.radians(azimuth), np.radians(elevation)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    across = x * np.cos(az) - y * np.sin(az)
    toward = x * np.sin(az) + y * np.cos(az)
    up = z * np.cos(el) + toward * np.sin(el)
    return across, up, toward


def stats(label, a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"{label} recorder shapes or finite values disagree")
    print(
        f"  {label:30} OpenSees {np.max(np.abs(a)):.10g}   Strut {np.max(np.abs(b)):.10g}"
        f"   max |difference| {np.max(np.abs(a - b)):.6g}"
    )


def peak(values):
    return values[np.argmax(np.abs(values))]


# Steel moment frame ----------------------------------------------------------


def draw_frame(a, b):
    fig, (model, drift, hinge) = figure((1.0, 1.65, 1.1), wspace=0.3)
    x = np.array(frame.COLUMN_X_IN) / 12
    y = np.array(frame.FLOOR_Y_IN) / 12
    for pier in x[:2]:
        model.plot([pier, pier], [0, y[-1]], lw=2.6, color=T.ink, solid_capstyle="butt")
        fixed_base(model, pier, 0, 2.6, ticks=5)
    model.plot([x[2], x[2]], [0, y[-1]], lw=1.3, color=T.muted)
    model.plot(x[2], 0, "o", ms=4, mfc=T.surface, mec=T.muted, mew=1.1)
    for floor in y[1:]:
        model.plot(x[:2], [floor, floor], lw=2.6, color=T.ink, solid_capstyle="butt")
        model.plot(x[1:], [floor, floor], lw=1.1, ls=(0, (3, 2)), color=T.muted)
    for pier in x[:2]:
        for floor in y[1:]:
            model.plot(pier, floor, "o", ms=3.2, color=T.surface, mec=T.ink, mew=1)
    model.plot(2.2, y[1], "o", ms=6, mfc=T.surface, mec=T.strut, mew=1.6, zorder=4)
    note(model, 3.5, y[1] + 1.2, "Hinge 4121", va="bottom", color=T.ink)
    note(model, 15, -3.8, "30 ft", ha="center", va="top")
    note(model, 45, -3.8, "30 ft", ha="center", va="top")
    note(model, 60, y[-1] + 1.6, "Leaning\ncolumn", ha="center", va="bottom")
    note(model, 31.5, 7.5, "15 ft", ha="left", va="center")
    note(model, 31.5, 21.5, "12 ft", ha="left", va="center")
    arrow(model, (0, -10.5), (14, -10.5), style="<|-|>", lw=1)
    note(model, 16.5, -10.5, "Northridge record", va="center", fontsize=7.5)
    model.set(xlim=(-4, 64), ylim=(-13, 35))

    titles(drift, "First-story drift", "Time (s)", "Drift (%)")
    legend(drift)
    drift.axvspan(frame.MOTION_DURATION_S, 34.95, color=T.fill, lw=0)
    note(
        drift,
        (frame.MOTION_DURATION_S + 34.95) / 2,
        0.95,
        "Free vibration",
        ha="center",
        va="top",
        transform=drift.get_xaxis_transform(),
    )
    compare(drift, a["time_s"], a["story1_pct"], b["time_s"], b["story1_pct"], lw=0.9)
    worst = np.argmax(np.abs(a["story1_pct"]))
    drift.annotate(
        f"{a['story1_pct'][worst]:.2f}% at {a['time_s'][worst]:.2f} s",
        xy=(a["time_s"][worst], a["story1_pct"][worst]),
        xytext=(8, -2),
        textcoords="offset points",
        fontsize=8,
        color=T.ink,
    )
    drift.annotate(
        f"{a['story1_pct'][-1]:.2f}% at end",
        xy=(a["time_s"][-1], a["story1_pct"][-1]),
        xytext=(-2, 22),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=T.ink,
        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": T.muted},
    )
    drift.axhline(0, lw=0.7, color=T.axis)
    drift.set_xlim(0, 35)

    titles(hinge, "Lower-beam hinge", "Rotation (mrad)", "Moment (kip·ft)")
    compare(
        hinge,
        a["hinge_rad"] * 1000,
        a["hinge_kip_ft"],
        b["hinge_rad"] * 1000,
        b["hinge_kip_ft"],
        lw=0.9,
    )
    hinge.axhline(0, lw=0.7, color=T.axis)
    return fig


def frame_stats(a, b):
    print("Steel moment frame")
    for k in (
        "story1_pct",
        "story2_pct",
        "roof_disp_in",
        "base_shear_kip",
        "hinge_kip_ft",
    ):
        stats(k, a[k], b[k])
    worst = np.argmax(np.abs(a["story1_pct"]))
    print(f"  peak first-story drift at {a['time_s'][worst]:.3f} s")
    print(
        f"  final first-story drift {a['story1_pct'][-1]:.4g}%, "
        f"roof {a['roof_disp_in'][-1]:.4g} in"
    )


# Pile in sand ----------------------------------------------------------------


def draw_pile(a, b):
    fig, (model, curve, profile) = figure((0.75, 1.35, 1.1))
    model.fill_between([-4.2, 5.2], 0, -20.6, color=T.fill, lw=0)
    model.plot([-4.2, 5.2], [0, 0], lw=1, color=T.muted)
    for z in np.arange(-1, -20, -2):
        model.plot(
            [-3.4, -2.8, -2.5, -2.2, -1.9, -1.6, -1.3, -0.5],
            [z, z, z + 0.3, z - 0.3, z + 0.3, z - 0.3, z, z],
            lw=0.8,
            color=T.muted,
        )
        model.plot([-3.4, -3.4], [z - 0.4, z + 0.4], lw=0.9, color=T.muted)
    model.add_patch(
        Rectangle((-0.5, -20), 1, 21, facecolor=T.surface, edgecolor=T.ink, lw=1.4)
    )
    arrow(model, (-4.3, 1.0), (-0.55, 1.0))
    note(model, -4.3, 1.8, "3.5 MN", color=T.ink)
    model.plot(8 * a["final_disp_m"], -a["node_depth_m"], **ref_line(1.4))
    model.plot(8 * b["final_disp_m"], -b["node_depth_m"], **strut_line(1.4))
    note(model, 2.2, -2.2, "Deflected\nshape ×8", va="top")
    note(model, 0.8, -12.5, "1 m dia.", va="center")
    note(model, 0.8, -17, "20 m\nembedded", va="center")
    note(model, -3.4, -21.6, "Nonlinear soil springs", fontsize=7.5)
    model.set(xlim=(-4.6, 5.4), ylim=(-22.4, 3))

    titles(curve, "Pile-head response", "Head displacement (mm)", "Applied load (MN)")
    legend(curve)
    compare(
        curve,
        a["head_disp_m"] * 1000,
        a["head_load_kn"] / 1000,
        b["head_disp_m"] * 1000,
        b["head_load_kn"] / 1000,
        lw=1.3,
    )
    curve.set_ylim(0, None)
    curve.set_xlim(0, None)

    titles(profile, "Bending at full load", "Moment (MN·m)", "Depth below grade (m)")
    compare(
        profile,
        a["element_i_moment_kn_m"][-1] / 1000,
        a["element_i_depth_m"],
        b["element_i_moment_kn_m"][-1] / 1000,
        b["element_i_depth_m"],
        lw=1.3,
    )
    profile.axvline(0, lw=0.7, color=T.axis)
    profile.invert_yaxis()
    i = np.argmax(np.abs(a["element_i_moment_kn_m"][-1]))
    point = (a["element_i_moment_kn_m"][-1, i] / 1000, a["element_i_depth_m"][i])
    profile.annotate(
        f"{abs(point[0]):.2f} MN·m at {point[1]:g} m",
        xy=point,
        xytext=(12, 2),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=T.ink,
    )
    return fig


def pile_stats(a, b):
    print("Pile in sand")
    stats("head displacement (m)", a["head_disp_m"], b["head_disp_m"])
    stats("pile moment (kN m)", a["element_i_moment_kn_m"], b["element_i_moment_kn_m"])
    i = np.argmax(np.abs(a["element_i_moment_kn_m"][-1]))
    print(f"  largest full-load moment at depth {a['element_i_depth_m'][i]:g} m")
    secant = a["head_load_kn"] / a["head_disp_m"] / 1000
    print(
        f"  secant stiffness {secant[0]:.4g} MN/m first, {secant[-1]:.4g} MN/m at full load"
    )


# RW2 wall --------------------------------------------------------------------


def draw_wall(a, b):
    fig, (model, loops, error) = figure((0.62, 1.4, 1.15))
    width = sum(wall.FIBER_WIDTHS_IN)
    model.add_patch(
        Rectangle(
            (0, 0), width, wall.HEIGHT_IN, facecolor=T.fill, edgecolor=T.ink, lw=1.2
        )
    )
    for x in np.cumsum(wall.FIBER_WIDTHS_IN)[:-1]:
        model.plot([x, x], [0, wall.HEIGHT_IN], lw=0.45, color=T.muted)
    for y in wall.NODE_Y_IN[1:-1]:
        model.plot([0, width], [y, y], lw=0.6, color=T.muted)
    fixed_base(model, width / 2, 0, width * 0.62)
    arrow(model, (24, 168), (24, 146))
    note(model, 28, 160, "85 kip", color=T.ink)
    arrow(model, (-30, wall.HEIGHT_IN), (78, wall.HEIGHT_IN), style="<|-|>", lw=1.1)
    note(model, 52, 72, "144 in", va="center")
    note(model, 24, -16, "48 in", ha="center", va="top")
    note(model, 24, -34, "16 MVLEM elements", ha="center", va="top", fontsize=7.5)
    model.set(xlim=(-32, 92), ylim=(-44, 176))

    titles(loops, "Lateral resistance", "Top drift (%)", "Base shear (kip)")
    legend(loops)
    compare(
        loops,
        a["drift_pct"],
        a["base_shear_kip"],
        b["drift_pct"],
        b["base_shear_kip"],
        lw=0.75,
    )
    loops.axhline(0, lw=0.7, color=T.axis)
    loops.axvline(0, lw=0.7, color=T.axis)

    titles(
        error, "Strut minus OpenSees", "Recorder row (thousands)", "Base shear (kip)"
    )
    diff = b["base_shear_kip"] - a["base_shear_kip"]
    error.axhline(0, linewidth=0.7, color=T.axis)
    error.plot(np.arange(1, diff.size + 1) / 1000, diff, lw=0.7, color=T.strut)
    worst = np.argmax(np.abs(diff))
    error.annotate(
        f"{diff[worst]:+.3f} kip",
        xy=((worst + 1) / 1000, diff[worst]),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8,
        color=T.ink,
    )
    limit = 1.15 * np.max(np.abs(diff))
    error.set_ylim(-limit, limit)
    error.set_xlim(0, diff.size / 1000)
    return fig


def wall_stats(a, b):
    print("RW2 wall")
    stats("top drift (%)", a["drift_pct"], b["drift_pct"])
    stats("base shear (kip)", a["base_shear_kip"], b["base_shear_kip"])
    diff = b["base_shear_kip"] - a["base_shear_kip"]
    worst = np.argmax(np.abs(diff))
    print(
        f"  largest shear difference {diff[worst]:+.6g} kip at row {worst + 1:,}, "
        f"drift {a['drift_pct'][worst]:.6g}%, "
        f"{100 * abs(diff[worst]) / np.max(np.abs(a['base_shear_kip'])):.4g}% of the OpenSees peak"
    )
    print(
        f"  largest |difference| before row 34,000: {np.max(np.abs(diff[:34000])):.4g} kip"
    )
    print(f"  recorder rows {a['drift_pct'].size:,}")
    for engine, d in (("OpenSees", a), ("Strut", b)):
        displacement = d["drift_pct"] * wall.HEIGHT_IN / 100
        work = np.trapezoid(d["base_shear_kip"], displacement)
        print(
            f"  {engine:8} max {d['base_shear_kip'].max():.6g} kip, "
            f"min {d['base_shear_kip'].min():.6g} kip, lateral work {work:.6f} kip·in, "
            f"peak drift {np.max(np.abs(d['drift_pct'])):.5g}%"
        )


# 3D RC frame -----------------------------------------------------------------


def frame3d_lines(view):
    xyz, members = frame3d.geometry()
    xyz = xyz[:, [0, 2, 1]] / 12  # z up, feet.
    sx, sy, depth = project(xyz, *view)
    return np.column_stack([sx, sy]), depth, members, xyz


def draw_frame3d_model(ax, view=(-36, 26), label=True):
    points, depth, members, xyz = frame3d_lines(view)
    corner = {
        i
        for i, p in enumerate(xyz)
        if p[0] == xyz[:, 0].max() and p[1] == xyz[:, 1].max()
    }
    side = 5 * frame3d.BAY_IN / 12
    for level in range(1, frame3d.STORIES + 1):
        z = level * frame3d.STORY_IN / 12
        slab = np.array([[0, 0, z], [side, 0, z], [side, side, z], [0, side, z]])
        sx, sy, _ = project(slab, *view)
        ax.add_patch(
            Polygon(
                np.column_stack([sx, sy]),
                facecolor=T.fill,
                edgecolor="none",
                alpha=0.55,
            )
        )
    order = np.argsort([-depth[i] - depth[j] for i, j in members])
    segments, colors, widths = [], [], []
    near, far = depth.min(), depth.max()
    for m in order:
        i, j = members[m]
        segments.append(points[[i, j]])
        hot = i in corner and j in corner
        shade = (depth[i] + depth[j]) / 2
        fade = 0.35 + 0.65 * (far - shade) / (far - near)
        colors.append(
            matplotlib.colors.to_rgba(T.ink if hot else T.muted, 1 if hot else fade)
        )
        widths.append(2.2 if hot else 0.7)
    ax.add_collection(
        LineCollection(segments, colors=colors, linewidths=widths, capstyle="round")
    )
    base = np.array([p for p in range(len(xyz)) if xyz[p, 2] == 0])
    ax.plot(*points[base].T, "s", ms=1.6, color=T.muted)
    ax.autoscale_view()
    if label:
        roof = max(corner, key=lambda i: xyz[i, 2])
        ax.annotate(
            "Recorded\ncorner",
            xy=points[roof],
            xytext=(10, 6),
            textcoords="offset points",
            fontsize=8,
            color=T.ink,
            va="bottom",
        )
        bottom = points[:, 1].min()
        mid = points[:, 0].mean()
        arrow(ax, (mid - 30, bottom - 14), (mid + 30, bottom - 14), style="<|-|>", lw=1)
        note(
            ax,
            mid,
            bottom - 22,
            "Ground motion, x",
            ha="center",
            va="top",
            fontsize=7.5,
        )
    return points


def peak_story_drift(d):
    """Peak interstory drift (%) along the recorded corner column line."""
    floors = np.column_stack([np.zeros(len(d["time_s"])), d["floor_disp_in"]])
    return np.max(np.abs(np.diff(floors, axis=1)), axis=0) / frame3d.STORY_IN * 100


def draw_frame3d(a, b):
    fig, (model, roof, drift) = figure((0.95, 1.45, 0.8), height=3.5)
    points = draw_frame3d_model(model)
    pad = 0.04 * np.ptp(points[:, 1])
    model.set(
        xlim=(points[:, 0].min() - pad, points[:, 0].max() + 6 * pad),
        ylim=(points[:, 1].min() - 9 * pad, points[:, 1].max() + pad),
    )

    titles(roof, "Corner roof displacement", "Time (s)", "Displacement (in)")
    legend(roof)
    compare(
        roof,
        a["time_s"],
        a["floor_disp_in"][:, -1],
        b["time_s"],
        b["floor_disp_in"][:, -1],
    )
    roof.axhline(0, lw=0.7, color=T.axis)
    roof.set_xlim(0, a["time_s"][-1])

    titles(drift, "Peak story drift", "Drift (%)", "Story")
    stories = np.arange(1, frame3d.STORIES + 1)
    drift.plot(peak_story_drift(a), stories, **ref_line(1.3))
    drift.plot(peak_story_drift(b), stories, **strut_line(1.3))
    drift.set_yticks(stories)
    drift.set_xlim(0, None)
    drift.set_ylim(0.5, frame3d.STORIES + 0.5)
    return fig


def frame3d_stats(a, b):
    print("3D RC frame")
    stats("corner floor displacement (in)", a["floor_disp_in"], b["floor_disp_in"])
    stats("base shear (kip)", a["base_shear_kip"], b["base_shear_kip"])
    drifts = peak_story_drift(a)
    story = np.argmax(drifts)
    worst = np.argmax(np.abs(a["floor_disp_in"][:, -1]))
    print(
        f"  peak story drift {drifts[story]:.4g}% in story {story + 1}; "
        f"peak roof displacement {np.abs(a['floor_disp_in'][worst, -1]):.4g} in at {a['time_s'][worst]:.2f} s"
    )
    xyz, members = frame3d.geometry()
    print(f"  {len(xyz)} nodes, {len(members)} elements, {frame3d.FREE_DOFS} free DOFs")


# One-dimensional consolidation -----------------------------------------------

ISOCHRONES_S = (1.0, 20.0, 50.0, 200.0)


def draw_consolidation(a, b):
    fig, (model, profile, settle) = figure((0.7, 1.2, 1.3), height=3.4)
    h = consolidation.HEIGHT_M
    model.add_patch(Rectangle((0, 0), 1, h, facecolor=T.fill, edgecolor=T.ink, lw=1.2))
    for y in range(1, consolidation.LAYERS):
        model.plot([0, 1], [y, y], lw=0.5, color=T.muted)
    fixed_base(model, 0.5, 0, 0.75, ticks=6)
    for x in (0.15, 0.5, 0.85):
        arrow(model, (x, h + 1.7), (x, h + 0.05), lw=1.1)
    note(model, 0.5, h + 1.9, "1,000 kN", ha="center", va="bottom", color=T.ink)
    for y in (h - 3.2, h - 1.6):
        arrow(model, (1.25, y), (1.25, y + 1.2), color=T.muted, lw=0.9)
    note(model, 1.55, h - 1.4, "Drains at\nthe surface", va="center")
    note(model, 1.55, h / 2 - 0.5, "10 m clay,\n10 u-p\nelements", va="center")
    note(model, 1.55, 0.9, "Sealed\nbase", va="center")
    model.set(xlim=(-0.5, 3.9), ylim=(-1.2, h + 3.2))

    titles(profile, "Pore pressure", "Pore pressure (kPa)", "Depth (m)")
    depth = h - a["elevation_m"]
    for t in ISOCHRONES_S:
        k = consolidation.step(t)
        profile.plot(a["pore_kpa"][k], depth, **ref_line(1.2))
        profile.plot(b["pore_kpa"][k], depth, **strut_line(1.2))
        profile.annotate(
            f"{t:g} s",
            xy=(a["pore_kpa"][k, 0], depth[0]),
            xytext=(-6, 0),
            textcoords="offset points",
            fontsize=7.5,
            color=T.ink,
            ha="right",
            va="center",
        )
    profile.invert_yaxis()
    profile.set_xlim(0, 680)

    titles(settle, "Surface settlement", "Time (s)", "Settlement (mm)")
    legend(settle)
    compare(
        settle,
        a["time_s"],
        a["settlement_mm"],
        b["time_s"],
        b["settlement_mm"],
        lw=1.3,
    )
    settle.set_xscale("log")
    settle.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    )
    settle.set_xlim(a["time_s"][0], a["time_s"][-1])
    settle.set_ylim(0, 1.08 * a["settlement_mm"].max())
    settle.invert_yaxis()
    return fig


def consolidation_stats(a, b):
    print("One-dimensional consolidation")
    stats("pore pressure (kPa)", a["pore_kpa"], b["pore_kpa"])
    stats("settlement (mm)", a["settlement_mm"], b["settlement_mm"])
    excess = (
        a["pore_kpa"][:, 0] - consolidation.UNIT_WEIGHT_WATER * consolidation.HEIGHT_M
    )
    k = np.argmax(excess)
    print(
        f"  peak base excess pore pressure {excess[k]:.4g} kPa at {a['time_s'][k]:g} s; "
        f"{excess[-1]:.3g} kPa at {a['time_s'][-1]:g} s"
    )
    for t in (1.0, 10.0, 50.0, 200.0):
        k = consolidation.step(t)
        print(f"  settlement at {t:g} s: {a['settlement_mm'][k]:.4g} mm")


# Shell strip rolled into a ring ----------------------------------------------

SHELL_STATES = (4, 9, 14, 19)  # Load steps drawn, up to one closed ring.
SHELL_VIEW = (-24, 24)


def shell_quads(xyz):
    tags = np.arange(20)
    corners = (tags, tags + 1, tags + 22, tags + 21)
    return np.stack([xyz[..., c, :] for c in corners], axis=-2)


def draw_shell_model(ax, a, b, states=SHELL_STATES, view=SHELL_VIEW):
    base = shell.initial_coordinates()
    shapes = [base] + [base + a["displacement"][k] for k in states]
    weights = np.linspace(0.2, 1.0, len(shapes))
    polys = []
    for shape, weight in zip(shapes, weights):
        sx, sy, depth = project(shell_quads(shape), *view)
        for q in range(len(sx)):
            polys.append((depth[q].mean(), np.column_stack([sx[q], sy[q]]), weight))
    polys.sort(key=lambda p: -p[0])
    ax.add_collection(
        PolyCollection(
            [p for _, p, _ in polys],
            facecolors=[
                matplotlib.colors.to_rgba(T.opensees, 0.06 + 0.3 * w) for *_, w in polys
            ],
            edgecolors=[
                matplotlib.colors.to_rgba(T.opensees, 0.25 + 0.75 * w)
                for *_, w in polys
            ],
            linewidths=0.5,
        )
    )
    edge = np.arange(0, 21)
    for k in states:
        sx, sy, _ = project(base[edge] + b["displacement"][k][edge], *view)
        ax.plot(sx, sy, **{**strut_line(1.3), "zorder": 4})
    sx, sy, _ = project(base[[0, 21]], *view)
    ax.plot(sx, sy, color=T.ink, lw=3.2, solid_capstyle="butt", zorder=5)
    ax.autoscale_view()
    return base


def draw_shell(a, b):
    fig, (model, tip) = figure((1.3, 1.0), height=3.5, wspace=0.12)
    base = draw_shell_model(model, a, b)
    sx, sy, _ = project(base, *SHELL_VIEW)
    note(
        model,
        sx[0] - 0.3,
        sy[0] - 0.5,
        "Clamped\nedge",
        ha="right",
        va="top",
        color=T.ink,
    )
    note(
        model,
        sx[20] - 1.0,
        sy[20] - 0.9,
        "Unloaded strip, 20 × 1 × 1",
        ha="right",
        va="top",
    )
    for k in SHELL_STATES[:2]:
        ex, ey, _ = project(base[20] + a["displacement"][k, 20], *SHELL_VIEW)
        share = a["load_factor"][k] * shell.END_MOMENT / shell.RING_MOMENT
        note(model, ex + 0.5, ey + 0.2, f"{share:g} M", fontsize=7.5, color=T.ink)
    rx, ry, _ = project(base + a["displacement"][SHELL_STATES[-1]], *SHELL_VIEW)
    left = np.argmin(rx)
    model.annotate(
        "M closes\nthe ring",
        xy=(rx[left], ry[left]),
        xytext=(rx[left] - 3.2, ry[left] - 1.2),
        ha="right",
        va="center",
        fontsize=7.5,
        color=T.ink,
        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": T.muted},
    )
    model.set_xlim(sx.min() - 7.5, sx.max() + 0.6)
    model.set_ylim(sy.min() - 3.2, None)

    ring = a["load_factor"] * shell.END_MOMENT / shell.RING_MOMENT
    titles(
        tip,
        "Free-end displacement",
        "End moment / ring-closing moment M",
        "Displacement / length",
    )
    legend(tip, theory="Closed form", inside="upper right")
    s = np.linspace(1e-6, ring[-1], 400)
    theta = 2 * np.pi * s
    for column, exact in (
        (0, np.sin(theta) / theta - 1),
        (2, (1 - np.cos(theta)) / theta),
    ):
        ya = a["displacement"][:, 20, column] / shell.LENGTH
        yb = b["displacement"][:, 20, column] / shell.LENGTH
        tip.plot(np.r_[0, ring], np.r_[0, ya], **ref_line(1.4))
        tip.plot(s, exact, color=T.ink, lw=0.8, ls=(0, (2, 2)), zorder=4)
        tip.plot(np.r_[0, ring], np.r_[0, yb], **strut_line(1.4))
    note(tip, 0.06, 0.82, "Out of plane", color=T.ink)
    note(tip, 0.45, -0.42, "Along the strip", color=T.ink)
    tip.axhline(0, lw=0.7, color=T.axis)
    tip.set_xlim(0, ring[-1] * 1.02)
    tip.set_ylim(-1.35, 1.05)
    return fig


def shell_stats(a, b):
    print("Shell strip rolled into a ring")
    stats("displacement", a["displacement"], b["displacement"])
    stats("rotation about y (rad)", a["rotation_y"], b["rotation_y"])
    ring = a["load_factor"] * shell.END_MOMENT / shell.RING_MOMENT
    for k in (19, len(ring) - 1):
        theta = 2 * np.pi * ring[k]
        exact = np.array([np.sin(theta) / theta - 1, 0, (1 - np.cos(theta)) / theta])
        print(
            f"  M/M_ring {ring[k]:.4g}: tip {a['displacement'][k, 20] / shell.LENGTH} "
            f"(closed form {exact}), end rotation {a['rotation_y'][k, 20]:.10g} rad"
        )


# Mega-tall building ----------------------------------------------------------


def draw_megatall_model(ax, view=(-35, 12)):
    g = megatall.geometry()
    sx, sy, depth = project(g["xyz"], *view)
    points = np.column_stack([sx, sy])
    quads = g["shells"]
    order = np.argsort(-depth[quads].mean(axis=1))
    ax.add_collection(
        PolyCollection(
            points[quads[order]],
            facecolors=matplotlib.colors.to_rgba(T.muted, 0.22),
            edgecolors="none",
        )
    )
    lines = g["lines"]
    shade = depth[lines].mean(axis=1)
    colors = np.tile(matplotlib.colors.to_rgba(T.ink), (len(lines), 1))
    colors[:, 3] = 0.12 + 0.5 * (shade.max() - shade) / np.ptp(shade)
    ax.add_collection(LineCollection(points[lines], colors=colors, linewidths=0.18))
    ax.autoscale_view()
    return g


def draw_megatall():
    fig = plt.figure(figsize=(WIDTH, 4.2), facecolor=T.surface)
    model = fig.add_axes((0.02, 0.03, 0.12, 0.94))
    sketch(model)
    g = draw_megatall_model(model)
    top = g["xyz"][:, 2].max()
    facts = (
        f"{top:.0f} m tall\n{g['counts'][0]:,} nodes\n{g['counts'][1]:,} elements\n"
        f"{megatall.FREE_DOFS:,} free DOFs"
    )
    fig.text(
        0.155, 0.62, facts, color=T.ink, fontsize=8.5, va="center", linespacing=1.6
    )
    fig.text(
        0.155,
        0.36,
        "Fiber beam-columns,\nlayered-shell walls,\ntrusses and rigid\ndiaphragms",
        color=T.muted,
        fontsize=8,
        va="center",
        linespacing=1.5,
    )
    bars = fig.add_axes((0.49, 0.2, 0.46, 0.58))
    chart(bars)
    bars.grid(axis="y", visible=False)
    times, earthquake_steps = megatall.published_seconds()
    names = list(times)
    if any(name.startswith("OpenSeesSP") for name in names):
        note_text = "OpenSees solver and numbering tuned for MegaTall."
        if any("Hybrid" in name for name in names):
            note_text += " Hybrid calibration ran before timing."
        fig.text(0.155, 0.045, note_text, color=T.muted, fontsize=8, va="bottom")
    seconds = np.array(list(times.values()))
    y = np.arange(len(names))[::-1]
    hybrid = "#008578" if T is LIGHT else "#40c9b1"
    colors = [
        hybrid
        if "Hybrid" in name
        else T.opensees
        if name.lower().startswith("opensees")
        else T.strut
        for name in names
    ]
    bars.barh(y, seconds, height=0.55, color=colors)
    for yi, sec in zip(y, seconds):
        note(
            bars,
            sec + seconds.max() * 0.025,
            yi,
            f"{sec:,.1f} s" if sec >= 10 else f"{sec:.2f} s",
            va="center",
            color=T.ink,
            fontsize=8.5,
        )
    bars.set_yticks(y, names, color=T.ink, fontsize=8.5)
    bars.set_xlabel("Wall time (s)", color=T.muted, fontsize=8.5)
    bars.set_xlim(0, seconds.max() * 1.22)
    bars.set_title(
        f"Wall time with recorders, 10 gravity + {earthquake_steps} earthquake steps",
        loc="left",
        fontsize=10,
        fontweight="semibold",
        color=T.ink,
        pad=10,
    )
    return fig


# Teasers ---------------------------------------------------------------------


def teaser(draw, *args):
    fig = plt.figure(figsize=(3.2, 2.4), facecolor=T.surface)
    ax = fig.add_axes((0.04, 0.04, 0.92, 0.92))
    draw(ax, *args)
    return fig


def teaser_frame3d(ax):
    sketch(ax)
    draw_frame3d_model(ax, label=False)


def teaser_shell(ax, a, b):
    sketch(ax)
    draw_shell_model(ax, a, b)


def teaser_wall(ax, a, b):
    chart(ax)
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    compare(
        ax,
        a["drift_pct"],
        a["base_shear_kip"],
        b["drift_pct"],
        b["base_shear_kip"],
        lw=0.8,
    )
    ax.axhline(0, lw=0.6, color=T.axis)
    ax.axvline(0, lw=0.6, color=T.axis)


def teaser_consolidation(ax, a, b):
    chart(ax)
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    depth = consolidation.HEIGHT_M - a["elevation_m"]
    for t in (0.5, 2.0, 5.0, 10.0, 20.0, 50.0, 200.0):
        k = consolidation.step(t)
        ax.plot(a["pore_kpa"][k], depth, **ref_line(1.3))
        ax.plot(b["pore_kpa"][k], depth, **strut_line(1.3))
    ax.invert_yaxis()


# Driver ----------------------------------------------------------------------


def save(fig, name, dpi=DPI):
    suffix = "" if T is LIGHT else "-dark"
    fig.savefig(OUTPUT / f"{name}{suffix}.png", dpi=dpi, facecolor=T.surface)
    plt.close(fig)


def timing_line(name, samples):
    line = "  ".join(
        f"{engine} {np.median(v):.3f} [{min(v):.3f}-{max(v):.3f}] n={len(v)}"
        for engine, v in samples.items()
    )
    print(f"  {name:50} {line}")


def timings():
    """End-to-end seconds from the gallery runners and run_benchmarks.py."""
    print("End-to-end timings (median [range] of measured samples, seconds)")
    for times in sorted(GALLERY.glob("*/times.json")):
        timing_line(times.parent.name, json.loads(times.read_text()))
    summary = ROOT / "build/gallery-times/summary.json"
    if summary.exists():
        data = json.loads(summary.read_text())
        print(f"  run_benchmarks.py at {data['git_rev'][:8]}:")
        for case in data["cases"]:
            samples = {
                e: case[e]["times_s"] for e in ("opensees", "strut") if e in case
            }
            timing_line(case["name"], samples)


def main():
    global T
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--megatall-only",
        action="store_true",
        help="Refresh the tower from the published benchmark report.",
    )
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "font.family": ["Inter", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.labelpad": 5,
            "axes.titlepad": 8,
            "axes.unicode_minus": True,
            "savefig.facecolor": "auto",
        }
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.megatall_only:
        for T in (LIGHT, DARK):
            save(draw_megatall(), "megatall")
        return
    frames = [
        frame.data(VALIDATION / "opensees_example_mrf_dynamic_concentrated" / e)
        for e in ("reference", "strut")
    ]
    piles = [
        pile.data(VALIDATION / "opensees_example_laterally_loaded_pile_foundation" / e)
        for e in ("reference", "strut")
    ]
    soils = [
        consolidation.data(
            VALIDATION / "opensees_example_one_dimensional_consolidation" / e
        )
        for e in ("reference", "strut")
    ]
    walls = [dict(np.load(wall.RESULTS / f"{e}.npz")) for e in ("reference", "strut")]
    frames3d = [
        dict(np.load(frame3d.RESULTS / f"{e}.npz")) for e in ("reference", "strut")
    ]
    shells = [dict(np.load(shell.RESULTS / f"{e}.npz")) for e in ("reference", "strut")]

    frame_stats(*frames)
    pile_stats(*piles)
    wall_stats(*walls)
    frame3d_stats(*frames3d)
    consolidation_stats(*soils)
    shell_stats(*shells)
    timings()

    for theme in (LIGHT, DARK):
        T = theme
        save(draw_frame(*frames), "frame")
        save(draw_pile(*piles), "pile")
        save(draw_wall(*walls), "wall")
        save(draw_frame3d(*frames3d), "frame3d")
        save(draw_consolidation(*soils), "consolidation")
        save(draw_shell(*shells), "shell")
        save(draw_megatall(), "megatall")
        save(teaser(teaser_frame3d), "teaser-frame3d")
        save(teaser(teaser_wall, *walls), "teaser-wall")
        save(teaser(teaser_shell, *shells), "teaser-shell")
        save(teaser(teaser_consolidation, *soils), "teaser-consolidation")


if __name__ == "__main__":
    main()
