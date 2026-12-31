"""Full-rate Stage 1.1 figures in the original OpenSim frame and clock."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK = "#162f49"
GRAY = "#53687b"
GRID = "#d9e2ec"
LEFT = "#0868b6"
RIGHT = "#c95414"
TEAL = "#00796d"
VIOLET = "#7948a7"
RED = "#b52345"


def _page(title, subtitle, height):
    fig = Figure(figsize=(13.4, height), dpi=155, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.035, 1 - 0.32 / height, title, fontsize=19, fontweight="bold", color=INK, va="top")
    fig.text(0.035, 1 - 0.76 / height, subtitle, fontsize=11, color=GRAY, va="top")
    return fig


def _export(fig, path):
    fig.savefig(path, dpi=155, facecolor="white")
    fig.clear()


def _style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.tick_params(colors=GRAY, length=0, labelsize=9.5, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _legend(fig, entries):
    lines = [Line2D([], [], lw=2.4, color=color, label=label, ls=ls) for label, color, ls in entries]
    fig.legend(
        handles=lines,
        ncol=len(entries),
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.027, 1 - 0.99 / fig.get_figheight()),
        fontsize=10,
        labelcolor=INK,
    )


def _timeline(title, subtitle, t, labels, legend=(), center=None):
    """Keep a shared physical time axis with the corresponding native frame numbers."""
    n = len(labels)
    height = 2.3 + 1.58 * n
    fig = _page(title, subtitle, height)
    axes = fig.subplots(n, sharex=True, squeeze=False)[:, 0]
    fig.subplots_adjust(top=1 - 1.53 / height, bottom=0.89 / height, left=0.203, right=0.96, hspace=0.25)
    _legend(fig, legend)
    if center is None:
        i, k = 0, len(t) - 1
    else:
        i, k = np.searchsorted(t, t[center] + np.array([-0.16, 0.16]))
        k = min(len(t) - 1, k)
    ticks = np.unique(np.rint(np.linspace(i, k, 9)).astype(int))
    for ax, (label, unit) in zip(axes, labels, strict=True):
        _style(ax)
        ax.set_facecolor("#f7f9fc")
        ax.grid(axis="y", color=GRID, lw=0.6, alpha=0.65)
        ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax.text(
            -0.215,
            0.61,
            label,
            transform=ax.transAxes,
            color=INK,
            va="center",
            weight="bold",
            fontsize=10.5,
        )
        ax.text(-0.215, 0.38, unit, transform=ax.transAxes, color=GRAY, va="center", fontsize=10)
        ax.set_xlim(t[i], t[k])
        if center is not None:
            ax.axvline(t[center], color=RED, ls=":", lw=1.2, zorder=1.8)
    axes[-1].set_xticks(t[ticks], [f"{t[j]:.3f}\n#{j}" for j in ticks])
    axes[-1].set_xlabel(
        "Original Header time (s)   /   zero-based frame", fontsize=10, color=GRAY, labelpad=7
    )
    return fig, axes, slice(i, k + 1)


def _stats(folder, out):
    with (folder / "overall_metrics.csv").open() as f:
        total = next(csv.DictReader(f))
    with (folder / "marker_metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda row: -float(row["rms_mm"] or -1))
    rows.insert(0, dict(marker="All markers", **total))
    fig = _page(
        "Marker agreement in world coordinates",
        f"{int(total['n_valid']):,} valid observations   /   Pooled RMS {float(total['rms_mm']):.2f} mm"
        f"   /   Maximum {float(total['max_mm']):.2f} mm at {total['max_marker']}, "
        f"{total['max_time_s']} s, frame {total['max_frame']}",
        3 + 0.34 * len(rows),
    )
    a, b = fig.subplots(1, 2, width_ratios=[1.05, 1])
    fig.subplots_adjust(left=0.175, right=0.878, top=0.851, bottom=0.07, wspace=0.165)
    _legend(
        fig,
        [("Mean", TEAL, "-"), ("RMS", LEFT, "-"), ("95th percentile", VIOLET, "-"), ("Maximum", RED, "-")],
    )
    y = np.arange(len(rows))
    for ax, title in zip([a, b], ["Distribution by marker", "Largest single residual"], strict=True):
        _style(ax)
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10, weight="bold")
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.axhspan(-0.5, 0.5, color="#dceaf6", zorder=-4)
        for j in y[2::2]:
            ax.axhspan(j - 0.5, j + 0.5, color="#f1f5f9", zorder=-4)
        ax.set_xlabel("Error (mm)", fontsize=10.5, color=GRAY, labelpad=6)
    a.set_yticks(y, [r["marker"] for r in rows])
    a.get_yticklabels()[0].set_weight("bold")
    b.set_yticks([])
    for key, offset, color in [("mean_mm", -0.22, TEAL), ("rms_mm", 0, LEFT), ("p95_mm", 0.22, VIOLET)]:
        a.barh(y + offset, [float(r[key] or "nan") for r in rows], height=0.18, color=color)
    maxima = np.array([float(r["max_mm"] or "nan") for r in rows])
    b.hlines(y, 0, maxima, color="#e9a4b3", lw=1.8)
    b.scatter(maxima, y, color=RED, s=24)
    b.set_xlim(0, np.nanmax(maxima) * 1.16)
    for j, (row, peak) in enumerate(zip(rows, maxima, strict=True)):
        if np.isfinite(peak):
            b.annotate(
                f"{peak:.1f}",
                (peak, j),
                xytext=(6, 0),
                textcoords="offset points",
                fontsize=9.5,
                va="center",
                color=INK,
            )
            b.text(
                1.04,
                j,
                f"{float(row['max_time_s']):.3f}   #{row['max_frame']}",
                transform=b.get_yaxis_transform(),
                fontsize=9.5,
                va="center",
                color=GRAY,
            )
    b.text(1.04, 1.02, "Time (s)  /  frame", transform=b.transAxes, weight="bold", fontsize=10, color=INK)
    _export(fig, out / "marker_errors.png")


SIDES = [("Left", LEFT, "-"), ("Right", RIGHT, "-")]


def _segments(data, stats, out):
    t = data["timestamps"]
    errors = stats["marker_error_mm"]
    bodies = data["marker_bodies"]
    parts = list(dict.fromkeys(b.removesuffix("_l").removesuffix("_r") for b in bodies))
    fig, axes, _ = _timeline(
        "Frame-by-frame marker RMS by segment",
        "Groups follow OpenSim marker attachments. Each panel uses its own vertical scale.",
        t,
        [(p.capitalize(), "RMS (mm)") for p in parts],
        [("Pelvis", INK, "-"), *SIDES],
    )
    for ax, part in zip(axes, parts, strict=True):
        for suffix, color in [("", INK), ("_l", LEFT), ("_r", RIGHT)]:
            idx = bodies == part + suffix
            if not np.any(idx):
                continue
            residual = errors[:, idx]
            n = np.isfinite(residual).sum(axis=1)
            rms = np.sqrt(np.nansum(residual**2, axis=1) / np.where(n > 0, n, np.nan))
            ax.plot(t, rms, lw=1.35, color=color)
        ax.set_ylim(bottom=0)
    _export(fig, out / "segment_errors.png")


def _pelvis(data, stats, out):
    t = data["timestamps"]
    body = list(data["body_names"]).index("pelvis")
    q = list(data["coordinate_names"])
    labels = [(f"World {a}", "m") for a in "XYZ"] + [(s, "degrees") for s in ("Tilt", "List", "Rotation")]
    fig, axes, _ = _timeline(
        "Pelvis translation and orientation",
        "OpenSim ground frame with Y up. IK coordinates retain their original angular branch.",
        t,
        [*labels, ("Relative turn", "degrees / step")],
        [
            ("FK body origin", TEAL, "-"),
            ("Raw IK angles", LEFT, "-"),
            ("Adjacent SO(3) angle", VIOLET, "-"),
        ],
    )
    for i, name in enumerate(("pelvis_tilt", "pelvis_list", "pelvis_rotation")):
        axes[i].plot(t, data["body_positions"][:, body, i], color=TEAL, lw=1.4)
        axes[i + 3].plot(t, np.rad2deg(data["coordinate_values"][:, q.index(name)]), color=LEFT, lw=1.4)
    axes[-1].plot(t, stats["body_rotation_step_deg"][:, body], color=VIOLET, lw=1.25)
    axes[-1].set_ylim(bottom=0)
    _export(fig, out / "pelvis.png")


def _joints(data, out):
    t = data["timestamps"]
    q = list(data["coordinate_names"])
    joints = ["hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle"]
    fig, axes, _ = _timeline(
        "Bilateral joint angles",
        "OpenSim IK coordinate signs and angular offsets are retained, including the knee flexion sign.",
        t,
        [(j.replace("_", " ").capitalize(), "degrees") for j in joints],
        SIDES,
    )
    for ax, joint in zip(axes, joints, strict=True):
        for side, color, _ in SIDES:
            idx = q.index(f"{joint}_{side[0].lower()}")
            ax.plot(t, np.rad2deg(data["coordinate_values"][:, idx]), color=color, lw=1.4)
    _export(fig, out / "joint_angles.png")


def _peak(data, stats, out):
    errors = stats["marker_error_mm"]
    frame, m = np.unravel_index(np.nanargmax(errors), errors.shape)
    names, bodies = data["marker_names"], data["marker_bodies"]
    t = data["timestamps"]
    measured = np.where(data["valid_mask"][..., None], data["measured_markers"], np.nan)
    predicted = data["predicted_markers"]

    # Select the companion on the same body with the largest pair-distance deviation at this frame.
    def distances(x):
        return np.linalg.norm(x - x[:, m : m + 1], axis=-1) * 1000

    raw, fk = distances(measured), distances(predicted)
    diff = np.abs(raw[frame] - fk[frame])
    diff[(bodies != bodies[m]) | (names == names[m])] = np.nan
    pair = np.nanargmax(diff)
    fig, axes, sl = _timeline(
        f"Peak marker residual      {names[m]}",
        f"{errors[frame, m]:.2f} mm at {t[frame]:.3f} s, frame {frame}."
        f"   Largest simultaneous distance change relative to the model on {bodies[m]} uses {names[pair]}.",
        t,
        [(f"World {a}", "mm") for a in "XYZ"]
        + [(f"To {names[pair]}", "Distance (mm)"), ("3D residual", "mm")],
        [
            ("Measured", LEFT, "-"),
            ("Virtual marker", RIGHT, "--"),
            ("Euclidean error", TEAL, "-"),
            ("Peak frame", RED, ":"),
        ],
        center=frame,
    )
    for i, ax in enumerate(axes[:4]):
        a, b = (
            (measured[sl, m, i] * 1000, predicted[sl, m, i] * 1000)
            if i < 3
            else (raw[sl, pair], fk[sl, pair])
        )
        ax.plot(t[sl], a, lw=1.5, marker=".", ms=4, color=LEFT)
        ax.plot(t[sl], b, lw=1.7, ls="--", color=RIGHT)
    axes[-1].plot(t[sl], errors[sl, m], lw=1.6, marker=".", ms=4, color=TEAL)
    axes[-1].set_ylim(bottom=0)
    _export(fig, out / "peak_detail.png")


def _impact(data, stats, out):
    t = data["timestamps"]
    pelvis = list(data["body_names"]).index("pelvis")
    markers = list(data["marker_names"])
    q = list(data["coordinate_names"])
    accel = stats["body_acceleration_mm_s2"][:, pelvis] / 1000
    frame = np.nanargmax(accel)
    fig, axes, sl = _timeline(
        "ASIS residuals and kinematic acceleration",
        f"Peak pelvic translation acceleration at {t[frame]:.3f} s, frame {frame}."
        "   Unsmoothed differences are shown at the final contributing frame.",
        t,
        [
            ("ASIS error", "mm"),
            ("Pelvis linear", "m/s²"),
            ("Pelvis angular", "degrees/s²"),
            ("Hip flexion", "degrees/s²"),
            ("Knee angle", "degrees/s²"),
            ("Ankle angle", "degrees/s²"),
        ],
        [
            *SIDES,
            ("Pelvis magnitude", INK, "-"),
            ("Acceleration peak", RED, ":"),
            ("Both ASIS > 40 mm", "#e6bd55", "-"),
        ],
        center=frame,
    )
    asis = [markers.index(name) for name in ("L_ASIS", "R_ASIS")]
    simultaneous = (stats["marker_error_mm"][sl][:, asis] > 40).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, simultaneous, False])).reshape(-1, 2)
    boundaries = np.r_[t[0], (t[:-1] + t[1:]) / 2, t[-1]]
    for start, stop in edges + sl.start:
        for ax in axes:
            ax.axvspan(boundaries[start], boundaries[stop], facecolor="#e6bd55", alpha=0.26, zorder=0.1)
    for side, color, _ in SIDES:
        j = markers.index(side[0] + "_ASIS")
        axes[0].plot(t[sl], stats["marker_error_mm"][sl, j], color=color, lw=1.7, marker=".", ms=5)
        for ax, joint in zip(axes[3:], ["hip_flexion", "knee_angle", "ankle_angle"], strict=True):
            idx = q.index(f"{joint}_{side[0].lower()}")
            ax.plot(
                t[sl], stats["joint_acceleration_deg_s2"][sl, idx], color=color, lw=1.45, marker=".", ms=4
            )
    axes[1].plot(t[sl], accel[sl], color=INK, lw=1.65, marker=".", ms=5)
    axes[2].plot(
        t[sl], stats["body_angular_acceleration_deg_s2"][sl, pelvis], color=INK, lw=1.65, marker=".", ms=5
    )
    for ax in axes[:3]:
        ax.set_ylim(bottom=0)
    _export(fig, out / "impact.png")


def plot_all(data: dict, folder: Path):
    """Write six PNG figures after metrics.evaluate has run."""
    out = folder / "figures"
    out.mkdir(exist_ok=True, parents=True)
    with np.load(folder / "continuity.npz", allow_pickle=False) as f:
        stats = dict(f)
    if not np.array_equal(stats["timestamps"], data["timestamps"]):
        raise ValueError("Time base differs between figures and continuity metrics")
    _stats(folder, out)
    _segments(data, stats, out)
    _pelvis(data, stats, out)
    _joints(data, out)
    _peak(data, stats, out)
    _impact(data, stats, out)
