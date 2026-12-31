"""Stage 4.1 diagnostic plots (9 per trial) and cross-mode comparison figure."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw, ImageFont

from camargo_stage1.viz.config import MARKER_COLORS_HEX, RESIDUAL_HIGHLIGHT_HEX
from camargo_stage1.viz.kinematics import KinematicsProvider
from camargo_stage1.viz.renderer import RenderOptions, StaticBoneRenderer

INK = "#1E293B"
MUTED = "#52606D"
GRID = "#DCE3EA"
BLUE = "#4F7FA8"
ORANGE = "#B8794B"
TEAL = "#007A70"
RED = "#B5384B"
SLATE = "#64748B"


def _fig(width: float, height: float, title: str, subtitle: str) -> Figure:
    fig = Figure(figsize=(width, height), dpi=135, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.04, 1 - 0.24 / height, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.04, 1 - 0.52 / height, subtitle, fontsize=9.5, color=MUTED, va="top")
    return fig


def _save(fig: Figure, path: Path) -> None:
    fig.savefig(path, dpi=135, facecolor="white")
    fig.clear()


def _style(ax) -> None:
    ax.set_facecolor("#F7F9FB")
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#CBD5E1")


def _load_pil_font(size: int, bold: bool = False):
    for name in (["DejaVuSans-Bold.ttf", "NotoSansCJK-Bold.ttc"] if bold else ["DejaVuSans.ttf", "NotoSansCJK-Regular.ttc"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_trial_plots(result: dict, out_dir: Path, renderer: StaticBoneRenderer) -> list[str]:
    """Generate all 9 required diagnostic figures for one trial."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    arr = result["_arrays"]
    data = arr["data"]
    e = arr["errors_mm"]
    fr_rmse = arr["frame_rmse_mm"]
    derivs = arr["derivs"]
    ts = data["timestamps"]
    mode = result["mode"]
    trial = result["trial"]
    peak = result["peak_diagnosis"]
    pf = peak["peak_frame"]
    pm_name = peak["peak_marker"]
    pm_idx = list(data["marker_names"]).index(pm_name)
    win = arr["window_indices"]
    header = f"{mode} / {trial}"
    saved = []

    # 1. Per-frame RMSE & Max error curves (+ condition speed for treadmill)
    nrows = 3 if arr["is_treadmill_speed"] else 2
    fig = _fig(12.2, 3.0 + 2.1 * nrows, f"01 · Frame-by-frame Marker RMSE & Max Error — {header}",
               f"Global pooled RMSE: {result['overall']['rms_mm']:.2f} mm  |  Mean of frame RMSE: {result['overall']['mean_of_frame_rmse_mm']:.2f} mm  |  Peak: {peak['peak_error_mm']:.2f} mm ({pm_name}, frame #{pf})")
    axes = fig.subplots(nrows, 1, sharex=True, squeeze=False)[:, 0]
    fig.subplots_adjust(left=0.08, right=0.97, top=1 - 0.85 / fig.get_figheight(), bottom=0.55 / fig.get_figheight(), hspace=0.25)
    _style(axes[0])
    axes[0].plot(ts, fr_rmse, color=BLUE, lw=0.9)
    axes[0].axhline(result["overall"]["rms_mm"], color=TEAL, ls="--", lw=1.0, label=f"Pooled RMSE {result['overall']['rms_mm']:.2f} mm")
    axes[0].axvline(ts[pf], color=RED, ls=":", lw=1.0)
    axes[0].set_ylabel("Frame RMSE (mm)", color=INK, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[0].set_ylim(bottom=0)

    _style(axes[1])
    fr_max = np.nanmax(e, axis=1)
    axes[1].plot(ts, fr_max, color=SLATE, lw=0.8)
    for thr, col in ((20, TEAL), (40, ORANGE), (100, RED)):
        axes[1].axhline(thr, color=col, ls="--", lw=0.8, alpha=0.8, label=f"{thr} mm")
    axes[1].scatter([ts[pf]], [peak["peak_error_mm"]], color=RED, s=26, zorder=5)
    axes[1].set_ylabel("Frame Max (mm)", color=INK, fontsize=9)
    axes[1].legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    axes[1].set_ylim(bottom=0)

    if arr["is_treadmill_speed"]:
        _style(axes[2])
        axes[2].plot(ts, data["condition_speed"], color=TEAL, lw=1.1)
        axes[2].set_ylabel("Belt Speed (m/s)", color=INK, fontsize=9)
        axes[2].set_ylim(bottom=0)
    axes[-1].set_xlabel("Original Header Time (s)", color=MUTED, fontsize=9.5)
    axes[-1].set_xlim(ts[0], ts[-1])
    p = fig_dir / "01_frame_rmse_and_max.png"
    _save(fig, p)
    saved.append(p.name)

    # 2. Per-marker RMSE ranking
    rows = result["markers"]
    fig = _fig(11.6, 8.2, f"02 · Per-Marker Error Ranking (Sorted by RMSE) — {header}",
               "All valid paired observations (mm). Bars show Mean, RMSE, P95; right panel shows Maximum single residual.")
    a, b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.25, 0.9]})
    fig.subplots_adjust(left=0.14, right=0.96, top=0.89, bottom=0.07, wspace=0.16)
    y = np.arange(len(rows))
    for ax in (a, b):
        _style(ax)
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.set_xlabel("Error (mm)", fontsize=9, color=MUTED)
    a.set_yticks(y, [r["marker"] for r in rows], fontsize=8)
    b.set_yticks([])
    a.barh(y - 0.24, [r["mean_mm"] for r in rows], height=0.22, color=TEAL, label="Mean")
    a.barh(y, [r["rms_mm"] for r in rows], height=0.22, color=BLUE, label="RMSE")
    a.barh(y + 0.24, [r["p95_mm"] for r in rows], height=0.22, color=ORANGE, label="P95")
    a.legend(frameon=False, fontsize=8.5, loc="lower right")
    maxv = np.array([r["max_mm"] for r in rows])
    b.hlines(y, 0, maxv, color="#E2A4AE", lw=1.6)
    b.scatter(maxv, y, color=RED, s=22, zorder=4)
    b.set_xlim(0, max(1.0, float(np.max(maxv)) * 1.18))
    for j, (r, mv) in enumerate(zip(rows, maxv)):
        b.text(mv + float(np.max(maxv)) * 0.02, j, f"{mv:.1f} (#{r['max_frame']})", va="center", fontsize=7.5, color=INK)
    p = fig_dir / "02_marker_rmse_ranking.png"
    _save(fig, p)
    saved.append(p.name)

    # 3. Marker x Time error heatmap (block-max downsampling preserves every spike!)
    order = [list(data["marker_names"]).index(r["marker"]) for r in rows]
    mat = e[:, order].T  # [M, T]
    max_cols = 900
    if mat.shape[1] > max_cols:
        edges = np.linspace(0, mat.shape[1], max_cols + 1, dtype=int)
        hm = np.full((mat.shape[0], max_cols), np.nan)
        t_hm = np.empty(max_cols)
        for c in range(max_cols):
            sl = mat[:, edges[c]:edges[c + 1]]
            hm[:, c] = np.nanmax(sl, axis=1)
            t_hm[c] = 0.5 * (ts[edges[c]] + ts[edges[c + 1] - 1])
        ds_note = f" (block-max into {max_cols} bins to preserve all transient spikes)"
    else:
        hm = mat
        t_hm = ts
        ds_note = " (full native resolution)"
    fig = _fig(12.2, 7.2, f"03 · Marker × Time Error Heatmap — {header}",
               f"Rows ordered by marker RMSE; color clipped at 60 mm for visibility{ds_note}")
    ax = fig.subplots(1, 1)
    fig.subplots_adjust(left=0.14, right=0.92, top=0.87, bottom=0.10)
    im = ax.imshow(hm, aspect="auto", interpolation="nearest", cmap="magma_r", vmin=0, vmax=60,
                   extent=[float(t_hm[0]), float(t_hm[-1]), len(rows) - 0.5, -0.5])
    ax.set_yticks(np.arange(len(rows)), [r["marker"] for r in rows], fontsize=7.5)
    ax.set_xlabel("Original Header Time (s)", fontsize=9.5, color=MUTED)
    cbar = fig.colorbar(im, ax=ax, pad=0.015)
    cbar.set_label("Error (mm, clipped at 60 mm)", fontsize=8.5, color=MUTED)
    ax.axvline(ts[pf], color="#00B4D8", ls=":", lw=1.1)
    p = fig_dir / "03_marker_time_heatmap.png"
    _save(fig, p)
    saved.append(p.name)

    # 4. Segment error stats
    segs = [s for s in result["segments"] if s["n_markers"] > 0]
    fig = _fig(10.8, 5.2, f"04 · Body-Segment Pooled Marker Error — {header}",
               "Segments without attached markers (talus, toes, torso) are omitted from bars.")
    ax = fig.subplots(1, 1)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.84, bottom=0.16)
    _style(ax)
    x = np.arange(len(segs))
    w = 0.24
    ax.bar(x - w, [s["mean_mm"] for s in segs], width=w, color=TEAL, label="Mean")
    ax.bar(x, [s["rms_mm"] for s in segs], width=w, color=BLUE, label="RMSE")
    ax.bar(x + w, [s["p95_mm"] for s in segs], width=w, color=ORANGE, label="P95")
    ax.scatter(x, [s["max_mm"] for s in segs], color=RED, marker="D", s=26, zorder=5, label="Max")
    for xi, s in zip(x, segs):
        ax.text(xi, s["max_mm"] + max(2.0, 0.02 * peak["peak_error_mm"]), f"{s['max_mm']:.0f}", ha="center", fontsize=7.5, color=RED)
    ax.set_xticks(x, [f"{s['body']}\n(n={s['n_markers']})" for s in segs], fontsize=8.5)
    ax.set_ylabel("Error (mm)", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper right")
    p = fig_dir / "04_segment_error_stats.png"
    _save(fig, p)
    saved.append(p.name)

    # 5. Error distribution (histogram + ECDF)
    vals = e[np.isfinite(e)]
    fig = _fig(11.6, 4.8, f"05 · Marker Error Distribution — {header}",
               f"n={vals.size:,} valid observations  |  P50={result['overall']['median_mm']:.2f}, P95={result['overall']['p95_mm']:.2f}, P99={result['overall']['p99_mm']:.2f}, Max={result['overall']['max_mm']:.2f} mm")
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.07, right=0.96, top=0.82, bottom=0.14, wspace=0.22)
    _style(a)
    clipped = np.clip(vals, 0, 80)
    a.hist(clipped, bins=60, color=BLUE, alpha=0.82, edgecolor="white", lw=0.4)
    for thr, col in ((20, TEAL), (40, ORANGE)):
        a.axvline(thr, color=col, ls="--", lw=1.1, label=f"{thr} mm")
    a.set_xlabel("Error (mm, tail >80 mm grouped at right bin)", fontsize=9, color=MUTED)
    a.set_ylabel("Observation Count", fontsize=9, color=INK)
    a.legend(frameon=False, fontsize=8.5)

    _style(b)
    sv = np.sort(vals)
    ecdf = np.linspace(0, 100, len(sv))
    step = max(1, len(sv) // 4000)
    b.plot(sv[::step], ecdf[::step], color=INK, lw=1.4)
    for thr, col in ((20, TEAL), (40, ORANGE), (100, RED)):
        pct = float(np.mean(vals <= thr) * 100.0)
        b.axvline(thr, color=col, ls="--", lw=0.9, label=f"≤{thr} mm: {pct:.2f}%")
    b.set_xlim(0, min(max(120.0, float(sv[-1]) * 1.02), 220.0))
    b.set_ylim(0, 102)
    b.set_xlabel("Error (mm)", fontsize=9, color=MUTED)
    b.set_ylabel("Cumulative Observations (%)", fontsize=9, color=INK)
    b.legend(frameon=False, fontsize=8, loc="lower right")
    p = fig_dir / "05_error_distribution.png"
    _save(fig, p)
    saved.append(p.name)

    # 6. Condition / speed-bin error stats
    c_rows = [c for c in result["conditions_agg"] if c["n_valid"] > 0]
    fig = _fig(11.6, max(4.6, 0.36 * len(c_rows) + 1.8), f"06 · Error Statistics by Condition / Speed Bin — {header}",
               "Treadmill uses official 0.05 m/s bins + standstill/speed_transition; other modes use exact original Label values.")
    ax = fig.subplots(1, 1)
    fig.subplots_adjust(left=0.20, right=0.95, top=1 - 0.85 / fig.get_figheight(), bottom=0.60 / fig.get_figheight())
    _style(ax)
    y = np.arange(len(c_rows))
    ax.set_ylim(len(y) - 0.5, -0.5)
    cols = [ORANGE if c["is_transition"] else BLUE for c in c_rows]
    ax.barh(y, [c["rms_mm"] for c in c_rows], height=0.58, color=cols, label="RMSE (orange = transition/turn)")
    ax.scatter([c["p95_mm"] for c in c_rows], y, color=INK, s=22, zorder=4, label="P95")
    for j, c in enumerate(c_rows):
        ax.text(max(c["rms_mm"], c["p95_mm"]) + 0.8, j, f"RMSE {c['rms_mm']:.1f} | max {c['max_mm']:.0f} mm (n={c['n_frames']})", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(y, [c["condition"] for c in c_rows], fontsize=8)
    ax.set_xlim(0, max(c["p95_mm"] for c in c_rows) * 1.38 + 4.0)
    ax.set_xlabel("Error (mm)", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    p = fig_dir / "06_condition_error_stats.png"
    _save(fig, p)
    saved.append(p.name)

    # 7. Peak marker Measured vs Virtual XYZ + 3D error norm (+/- 0.35 s)
    meas_mm = data["measured_markers"][win, pm_idx, :] * 1000.0
    virt_mm = data["predicted_markers"][win, pm_idx, :] * 1000.0
    err_win = e[win, pm_idx]
    t_win = ts[win]
    fig = _fig(11.6, 8.2, f"07 · Peak Anomaly Marker XYZ Window — {pm_name} @ Frame #{pf} ({header})",
               f"Peak {peak['peak_error_mm']:.2f} mm at {ts[pf]:.3f} s ({peak['peak_condition']})  |  Pattern (>40 mm): {peak['pattern_at_40mm']}  |  Scope: {peak['scope_at_40mm']}")
    axes = fig.subplots(4, 1, sharex=True)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.89, bottom=0.07, hspace=0.22)
    for k, axis_name in enumerate(("X", "Y", "Z")):
        _style(axes[k])
        axes[k].plot(t_win, meas_mm[:, k], color=BLUE, lw=1.4, marker=".", ms=3.5, label="Measured (mm)")
        axes[k].plot(t_win, virt_mm[:, k], color=ORANGE, lw=1.4, ls="--", label="Virtual (mm)")
        axes[k].axvline(ts[pf], color=RED, ls=":", lw=1.2)
        axes[k].set_ylabel(f"World {axis_name}\n(mm)", fontsize=8.5, color=INK)
        axes[k].ticklabel_format(axis="y", useOffset=False, style="plain")
        if k == 0:
            axes[k].legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
    _style(axes[3])
    axes[3].plot(t_win, err_win, color=TEAL, lw=1.5, marker=".", ms=3.5, label="3D Euclidean Error")
    for thr, col in ((20, SLATE), (40, ORANGE), (100, RED)):
        if peak["peak_error_mm"] >= thr * 0.7:
            axes[3].axhline(thr, color=col, ls="--", lw=0.8)
    axes[3].axvline(ts[pf], color=RED, ls=":", lw=1.2)
    axes[3].set_ylabel("3D Error\n(mm)", fontsize=8.5, color=INK)
    axes[3].set_xlabel("Original Header Time (s)", fontsize=9.5, color=MUTED)
    axes[3].set_ylim(bottom=0)
    p = fig_dir / "07_peak_marker_xyz_window.png"
    _save(fig, p)
    saved.append(p.name)

    # 8. Kinematics curves near peak (+/- 0.35 s)
    body_names = data["body_names"].tolist()
    coord_names = data["coordinate_names"].tolist()
    pelvis_idx = body_names.index("pelvis")
    fig = _fig(11.6, 9.2, f"08 · Pelvis & Hip/Knee/Ankle Kinematics Near Peak Frame #{pf} — {header}",
               "Unsmoothed differences on original 200 Hz Header (backward step / midpoint accel, aligned to interval end).")
    axes = fig.subplots(5, 1, sharex=True)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.90, bottom=0.06, hspace=0.24)
    _style(axes[0])
    axes[0].plot(t_win, derivs["body_step_mm"][win, pelvis_idx], color=INK, lw=1.3, label="Pelvis step (mm)")
    axes[0].axvline(ts[pf], color=RED, ls=":", lw=1.2)
    axes[0].set_ylabel("Pelvis Step\n(mm)", fontsize=8.5, color=INK)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")

    _style(axes[1])
    axes[1].plot(t_win, derivs["body_acceleration_mm_s2"][win, pelvis_idx] / 1000.0, color=TEAL, lw=1.3, label="Pelvis linear accel (m/s²)")
    axes[1].axvline(ts[pf], color=RED, ls=":", lw=1.2)
    axes[1].set_ylabel("Pelvis Accel\n(m/s²)", fontsize=8.5, color=INK)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")

    for ax, jbase, lbl in ((axes[2], "hip_flexion", "Hip Flexion"), (axes[3], "knee_angle", "Knee Angle"), (axes[4], "ankle_angle", "Ankle Angle")):
        _style(ax)
        for s, col, nm in (("l", BLUE, "Left"), ("r", ORANGE, "Right")):
            ci = coord_names.index(f"{jbase}_{s}")
            ax.plot(t_win, np.rad2deg(data["coordinate_values"][win, ci]), color=col, lw=1.35, label=f"{nm} (°)")
        ax.axvline(ts[pf], color=RED, ls=":", lw=1.2)
        ax.set_ylabel(f"{lbl}\n(deg)", fontsize=8.5, color=INK)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    axes[-1].set_xlabel("Original Header Time (s)", fontsize=9.5, color=MUTED)
    p = fig_dir / "08_peak_kinematics_window.png"
    _save(fig, p)
    saved.append(p.name)

    # 9. 3D bone + marker overlay screenshot at (peak-1, peak, peak+1)
    prov = KinematicsProvider(Path(result["run_dir"]) / "source_kinematics.npz")
    opts = RenderOptions(show_bones=True, show_markers=True, show_residuals=True, show_axes=True, residual_threshold_mm=40.0)
    triplet = [max(0, pf - 1), pf, min(len(ts) - 1, pf + 1)]
    # Focused view around peak marker's virtual position so the spike & residual vector are unmistakable
    p_ref = data["virtual_markers"][pf, pm_idx] if "virtual_markers" in data else data["predicted_markers"][pf, pm_idx]
    body_idx = body_names.index(peak["peak_body"])
    center_3d = 0.5 * (p_ref + data["body_positions"][pf, body_idx])
    focus_lo = center_3d - np.array([0.36, 0.42, 0.36])
    focus_hi = center_3d + np.array([0.36, 0.42, 0.36])
    panels = []
    for fidx in triplet:
        mf = prov.get_frame(fidx)
        err_f = float(e[fidx, pm_idx])
        img = renderer.render(mf, "three_quarter", opts, focus_bounds=(focus_lo, focus_hi))
        panels.append((f"Frame #{fidx} ({ts[fidx]:.3f} s)  |  {pm_name}: {err_f:.1f} mm", img))

    pad, hh, lh = 14, 72, 26
    pw, ph = panels[0][1].size
    canvas = Image.new("RGB", (3 * pw + 4 * pad, hh + ph + lh + pad), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 14), f"09 · 3D Bone & Marker Anomaly Overlay — {header}", fill=INK, font=_load_pil_font(20, bold=True))
    draw.text((pad, 44), f"Peak: {pm_name} ({peak['peak_body']}) = {peak['peak_error_mm']:.2f} mm @ #{pf}  |  Red highlight >40 mm  |  Measured solid 5mm / Virtual hollow 7mm  |  L {MARKER_COLORS_HEX['L']} R {MARKER_COLORS_HEX['R']}", fill=MUTED, font=_load_pil_font(12))
    for i, (cap, im) in enumerate(panels):
        x = pad + i * (pw + pad)
        draw.rectangle((x - 1, hh - 1, x + pw, hh + ph), outline=RESIDUAL_HIGHLIGHT_HEX if i == 1 else GRID, width=2 if i == 1 else 1)
        canvas.paste(im, (x, hh))
        draw.text((x + pw // 2, hh + ph + 13), cap, fill=RED if i == 1 else INK, font=_load_pil_font(13, bold=(i == 1)), anchor="mm")
    p = fig_dir / "09_peak_3d_bone_marker_overlay.png"
    canvas.save(p)
    saved.append(p.name)
    return saved


def generate_cross_mode_summary(results: list[dict], out_path: Path) -> None:
    """Compare global pooled RMSE, mean of frame RMSE, P95, and Max across the 4 trials."""
    fig = _fig(11.4, 5.0, "Cross-Mode Marker Registration Quality Summary (AB06)",
               "Pooled global RMSE vs arithmetic mean of frame RMSE, P95, and Max (mm). Descriptive comparison only.")
    a, b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.3, 0.9]})
    fig.subplots_adjust(left=0.07, right=0.96, top=0.81, bottom=0.17, wspace=0.22)
    labels = [r["mode"] for r in results]
    x = np.arange(len(labels))
    _style(a)
    w = 0.24
    a.bar(x - w, [r["overall"]["rms_mm"] for r in results], width=w, color=BLUE, label="Pooled RMSE")
    a.bar(x, [r["overall"]["mean_of_frame_rmse_mm"] for r in results], width=w, color=TEAL, label="Mean of Frame RMSE")
    a.bar(x + w, [r["overall"]["p95_mm"] for r in results], width=w, color=ORANGE, label="P95")
    a.set_xticks(x, labels, fontsize=9)
    a.set_ylabel("Error (mm)", fontsize=9.5, color=INK)
    a.legend(frameon=False, fontsize=8, loc="upper right")

    _style(b)
    b.bar(x, [r["peak_diagnosis"]["peak_error_mm"] for r in results], width=0.52, color=RED, alpha=0.85)
    for xi, r in zip(x, results):
        pk = r["peak_diagnosis"]
        b.text(xi, pk["peak_error_mm"] + 4, f"{pk['peak_error_mm']:.1f}\n{pk['peak_marker']}", ha="center", va="bottom", fontsize=7.5, color=INK)
    b.set_xticks(x, labels, fontsize=9)
    b.set_ylabel("Max Single Error (mm)", fontsize=9.5, color=INK)
    b.set_ylim(0, max(r["peak_diagnosis"]["peak_error_mm"] for r in results) * 1.24)
    _save(fig, out_path)
