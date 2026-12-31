"""Full-sequence and local diagnostic plots for Stage 4.3 (Task 5)."""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from camargo_stage1.reference.motion import ReferenceMotion

from .detector import AnomalyEventRecord, DetectionResult
from .metrics import TemporalMetricsBundle

CLASS_COLORS = {
    "marker_only_anomaly": "#4F7FA8",
    "kinematic_only_anomaly": "#C0392B",
    "marker_and_kinematic_joint_anomaly": "#8E24AA",
    "sustained_spatial_fit_bias": "#D4882A",
    "likely_rapid_physiological_motion": "#2E8B57",
    "uncertain": "#7F8C8D",
}

CLASS_LABELS = {
    "marker_only_anomaly": "Marker only (>40 mm)",
    "kinematic_only_anomaly": "Kinematic only",
    "marker_and_kinematic_joint_anomaly": "Marker + Kinematic joint",
    "sustained_spatial_fit_bias": "Sustained bias (>20 mm, ≥0.25 s)",
    "likely_rapid_physiological_motion": "Likely rapid physio.",
    "uncertain": "Uncertain",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F9FBFD",
            "axes.edgecolor": "#BCC6D0",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.6,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )


def _max_pool_time(mat: np.ndarray, ts: np.ndarray, max_bins: int = 800) -> tuple[np.ndarray, np.ndarray]:
    """Max-pool [T, C] along time so transient spikes are preserved in long-sequence heatmaps."""
    T, C = mat.shape
    if T <= max_bins:
        return mat.T, ts
    edges = np.linspace(0, T, max_bins + 1, dtype=int)
    pooled = np.zeros((max_bins, C), dtype=np.float64)
    t_mid = np.zeros(max_bins, dtype=np.float64)
    for b in range(max_bins):
        s, e = edges[b], max(edges[b] + 1, edges[b + 1])
        sub = mat[s:e]
        pooled[b] = np.nanmax(np.where(np.isfinite(sub), sub, 0.0), axis=0)
        t_mid[b] = 0.5 * (ts[s] + ts[min(e - 1, T - 1)])
    return pooled.T, t_mid


def plot_overview_timeline(
    items: list[tuple[ReferenceMotion, TemporalMetricsBundle, DetectionResult]],
    out_path: Path,
) -> Path:
    _setup_style()
    fig, axes = plt.subplots(len(items), 1, figsize=(13, 2.8 * len(items)), constrained_layout=True)
    if len(items) == 1:
        axes = [axes]
    for ax, (ref, _bundle, det) in zip(axes, items, strict=True):
        t = ref.time.relative_time_s
        p_acc = det.frame_pelvis_acc
        m_err = det.frame_max_marker_err
        ax.plot(t, p_acc, color="#2C3E50", lw=0.7, label="Pelvis accel (m/s²)")
        ax.axhline(10.5, color="#C0392B", ls="--", lw=0.7, alpha=0.65, label="Pelvis floor (10.5 m/s²)")
        ax2 = ax.twinx()
        ax2.plot(t, m_err, color="#4F7FA8", lw=0.6, alpha=0.65, label="Max marker err (mm)")
        ax2.axhline(40.0, color="#4F7FA8", ls=":", lw=0.7, alpha=0.65)
        ax2.set_ylabel("Marker err (mm)", color="#4F7FA8")
        ax2.tick_params(axis="y", labelcolor="#4F7FA8")

        for ev in det.events:
            if ev.diagnostic_class == "sustained_spatial_fit_bias":
                continue
            ts_ev = ref.time.relative_time_s[ev.start_frame]
            te_ev = ref.time.relative_time_s[ev.end_frame]
            col = CLASS_COLORS.get(ev.diagnostic_class, "#7F8C8D")
            ax.axvspan(ts_ev, max(te_ev, ts_ev + t[-1] * 0.002), color=col, alpha=0.28, lw=0)
            ax.axvline(ref.time.relative_time_s[ev.peak_frame], color=col, lw=0.7, alpha=0.7)

        ax.set_title(
            f"{ref.metadata.subject} / {ref.metadata.mode} / {ref.metadata.trial} "
            f"(N={ref.num_frames}, transient events={sum(e.diagnostic_class != 'sustained_spatial_fit_bias' for e in det.events)}, "
            f"bias spans={sum(e.diagnostic_class == 'sustained_spatial_fit_bias' for e in det.events)})"
        )
        ax.set_ylabel("Pelvis accel (m/s²)")
        ax.set_xlim(t[0], t[-1])
        ax.grid(True, alpha=0.5)

    axes[-1].set_xlabel("Relative trial time (s)")
    handles = [
        mpatches.Patch(color=CLASS_COLORS[k], alpha=0.5, label=CLASS_LABELS[k])
        for k in (
            "marker_and_kinematic_joint_anomaly",
            "marker_only_anomaly",
            "kinematic_only_anomaly",
            "likely_rapid_physiological_motion",
            "uncertain",
        )
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), frameon=False)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_trial_timeline(
    ref: ReferenceMotion,
    bundle: TemporalMetricsBundle,
    det: DetectionResult,
    out_path: Path,
) -> Path:
    _setup_style()
    t = ref.time.relative_time_s
    fig, axes = plt.subplots(3, 1, figsize=(13, 7.2), sharex=True, constrained_layout=True)

    # Panel 1: Pelvis linear acceleration & SO(3) angular acceleration
    bi_p = bundle.body_names.index("pelvis")
    axes[0].plot(t, bundle.body_lin_accel_m_s2[:, bi_p], color="#2C3E50", lw=0.75, label="Pelvis lin accel (m/s²)")
    axes[0].axhline(10.5, color="#C0392B", ls="--", lw=0.7, alpha=0.7, label="Floor 10.5 m/s²")
    ax0r = axes[0].twinx()
    ax0r.plot(t, bundle.body_ang_accel_deg_s2[:, bi_p], color="#8E44AD", lw=0.55, alpha=0.55, label="Pelvis ang accel (deg/s²)")
    ax0r.set_ylabel("Ang accel (deg/s²)", color="#8E44AD")
    axes[0].set_ylabel("Lin accel (m/s²)")
    axes[0].legend(loc="upper left")
    axes[0].set_title(f"{ref.metadata.subject} / {ref.metadata.mode} / {ref.metadata.trial} — Full-Sequence Temporal Diagnostics")

    # Panel 2: Max active lower-limb joint angular acceleration
    axes[1].plot(t, det.frame_max_joint_acc, color="#D35400", lw=0.65, label="Max lower-limb joint |accel| (deg/s²)")
    axes[1].axhline(8000.0, color="#C0392B", ls="--", lw=0.65, alpha=0.6, label="Proximal floor 8,000 deg/s²")
    axes[1].axhline(15000.0, color="#7D3C98", ls=":", lw=0.65, alpha=0.6, label="Distal floor 15,000 deg/s²")
    axes[1].set_ylabel("Joint |accel| (deg/s²)")
    axes[1].legend(loc="upper left")

    # Panel 3: Max marker residual & condition speed if treadmill
    axes[2].plot(t, det.frame_max_marker_err, color="#4F7FA8", lw=0.7, label="Frame max valid marker residual (mm)")
    axes[2].axhline(20.0, color="#D4882A", ls=":", lw=0.7, label="20 mm")
    axes[2].axhline(40.0, color="#C0392B", ls="--", lw=0.7, label="40 mm")
    axes[2].axhline(100.0, color="#7B241C", ls="-.", lw=0.7, label="100 mm")
    if ref.conditions.condition_kind == "speed" and ref.conditions.speed_m_s is not None:
        ax2r = axes[2].twinx()
        ax2r.plot(t, ref.conditions.speed_m_s, color="#2E8B57", lw=0.8, alpha=0.6, label="Treadmill speed (m/s)")
        ax2r.set_ylabel("Speed (m/s)", color="#2E8B57")
    axes[2].set_ylabel("Marker error (mm)")
    axes[2].set_xlabel("Relative trial time (s)")
    axes[2].legend(loc="upper left")

    for ev in det.events:
        if ev.diagnostic_class == "sustained_spatial_fit_bias":
            continue
        ts_ev = ref.time.relative_time_s[ev.start_frame]
        te_ev = ref.time.relative_time_s[ev.end_frame]
        col = CLASS_COLORS.get(ev.diagnostic_class, "#7F8C8D")
        for ax in axes:
            ax.axvspan(ts_ev, max(te_ev, ts_ev + t[-1] * 0.002), color=col, alpha=0.22, lw=0)

    axes[-1].set_xlim(t[0], t[-1])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_score_heatmap(
    score_mat: np.ndarray,
    row_names: tuple[str, ...],
    rel_time_s: np.ndarray,
    title: str,
    out_path: Path,
    *,
    vmax: float = 2.5,
) -> Path:
    _setup_style()
    pooled, t_mid = _max_pool_time(score_mat, rel_time_s, max_bins=750)
    fig, ax = plt.subplots(figsize=(12.5, max(3.6, 0.34 * len(row_names) + 1.1)), constrained_layout=True)
    im = ax.imshow(
        pooled,
        aspect="auto",
        interpolation="nearest",
        origin="upper",
        cmap="magma_r",
        vmin=0.0,
        vmax=vmax,
        extent=[float(t_mid[0]), float(t_mid[-1]), len(row_names) - 0.5, -0.5],
    )
    ax.set_yticks(np.arange(len(row_names)))
    ax.set_yticklabels(row_names)
    ax.set_xlabel("Relative trial time (s)  [max-pooled bins preserve single-frame spikes]")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, pad=0.015, shrink=0.92)
    cb.set_label("Score / trigger floor ratio (≥1.0 reaches physical floor)")
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_marker_vs_kinematics(
    items: list[tuple[ReferenceMotion, TemporalMetricsBundle, DetectionResult]],
    out_path: Path,
) -> Path:
    _setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)
    axes_flat = axes.ravel()
    for ax, (ref, _bundle, det) in zip(axes_flat, items, strict=True):
        m_err = det.frame_max_marker_err
        p_acc = det.frame_pelvis_acc
        fin = np.isfinite(m_err) & np.isfinite(p_acc)
        # Compute ±25 ms window max marker error for visual comparison
        T = len(m_err)
        m_win = np.full(T, np.nan)
        safe = np.where(np.isfinite(m_err), m_err, -np.inf)
        for i in range(T):
            lo, hi = max(0, i - 5), min(T, i + 6)
            mx = np.max(safe[lo:hi])
            if np.isfinite(mx):
                m_win[i] = mx

        normal = fin & ~det.frame_kin_candidate_mask & ~det.frame_marker_spike_mask
        mk_only = fin & det.frame_marker_spike_mask & ~det.frame_kin_candidate_mask
        kin_only = fin & det.frame_kin_candidate_mask & (m_win <= 40.0)
        joint = fin & det.frame_kin_candidate_mask & (m_win > 40.0)

        ax.scatter(m_err[normal], p_acc[normal], s=4, c="#95A5A6", alpha=0.22, label=f"Normal ({normal.sum()})")
        if mk_only.any():
            ax.scatter(m_err[mk_only], p_acc[mk_only], s=14, c="#4F7FA8", alpha=0.8, label=f"Marker >40 mm only ({mk_only.sum()})")
        if kin_only.any():
            ax.scatter(m_err[kin_only], p_acc[kin_only], s=14, c="#C0392B", alpha=0.85, label=f"Kin only, ±25ms mk≤40 ({kin_only.sum()})")
        if joint.any():
            ax.scatter(m_err[joint], p_acc[joint], s=20, c="#8E24AA", alpha=0.9, label=f"Joint kin + ±25ms mk>40 ({joint.sum()})")

        ax.axvline(40.0, color="#4F7FA8", ls="--", lw=0.7, alpha=0.7)
        ax.axhline(10.5, color="#C0392B", ls="--", lw=0.7, alpha=0.7)
        r_same = float(np.corrcoef(m_err[fin], p_acc[fin])[0, 1]) if fin.sum() > 2 else float("nan")
        r_win = float(np.corrcoef(m_win[fin], p_acc[fin])[0, 1]) if fin.sum() > 2 else float("nan")
        ax.set_title(f"{ref.metadata.mode} (N={ref.num_frames})  |  r_same={r_same:.3f}, r_±25ms={r_win:.3f}")
        ax.set_xlabel("Same-frame max valid marker residual (mm)")
        ax.set_ylabel("Pelvis linear accel (m/s²)")
        ax.legend(loc="upper right", fontsize=7.5, markerscale=1.3)

    fig.suptitle("Frame Max Marker Residual vs Pelvis Linear Acceleration (Same-Frame vs ±25 ms Window)", fontsize=12)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_local_event_detail(
    ref: ReferenceMotion,
    bundle: TemporalMetricsBundle,
    det: DetectionResult,
    *,
    center_frame: int,
    marker_name: str,
    title_prefix: str,
    out_path: Path,
    half_window_frames: int = 70,
    joint_override: str | None = None,
) -> Path:
    """Detailed 4-panel local diagnostic window around a specific frame & marker."""
    _setup_style()
    T = ref.num_frames
    lo = max(0, center_frame - half_window_frames)
    hi = min(T, center_frame + half_window_frames + 1)
    idx = np.arange(lo, hi)
    t_rel = ref.time.timestamps[idx] - ref.time.timestamps[center_frame]

    m_idx = ref.observations.marker_names.index(marker_name)
    meas = ref.observations.measured_markers_m[idx, m_idx, :] * 1000.0
    virt = ref.observations.virtual_markers_m[idx, m_idx, :] * 1000.0
    res_m = ref.quality.marker_residuals_mm[idx, m_idx]
    max_res = det.frame_max_marker_err[idx]

    bi_p = bundle.body_names.index("pelvis")
    p_acc = bundle.body_lin_accel_m_s2[idx, bi_p]
    p_aacc = bundle.body_ang_accel_deg_s2[idx, bi_p]

    side = "l" if marker_name.startswith("L_") else "r"
    jname = joint_override or (f"hip_flexion_{side}" if f"hip_flexion_{side}" in bundle.coordinate_names else bundle.coordinate_names[0])
    ci = bundle.coordinate_names.index(jname)
    j_ang = bundle.joint_angle_deg[idx, ci]
    j_acc = bundle.joint_accel_deg_s2[idx, ci]
    j_cub = bundle.joint_cubic_res_deg[idx, ci]

    fig, axes = plt.subplots(4, 1, figsize=(10.5, 8.8), sharex=True, constrained_layout=True)

    # Panel 1: Marker XYZ measured vs virtual (relative to virtual mean to stay legible)
    offset = np.nanmean(virt, axis=0)
    for ax_i, (lbl, col) in enumerate((("X", "#C0392B"), ("Y", "#27AE60"), ("Z", "#2980B9"))):
        axes[0].plot(t_rel, meas[:, ax_i] - offset[ax_i], color=col, lw=1.0, label=f"{lbl} meas")
        axes[0].plot(t_rel, virt[:, ax_i] - offset[ax_i], color=col, lw=1.0, ls="--", alpha=0.8, label=f"{lbl} virt")
    axes[0].set_ylabel("Centered pos (mm)")
    axes[0].legend(loc="upper right", ncol=6, fontsize=7.5)
    cond_str = (
        str(ref.conditions.labels[center_frame])
        if ref.conditions.labels is not None
        else (f"{float(ref.conditions.speed_m_s[center_frame]):.2f} m/s" if ref.conditions.speed_m_s is not None else "n/a")
    )
    axes[0].set_title(
        f"{title_prefix} — {ref.metadata.mode} #{center_frame} (t={ref.time.timestamps[center_frame]:.3f} s, cond={cond_str}, marker={marker_name})"
    )

    # Panel 2: Marker residual & frame max residual
    axes[1].plot(t_rel, res_m, color="#4F7FA8", lw=1.2, label=f"{marker_name} residual (mm)")
    axes[1].plot(t_rel, max_res, color="#7F8C8D", lw=0.8, ls=":", label="Frame max marker err (mm)")
    axes[1].axhline(40.0, color="#C0392B", ls="--", lw=0.7, alpha=0.7)
    axes[1].set_ylabel("Residual (mm)")
    axes[1].legend(loc="upper right")

    # Panel 3: Pelvis linear & angular accel
    axes[2].plot(t_rel, p_acc, color="#2C3E50", lw=1.1, label="Pelvis lin accel (m/s²)")
    axes[2].axhline(10.5, color="#C0392B", ls="--", lw=0.7, alpha=0.7)
    ax2r = axes[2].twinx()
    ax2r.plot(t_rel, p_aacc, color="#8E44AD", lw=0.9, alpha=0.75, label="Pelvis ang accel (deg/s²)")
    ax2r.set_ylabel("Ang accel (deg/s²)", color="#8E44AD")
    axes[2].set_ylabel("Lin accel (m/s²)")
    axes[2].legend(loc="upper left")

    # Panel 4: Joint angle, accel, and 4-pt cubic residual
    axes[3].plot(t_rel, j_acc, color="#D35400", lw=1.1, label=f"{jname} accel (deg/s²)")
    ax3r = axes[3].twinx()
    ax3r.plot(t_rel, j_cub, color="#16A085", lw=0.9, alpha=0.85, label=f"{jname} 4-pt cubic res (deg)")
    ax3r.set_ylabel("Cubic res (deg)", color="#16A085")
    axes[3].set_ylabel("Joint accel (deg/s²)")
    axes[3].set_xlabel(f"Time relative to frame #{center_frame} (s)")
    axes[3].legend(loc="upper left")
    ax3r.legend(loc="upper right")

    for ax in axes:
        ax.axvline(0.0, color="#C0392B", lw=0.9, ls="-.", alpha=0.7)
        ax.axvspan(-0.025, 0.025, color="#F39C12", alpha=0.10, lw=0)

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_known_events_4panel(
    entries: list[tuple[ReferenceMotion, TemporalMetricsBundle, DetectionResult, dict[str, Any]]],
    out_path: Path,
) -> Path:
    _setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), constrained_layout=True)
    for ax, (ref, bundle, det, rev) in zip(axes.ravel(), entries, strict=True):
        cf = rev["target_frame"]
        mn = rev["target_marker"]
        T = ref.num_frames
        lo, hi = max(0, cf - 70), min(T, cf + 71)
        idx = np.arange(lo, hi)
        t_rel = ref.time.timestamps[idx] - ref.time.timestamps[cf]
        m_idx = ref.observations.marker_names.index(mn)
        res = ref.quality.marker_residuals_mm[idx, m_idx]
        p_acc = bundle.body_lin_accel_m_s2[idx, bundle.body_names.index("pelvis")]

        ax.plot(t_rel, p_acc, color="#2C3E50", lw=1.15, label="Pelvis accel (m/s²)")
        ax.axhline(10.5, color="#C0392B", ls="--", lw=0.7, alpha=0.6)
        axr = ax.twinx()
        axr.plot(t_rel, res, color="#4F7FA8", lw=1.1, label=f"{mn} err (mm)")
        axr.axhline(40.0, color="#4F7FA8", ls=":", lw=0.7, alpha=0.6)
        axr.set_ylabel("Marker err (mm)", color="#4F7FA8")
        ax.axvline(0.0, color="#C0392B", ls="-.", lw=0.8, alpha=0.75)
        ax.axvspan(-0.025, 0.025, color="#F39C12", alpha=0.12, lw=0)
        prop_txt = "PROPAGATED" if rev["stage4_3_kinematic_propagated"] else "NOT propagated"
        ax.set_title(
            f"{ref.metadata.mode} #{cf} ({mn}, {rev['condition_at_target']})\n"
            f"4.3: {prop_txt} | classes={rev['stage4_3_classes'] or ['none']}"
        )
        ax.set_xlabel("Time relative to peak (s)")
        ax.set_ylabel("Pelvis accel (m/s²)")
        ax.legend(loc="upper left", fontsize=7.5)

    fig.suptitle("Stage 4.1 Known Peak Events — Independent Stage 4.3 Local Review (±0.35 s)", fontsize=12)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_new_events_summary(
    cards: list[tuple[ReferenceMotion, TemporalMetricsBundle, DetectionResult, AnomalyEventRecord, str]],
    out_path: Path,
) -> Path:
    """Grid of newly discovered representative events (pelvis/joint accel vs window max marker)."""
    _setup_style()
    n = len(cards)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(13.2, 3.3 * rows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, (ref, bundle, det, ev, jname) in zip(axes_flat, cards, strict=True):
        cf = ev.peak_frame
        T = ref.num_frames
        lo, hi = max(0, cf - 60), min(T, cf + 61)
        idx = np.arange(lo, hi)
        t_rel = ref.time.timestamps[idx] - ref.time.timestamps[cf]
        p_acc = bundle.body_lin_accel_m_s2[idx, bundle.body_names.index("pelvis")]
        ci = bundle.coordinate_names.index(jname)
        j_acc = np.abs(bundle.joint_accel_deg_s2[idx, ci])
        mk_max = det.frame_max_marker_err[idx]

        ax.plot(t_rel, p_acc, color="#2C3E50", lw=1.05, label="Pelvis accel (m/s²)")
        ax.plot(t_rel, j_acc / 1000.0, color="#D35400", lw=0.95, alpha=0.85, label=f"|{jname} acc|/1000 (kdeg/s²)")
        axr = ax.twinx()
        axr.plot(t_rel, mk_max, color="#4F7FA8", lw=0.95, ls="--", label="Max marker err (mm)")
        axr.set_ylabel("Max mk (mm)", color="#4F7FA8")
        col = CLASS_COLORS.get(ev.diagnostic_class, "#7F8C8D")
        ax.axvline(0.0, color=col, ls="-.", lw=0.9)
        ax.axvspan(-0.025, 0.025, color=col, alpha=0.10, lw=0)
        ax.set_title(f"{ev.event_id}  [{ev.diagnostic_class}]\ncond={ev.evidence['condition_at_peak']}, mk_win={ev.peak_values['window_max_marker_err_mm']} mm")
        ax.set_xlabel(f"Time rel. to #{cf} (s)")
        ax.set_ylabel("m/s²  or  kdeg/s²")
        ax.legend(loc="upper left", fontsize=7.2)

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle("Representative Newly Discovered Stage 4.3 Events (±0.30 s)", fontsize=12)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
