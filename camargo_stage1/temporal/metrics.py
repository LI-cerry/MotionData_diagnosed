"""Gap-safe, segment-aware temporal metrics for Stage 4.3 (Task 1).

Computes:
- Time-axis audit & contiguous segment detection (never bridges gaps or trials).
- Backward 1st-order step & speed (matches Stage 1.1 ``continuity.npz`` directly).
- Centered 2nd-order linear & world-frame SO(3) angular acceleration (aligned to frame i;
  equals ``continuity.npz`` acceleration shifted by +1 frame on contiguous segments).
- Mathematically independent 4-point Lagrange cubic local prediction residuals for
  positions, unwrapped joint angles, and intrinsic SO(3) tangent space.
- Joint centers (preserving angle-coupled knee translation) and virtual foot markers.
- Robust per-channel summary statistics handling MAD==0 and constant/locked coordinates.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from camargo_stage1.reference.motion import ReferenceMotion
from camargo_stage1.reference.schema import DiagnosticStatus

from .config import DiagnosticConfig, VIRTUAL_FOOT_MARKERS, default_config


@dataclass(frozen=True)
class TimeAxisAudit:
    """Summary of timestamp continuity and contiguous segment boundaries."""

    n_frames: int
    dt_median_s: float
    dt_min_s: float
    dt_max_s: float
    sample_rate_hz: float
    n_finite_frames: int
    n_duplicate_frames: int
    n_nonmonotonic_frames: int
    n_missing_gaps: int
    segments: tuple[tuple[int, int], ...]  # half-open [start, end)
    evaluable_order1: np.ndarray  # [T] bool: [i-1, i] inside same segment
    evaluable_order2: np.ndarray  # [T] bool: [i-1, i, i+1] inside same segment
    evaluable_cubic4: np.ndarray  # [T] bool: [i-2, i-1, i+1, i+2] inside same segment


@dataclass(frozen=True)
class ChannelStats:
    """Robust and descriptive distribution statistics for a single 1D channel."""

    category: str
    name: str
    metric: str
    unit: str
    n_total: int
    n_evaluable: int
    coverage_ratio: float
    median: float | None
    mad_scaled: float | None
    robust_scale: float | None
    scale_source: str  # 'mad', 'iqr', 'std', 'degenerate_zero', 'none'
    zero_mad: bool
    mean: float | None
    std: float | None
    p95: float | None
    p99: float | None
    p99_9: float | None
    max_val: float | None
    max_frame: int | None
    max_time_s: float | None
    is_locked: bool = False
    is_constant_in_trial: bool = False


@dataclass
class TemporalMetricsBundle:
    """All computed Stage 4.3 full-sequence temporal metrics for one trial/sequence."""

    timestamps: np.ndarray  # [T]
    frame_indices: np.ndarray  # [T]
    time_audit: TimeAxisAudit

    coordinate_names: tuple[str, ...]
    coordinate_types: tuple[str, ...]
    body_names: tuple[str, ...]
    joint_center_names: tuple[str, ...]
    foot_marker_names: tuple[str, ...]

    # Joint space [T, C] (rotational joints in deg; translational in m -> NaN in angle metrics)
    joint_angle_deg: np.ndarray
    joint_step_deg: np.ndarray
    joint_speed_deg_s: np.ndarray
    joint_accel_deg_s2: np.ndarray
    joint_cubic_res_deg: np.ndarray
    joint_is_locked: tuple[bool, ...]
    joint_is_constant: tuple[bool, ...]
    joint_range_deg: dict[str, float]

    # Body space [T, B]
    body_pos_step_mm: np.ndarray
    body_lin_speed_m_s: np.ndarray
    body_lin_accel_m_s2: np.ndarray
    body_cubic_pos_res_mm: np.ndarray
    body_rot_step_deg: np.ndarray
    body_ang_vel_world_deg_s: np.ndarray  # [T, B, 3] in OpenSim Ground frame
    body_ang_speed_deg_s: np.ndarray
    body_ang_accel_deg_s2: np.ndarray
    body_cubic_rot_res_deg: np.ndarray

    # Joint centers [T, J]
    jc_step_mm: np.ndarray
    jc_speed_m_s: np.ndarray
    jc_accel_m_s2: np.ndarray
    jc_cubic_res_mm: np.ndarray

    # Virtual foot markers [T, F]
    foot_step_mm: np.ndarray
    foot_speed_m_s: np.ndarray
    foot_accel_m_s2: np.ndarray
    foot_cubic_res_mm: np.ndarray

    # Observed/measured marker step [T, M] (mm, gap-safe, only when valid at i-1 and i)
    measured_marker_step_mm: np.ndarray | None
    marker_names: tuple[str, ...]

    # Constant/locked coordinate audit
    constant_coordinate_report: dict[str, dict[str, Any]]
    channel_stats: list[ChannelStats]
    scale_map: dict[tuple[str, str], tuple[float, float, str]]  # (metric, name) -> (median, scale, source)


def audit_time_axis(timestamps: np.ndarray, gap_factor: float = 1.5) -> TimeAxisAudit:
    """Audit timestamp monotonicity, duplicates, and gaps; split into contiguous segments."""
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.ndim != 1:
        raise ValueError(f"timestamps must be 1D, got shape {ts.shape}")
    T = len(ts)
    fin = np.isfinite(ts)
    n_fin = int(fin.sum())

    eval1 = np.zeros(T, dtype=bool)
    eval2 = np.zeros(T, dtype=bool)
    eval4 = np.zeros(T, dtype=bool)

    if T < 2 or n_fin < 2:
        segs = tuple((i, i + 1) for i in range(T) if fin[i])
        return TimeAxisAudit(
            n_frames=T,
            dt_median_s=float("nan"),
            dt_min_s=float("nan"),
            dt_max_s=float("nan"),
            sample_rate_hz=float("nan"),
            n_finite_frames=n_fin,
            n_duplicate_frames=0,
            n_nonmonotonic_frames=0,
            n_missing_gaps=0,
            segments=segs,
            evaluable_order1=eval1,
            evaluable_order2=eval2,
            evaluable_cubic4=eval4,
        )

    dt = np.diff(ts)
    pair_fin = fin[:-1] & fin[1:]
    pos_dt = dt[pair_fin & (dt > 0)]
    if pos_dt.size == 0:
        n_dup = int((pair_fin & (dt == 0)).sum())
        n_neg = int((pair_fin & (dt < 0)).sum())
        return TimeAxisAudit(
            n_frames=T,
            dt_median_s=float("nan"),
            dt_min_s=float(np.min(dt[pair_fin])) if pair_fin.any() else float("nan"),
            dt_max_s=float(np.max(dt[pair_fin])) if pair_fin.any() else float("nan"),
            sample_rate_hz=float("nan"),
            n_finite_frames=n_fin,
            n_duplicate_frames=n_dup,
            n_nonmonotonic_frames=n_neg,
            n_missing_gaps=0,
            segments=(),
            evaluable_order1=eval1,
            evaluable_order2=eval2,
            evaluable_cubic4=eval4,
        )

    dt_med = float(np.median(pos_dt))
    n_dup = int((pair_fin & (dt == 0)).sum())
    n_neg = int((pair_fin & (dt < 0)).sum())
    n_gaps = int((pair_fin & (dt > gap_factor * dt_med)).sum())
    good_link = pair_fin & (dt > 0) & (dt <= gap_factor * dt_med)

    segments: list[tuple[int, int]] = []
    i = 0
    while i < T:
        if not fin[i]:
            i += 1
            continue
        j = i + 1
        while j < T and good_link[j - 1]:
            j += 1
        segments.append((i, j))
        i = j

    for s, e in segments:
        if e - s >= 2:
            eval1[s + 1 : e] = True
        if e - s >= 3:
            eval2[s + 1 : e - 1] = True
        if e - s >= 5:
            eval4[s + 2 : e - 2] = True

    return TimeAxisAudit(
        n_frames=T,
        dt_median_s=dt_med,
        dt_min_s=float(np.min(dt[pair_fin])) if pair_fin.any() else float("nan"),
        dt_max_s=float(np.max(dt[pair_fin])) if pair_fin.any() else float("nan"),
        sample_rate_hz=float(1.0 / dt_med),
        n_finite_frames=n_fin,
        n_duplicate_frames=n_dup,
        n_nonmonotonic_frames=n_neg,
        n_missing_gaps=n_gaps,
        segments=tuple(segments),
        evaluable_order1=eval1,
        evaluable_order2=eval2,
        evaluable_cubic4=eval4,
    )


def _lagrange4_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 4-point Lagrange weights predicting t[2:-2] from {i-2, i-1, i+1, i+2}."""
    t0 = t[2:-2]
    tm2, tm1, tp1, tp2 = t[0:-4], t[1:-3], t[3:-1], t[4:]
    w_m2 = ((t0 - tm1) * (t0 - tp1) * (t0 - tp2)) / ((tm2 - tm1) * (tm2 - tp1) * (tm2 - tp2))
    w_m1 = ((t0 - tm2) * (t0 - tp1) * (t0 - tp2)) / ((tm1 - tm2) * (tm1 - tp1) * (tm1 - tp2))
    w_p1 = ((t0 - tm2) * (t0 - tm1) * (t0 - tp2)) / ((tp1 - tm2) * (tp1 - tm1) * (tp1 - tp2))
    w_p2 = ((t0 - tm2) * (t0 - tm1) * (t0 - tp1)) / ((tp2 - tm2) * (tp2 - tm1) * (tp2 - tp1))
    return w_m2, w_m1, w_p1, w_p2


def _euclidean_kinematics(
    pos: np.ndarray,
    ts: np.ndarray,
    segments: tuple[tuple[int, int], ...],
    *,
    pos_to_step_scale: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gap-safe step, speed, centered accel, and 4-pt cubic residual for [T, N, 3] arrays."""
    T, N = pos.shape[:2]
    step_out = np.full((T, N), np.nan, dtype=np.float64)
    speed_out = np.full((T, N), np.nan, dtype=np.float64)
    accel_out = np.full((T, N), np.nan, dtype=np.float64)
    cubic_out = np.full((T, N), np.nan, dtype=np.float64)

    for s, e in segments:
        if e - s < 2:
            continue
        p = pos[s:e]
        t = ts[s:e]
        dt = np.diff(t)
        dp = np.diff(p, axis=0)
        v = dp / dt[:, None, None]
        step_out[s + 1 : e] = np.linalg.norm(dp, axis=-1) * pos_to_step_scale
        speed_out[s + 1 : e] = np.linalg.norm(v, axis=-1)
        if e - s >= 3:
            dt_mid = 0.5 * (dt[:-1] + dt[1:])
            a = np.diff(v, axis=0) / dt_mid[:, None, None]
            accel_out[s + 1 : e - 1] = np.linalg.norm(a, axis=-1)
        if e - s >= 5:
            wm2, wm1, wp1, wp2 = _lagrange4_weights(t)
            pred = (
                wm2[:, None, None] * p[0:-4]
                + wm1[:, None, None] * p[1:-3]
                + wp1[:, None, None] * p[3:-1]
                + wp2[:, None, None] * p[4:]
            )
            cubic_out[s + 2 : e - 2] = np.linalg.norm(p[2:-2] - pred, axis=-1) * pos_to_step_scale

    return step_out, speed_out, accel_out, cubic_out


def _so3_kinematics(
    rotations: np.ndarray,
    ts: np.ndarray,
    segments: tuple[tuple[int, int], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gap-safe SO(3) geodesic step, world-frame omega, alpha, and intrinsic 4-pt cubic residual."""
    T, B = rotations.shape[:2]
    step_deg = np.full((T, B), np.nan, dtype=np.float64)
    omega_world = np.full((T, B, 3), np.nan, dtype=np.float64)
    ang_speed = np.full((T, B), np.nan, dtype=np.float64)
    ang_accel = np.full((T, B), np.nan, dtype=np.float64)
    cubic_rot = np.full((T, B), np.nan, dtype=np.float64)

    for s, e in segments:
        if e - s < 2:
            continue
        R = rotations[s:e]
        t = ts[s:e]
        dt = np.diff(t)
        rel = R[1:] @ R[:-1].swapaxes(-1, -2)  # world-frame relative rotation
        rv = Rotation.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec(degrees=True).reshape(e - s - 1, B, 3)
        w = rv / dt[:, None, None]
        step_deg[s + 1 : e] = np.linalg.norm(rv, axis=-1)
        omega_world[s + 1 : e] = w
        ang_speed[s + 1 : e] = np.linalg.norm(w, axis=-1)
        if e - s >= 3:
            dt_mid = 0.5 * (dt[:-1] + dt[1:])
            # All omega vectors are expressed in the fixed OpenSim Ground world frame.
            alpha = np.diff(w, axis=0) / dt_mid[:, None, None]
            ang_accel[s + 1 : e - 1] = np.linalg.norm(alpha, axis=-1)
        if e - s >= 5:
            wm2, wm1, wp1, wp2 = _lagrange4_weights(t)
            Ri_T = R[2:-2].swapaxes(-1, -2)
            xi_sum = np.zeros((e - s - 4, B, 3), dtype=np.float64)
            for w_k, R_k in ((wm2, R[0:-4]), (wm1, R[1:-3]), (wp1, R[3:-1]), (wp2, R[4:])):
                Rk_rel = (Ri_T @ R_k).reshape(-1, 3, 3)
                xi_k = Rotation.from_matrix(Rk_rel).as_rotvec(degrees=True).reshape(e - s - 4, B, 3)
                xi_sum += w_k[:, None, None] * xi_k
            # Exact 0 for constant orientation and constant-angular-velocity rotation.
            cubic_rot[s + 2 : e - 2] = np.linalg.norm(xi_sum, axis=-1)

    return step_deg, omega_world, ang_speed, ang_accel, cubic_rot


def _joint_angle_kinematics(
    q_si: np.ndarray,
    coord_types: tuple[str, ...],
    ts: np.ndarray,
    segments: tuple[tuple[int, int], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gap-safe wrapped-angle step, speed, centered accel, and 4-pt cubic residual."""
    T, C = q_si.shape
    rot_mask = np.array([ct == "rotational" for ct in coord_types], dtype=bool)
    angle_deg = np.full((T, C), np.nan, dtype=np.float64)
    step_deg = np.full((T, C), np.nan, dtype=np.float64)
    speed_deg_s = np.full((T, C), np.nan, dtype=np.float64)
    accel_deg_s2 = np.full((T, C), np.nan, dtype=np.float64)
    cubic_deg = np.full((T, C), np.nan, dtype=np.float64)

    if not rot_mask.any():
        return angle_deg, step_deg, speed_deg_s, accel_deg_s2, cubic_deg

    angle_deg[:, rot_mask] = np.rad2deg(q_si[:, rot_mask])
    q_rot = q_si[:, rot_mask]

    for s, e in segments:
        if e - s < 2:
            continue
        t = ts[s:e]
        dt = np.diff(t)
        dq = np.diff(q_rot[s:e], axis=0)
        # Shortest signed angular increment across ±180° wrap boundaries.
        dq_wrap_deg = np.rad2deg(np.arctan2(np.sin(dq), np.cos(dq)))
        v = dq_wrap_deg / dt[:, None]
        step_deg[s + 1 : e, rot_mask] = dq_wrap_deg
        speed_deg_s[s + 1 : e, rot_mask] = v
        if e - s >= 3:
            dt_mid = 0.5 * (dt[:-1] + dt[1:])
            a = np.diff(v, axis=0) / dt_mid[:, None]
            accel_deg_s2[s + 1 : e - 1, rot_mask] = a
        if e - s >= 5:
            # Unwrap within this contiguous segment so ±180° crossing produces 0 spurious residual.
            q_unwrap_deg = np.rad2deg(np.unwrap(q_rot[s:e], axis=0))
            wm2, wm1, wp1, wp2 = _lagrange4_weights(t)
            pred = (
                wm2[:, None] * q_unwrap_deg[0:-4]
                + wm1[:, None] * q_unwrap_deg[1:-3]
                + wp1[:, None] * q_unwrap_deg[3:-1]
                + wp2[:, None] * q_unwrap_deg[4:]
            )
            cubic_deg[s + 2 : e - 2, rot_mask] = q_unwrap_deg[2:-2] - pred

    return angle_deg, step_deg, speed_deg_s, accel_deg_s2, cubic_deg


def quaternions_wxyz_to_matrices(quats_wxyz: np.ndarray) -> np.ndarray:
    """Convert [T, B, 4] unit wxyz quaternions to [T, B, 3, 3] SO(3) matrices.

    Because R(-q) == R(q), quaternion sign flips vanish identically.
    """
    q = np.asarray(quats_wxyz, dtype=np.float64)
    shape = q.shape[:-1]
    xyzw = np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1).reshape(-1, 4)
    mats = Rotation.from_quat(xyzw).as_matrix().reshape(shape + (3, 3))
    return mats


def robust_stats(
    values: np.ndarray,
    timestamps: np.ndarray,
    *,
    category: str,
    name: str,
    metric: str,
    unit: str,
    mad_scale: float = 1.4826,
    mad_eps: float = 1e-9,
    is_locked: bool = False,
    is_constant_in_trial: bool = False,
    frame_indices: np.ndarray | None = None,
) -> ChannelStats:
    """Compute robust statistics safely handling NaNs, constant channels, and MAD==0."""
    arr = np.asarray(values, dtype=np.float64)
    n_total = int(arr.size)
    fin = np.isfinite(arr)
    vals = arr[fin]
    n_eval = int(vals.size)
    cov = n_eval / n_total if n_total else 0.0
    if n_eval == 0:
        return ChannelStats(
            category=category,
            name=name,
            metric=metric,
            unit=unit,
            n_total=n_total,
            n_evaluable=0,
            coverage_ratio=cov,
            median=None,
            mad_scaled=None,
            robust_scale=None,
            scale_source="none",
            zero_mad=True,
            mean=None,
            std=None,
            p95=None,
            p99=None,
            p99_9=None,
            max_val=None,
            max_frame=None,
            max_time_s=None,
            is_locked=is_locked,
            is_constant_in_trial=is_constant_in_trial,
        )

    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    mad_s = mad_scale * mad
    q25, q75 = np.percentile(vals, [25.0, 75.0])
    iqr_s = float((q75 - q25) / 1.3489795)
    std = float(np.std(vals))
    zero_mad = mad_s <= mad_eps
    if mad_s > mad_eps:
        r_scale, src = mad_s, "mad"
    elif iqr_s > mad_eps:
        r_scale, src = iqr_s, "iqr"
    elif std > mad_eps:
        r_scale, src = std, "std"
    else:
        r_scale, src = 0.0, "degenerate_zero"

    p95, p99, p999 = np.percentile(vals, [95.0, 99.0, 99.9])
    max_pos = int(np.nanargmax(arr))
    max_frame = int(frame_indices[max_pos]) if frame_indices is not None else max_pos
    max_time = float(timestamps[max_pos]) if np.isfinite(timestamps[max_pos]) else None

    return ChannelStats(
        category=category,
        name=name,
        metric=metric,
        unit=unit,
        n_total=n_total,
        n_evaluable=n_eval,
        coverage_ratio=cov,
        median=med,
        mad_scaled=mad_s,
        robust_scale=r_scale,
        scale_source=src,
        zero_mad=zero_mad,
        mean=float(np.mean(vals)),
        std=std,
        p95=float(p95),
        p99=float(p99),
        p99_9=float(p999),
        max_val=float(arr[max_pos]),
        max_frame=max_frame,
        max_time_s=max_time,
        is_locked=is_locked,
        is_constant_in_trial=is_constant_in_trial,
    )


def _compute_bundle_from_arrays(
    *,
    timestamps: np.ndarray,
    frame_indices: np.ndarray,
    coordinate_names: tuple[str, ...],
    coordinate_types: tuple[str, ...],
    coordinate_values_si: np.ndarray,
    coord_locked: tuple[bool, ...],
    coord_constant: tuple[bool, ...],
    body_names: tuple[str, ...],
    body_positions: np.ndarray,
    body_rotations: np.ndarray,
    joint_center_names: tuple[str, ...],
    joint_center_positions: np.ndarray,
    foot_marker_names: tuple[str, ...],
    foot_marker_positions: np.ndarray,
    marker_names: tuple[str, ...] = (),
    measured_markers_m: np.ndarray | None = None,
    marker_valid_mask: np.ndarray | None = None,
    config: DiagnosticConfig | None = None,
) -> TemporalMetricsBundle:
    cfg = config or default_config()
    ts = np.asarray(timestamps, dtype=np.float64)
    t_audit = audit_time_axis(ts, gap_factor=cfg.gap_factor)
    segs = t_audit.segments

    # Joint space
    j_ang, j_step, j_spd, j_acc, j_cub = _joint_angle_kinematics(
        coordinate_values_si, coordinate_types, ts, segs
    )
    joint_range_deg: dict[str, float] = {}
    const_report: dict[str, dict[str, Any]] = {}
    for ci, cname in enumerate(coordinate_names):
        if coordinate_types[ci] == "rotational":
            col = j_ang[:, ci]
            fin = col[np.isfinite(col)]
            rng = float(np.max(fin) - np.min(fin)) if fin.size else 0.0
            unit = "deg"
        else:
            col = coordinate_values_si[:, ci]
            fin = col[np.isfinite(col)]
            rng = float(np.max(fin) - np.min(fin)) if fin.size else 0.0
            unit = "m"
        joint_range_deg[cname] = rng
        if coord_locked[ci] or coord_constant[ci] or rng <= 1e-12:
            const_report[cname] = {
                "type": coordinate_types[ci],
                "unit": unit,
                "is_locked_mechanically": bool(coord_locked[ci]),
                "is_constant_in_trial": bool(coord_constant[ci] or rng <= 1e-12),
                "range": rng,
                "note": (
                    "Mechanically locked DOF."
                    if coord_locked[ci]
                    else "Mechanically unlocked coordinate that is numerically constant throughout this trial."
                ),
            }

    # Body space
    b_step, b_spd, b_acc, b_cub = _euclidean_kinematics(body_positions, ts, segs, pos_to_step_scale=1000.0)
    b_rstep, b_omega, b_aspd, b_aacc, b_rcub = _so3_kinematics(body_rotations, ts, segs)

    # Joint centers
    jc_step, jc_spd, jc_acc, jc_cub = _euclidean_kinematics(joint_center_positions, ts, segs, pos_to_step_scale=1000.0)

    # Virtual foot markers
    if foot_marker_positions.shape[1] > 0:
        f_step, f_spd, f_acc, f_cub = _euclidean_kinematics(foot_marker_positions, ts, segs, pos_to_step_scale=1000.0)
    else:
        T = len(ts)
        empty = np.zeros((T, 0), dtype=np.float64)
        f_step = f_spd = f_acc = f_cub = empty

    # Measured marker frame-to-frame step (gap-safe & validity-safe)
    meas_step = None
    if measured_markers_m is not None and marker_valid_mask is not None:
        T, M = measured_markers_m.shape[:2]
        meas_step = np.full((T, M), np.nan, dtype=np.float64)
        valid = marker_valid_mask.astype(bool) & np.isfinite(measured_markers_m).all(axis=-1)
        for s, e in segs:
            if e - s < 2:
                continue
            both_v = valid[s : e - 1] & valid[s + 1 : e]
            dp = np.linalg.norm(measured_markers_m[s + 1 : e] - measured_markers_m[s : e - 1], axis=-1) * 1000.0
            meas_step[s + 1 : e] = np.where(both_v, dp, np.nan)

    # Per-channel robust statistics
    stats: list[ChannelStats] = []
    scale_map: dict[tuple[str, str], tuple[float, float, str]] = {}

    def _add(category: str, name: str, metric: str, unit: str, col: np.ndarray, *, locked: bool = False, const: bool = False) -> None:
        cs = robust_stats(
            col,
            ts,
            category=category,
            name=name,
            metric=metric,
            unit=unit,
            mad_scale=cfg.mad_scale,
            mad_eps=cfg.mad_eps,
            is_locked=locked,
            is_constant_in_trial=const,
            frame_indices=frame_indices,
        )
        stats.append(cs)
        if cs.median is not None and cs.robust_scale is not None:
            scale_map[(metric, name)] = (cs.median, cs.robust_scale, cs.scale_source)

    for ci, cname in enumerate(coordinate_names):
        if coordinate_types[ci] != "rotational":
            continue
        is_l, is_c = coord_locked[ci], coord_constant[ci] or joint_range_deg[cname] <= 1e-12
        _add("joint", cname, "joint_speed_abs", "deg/s", np.abs(j_spd[:, ci]), locked=is_l, const=is_c)
        _add("joint", cname, "joint_accel_abs", "deg/s^2", np.abs(j_acc[:, ci]), locked=is_l, const=is_c)
        _add("joint", cname, "joint_cubic_res_abs", "deg", np.abs(j_cub[:, ci]), locked=is_l, const=is_c)

    for bi, bname in enumerate(body_names):
        _add("body", bname, "body_pos_step", "mm", b_step[:, bi])
        _add("body", bname, "body_lin_speed", "m/s", b_spd[:, bi])
        _add("body", bname, "body_lin_accel", "m/s^2", b_acc[:, bi])
        _add("body", bname, "body_cubic_pos_res", "mm", b_cub[:, bi])
        _add("body", bname, "body_rot_step", "deg", b_rstep[:, bi])
        _add("body", bname, "body_ang_speed", "deg/s", b_aspd[:, bi])
        _add("body", bname, "body_ang_accel", "deg/s^2", b_aacc[:, bi])
        _add("body", bname, "body_cubic_rot_res", "deg", b_rcub[:, bi])

    for ji, jname in enumerate(joint_center_names):
        _add("joint_center", jname, "jc_step", "mm", jc_step[:, ji])
        _add("joint_center", jname, "jc_speed", "m/s", jc_spd[:, ji])
        _add("joint_center", jname, "jc_accel", "m/s^2", jc_acc[:, ji])
        _add("joint_center", jname, "jc_cubic_res", "mm", jc_cub[:, ji])

    for fi, fname in enumerate(foot_marker_names):
        _add("virtual_foot_marker", fname, "foot_step", "mm", f_step[:, fi])
        _add("virtual_foot_marker", fname, "foot_speed", "m/s", f_spd[:, fi])
        _add("virtual_foot_marker", fname, "foot_accel", "m/s^2", f_acc[:, fi])
        _add("virtual_foot_marker", fname, "foot_cubic_res", "mm", f_cub[:, fi])

    return TemporalMetricsBundle(
        timestamps=ts,
        frame_indices=np.asarray(frame_indices, dtype=np.int64),
        time_audit=t_audit,
        coordinate_names=coordinate_names,
        coordinate_types=coordinate_types,
        body_names=body_names,
        joint_center_names=joint_center_names,
        foot_marker_names=foot_marker_names,
        joint_angle_deg=j_ang,
        joint_step_deg=j_step,
        joint_speed_deg_s=j_spd,
        joint_accel_deg_s2=j_acc,
        joint_cubic_res_deg=j_cub,
        joint_is_locked=coord_locked,
        joint_is_constant=coord_constant,
        joint_range_deg=joint_range_deg,
        body_pos_step_mm=b_step,
        body_lin_speed_m_s=b_spd,
        body_lin_accel_m_s2=b_acc,
        body_cubic_pos_res_mm=b_cub,
        body_rot_step_deg=b_rstep,
        body_ang_vel_world_deg_s=b_omega,
        body_ang_speed_deg_s=b_aspd,
        body_ang_accel_deg_s2=b_aacc,
        body_cubic_rot_res_deg=b_rcub,
        jc_step_mm=jc_step,
        jc_speed_m_s=jc_spd,
        jc_accel_m_s2=jc_acc,
        jc_cubic_res_mm=jc_cub,
        foot_step_mm=f_step,
        foot_speed_m_s=f_spd,
        foot_accel_m_s2=f_acc,
        foot_cubic_res_mm=f_cub,
        measured_marker_step_mm=meas_step,
        marker_names=marker_names,
        constant_coordinate_report=const_report,
        channel_stats=stats,
        scale_map=scale_map,
    )


def compute_temporal_metrics(
    ref_or_data: ReferenceMotion | dict[str, Any],
    *,
    config: DiagnosticConfig | None = None,
) -> TemporalMetricsBundle:
    """Compute Stage 4.3 gap-safe temporal metrics from a ReferenceMotion or synthetic dict."""
    if isinstance(ref_or_data, ReferenceMotion):
        ref = ref_or_data
        m_names = ref.observations.marker_names
        foot_names = tuple(m for m in VIRTUAL_FOOT_MARKERS if m in m_names)
        if foot_names:
            f_idx = [m_names.index(m) for m in foot_names]
            foot_pos = ref.observations.virtual_markers_m[:, f_idx, :]
        else:
            foot_pos = np.zeros((ref.num_frames, 0, 3), dtype=np.float64)

        spec_by_name = {sp.name: sp for sp in ref.metadata.coordinate_specs}
        c_locked = tuple(bool(spec_by_name[n].locked) for n in ref.kinematics.coordinate_names)
        c_const = tuple(bool(spec_by_name[n].constant_in_trial) for n in ref.kinematics.coordinate_names)

        return _compute_bundle_from_arrays(
            timestamps=ref.time.timestamps,
            frame_indices=ref.time.frame_indices,
            coordinate_names=ref.kinematics.coordinate_names,
            coordinate_types=ref.kinematics.coordinate_types,
            coordinate_values_si=ref.kinematics.coordinate_values_si,
            coord_locked=c_locked,
            coord_constant=c_const,
            body_names=ref.kinematics.body_names,
            body_positions=ref.kinematics.body_positions,
            body_rotations=ref.kinematics.body_rotations,
            joint_center_names=ref.kinematics.joint_center_names,
            joint_center_positions=ref.kinematics.joint_center_positions,
            foot_marker_names=foot_names,
            foot_marker_positions=foot_pos,
            marker_names=m_names,
            measured_markers_m=ref.observations.measured_markers_m,
            marker_valid_mask=ref.quality.marker_valid_mask,
            config=config,
        )

    d = ref_or_data
    ts = np.asarray(d["timestamps"], dtype=np.float64)
    T = len(ts)
    f_idx = np.asarray(d.get("frame_indices", np.arange(T)), dtype=np.int64)
    c_names = tuple(d.get("coordinate_names", ()))
    c_types = tuple(d.get("coordinate_types", ("rotational",) * len(c_names)))
    c_vals = np.asarray(d.get("coordinate_values_si", np.zeros((T, len(c_names)))), dtype=np.float64)
    c_locked = tuple(bool(x) for x in d.get("coord_locked", (False,) * len(c_names)))
    c_const = tuple(bool(x) for x in d.get("coord_constant", (False,) * len(c_names)))
    b_names = tuple(d["body_names"])
    b_pos = np.asarray(d["body_positions"], dtype=np.float64)
    if "body_rotations" in d:
        b_rot = np.asarray(d["body_rotations"], dtype=np.float64)
    elif "body_quaternions_wxyz" in d:
        b_rot = quaternions_wxyz_to_matrices(d["body_quaternions_wxyz"])
    else:
        b_rot = np.broadcast_to(np.eye(3), (T, len(b_names), 3, 3)).copy()
    jc_names = tuple(d.get("joint_center_names", ()))
    jc_pos = np.asarray(d.get("joint_center_positions", np.zeros((T, len(jc_names), 3))), dtype=np.float64)
    f_names = tuple(d.get("foot_marker_names", ()))
    f_pos = np.asarray(d.get("foot_marker_positions", np.zeros((T, len(f_names), 3))), dtype=np.float64)
    return _compute_bundle_from_arrays(
        timestamps=ts,
        frame_indices=f_idx,
        coordinate_names=c_names,
        coordinate_types=c_types,
        coordinate_values_si=c_vals,
        coord_locked=c_locked,
        coord_constant=c_const,
        body_names=b_names,
        body_positions=b_pos,
        body_rotations=b_rot,
        joint_center_names=jc_names,
        joint_center_positions=jc_pos,
        foot_marker_names=f_names,
        foot_marker_positions=f_pos,
        marker_names=tuple(d.get("marker_names", ())),
        measured_markers_m=d.get("measured_markers_m"),
        marker_valid_mask=d.get("marker_valid_mask"),
        config=config,
    )


def compare_with_continuity_npz(bundle: TemporalMetricsBundle, ref: ReferenceMotion) -> dict[str, Any]:
    """Verify numerical agreement between Stage 4.3 metrics and cached Stage 1.1 continuity.npz.

    Explicitly accounts for alignment: Stage 1.1 ``continuity.npz`` stores 2nd-order acceleration
    at the END of the 3-frame stencil (frame ``i+1``), whereas Stage 4.3 centers acceleration
    at frame ``i``.
    """
    derivs = ref.kinematics.diagnostic_derivatives
    if derivs is None:
        return {"checked": False, "reason": "diagnostic_derivatives not loaded"}

    checks: dict[str, float] = {}

    # 1st-order backward metrics align identically at frame i
    b_step_diff = np.nanmax(np.abs(bundle.body_pos_step_mm - derivs["body_step_mm"]))
    b_spd_diff = np.nanmax(np.abs(bundle.body_lin_speed_m_s * 1000.0 - derivs["body_speed_mm_s"]))
    b_rstep_diff = np.nanmax(np.abs(bundle.body_rot_step_deg - derivs["body_rotation_step_deg"]))
    b_aspd_diff = np.nanmax(np.abs(bundle.body_ang_speed_deg_s - derivs["body_angular_speed_deg_s"]))
    j_step_diff = np.nanmax(np.abs(bundle.joint_step_deg - derivs["joint_step_deg"]))
    j_spd_diff = np.nanmax(np.abs(bundle.joint_speed_deg_s - derivs["joint_speed_deg_s"]))

    # 2nd-order centered at i equals backward-aligned continuity.npz at i+1 (on contiguous segments)
    b_acc_diff = np.nanmax(np.abs(bundle.body_lin_accel_m_s2[:-1] * 1000.0 - derivs["body_acceleration_mm_s2"][1:]))
    b_aacc_diff = np.nanmax(np.abs(bundle.body_ang_accel_deg_s2[:-1] - derivs["body_angular_acceleration_deg_s2"][1:]))
    j_acc_diff = np.nanmax(np.abs(bundle.joint_accel_deg_s2[:-1] - derivs["joint_acceleration_deg_s2"][1:]))

    # Note: verify exact 3-point linear midpoint equivalence to 2nd-order acceleration
    dt_med = bundle.time_audit.dt_median_s
    checks = {
        "body_step_mm_max_diff": float(b_step_diff),
        "body_lin_speed_mm_s_max_diff": float(b_spd_diff),
        "body_lin_accel_mm_s2_shifted1_max_diff": float(b_acc_diff),
        "body_rot_step_deg_max_diff": float(b_rstep_diff),
        "body_ang_speed_deg_s_max_diff": float(b_aspd_diff),
        "body_ang_accel_deg_s2_shifted1_max_diff": float(b_aacc_diff),
        "joint_step_deg_max_diff": float(j_step_diff),
        "joint_speed_deg_s_max_diff": float(j_spd_diff),
        "joint_accel_deg_s2_shifted1_max_diff": float(j_acc_diff),
    }
    return {
        "checked": True,
        "alignment_note": (
            "Stage 1.1 continuity.npz aligns 2nd-order acceleration to the stencil end frame (i+1); "
            "Stage 4.3 centers acceleration at frame i (no 1-frame lag). On contiguous segments, "
            "Stage4.3[i] == continuity.npz[i+1]."
        ),
        "midpoint_equivalence_note": (
            f"On uniform dt={dt_med*1000:.3f} ms, 3-point linear midpoint residual "
            "r_lin[i] = -(dt^2/2)*a[i] is algebraically identical to acceleration and is NOT double-counted."
        ),
        "max_abs_diffs": checks,
        "all_below_1e_6": all(v < 1e-6 for v in checks.values()),
    }


def frame_status_summary(mask_anomalous: np.ndarray, mask_evaluable: np.ndarray) -> np.ndarray:
    """Explicit 3-state array: not_evaluable, anomalous, normal."""
    out = np.full(mask_anomalous.shape, DiagnosticStatus.NOT_EVALUABLE.value, dtype="<U16")
    out[mask_evaluable] = DiagnosticStatus.NORMAL.value
    out[mask_anomalous] = DiagnosticStatus.ANOMALOUS.value
    return out
