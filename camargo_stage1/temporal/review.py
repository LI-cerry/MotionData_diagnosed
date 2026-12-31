"""Post-hoc independent cross-check of the 4 Stage 4.1 known peak events (Task 4).

This module is strictly post-hoc: known event positions are NEVER fed into
``detector.py``. It inspects ≥ ±0.35 s local windows around each known event
and explicitly compares independent Stage 4.3 findings against Stage 4.1.
"""

from typing import Any

import numpy as np

from camargo_stage1.reference.motion import ReferenceMotion

from .detector import DetectionResult
from .metrics import TemporalMetricsBundle

KNOWN_STAGE4_1_EVENTS = (
    {"mode": "stair", "frame": 2237, "marker": "R_PSIS"},
    {"mode": "ramp", "frame": 201, "marker": "L_Toe_Lat"},
    {"mode": "levelground", "frame": 431, "marker": "L_PSIS"},
    {"mode": "treadmill", "frame": 21478, "marker": "R_PSIS"},
)


def _window_max(arr: np.ndarray, lo: int, hi: int, *, abs_val: bool = False) -> tuple[float | None, int | None]:
    sub = arr[lo : hi + 1]
    if abs_val:
        sub = np.abs(sub)
    fin = np.isfinite(sub)
    if not fin.any():
        return None, None
    idx = int(np.argmax(np.where(fin, sub, -np.inf)))
    return float(sub[idx]), lo + idx


def review_known_event(
    ref: ReferenceMotion,
    bundle: TemporalMetricsBundle,
    det: DetectionResult,
    *,
    target_frame: int,
    target_marker: str,
    min_half_window_s: float = 0.35,
) -> dict[str, Any]:
    """Build detailed local window review for one known Stage 4.1 event."""
    T = ref.num_frames
    dt = bundle.time_audit.dt_median_s
    hw = max(int(round(min_half_window_s / dt)), 50)

    # Expand window if any overlapping Stage 4.3 event extends wider
    overlapping = [
        ev for ev in det.events
        if ev.diagnostic_class != "sustained_spatial_fit_bias"
        and ev.end_frame >= target_frame - 10
        and ev.start_frame <= target_frame + 10
    ]
    lo = max(0, target_frame - hw)
    hi = min(T - 1, target_frame + hw)
    for ev in overlapping:
        lo = min(lo, max(0, ev.start_frame - int(round(0.25 / dt))))
        hi = max(hi, min(T - 1, ev.end_frame + int(round(0.25 / dt))))

    # Narrow propagation probe window (±5 frames / ±25 ms)
    p_lo = max(0, target_frame - 5)
    p_hi = min(T - 1, target_frame + 5)

    m_idx = ref.observations.marker_names.index(target_marker)
    m_body = ref.observations.marker_bodies[m_idx]
    b_idx_map = {n: i for i, n in enumerate(bundle.body_names)}
    c_idx_map = {n: i for i, n in enumerate(bundle.coordinate_names)}
    side = "l" if target_marker.startswith("L_") else ("r" if target_marker.startswith("R_") else "r")

    res_col = ref.quality.marker_residuals_mm[:, m_idx]
    res_at_f = float(res_col[target_frame]) if np.isfinite(res_col[target_frame]) else None

    # Same-body marker peak errors in ±5f
    same_body_errs: dict[str, float | None] = {}
    for j, mn in enumerate(ref.observations.marker_names):
        if ref.observations.marker_bodies[j] == m_body:
            mx, _ = _window_max(ref.quality.marker_residuals_mm[:, j], p_lo, p_hi)
            same_body_errs[mn] = round(mx, 3) if mx is not None else None

    # Body propagation stats in ±5f probe window
    probe_bodies = ("pelvis", f"femur_{side}", f"tibia_{side}", f"calcn_{side}", f"toes_{side}")
    body_probe: dict[str, dict[str, Any]] = {}
    for bn in probe_bodies:
        if bn not in b_idx_map:
            continue
        bi = b_idx_map[bn]
        la, la_f = _window_max(bundle.body_lin_accel_m_s2[:, bi], p_lo, p_hi)
        aa, aa_f = _window_max(bundle.body_ang_accel_deg_s2[:, bi], p_lo, p_hi)
        cp, cp_f = _window_max(bundle.body_cubic_pos_res_mm[:, bi], p_lo, p_hi)
        cr, cr_f = _window_max(bundle.body_cubic_rot_res_deg[:, bi], p_lo, p_hi)
        rs, rs_f = _window_max(bundle.body_rot_step_deg[:, bi], p_lo, p_hi)
        body_probe[bn] = {
            "lin_accel_max_m_s2": round(la, 3) if la is not None else None,
            "lin_accel_peak_frame": la_f,
            "ang_accel_max_deg_s2": round(aa, 1) if aa is not None else None,
            "ang_accel_peak_frame": aa_f,
            "cubic_pos_max_mm": round(cp, 4) if cp is not None else None,
            "cubic_pos_peak_frame": cp_f,
            "cubic_rot_max_deg": round(cr, 4) if cr is not None else None,
            "cubic_rot_peak_frame": cr_f,
            "rot_step_max_deg": round(rs, 4) if rs is not None else None,
            "rot_step_peak_frame": rs_f,
        }

    # Joint propagation stats in ±5f probe window (plus baseline P99 for comparison)
    probe_joints = (
        f"hip_flexion_{side}",
        f"hip_adduction_{side}",
        f"hip_rotation_{side}",
        f"knee_angle_{side}",
        f"ankle_angle_{side}",
        f"subtalar_angle_{side}",
        "hip_flexion_r" if side == "l" else "hip_flexion_l",
    )
    joint_probe: dict[str, dict[str, Any]] = {}
    stats_lookup = {(cs.metric, cs.name): cs for cs in bundle.channel_stats}
    for jn in probe_joints:
        if jn not in c_idx_map:
            continue
        ci = c_idx_map[jn]
        spd, spd_f = _window_max(bundle.joint_speed_deg_s[:, ci], p_lo, p_hi, abs_val=True)
        acc, acc_f = _window_max(bundle.joint_accel_deg_s2[:, ci], p_lo, p_hi, abs_val=True)
        cub, cub_f = _window_max(bundle.joint_cubic_res_deg[:, ci], p_lo, p_hi, abs_val=True)
        cs_spd = stats_lookup.get(("joint_speed_abs", jn))
        cs_acc = stats_lookup.get(("joint_accel_abs", jn))
        joint_probe[jn] = {
            "angle_at_target_deg": round(float(bundle.joint_angle_deg[target_frame, ci]), 3),
            "speed_abs_max_deg_s": round(spd, 2) if spd is not None else None,
            "speed_peak_frame": spd_f,
            "speed_trial_p99_deg_s": round(cs_spd.p99, 2) if cs_spd and cs_spd.p99 is not None else None,
            "accel_abs_max_deg_s2": round(acc, 1) if acc is not None else None,
            "accel_peak_frame": acc_f,
            "accel_trial_p99_deg_s2": round(cs_acc.p99, 1) if cs_acc and cs_acc.p99 is not None else None,
            "cubic_abs_max_deg": round(cub, 4) if cub is not None else None,
            "cubic_peak_frame": cub_f,
        }

    # Retrieve Stage 4.1 conclusion from ReferenceMotion anomaly events
    s41_ev = [
        ev for ev in ref.quality.anomaly_events
        if ev.rule_id == "stage4_1_peak_window_diagnosis" and ev.peak_frame == target_frame
    ]
    s41_summary: dict[str, Any] = {}
    if s41_ev:
        e41 = s41_ev[0]
        s41_summary = {
            "domain": e41.domain,
            "scope": e41.scope,
            "pattern": e41.pattern,
            "peak_error_mm": e41.peak_error_mm,
            "involved_markers": list(e41.involved_markers),
            "kinematics_gt_p99_near_peak": e41.kinematic_evidence.get("kinematics_gt_p99_near_peak", []),
        }

    # Stage 4.3 independent verdict
    s43_classes = sorted({ev.diagnostic_class for ev in overlapping})
    kin_hit_in_probe = bool(det.frame_kin_candidate_mask[p_lo : p_hi + 1].any())
    p_acc_probe = body_probe.get("pelvis", {}).get("lin_accel_max_m_s2") or 0.0
    p_aacc_probe = body_probe.get("pelvis", {}).get("ang_accel_max_deg_s2") or 0.0
    hip_acc_probe = joint_probe.get(f"hip_flexion_{side}", {}).get("accel_abs_max_deg_s2") or 0.0
    knee_acc_probe = joint_probe.get(f"knee_angle_{side}", {}).get("accel_abs_max_deg_s2") or 0.0
    ankle_acc_probe = joint_probe.get(f"ankle_angle_{side}", {}).get("accel_abs_max_deg_s2") or 0.0
    foot_acc_probe = body_probe.get(f"calcn_{side}", {}).get("lin_accel_max_m_s2") or 0.0

    propagation_flags = {
        "pelvis": bool(p_acc_probe >= 10.5 or p_aacc_probe >= 5000.0),
        "hip": bool(hip_acc_probe >= 8000.0),
        "knee": bool(knee_acc_probe >= 8000.0),
        "ankle": bool(ankle_acc_probe >= 15000.0),
        "foot": bool(foot_acc_probe >= 60.0),
    }

    # Check if Stage 4.3 agrees or differs with Stage 4.1
    s41_domain = s41_summary.get("domain", "unknown")
    s43_propagated = kin_hit_in_probe or any(propagation_flags.values())
    agrees_with_stage41 = (s41_domain == "marker_and_kinematic") == s43_propagated

    if ref.conditions.condition_kind == "label" and ref.conditions.labels is not None:
        cond_str = str(ref.conditions.labels[target_frame])
    elif ref.conditions.condition_kind == "speed" and ref.conditions.speed_m_s is not None:
        cond_str = f"speed_{float(ref.conditions.speed_m_s[target_frame]):.3f}m_s"
    else:
        cond_str = "unavailable"

    diff_note = ""
    if not agrees_with_stage41:
        diff_note = (
            f"Stage 4.1 仅基于 [peak-1, peak+2] 窗口内单一试次 >P99 阈值判定为 '{s41_domain}'；"
            f"Stage 4.3 独立多阶物理阈值+稳健 Z 分数全序列检测得出 propagated={s43_propagated}"
            f"（pelvis_acc={p_acc_probe:.2f} m/s²、hip_acc={hip_acc_probe:.1f} deg/s²、"
            f"knee_acc={knee_acc_probe:.1f} deg/s²、ankle_acc={ankle_acc_probe:.1f} deg/s²、"
            f"foot_acc={foot_acc_probe:.2f} m/s²），未达运动学异常传播判据。"
        )
    else:
        diff_note = f"Stage 4.3 独立判定与 Stage 4.1 传播结论一致（'{s41_domain}'）。"

    return {
        "mode": ref.metadata.mode,
        "trial": ref.metadata.trial,
        "target_frame": int(target_frame),
        "target_time_s": float(ref.time.timestamps[target_frame]),
        "target_marker": target_marker,
        "attached_body": m_body,
        "condition_at_target": cond_str,
        "marker_residual_at_target_mm": round(res_at_f, 4) if res_at_f is not None else None,
        "analysis_window_frames": [int(lo), int(hi)],
        "analysis_window_time_s": [float(ref.time.timestamps[lo]), float(ref.time.timestamps[hi])],
        "probe_window_frames": [int(p_lo), int(p_hi)],
        "same_body_marker_max_errors_mm_probe": same_body_errs,
        "body_propagation_probe": body_probe,
        "joint_propagation_probe": joint_probe,
        "propagation_flags": propagation_flags,
        "stage4_1_conclusion": s41_summary,
        "stage4_3_overlapping_events": [
            {
                "event_id": ev.event_id,
                "diagnostic_class": ev.diagnostic_class,
                "start_frame": ev.start_frame,
                "end_frame": ev.end_frame,
                "peak_frame": ev.peak_frame,
                "triggering_metrics": list(ev.triggering_metrics),
                "peak_values": ev.peak_values,
            }
            for ev in overlapping
        ],
        "stage4_3_classes": s43_classes,
        "stage4_3_kinematic_propagated": s43_propagated,
        "agrees_with_stage4_1": agrees_with_stage41,
        "comparison_explanation": diff_note,
    }
