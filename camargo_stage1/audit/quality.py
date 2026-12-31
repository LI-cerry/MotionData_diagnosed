"""Core statistical quality metrics, anomaly diagnosis, condition analysis, and video map audit."""

import csv
from itertools import combinations, pairwise
import json
from pathlib import Path

import numpy as np

from camargo_stage1.anomalies import runs, screen
from camargo_stage1.mat import read_table
from camargo_stage1.metrics import continuity, error_stats, marker_errors
from camargo_stage1.viz.playback import export_frame_indices

DIAGNOSTIC_THRESHOLDS_MM = (20, 40, 100)
TREADMILL_STEADY_EDGES = np.arange(0.475, 1.876, 0.05)  # Camargo GetConditionFromStrides.m


def pooled_and_frame_rmse(errors_mm: np.ndarray) -> dict:
    """Explicitly distinguish pooled global RMSE from arithmetic mean of per-frame RMSE."""
    e = np.asarray(errors_mm, dtype=np.float64)
    valid = np.isfinite(e)
    vals = e[valid]
    global_pooled = float(np.sqrt(np.mean(vals ** 2))) if vals.size else None
    n_per_frame = valid.sum(axis=1)
    frame_rmse = np.sqrt(np.nansum(e ** 2, axis=1) / np.where(n_per_frame > 0, n_per_frame, np.nan))
    fin_fr = frame_rmse[np.isfinite(frame_rmse)]
    mean_of_frame_rmse = float(np.mean(fin_fr)) if fin_fr.size else None
    return {
        "global_pooled_rmse_mm": global_pooled,
        "mean_of_frame_rmse_mm": mean_of_frame_rmse,
        "frame_rmse_median_mm": float(np.median(fin_fr)) if fin_fr.size else None,
        "frame_rmse_p95_mm": float(np.percentile(fin_fr, 95)) if fin_fr.size else None,
        "frame_rmse_max_mm": float(np.max(fin_fr)) if fin_fr.size else None,
        "frame_rmse_series": frame_rmse,
    }


def _inspect_extra_markers(marker_mat_path: Path, model_marker_names: list[str]) -> list[dict]:
    table = read_table(marker_mat_path)
    cols_base = sorted({k.rsplit("_", 1)[0] for k in table if k != "Header"})
    extras = sorted(set(cols_base) - set(model_marker_names))
    out = []
    for name in extras:
        if all(f"{name}_{a}" in table for a in "xyz"):
            xyz = np.column_stack([table[f"{name}_{a}"] for a in "xyz"]).astype(np.float64)
            fin = np.isfinite(xyz).all(axis=1)
            entry = {
                "name": name,
                "finite_frames": int(fin.sum()),
                "total_frames": int(len(fin)),
                "mean_xyz_mm": np.mean(xyz[fin], axis=0).tolist() if np.any(fin) else None,
                "std_xyz_mm": np.std(xyz[fin], axis=0).tolist() if np.any(fin) else None,
                "provenance": "Vicon C3D unlabeled trajectory (TRCtoC3D.m maps 'C_' -> '*'; not mapped to OpenSim markers)",
            }
            out.append(entry)
    return out


def _classify_treadmill_conditions(timestamps: np.ndarray, speed_m_s: np.ndarray) -> np.ndarray:
    """Group treadmill frames strictly by belt Speed (m/s) and |dSpeed/dt| without inventing running labels."""
    dsdt = np.abs(np.gradient(speed_m_s, timestamps))
    labels = np.empty(len(timestamps), dtype=object)
    for i, (v, a) in enumerate(zip(speed_m_s, dsdt)):
        if not np.isfinite(v):
            labels[i] = "unmatched"
        elif v == 0.0:
            labels[i] = "standstill_0.00"
        elif a > 0.02 or v < TREADMILL_STEADY_EDGES[0] or v >= TREADMILL_STEADY_EDGES[-1]:
            labels[i] = "speed_transition"
        else:
            b = int(np.searchsorted(TREADMILL_STEADY_EDGES, v, side="right") - 1)
            center = 0.5 * (TREADMILL_STEADY_EDGES[b] + TREADMILL_STEADY_EDGES[b + 1])
            labels[i] = f"steady_{center:.2f}m_s"
    return np.array(labels, dtype=str)


def _condition_statistics(
    errors_mm: np.ndarray,
    ts: np.ndarray,
    marker_names: np.ndarray,
    cond_labels: np.ndarray,
    is_treadmill_speed: bool,
) -> tuple[list[dict], list[dict]]:
    """Return (aggregated_by_condition, per_continuous_segment)."""
    agg = []
    for lbl in sorted(set(cond_labels.tolist())):
        mask = cond_labels == lbl
        sub = errors_mm[mask]
        sub_t = ts[mask]
        st = error_stats(sub, sub_t, marker_names)
        # Preserve actual global frame index for max_mm
        if st["n_valid"] > 0:
            global_frames = np.flatnonzero(mask)
            local_t, local_m = np.unravel_index(np.nanargmax(sub), sub.shape)
            st["max_frame"] = int(global_frames[local_t])
            st["max_time_s"] = float(ts[st["max_frame"]])
        agg.append({
            "condition": lbl,
            "kind": "speed_bin" if is_treadmill_speed else "original_label",
            "is_transition": ("-" in lbl) or (lbl in ("turn1", "turn2", "speed_transition")),
            "n_frames": int(mask.sum()),
            "gt20_obs": int((sub > 20).sum()),
            "gt40_obs": int((sub > 40).sum()),
            "gt100_obs": int((sub > 100).sum()),
            **st,
        })
    # Continuous segments (preserving order and repeated labels)
    cuts = np.r_[0, 1 + np.flatnonzero(cond_labels[1:] != cond_labels[:-1]), len(ts)]
    segs = []
    for a, b in pairwise(cuts):
        sub = errors_mm[a:b]
        st = error_stats(sub, ts[a:b], marker_names, frame_offset=int(a))
        segs.append({
            "condition": str(cond_labels[a]),
            "start_frame": int(a),
            "end_frame": int(b - 1),
            "start_s": float(ts[a]),
            "end_s": float(ts[b - 1]),
            "n_frames": int(b - a),
            "gt20_obs": int((sub > 20).sum()),
            "gt40_obs": int((sub > 40).sum()),
            "gt100_obs": int((sub > 100).sum()),
            **st,
        })
    return agg, segs


def _peak_anomaly_diagnosis(
    data: dict,
    errors_mm: np.ndarray,
    derivs: dict,
    cond_labels: np.ndarray,
    window_half_s: float = 0.35,
) -> dict:
    """Objective phenomenological diagnosis around the trial's peak marker error frame."""
    ts = data["timestamps"]
    dt_med = float(np.median(np.diff(ts)))
    marker_names = data["marker_names"]
    marker_bodies = data["marker_bodies"]
    body_names = data["body_names"].tolist()
    coord_names = data["coordinate_names"].tolist()

    peak_frame, peak_m = map(int, np.unravel_index(np.nanargmax(errors_mm), errors_mm.shape))
    peak_marker = str(marker_names[peak_m])
    peak_body = str(marker_bodies[peak_m])
    peak_err_mm = float(errors_mm[peak_frame, peak_m])
    pelvis_idx = body_names.index("pelvis")

    half_n = int(round(window_half_s / dt_med))
    w0 = max(0, peak_frame - half_n)
    w1 = min(len(ts), peak_frame + half_n + 1)
    win = np.arange(w0, w1)

    meas_mm = data["measured_markers"][:, peak_m, :] * 1000.0
    virt_mm = data["predicted_markers"][:, peak_m, :] * 1000.0
    vec_mm = meas_mm - virt_mm

    # Spatial scope at exact peak frame
    same_body_idx = np.flatnonzero(marker_bodies == peak_body)
    other_body_idx = np.flatnonzero(marker_bodies != peak_body)
    other_same_body = [int(k) for k in same_body_idx if k != peak_m]
    same_body_errs = {str(marker_names[k]): float(errors_mm[peak_frame, k]) for k in same_body_idx}
    other_body_max = float(np.nanmax(errors_mm[peak_frame, other_body_idx]))
    other_body_max_name = str(marker_names[other_body_idx[int(np.nanargmax(errors_mm[peak_frame, other_body_idx]))]])

    # Rigid pairwise distance deviation on same body
    pair_devs = []
    for k in other_same_body:
        d_meas = np.linalg.norm(data["measured_markers"][:, peak_m] - data["measured_markers"][:, k], axis=1) * 1000.0
        d_virt = np.linalg.norm(data["predicted_markers"][:, peak_m] - data["predicted_markers"][:, k], axis=1) * 1000.0
        diff = np.abs(d_meas - d_virt)
        pair_devs.append({
            "pair": f"{peak_marker} / {marker_names[k]}",
            "meas_at_peak_mm": float(d_meas[peak_frame]),
            "virt_at_peak_mm": float(d_virt[peak_frame]),
            "abs_dev_at_peak_mm": float(diff[peak_frame]),
            "median_meas_mm": float(np.nanmedian(d_meas)),
        })

    # Temporal extent of peak marker exceeding 20/40/100 mm
    temporal = {}
    for thr in DIAGNOSTIC_THRESHOLDS_MM:
        hits = errors_mm[:, peak_m] > thr
        # Find interval containing peak_frame
        ivals = runs(hits)
        containing = [iv for iv in ivals if iv[0] <= peak_frame < iv[1]]
        if containing:
            a, b = map(int, containing[0])
            temporal[str(thr)] = {
                "start_frame": a,
                "end_frame": b - 1,
                "n_frames": b - a,
                "duration_ms": float((b - a) * dt_med * 1000.0),
                "concurrent_markers_at_peak": [str(n) for n in marker_names[errors_mm[peak_frame] > thr] if n != peak_marker],
            }
        else:
            temporal[str(thr)] = None

    # Kinematics co-occurrence at [peak-1, peak, peak+1, peak+2] vs trial-wide P99 and Max
    probe_frames = [f for f in range(max(0, peak_frame - 1), min(len(ts), peak_frame + 3))]
    kin_metrics = {
        "pelvis_step_mm": derivs["body_step_mm"][:, pelvis_idx],
        "pelvis_rot_step_deg": derivs["body_rotation_step_deg"][:, pelvis_idx],
        "pelvis_speed_mm_s": derivs["body_speed_mm_s"][:, pelvis_idx],
        "pelvis_accel_mm_s2": derivs["body_acceleration_mm_s2"][:, pelvis_idx],
        "pelvis_ang_accel_deg_s2": derivs["body_angular_acceleration_deg_s2"][:, pelvis_idx],
    }
    for jname in ("hip_flexion_r", "hip_flexion_l", "knee_angle_r", "knee_angle_l", "ankle_angle_r", "ankle_angle_l"):
        c_idx = coord_names.index(jname)
        kin_metrics[f"{jname}_speed_deg_s"] = np.abs(derivs["joint_speed_deg_s"][:, c_idx])
        kin_metrics[f"{jname}_accel_deg_s2"] = np.abs(derivs["joint_acceleration_deg_s2"][:, c_idx])

    kin_summary = {}
    any_above_p99_near_peak = []
    for k, series in kin_metrics.items():
        p99 = float(np.nanpercentile(series, 99))
        mx = float(np.nanmax(series))
        mx_f = int(np.nanargmax(series))
        near = {str(f): (float(series[f]) if np.isfinite(series[f]) else None) for f in probe_frames}
        hits_p99 = [f for f in probe_frames if np.isfinite(series[f]) and series[f] > p99]
        if hits_p99:
            any_above_p99_near_peak.append({"metric": k, "frames_gt_p99": hits_p99})
        kin_summary[k] = {"p99": p99, "max": mx, "max_frame": mx_f, "near_peak": near}

    # Immediate neighbor trajectory (+/- 2 frames)
    neighbors = []
    for f in range(max(0, peak_frame - 2), min(len(ts), peak_frame + 3)):
        neighbors.append({
            "frame": int(f),
            "time_s": float(ts[f]),
            "error_mm": float(errors_mm[f, peak_m]),
            "err_xyz_mm": vec_mm[f].tolist(),
            "meas_step_mm": float(derivs["measured_step_mm"][f, peak_m]) if np.isfinite(derivs["measured_step_mm"][f, peak_m]) else None,
            "virt_step_mm": float(derivs["predicted_step_mm"][f, peak_m]) if np.isfinite(derivs["predicted_step_mm"][f, peak_m]) else None,
        })

    # Objective classification based strictly on observed numbers
    span40 = temporal["40"]["n_frames"] if temporal["40"] else 0
    span100 = temporal["100"]["n_frames"] if temporal["100"] else 0
    if span40 == 1:
        pattern = "single_frame_spike"
    elif span40 <= 10:
        pattern = "short_burst"
    else:
        pattern = "sustained_elevation"
    conc40 = temporal["40"]["concurrent_markers_at_peak"] if temporal["40"] else []
    if not conc40:
        scope = "isolated_single_marker"
    elif all(str(marker_bodies[list(marker_names).index(c)]) == peak_body for c in conc40):
        scope = "same_segment_multi_marker"
    else:
        scope = "multi_segment_simultaneous"

    return {
        "peak_frame": peak_frame,
        "peak_time_s": float(ts[peak_frame]),
        "peak_marker": peak_marker,
        "peak_body": peak_body,
        "peak_condition": str(cond_labels[peak_frame]),
        "peak_error_mm": peak_err_mm,
        "peak_error_xyz_mm": vec_mm[peak_frame].tolist(),
        "window_frames": [int(w0), int(w1 - 1)],
        "window_half_s": float(window_half_s),
        "pattern_at_40mm": pattern,
        "scope_at_40mm": scope,
        "span_frames_gt40": span40,
        "span_frames_gt100": span100,
        "temporal_intervals": temporal,
        "same_body_marker_errors_mm": same_body_errs,
        "other_body_max_error_mm": other_body_max,
        "other_body_max_marker": other_body_max_name,
        "same_body_pair_deviations": pair_devs,
        "neighbors": neighbors,
        "kinematics_near_peak": kin_summary,
        "kinematics_gt_p99_near_peak": any_above_p99_near_peak,
        "window_indices": win,
    }


def audit_video_time_mapping(frame_map_csv: Path, timestamps: np.ndarray, errors_mm: np.ndarray, export_fps: float = 40.0) -> dict:
    """Audit export_frame_indices() and existing video frame map CSV (read-only audit)."""
    with frame_map_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sf = np.array([int(r["source_frame"]) for r in rows], dtype=int)
    hs = np.array([float(r["header_s"]) for r in rows], dtype=np.float64)
    ps = np.array([float(r["playback_s"]) for r in rows], dtype=np.float64)
    diffs = np.diff(sf)
    mode_step = int(np.median(diffs))
    t_err_ms = ((hs - hs[0]) - ps) * 1000.0
    non_uniform = []
    for k in np.flatnonzero(diffs != mode_step):
        non_uniform.append({
            "video_frame_from": int(k),
            "video_frame_to": int(k + 1),
            "source_frame_from": int(sf[k]),
            "source_frame_to": int(sf[k + 1]),
            "source_step": int(diffs[k]),
            "dt_header_ms": float((hs[k + 1] - hs[k]) * 1000.0),
            "dt_playback_ms": float((ps[k + 1] - ps[k]) * 1000.0),
        })

    # Compare pure uniform sampling vs peak-preserving sampling on same timestamps
    uniform_idx = export_frame_indices(timestamps, export_fps, errors_mm=None)
    peak_idx = export_frame_indices(timestamps, export_fps, errors_mm=errors_mm)
    peak_frame = int(np.nanargmax(errors_mm) // errors_mm.shape[1])
    replaced_positions = np.flatnonzero(uniform_idx != peak_idx).tolist()

    return {
        "frame_map_csv": str(frame_map_csv),
        "export_fps": float(export_fps),
        "total_video_frames": int(len(rows)),
        "unique_source_frames": int(len(np.unique(sf))),
        "duplicate_source_frames": int(len(sf) - len(np.unique(sf))),
        "nominal_source_step": mode_step,
        "peak_frame_in_source": peak_frame,
        "peak_frame_in_uniform_sample": bool(peak_frame in uniform_idx),
        "peak_frame_in_exported_video": bool(peak_frame in peak_idx),
        "replaced_video_positions": replaced_positions,
        "max_local_time_offset_ms": float(np.max(np.abs(t_err_ms))),
        "non_uniform_steps": non_uniform,
        "recommendation": (
            "Distinguish two video modes: (1) strict uniform-time presentation video "
            "(errors_mm=None, constant 5-frame step at 200->40 fps, max rounding <= 10 ms); "
            "(2) peak-preserving diagnostic video (forces global peak frame into its nearest time bin, "
            "creating a local +/-2 frame / +/-10 ms step deviation around the peak)."
        ),
    }


def analyze_trial(
    mode: str,
    trial: str,
    run_dir: Path,
    marker_mat_path: Path,
) -> dict:
    """Run complete Stage 4.1 quality audit for one cached Stage 1.1 trial (read-only)."""
    with np.load(run_dir / "source_kinematics.npz", allow_pickle=False) as arch:
        data = {k: arch[k] for k in arch.files}
    audit_json = json.loads((run_dir / "source_audit.json").read_text(encoding="utf-8"))
    model_json = json.loads((run_dir / "model_audit.json").read_text(encoding="utf-8"))

    ts = data["timestamps"]
    names = data["marker_names"]
    bodies = data["marker_bodies"]
    errors_mm = marker_errors(data["measured_markers"], data["predicted_markers"], data["valid_mask"])
    derivs = continuity(data)
    rmse_info = pooled_and_frame_rmse(errors_mm)
    overall = error_stats(errors_mm, ts, names)
    overall["mean_of_frame_rmse_mm"] = rmse_info["mean_of_frame_rmse_mm"]
    overall["frame_rmse_median_mm"] = rmse_info["frame_rmse_median_mm"]
    overall["frame_rmse_p95_mm"] = rmse_info["frame_rmse_p95_mm"]
    overall["frame_rmse_max_mm"] = rmse_info["frame_rmse_max_mm"]

    # Per-marker & per-segment stats
    marker_rows = []
    for j, mname in enumerate(names):
        st = error_stats(errors_mm[:, [j]], ts, names[[j]])
        marker_rows.append({"marker": str(mname), "body": str(bodies[j]), **st})
    marker_rows.sort(key=lambda r: -(r["rms_mm"] if r["rms_mm"] is not None else -1.0))

    segment_rows = []
    for bname in data["body_names"]:
        mask = bodies == bname
        st = error_stats(errors_mm[:, mask], ts, names[mask])
        segment_rows.append({"body": str(bname), "n_markers": int(mask.sum()), **st})

    # Condition labels (original labels vs treadmill Speed bins)
    is_treadmill_speed = "condition_speed" in data and "condition_labels" not in data
    if is_treadmill_speed:
        cond_labels = _classify_treadmill_conditions(ts, data["condition_speed"])
    else:
        cond_labels = data.get("condition_labels", np.full(len(ts), "unlabeled"))
    cond_agg, cond_segs = _condition_statistics(errors_mm, ts, names, cond_labels, is_treadmill_speed)

    # Descriptive thresholds: 20, 40, 100 mm
    thresholds = {}
    all_events = []
    for thr in DIAGNOSTIC_THRESHOLDS_MM:
        st, ev = screen(errors_mm, ts, names, cond_labels, thr)
        thresholds[str(thr)] = st
        all_events.extend(ev)
    all_events.sort(key=lambda r: (r["threshold_mm"], -r["peak_mm"]))

    # Extra unlabeled marker columns
    extra_markers = _inspect_extra_markers(marker_mat_path, [str(x) for x in names.tolist()])

    # Constant coordinates
    constant_coords = [k for k, v in model_json["coordinates"].items() if v.get("constant")]

    # Peak anomaly diagnosis
    peak_diag = _peak_anomaly_diagnosis(data, errors_mm, derivs, cond_labels, window_half_s=0.35)
    win_idx = peak_diag.pop("window_indices")

    # Save top-5 events per threshold (for report)
    top_events = {
        str(thr): [e for e in all_events if e["threshold_mm"] == thr][:5]
        for thr in DIAGNOSTIC_THRESHOLDS_MM
    }

    return {
        "mode": mode,
        "trial": trial,
        "run_dir": str(run_dir),
        "integrity": {
            "frames": int(len(ts)),
            "time_start_s": float(ts[0]),
            "time_end_s": float(ts[-1]),
            "duration_s": float(ts[-1] - ts[0]),
            "ik_sample_rate_hz": audit_json["tables"]["ik"]["sample_rate_hz"],
            "marker_sample_rate_hz": audit_json["tables"]["markers"]["sample_rate_hz"],
            "conditions_sample_rate_hz": audit_json["tables"]["conditions"]["sample_rate_hz"],
            "conditions_kind": audit_json["tables"]["conditions"].get("condition_kind"),
            "conditions_fields": audit_json["tables"]["conditions"]["fields"],
            "conditions_matched_to_ik": audit_json["tables"]["conditions"].get("matched_to_ik"),
            "conditions_max_dt_s": audit_json["tables"]["conditions"].get("max_time_difference_s"),
            "ik_marker_matched_frames": audit_json["matching"]["matched_frames"],
            "ik_marker_unmatched_frames": audit_json["matching"]["unmatched_ik_frames"],
            "ik_marker_max_dt_s": audit_json["matching"]["max_time_difference_s"],
            "model_markers_count": int(len(names)),
            "extra_unlabeled_markers": extra_markers,
            "coordinates_count": int(len(data["coordinate_names"])),
            "constant_coordinates": constant_coords,
            "units": audit_json["units"],
        },
        "overall": overall,
        "thresholds": thresholds,
        "top_events": top_events,
        "markers": marker_rows,
        "segments": segment_rows,
        "conditions_agg": cond_agg,
        "conditions_segments": cond_segs,
        "peak_diagnosis": peak_diag,
        # Arrays kept in memory for plotting/CSV export (dropped before JSON dump)
        "_arrays": {
            "data": data,
            "errors_mm": errors_mm,
            "frame_rmse_mm": rmse_info["frame_rmse_series"],
            "derivs": derivs,
            "cond_labels": cond_labels,
            "is_treadmill_speed": is_treadmill_speed,
            "all_events": all_events,
            "window_indices": win_idx,
        },
    }
