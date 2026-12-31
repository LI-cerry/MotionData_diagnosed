"""Independent full-sequence anomaly candidate detection, event merging & classification.

Strictly NO hardcoded Stage 4.1 frame indices or trial-specific overrides.
Separates transient anomaly events (merged within ``merge_gap_frames``) from
sustained spatial fit bias intervals (>20 mm for >=250 ms) so transient kinematic
spikes are never obscured inside multi-second bias windows.
"""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from camargo_stage1.reference.motion import ReferenceMotion
from camargo_stage1.reference.schema import DiagnosticStatus

from .config import (
    ACTIVE_LOWER_LIMB_JOINTS,
    DISTAL_JOINTS,
    DiagnosticConfig,
    KEY_JOINT_CENTERS,
    LOWER_LIMB_BODIES,
    PROXIMAL_JOINTS,
    VIRTUAL_FOOT_MARKERS,
    default_config,
)
from .metrics import TemporalMetricsBundle

DIAGNOSTIC_CLASSES = (
    "marker_only_anomaly",
    "kinematic_only_anomaly",
    "marker_and_kinematic_joint_anomaly",
    "sustained_spatial_fit_bias",
    "likely_rapid_physiological_motion",
    "uncertain",
)


@dataclass(frozen=True)
class AnomalyEventRecord:
    """Full Stage 4.3 anomaly event record containing all required traceability fields."""

    event_id: str
    subject: str
    mode: str
    trial: str
    start_frame: int
    end_frame: int
    peak_frame: int
    core_start_frame: int
    core_end_frame: int
    stencil_affected_start_frame: int
    stencil_affected_end_frame: int
    start_time: float
    end_time: float
    duration: float  # inclusive: (end_frame - start_frame + 1) * dt_median_s
    duration_span_s: float  # end_time - start_time
    involved_coordinates: tuple[str, ...]
    involved_bodies: tuple[str, ...]
    involved_markers: tuple[str, ...]
    triggering_metrics: tuple[str, ...]
    peak_values: dict[str, Any]
    evidence: dict[str, Any]
    diagnostic_class: str
    uncertainty_or_limitations: str

    def to_flat_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "subject": self.subject,
            "mode": self.mode,
            "trial": self.trial,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "peak_frame": self.peak_frame,
            "core_start_frame": self.core_start_frame,
            "core_end_frame": self.core_end_frame,
            "stencil_affected_start_frame": self.stencil_affected_start_frame,
            "stencil_affected_end_frame": self.stencil_affected_end_frame,
            "start_time": f"{self.start_time:.6f}",
            "end_time": f"{self.end_time:.6f}",
            "duration": f"{self.duration:.6f}",
            "duration_span_s": f"{self.duration_span_s:.6f}",
            "involved_coordinates": "|".join(self.involved_coordinates),
            "involved_bodies": "|".join(self.involved_bodies),
            "involved_markers": "|".join(self.involved_markers),
            "triggering_metrics": "|".join(self.triggering_metrics),
            "peak_values": "; ".join(f"{k}={v}" for k, v in self.peak_values.items()),
            "evidence": "; ".join(f"{k}={v}" for k, v in self.evidence.items()),
            "diagnostic_class": self.diagnostic_class,
            "uncertainty_or_limitations": self.uncertainty_or_limitations,
        }


@dataclass
class DetectionResult:
    """Per-frame statuses, normalized heatmaps, candidate rows, and merged events."""

    subject: str
    mode: str
    trial: str
    kinematic_status: np.ndarray  # [T] str: normal / anomalous / not_evaluable
    marker_status: np.ndarray  # [T] str: normal / anomalous / not_evaluable
    kinematic_evaluable_mask: np.ndarray  # [T] bool
    marker_evaluable_mask: np.ndarray  # [T] bool
    joint_score_matrix: np.ndarray  # [T, n_active_joints] float64 (normalized score for heatmaps)
    joint_score_names: tuple[str, ...]
    body_score_matrix: np.ndarray  # [T, n_bodies] float64 (normalized score for heatmaps)
    body_score_names: tuple[str, ...]
    frame_pelvis_acc: np.ndarray  # [T] float64
    frame_max_joint_acc: np.ndarray  # [T] float64
    frame_max_marker_err: np.ndarray  # [T] float64
    frame_max_marker_name: list[str]
    frame_kin_candidate_mask: np.ndarray  # [T] bool
    frame_marker_spike_mask: np.ndarray  # [T] bool
    frame_marker_bias_mask: np.ndarray  # [T] bool
    candidate_rows: list[dict[str, Any]]
    events: list[AnomalyEventRecord]
    overlap_summary: dict[str, Any]


def _robust_trigger(
    values: np.ndarray,
    med: float,
    scale: float,
    scale_source: str,
    floor: float,
    z_thr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (hit_mask, score_ratio) without NaN/Inf even when MAD == 0."""
    arr = np.asarray(values, dtype=np.float64)
    fin = np.isfinite(arr)
    hit = np.zeros(arr.shape, dtype=bool)
    z = np.zeros(arr.shape, dtype=np.float64)
    if scale_source == "none" or not np.isfinite(med):
        return hit, z
    if scale_source == "degenerate_zero" or scale <= 0.0:
        hit[fin] = (arr[fin] >= floor) & (np.abs(arr[fin] - med) >= floor)
        z[fin] = np.abs(arr[fin] - med) / max(floor, 1e-12)
        return hit, z
    z[fin] = (arr[fin] - med) / scale
    hit[fin] = (arr[fin] >= floor) & (z[fin] >= z_thr)
    return hit, z


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive [start, end] runs where mask is True."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(idx) - 1]
    return [(int(idx[s]), int(idx[e])) for s, e in zip(starts, ends, strict=True)]


def _merge_runs(runs: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    if not runs:
        return []
    sr = sorted(runs)
    merged = [sr[0]]
    for s, e in sr[1:]:
        ps, pe = merged[-1]
        if s - pe - 1 <= max_gap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _segment_bounds(pos: int, segments: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    for s, e in segments:
        if s <= pos < e:
            return s, e - 1
    return pos, pos


def _cond_at(pos: int, cond_kind: str, labels: np.ndarray | None, speed: np.ndarray | None) -> str:
    if cond_kind == "label" and labels is not None:
        return str(labels[pos])
    if cond_kind == "speed" and speed is not None and np.isfinite(speed[pos]):
        return f"speed_{float(speed[pos]):.2f}m_s"
    return "unavailable"


def detect_anomalies(
    bundle: TemporalMetricsBundle,
    ref_or_obs: ReferenceMotion | dict[str, Any],
    *,
    config: DiagnosticConfig | None = None,
) -> DetectionResult:
    """Run independent full-sequence anomaly detection, event merging & 6-class taxonomy."""
    cfg = config or default_config()
    T = bundle.time_audit.n_frames
    ts = bundle.timestamps
    f_idx = bundle.frame_indices
    dt_med = bundle.time_audit.dt_median_s if np.isfinite(bundle.time_audit.dt_median_s) else 0.005

    if isinstance(ref_or_obs, ReferenceMotion):
        subject = ref_or_obs.metadata.subject
        mode = ref_or_obs.metadata.mode
        trial = ref_or_obs.metadata.trial
        marker_names = ref_or_obs.observations.marker_names
        marker_bodies = ref_or_obs.observations.marker_bodies
        valid_mask = ref_or_obs.quality.marker_valid_mask
        residuals_mm = ref_or_obs.quality.marker_residuals_mm
        cond_kind = ref_or_obs.conditions.condition_kind
        labels = ref_or_obs.conditions.labels
        speed = ref_or_obs.conditions.speed_m_s
    else:
        subject = str(ref_or_obs.get("subject", "SYNTH"))
        mode = str(ref_or_obs.get("mode", "synthetic"))
        trial = str(ref_or_obs.get("trial", "synthetic.mat"))
        marker_names = tuple(ref_or_obs.get("marker_names", ()))
        marker_bodies = tuple(ref_or_obs.get("marker_bodies", ()))
        M = len(marker_names)
        valid_mask = np.asarray(ref_or_obs.get("marker_valid_mask", np.zeros((T, M), dtype=bool)), dtype=bool)
        residuals_mm = np.asarray(ref_or_obs.get("marker_residuals_mm", np.full((T, M), np.nan)), dtype=np.float64)
        cond_kind = str(ref_or_obs.get("condition_kind", "unavailable"))
        labels = ref_or_obs.get("labels")
        speed = ref_or_obs.get("speed_m_s")

    body_by_marker = dict(zip(marker_names, marker_bodies, strict=True))
    body_idx_map = {n: i for i, n in enumerate(bundle.body_names)}
    coord_idx_map = {n: i for i, n in enumerate(bundle.coordinate_names)}

    # Track per-frame trigger tags, bodies, coordinates, and scores
    kin_triggers: list[list[str]] = [[] for _ in range(T)]
    kin_bodies: list[set[str]] = [set() for _ in range(T)]
    kin_coords: list[set[str]] = [set() for _ in range(T)]
    kin_core_mask = np.zeros(T, dtype=bool)  # cubic residuals & peak accel cores
    kin_score_max = np.zeros(T, dtype=np.float64)

    def _mark(
        mask: np.ndarray,
        score: np.ndarray,
        tag: str,
        *,
        body: str | None = None,
        coord: str | None = None,
        is_core: bool = False,
    ) -> None:
        hits = np.flatnonzero(mask)
        if hits.size == 0:
            return
        if is_core:
            kin_core_mask[hits] = True
        kin_score_max[hits] = np.maximum(kin_score_max[hits], score[hits])
        for i in hits:
            kin_triggers[i].append(tag)
            if body is not None:
                kin_bodies[i].add(body)
            if coord is not None:
                kin_coords[i].add(coord)

    # 1. Body-space triggers (pelvis + lower limb bodies + any present body)
    body_score_names = tuple(b for b in LOWER_LIMB_BODIES if b in body_idx_map) or bundle.body_names
    body_score_mat = np.zeros((T, len(body_score_names)), dtype=np.float64)
    for b_pos, bname in enumerate(body_score_names):
        bi = body_idx_map[bname]
        is_pelvis = bname == "pelvis"
        specs = [
            (
                "body_lin_accel",
                bundle.body_lin_accel_m_s2[:, bi],
                cfg.pelvis_lin_acc_floor_m_s2 if is_pelvis else cfg.body_lin_acc_floor_m_s2,
                cfg.pelvis_lin_acc_z if is_pelvis else cfg.body_lin_acc_z,
                False,
            ),
            (
                "body_ang_accel",
                bundle.body_ang_accel_deg_s2[:, bi],
                cfg.pelvis_ang_acc_floor_deg_s2 if is_pelvis else cfg.body_ang_acc_floor_deg_s2,
                cfg.pelvis_ang_acc_z if is_pelvis else cfg.body_ang_acc_z,
                False,
            ),
            (
                "body_cubic_pos_res",
                bundle.body_cubic_pos_res_mm[:, bi],
                cfg.pelvis_cubic_pos_floor_mm if is_pelvis else cfg.body_cubic_pos_floor_mm,
                cfg.pelvis_cubic_pos_z if is_pelvis else cfg.body_cubic_pos_z,
                True,
            ),
            (
                "body_cubic_rot_res",
                bundle.body_cubic_rot_res_deg[:, bi],
                cfg.pelvis_cubic_rot_floor_deg if is_pelvis else cfg.body_cubic_rot_floor_deg,
                cfg.pelvis_cubic_rot_z if is_pelvis else cfg.body_cubic_rot_z,
                True,
            ),
        ]
        for mkey, arr, floor, z_thr, is_core in specs:
            med, scale, src = bundle.scale_map.get((mkey, bname), (float("nan"), 0.0, "none"))
            hit, z = _robust_trigger(arr, med, scale, src, floor, z_thr)
            # Normalized score relative to trigger floor for heatmap clarity (1.0 == floor)
            with np.errstate(invalid="ignore", divide="ignore"):
                norm_floor = np.where(np.isfinite(arr), arr / max(floor, 1e-12), 0.0)
            body_score_mat[:, b_pos] = np.maximum(body_score_mat[:, b_pos], norm_floor)
            _mark(hit, np.maximum(z, norm_floor), f"{bname}:{mkey}", body=bname, is_core=is_core)

    # 2. Joint-space triggers (active lower-limb rotational coordinates)
    joint_score_names = tuple(j for j in ACTIVE_LOWER_LIMB_JOINTS if j in coord_idx_map)
    if not joint_score_names:
        joint_score_names = tuple(
            n for n, t in zip(bundle.coordinate_names, bundle.coordinate_types, strict=True) if t == "rotational"
        )
    joint_score_mat = np.zeros((T, len(joint_score_names)), dtype=np.float64)
    for j_pos, jname in enumerate(joint_score_names):
        ci = coord_idx_map[jname]
        if bundle.joint_is_locked[ci] or bundle.joint_is_constant[ci] or bundle.joint_range_deg.get(jname, 0.0) <= 1e-12:
            continue
        acc_floor = cfg.joint_distal_acc_floor_deg_s2 if jname in DISTAL_JOINTS else cfg.joint_proximal_acc_floor_deg_s2
        for mkey, arr, floor, z_thr, is_core in (
            ("joint_accel_abs", np.abs(bundle.joint_accel_deg_s2[:, ci]), acc_floor, cfg.joint_acc_z, False),
            ("joint_cubic_res_abs", np.abs(bundle.joint_cubic_res_deg[:, ci]), cfg.joint_cubic_floor_deg, cfg.joint_cubic_z, True),
        ):
            med, scale, src = bundle.scale_map.get((mkey, jname), (float("nan"), 0.0, "none"))
            hit, z = _robust_trigger(arr, med, scale, src, floor, z_thr)
            with np.errstate(invalid="ignore", divide="ignore"):
                norm_floor = np.where(np.isfinite(arr), arr / max(floor, 1e-12), 0.0)
            joint_score_mat[:, j_pos] = np.maximum(joint_score_mat[:, j_pos], norm_floor)
            _mark(hit, np.maximum(z, norm_floor), f"{jname}:{mkey}", coord=jname, is_core=is_core)

    # 3. Joint-center triggers
    for ji, jcname in enumerate(bundle.joint_center_names):
        if jcname not in KEY_JOINT_CENTERS and len(bundle.joint_center_names) > 6:
            continue
        acc_floor = cfg.jc_hip_acc_floor_m_s2 if jcname.startswith("hip") else cfg.jc_distal_acc_floor_m_s2
        for mkey, arr, floor, z_thr, is_core in (
            ("jc_accel", bundle.jc_accel_m_s2[:, ji], acc_floor, cfg.jc_acc_z, False),
            ("jc_cubic_res", bundle.jc_cubic_res_mm[:, ji], cfg.jc_cubic_floor_mm, cfg.jc_cubic_z, True),
        ):
            med, scale, src = bundle.scale_map.get((mkey, jcname), (float("nan"), 0.0, "none"))
            hit, z = _robust_trigger(arr, med, scale, src, floor, z_thr)
            _mark(hit, np.maximum(z, 0.0), f"jc_{jcname}:{mkey}", body=jcname, is_core=is_core)

    # 4. Virtual foot-marker endpoint triggers
    for fi, fname in enumerate(bundle.foot_marker_names):
        if fname not in VIRTUAL_FOOT_MARKERS and len(bundle.foot_marker_names) > 4:
            continue
        for mkey, arr, floor, z_thr, is_core in (
            ("foot_accel", bundle.foot_accel_m_s2[:, fi], cfg.foot_marker_acc_floor_m_s2, cfg.foot_marker_acc_z, False),
            ("foot_cubic_res", bundle.foot_cubic_res_mm[:, fi], cfg.foot_marker_cubic_floor_mm, cfg.foot_marker_cubic_z, True),
        ):
            med, scale, src = bundle.scale_map.get((mkey, fname), (float("nan"), 0.0, "none"))
            hit, z = _robust_trigger(arr, med, scale, src, floor, z_thr)
            _mark(hit, np.maximum(z, 0.0), f"foot_{fname}:{mkey}", body=body_by_marker.get(fname), is_core=is_core)

    kin_cand_mask = np.array([len(t) > 0 for t in kin_triggers], dtype=bool)
    kin_eval_mask = bundle.time_audit.evaluable_order2.copy()

    # 5. Marker residual spike (>40 mm) & sustained bias (>20 mm for >=250 ms)
    M = len(marker_names)
    if M > 0:
        fin_mk = valid_mask & np.isfinite(residuals_mm)
        mk_eval_mask = fin_mk.any(axis=1)
        safe_res = np.where(fin_mk, residuals_mm, -np.inf)
        frame_max_mk = np.where(mk_eval_mask, np.max(safe_res, axis=1), np.nan)
        argmax_mk = np.argmax(safe_res, axis=1)
        frame_max_mk_name = [marker_names[int(j)] if mk_eval_mask[i] else "" for i, j in enumerate(argmax_mk)]
        mk_spike_per_marker = fin_mk & (residuals_mm > cfg.marker_spike_mm)
        mk_spike_mask = mk_spike_per_marker.any(axis=1)
    else:
        mk_eval_mask = np.zeros(T, dtype=bool)
        frame_max_mk = np.full(T, np.nan, dtype=np.float64)
        frame_max_mk_name = ["" for _ in range(T)]
        mk_spike_per_marker = np.zeros((T, 0), dtype=bool)
        mk_spike_mask = np.zeros(T, dtype=bool)

    # Sustained spatial fit bias per marker
    mk_bias_mask = np.zeros(T, dtype=bool)
    sustained_events: list[tuple[str, int, int]] = []
    if M > 0:
        fin_mk = valid_mask & np.isfinite(residuals_mm)
        for j, mname in enumerate(marker_names):
            gt20 = fin_mk[:, j] & (residuals_mm[:, j] > cfg.marker_bias_mm)
            for s, e in _contiguous_runs(gt20):
                n_f = e - s + 1
                dur_s = n_f * dt_med
                if n_f >= cfg.marker_bias_min_frames or dur_s >= cfg.marker_bias_min_duration_s:
                    mk_bias_mask[s : e + 1] = True
                    sustained_events.append((mname, s, e))

    # Summary time series for plotting / compact frame status
    pelvis_bi = body_idx_map.get("pelvis", 0)
    frame_pelvis_acc = bundle.body_lin_accel_m_s2[:, pelvis_bi] if len(bundle.body_names) else np.full(T, np.nan)
    if joint_score_names:
        j_idxs = [coord_idx_map[n] for n in joint_score_names]
        j_acc_sub = np.abs(bundle.joint_accel_deg_s2[:, j_idxs])
        any_j_fin = np.isfinite(j_acc_sub).any(axis=1)
        frame_max_joint_acc = np.where(any_j_fin, np.nanmax(np.where(np.isfinite(j_acc_sub), j_acc_sub, -np.inf), axis=1), np.nan)
    else:
        frame_max_joint_acc = np.full(T, np.nan)

    # Explicit frame-level statuses (normal / anomalous / not_evaluable)
    kin_status = np.full(T, DiagnosticStatus.NOT_EVALUABLE.value, dtype="<U16")
    kin_status[kin_eval_mask] = DiagnosticStatus.NORMAL.value
    kin_status[kin_cand_mask] = DiagnosticStatus.ANOMALOUS.value

    mk_status = np.full(T, DiagnosticStatus.NOT_EVALUABLE.value, dtype="<U16")
    mk_status[mk_eval_mask] = DiagnosticStatus.NORMAL.value
    mk_status[mk_spike_mask | mk_bias_mask] = DiagnosticStatus.ANOMALOUS.value

    # Build per-frame candidate rows (transient candidates)
    candidate_rows: list[dict[str, Any]] = []
    trans_mask = kin_cand_mask | mk_spike_mask
    for i in np.flatnonzero(trans_mask):
        is_k = bool(kin_cand_mask[i])
        is_m = bool(mk_spike_mask[i])
        dom = "marker_and_kinematic" if (is_k and is_m) else ("kinematic" if is_k else "marker")
        m_hits = [marker_names[j] for j in np.flatnonzero(mk_spike_per_marker[i])] if M > 0 else []
        trigs = list(kin_triggers[i])
        if is_m:
            trigs.extend(f"{m}:marker_residual_gt{int(cfg.marker_spike_mm)}mm" for m in m_hits)
        p_val = float(frame_pelvis_acc[i]) if np.isfinite(frame_pelvis_acc[i]) else None
        j_val = float(frame_max_joint_acc[i]) if np.isfinite(frame_max_joint_acc[i]) else None
        m_val = float(frame_max_mk[i]) if np.isfinite(frame_max_mk[i]) else None
        candidate_rows.append(
            {
                "subject": subject,
                "mode": mode,
                "trial": trial,
                "frame": int(f_idx[i]),
                "time_s": f"{float(ts[i]):.6f}",
                "domain": dom,
                "condition": _cond_at(int(i), cond_kind, labels, speed),
                "pelvis_acc_m_s2": f"{p_val:.4f}" if p_val is not None else "",
                "max_joint_acc_deg_s2": f"{j_val:.2f}" if j_val is not None else "",
                "max_marker_err_mm": f"{m_val:.3f}" if m_val is not None else "",
                "max_marker_name": frame_max_mk_name[i],
                "involved_markers": "|".join(m_hits),
                "involved_bodies": "|".join(sorted(kin_bodies[i])),
                "involved_coordinates": "|".join(sorted(kin_coords[i])),
                "triggering_metrics": "|".join(trigs),
                "in_sustained_bias": bool(mk_bias_mask[i]),
            }
        )

    # Merge transient events (never cross segment boundaries silently; gap <= merge_gap_frames)
    raw_runs = _contiguous_runs(trans_mask)
    merged_runs = _merge_runs(raw_runs, max_gap=cfg.merge_gap_frames)

    events: list[AnomalyEventRecord] = []
    ev_counter = 1
    win_hw = cfg.marker_kin_association_window_frames
    st_hw = cfg.derivative_stencil_half_width

    for s, e in merged_runs:
        has_kin = bool(kin_cand_mask[s : e + 1].any())
        has_mk_spike = bool(mk_spike_mask[s : e + 1].any())
        seg_lo, seg_hi = _segment_bounds(s, bundle.time_audit.segments)

        # Association window around event for time-offset marker <-> FK check
        w_lo = max(0, s - win_hw)
        w_hi = min(T - 1, e + win_hw)
        win_max_mk = float(np.nanmax(frame_max_mk[w_lo : w_hi + 1])) if np.isfinite(frame_max_mk[w_lo : w_hi + 1]).any() else 0.0
        win_mk_pos = w_lo + int(np.nanargmax(np.where(np.isfinite(frame_max_mk[w_lo : w_hi + 1]), frame_max_mk[w_lo : w_hi + 1], -np.inf))) if win_max_mk > 0 else s
        win_mk_name = frame_max_mk_name[win_mk_pos] if win_max_mk > 0 else ""

        # Check marker step in association window
        win_mk_step_max = 0.0
        if bundle.measured_marker_step_mm is not None and bundle.measured_marker_step_mm.shape[1] > 0:
            sub_step = bundle.measured_marker_step_mm[w_lo : w_hi + 1]
            if np.isfinite(sub_step).any():
                win_mk_step_max = float(np.nanmax(sub_step))

        # Gather involved entities & triggers across [s, e]
        inv_bodies: set[str] = set()
        inv_coords: set[str] = set()
        inv_markers: set[str] = set()
        trigs_set: set[str] = set()
        for i in range(s, e + 1):
            inv_bodies.update(kin_bodies[i])
            inv_coords.update(kin_coords[i])
            trigs_set.update(kin_triggers[i])
            if M > 0 and mk_spike_mask[i]:
                for j in np.flatnonzero(mk_spike_per_marker[i]):
                    inv_markers.add(marker_names[j])
                    inv_bodies.add(body_by_marker.get(marker_names[j], ""))
                    trigs_set.add(f"{marker_names[j]}:marker_residual_gt{int(cfg.marker_spike_mm)}mm")
        inv_bodies.discard("")

        # Also include nearby >30 mm marker when kin event has offset marker jump
        if has_kin and win_max_mk >= cfg.marker_jump_assoc_mm and win_mk_name:
            inv_markers.add(win_mk_name)

        # Peak frame & core frame span
        p_sub = frame_pelvis_acc[s : e + 1]
        p_max = float(np.nanmax(p_sub)) if np.isfinite(p_sub).any() else 0.0
        j_sub = frame_max_joint_acc[s : e + 1]
        j_max = float(np.nanmax(j_sub)) if np.isfinite(j_sub).any() else 0.0
        m_sub = frame_max_mk[s : e + 1]
        m_max = float(np.nanmax(m_sub)) if np.isfinite(m_sub).any() else 0.0

        # Peak cubic residuals inside event
        b_cub_sub = bundle.body_cubic_pos_res_mm[s : e + 1]
        b_cub_max = float(np.nanmax(b_cub_sub)) if np.isfinite(b_cub_sub).any() else 0.0
        br_cub_sub = bundle.body_cubic_rot_res_deg[s : e + 1]
        br_cub_max = float(np.nanmax(br_cub_sub)) if np.isfinite(br_cub_sub).any() else 0.0
        jc_cub_sub = bundle.joint_cubic_res_deg[s : e + 1]
        j_cub_max = float(np.nanmax(np.abs(jc_cub_sub))) if np.isfinite(jc_cub_sub).any() else 0.0

        if has_kin:
            peak_pos = s + int(np.argmax(kin_score_max[s : e + 1]))
        else:
            peak_pos = s + int(np.nanargmax(np.where(np.isfinite(m_sub), m_sub, -np.inf)))

        # Core frames: cubic impulse frames or marker spike frames or peak frame
        core_mask = kin_core_mask[s : e + 1] | mk_spike_mask[s : e + 1]
        if core_mask.any():
            c_idx = np.flatnonzero(core_mask)
            core_s, core_e = int(s + c_idx[0]), int(s + c_idx[-1])
        else:
            core_s, core_e = peak_pos, peak_pos

        st_s = max(seg_lo, core_s - st_hw)
        st_e = min(seg_hi, core_e + st_hw)

        # Condition at peak
        cond_peak = _cond_at(peak_pos, cond_kind, labels, speed)
        is_static = cond_kind == "label" and labels is not None and str(labels[peak_pos]) in cfg.static_labels
        is_active_gait = (
            (cond_kind == "label" and labels is not None and str(labels[peak_pos]) in cfg.active_gait_labels)
            or (cond_kind == "speed" and speed is not None and np.isfinite(speed[peak_pos]) and float(speed[peak_pos]) >= cfg.rapid_treadmill_speed_m_s)
        )
        has_pelvis_or_prox = (
            p_max >= cfg.pelvis_lin_acc_floor_m_s2
            or "pelvis" in inv_bodies
            or any(c in PROXIMAL_JOINTS and "hip_rotation" not in c for c in inv_coords)
        )
        distal_only = bool(inv_coords or inv_bodies) and ("pelvis" not in inv_bodies) and (
            all(c in DISTAL_JOINTS or c.startswith("hip_rotation") or c.startswith("knee_angle") for c in inv_coords)
        )

        # Mutually exclusive diagnostic class (NOT training admission label!)
        marker_assoc = has_mk_spike or (win_max_mk > cfg.marker_spike_mm) or (
            has_pelvis_or_prox and (win_max_mk >= cfg.marker_jump_assoc_mm or win_mk_step_max >= cfg.marker_step_assoc_mm)
        )
        if has_kin and marker_assoc:
            d_class = "marker_and_kinematic_joint_anomaly"
            c_short = "mk_kin"
            uncert = "Temporal co-occurrence within ±25 ms links marker error and FK anomaly; causal direction requires raw C3D/video verification."
        elif has_mk_spike and not has_kin:
            d_class = "marker_only_anomaly"
            c_short = "mk_only"
            uncert = "Marker error exceeded 40 mm without triggering FK kinematic anomaly; cannot distinguish soft-tissue artifact, occlusion, or IK robust weighting without raw video."
        elif is_static or p_max >= cfg.pelvis_lin_acc_floor_m_s2 or (b_cub_max >= cfg.body_cubic_pos_floor_mm * 2.0) or (br_cub_max >= cfg.body_cubic_rot_floor_deg * 2.0):
            d_class = "kinematic_only_anomaly"
            c_short = "kin_only"
            uncert = "Kinematic anomaly occurred with window marker residual ≤40 mm (possible pre-IK filter artifact, subtle marker shift, or IK solver instability)."
        elif is_active_gait and distal_only and p_max < cfg.pelvis_lin_acc_floor_m_s2 and win_max_mk < 30.0 and j_cub_max < cfg.joint_cubic_floor_deg * 2.5:
            d_class = "likely_rapid_physiological_motion"
            c_short = "rapid_phys"
            uncert = "Consistent with rapid distal/foot-strike motion during active gait, but unverified without GRF/EMG/video ground truth."
        else:
            d_class = "uncertain"
            c_short = "uncertain"
            uncert = "Borderline distal/turn/moderate-residual event; available kinematics and markers alone cannot separate rapid physiological impact from IK sensitivity."

        peak_vals: dict[str, Any] = {
            "pelvis_acc_m_s2": round(p_max, 3),
            "max_joint_acc_deg_s2": round(j_max, 1),
            "body_cubic_pos_mm": round(b_cub_max, 4),
            "body_cubic_rot_deg": round(br_cub_max, 4),
            "joint_cubic_deg": round(j_cub_max, 4),
            "max_marker_err_mm": round(m_max, 3),
            "window_max_marker_err_mm": round(win_max_mk, 3),
        }
        evidence = {
            "condition_at_peak": cond_peak,
            "has_kinematic_trigger": has_kin,
            "has_marker_spike_gt40mm": has_mk_spike,
            "window_max_marker_name": win_mk_name,
            "window_max_marker_frame": int(f_idx[win_mk_pos]) if win_max_mk > 0 else "",
            "window_marker_frame_offset": int(f_idx[win_mk_pos] - f_idx[peak_pos]) if win_max_mk > 0 else "",
            "window_max_marker_step_mm": round(win_mk_step_max, 3),
            "overlaps_sustained_bias": bool(mk_bias_mask[s : e + 1].any()),
            "is_static_condition": is_static,
            "is_active_gait": is_active_gait,
            "distal_only": distal_only,
        }
        dur_inc = float((e - s + 1) * dt_med)
        dur_span = float(ts[e] - ts[s])
        events.append(
            AnomalyEventRecord(
                event_id=f"{mode}_E{ev_counter:03d}_{c_short}_f{int(f_idx[peak_pos])}",
                subject=subject,
                mode=mode,
                trial=trial,
                start_frame=int(f_idx[s]),
                end_frame=int(f_idx[e]),
                peak_frame=int(f_idx[peak_pos]),
                core_start_frame=int(f_idx[core_s]),
                core_end_frame=int(f_idx[core_e]),
                stencil_affected_start_frame=int(f_idx[st_s]),
                stencil_affected_end_frame=int(f_idx[st_e]),
                start_time=float(ts[s]),
                end_time=float(ts[e]),
                duration=dur_inc,
                duration_span_s=dur_span,
                involved_coordinates=tuple(sorted(inv_coords)),
                involved_bodies=tuple(sorted(inv_bodies)),
                involved_markers=tuple(sorted(inv_markers)),
                triggering_metrics=tuple(sorted(trigs_set)),
                peak_values=peak_vals,
                evidence=evidence,
                diagnostic_class=d_class,
                uncertainty_or_limitations=uncert,
            )
        )
        ev_counter += 1

    # Add separate sustained spatial fit bias events (>20 mm continuously >= 250 ms)
    for mname, s, e in sorted(sustained_events, key=lambda x: (x[1], x[0])):
        j = marker_names.index(mname)
        col = residuals_mm[s : e + 1, j]
        pk_rel = int(np.nanargmax(col))
        peak_pos = s + pk_rel
        dur_inc = float((e - s + 1) * dt_med)
        dur_span = float(ts[e] - ts[s])
        seg_lo, seg_hi = _segment_bounds(s, bundle.time_audit.segments)
        events.append(
            AnomalyEventRecord(
                event_id=f"{mode}_B{ev_counter:03d}_bias_{mname}_f{int(f_idx[s])}",
                subject=subject,
                mode=mode,
                trial=trial,
                start_frame=int(f_idx[s]),
                end_frame=int(f_idx[e]),
                peak_frame=int(f_idx[peak_pos]),
                core_start_frame=int(f_idx[s]),
                core_end_frame=int(f_idx[e]),
                stencil_affected_start_frame=int(f_idx[s]),
                stencil_affected_end_frame=int(f_idx[e]),
                start_time=float(ts[s]),
                end_time=float(ts[e]),
                duration=dur_inc,
                duration_span_s=dur_span,
                involved_coordinates=(),
                involved_bodies=(body_by_marker.get(mname, ""),) if body_by_marker.get(mname) else (),
                involved_markers=(mname,),
                triggering_metrics=(f"{mname}:marker_residual_gt{int(cfg.marker_bias_mm)}mm_sustained",),
                peak_values={
                    "peak_marker_err_mm": round(float(col[pk_rel]), 3),
                    "median_marker_err_mm": round(float(np.nanmedian(col)), 3),
                    "mean_marker_err_mm": round(float(np.nanmean(col)), 3),
                },
                evidence={
                    "condition_at_peak": _cond_at(peak_pos, cond_kind, labels, speed),
                    "samples": int(e - s + 1),
                    "overlaps_kinematic_event": bool(kin_cand_mask[s : e + 1].any()),
                    "kinematic_anomaly_frames_inside": int(kin_cand_mask[s : e + 1].sum()),
                },
                diagnostic_class="sustained_spatial_fit_bias",
                uncertainty_or_limitations=(
                    "Persistent marker-to-model residual >20 mm for ≥250 ms. Often reflects anatomical scaling, "
                    "marker placement offset, or persistent soft-tissue artifact; cannot be resolved without subject calibration check."
                ),
            )
        )
        ev_counter += 1

    # Overlap statistics across domains
    overlap_summary = {
        "n_total_frames": T,
        "n_kinematic_evaluable_frames": int(kin_eval_mask.sum()),
        "n_kinematic_not_evaluable_frames": int((~kin_eval_mask).sum()),
        "n_marker_evaluable_frames": int(mk_eval_mask.sum()),
        "n_kinematic_candidate_frames": int(kin_cand_mask.sum()),
        "n_marker_spike_frames_gt40mm": int(mk_spike_mask.sum()),
        "n_marker_bias_frames_gt20mm_250ms": int(mk_bias_mask.sum()),
        "overlap_kin_and_marker_spike_frames": int((kin_cand_mask & mk_spike_mask).sum()),
        "overlap_kin_and_marker_bias_frames": int((kin_cand_mask & mk_bias_mask).sum()),
        "overlap_marker_spike_and_bias_frames": int((mk_spike_mask & mk_bias_mask).sum()),
        "overlap_kin_only_frames": int((kin_cand_mask & ~mk_spike_mask).sum()),
        "overlap_marker_spike_only_frames": int((mk_spike_mask & ~kin_cand_mask).sum()),
    }

    return DetectionResult(
        subject=subject,
        mode=mode,
        trial=trial,
        kinematic_status=kin_status,
        marker_status=mk_status,
        kinematic_evaluable_mask=kin_eval_mask,
        marker_evaluable_mask=mk_eval_mask,
        joint_score_matrix=joint_score_mat,
        joint_score_names=joint_score_names,
        body_score_matrix=body_score_mat,
        body_score_names=body_score_names,
        frame_pelvis_acc=frame_pelvis_acc,
        frame_max_joint_acc=frame_max_joint_acc,
        frame_max_marker_err=frame_max_mk,
        frame_max_marker_name=frame_max_mk_name,
        frame_kin_candidate_mask=kin_cand_mask,
        frame_marker_spike_mask=mk_spike_mask,
        frame_marker_bias_mask=mk_bias_mask,
        candidate_rows=candidate_rows,
        events=events,
        overlap_summary=overlap_summary,
    )


def summarize_events_by_class(events: list[AnomalyEventRecord]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for cls in DIAGNOSTIC_CLASSES:
        sub = [e for e in events if e.diagnostic_class == cls]
        total_frames = sum(e.end_frame - e.start_frame + 1 for e in sub)
        total_dur_s = sum(e.duration for e in sub)
        out[cls] = {
            "event_count": len(sub),
            "sum_event_frames": int(total_frames),
            "sum_duration_s": round(float(total_dur_s), 4),
            "event_ids": [e.event_id for e in sub],
        }
    return out
