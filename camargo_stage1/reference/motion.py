"""Read-only thin adapter loading cached Camargo Stage 1.1 + 4.1 data as ReferenceMotion.

No OpenGL, GLFW, MuJoCo, MyoLeg, or Matplotlib imports.
Does not recompute FK, smooth trajectories, or alter coordinates.
Compressed ``.npz`` arrays are loaded into RAM once on ``load_reference_motion()``;
subsequent ``slice_frames()`` and ``slice_time()`` calls return zero-copy NumPy views
over those in-memory arrays (not on-disk memory maps).
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from camargo_stage1.metrics import marker_errors
from .schema import (
    AnomalyEvent,
    ConditionsSection,
    CoordinateSpec,
    DiagnosticStatus,
    JointCenterSpec,
    KinematicsSection,
    MetadataSection,
    ObservationsSection,
    PlaceholderSlot,
    QualitySection,
    ReferenceFrame,
    TemporalQualityView,
    TimeSection,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = WORKSPACE_ROOT / "runs" / "camargo_stage1"
DEFAULT_AUDIT_ROOT = WORKSPACE_ROOT / "runs" / "camargo_stage4_1"
DEFAULT_TEMPORAL_ROOT = WORKSPACE_ROOT / "runs" / "camargo_stage4_3"
SCHEMA_VERSION = "stage4_2.v1"
FOOT_BODY_NAMES = ("talus_r", "calcn_r", "toes_r", "talus_l", "calcn_l", "toes_l")
DIAGNOSTIC_THRESHOLDS_MM = (20.0, 40.0, 100.0)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


class ReferenceMotion:
    """Unified, read-only source human reference motion in OpenSim Ground (m, Y-up)."""

    def __init__(
        self,
        metadata: MetadataSection,
        time: TimeSection,
        kinematics: KinematicsSection,
        observations: ObservationsSection,
        quality: QualitySection,
        conditions: ConditionsSection,
    ):
        self.metadata = metadata
        self.time = time
        self.kinematics = kinematics
        self.observations = observations
        self.quality = quality
        self.conditions = conditions

        self._body_idx = {n: i for i, n in enumerate(kinematics.body_names)}
        self._coord_idx = {n: i for i, n in enumerate(kinematics.coordinate_names)}
        self._joint_idx = {n: i for i, n in enumerate(kinematics.joint_center_names)}
        self._marker_idx = {n: i for i, n in enumerate(observations.marker_names)}

    @property
    def num_frames(self) -> int:
        return int(len(self.time.timestamps))

    @property
    def sample_rate_hz(self) -> float:
        return self.metadata.sample_rate_hz

    @property
    def duration_s(self) -> float:
        if self.num_frames < 2:
            return 0.0
        return float(self.time.timestamps[-1] - self.time.timestamps[0])

    def _resolve_pos(self, index: int, by_original_index: bool) -> int:
        if not by_original_index:
            if not (0 <= index < self.num_frames):
                raise IndexError(f"Frame position {index} out of range [0, {self.num_frames - 1}]")
            return int(index)
        hits = np.flatnonzero(self.time.frame_indices == index)
        if hits.size == 0:
            raise KeyError(f"Original frame index {index} not present in this ReferenceMotion")
        return int(hits[0])

    def get_frame(self, index: int, *, by_original_index: bool = False) -> ReferenceFrame:
        pos = self._resolve_pos(index, by_original_index)
        rmse = float(self.quality.frame_rmse_mm[pos])
        mx = float(self.quality.frame_max_error_mm[pos])
        lbl = str(self.conditions.labels[pos]) if self.conditions.labels is not None else None
        spd = (
            float(self.conditions.speed_m_s[pos])
            if self.conditions.speed_m_s is not None and np.isfinite(self.conditions.speed_m_s[pos])
            else None
        )
        return ReferenceFrame(
            original_frame_index=int(self.time.frame_indices[pos]),
            position_in_sequence=pos,
            timestamp=float(self.time.timestamps[pos]),
            relative_time_s=float(self.time.relative_time_s[pos]),
            coordinate_names=self.kinematics.coordinate_names,
            coordinate_values_si=self.kinematics.coordinate_values_si[pos],
            coordinate_values_raw=self.kinematics.coordinate_values_raw[pos],
            body_names=self.kinematics.body_names,
            body_positions=self.kinematics.body_positions[pos],
            body_rotations=self.kinematics.body_rotations[pos],
            body_quaternions=self.kinematics.body_quaternions[pos],
            pelvis_position=self.kinematics.pelvis_position[pos],
            pelvis_rotation=self.kinematics.pelvis_rotation[pos],
            joint_center_names=self.kinematics.joint_center_names,
            joint_center_positions=self.kinematics.joint_center_positions[pos],
            marker_names=self.observations.marker_names,
            marker_bodies=self.observations.marker_bodies,
            measured_markers_m=self.observations.measured_markers_m[pos],
            virtual_markers_m=self.observations.virtual_markers_m[pos],
            marker_valid_mask=self.quality.marker_valid_mask[pos],
            marker_residuals_mm=self.quality.marker_residuals_mm[pos],
            frame_rmse_mm=rmse if np.isfinite(rmse) else None,
            frame_max_error_mm=mx if np.isfinite(mx) else None,
            kinematic_status=str(self.quality.kinematic_anomaly_flags["frame_status"][pos]),
            condition_kind=self.conditions.condition_kind,
            condition_label=lbl,
            condition_speed_m_s=spd,
        )

    def slice_frames(self, start: int, stop: int) -> "ReferenceMotion":
        """Return a zero-copy NumPy view over in-memory arrays for [start, stop).

        Original 0-based frame indices are preserved. Note: ``load_reference_motion()``
        reads compressed ``.npz`` arrays into RAM once (not on-disk memmap); this slice
        does not duplicate those in-memory arrays.
        """
        s = slice(int(start), int(stop))
        if s.start < 0 or s.stop > self.num_frames or s.start >= s.stop:
            raise ValueError(f"Invalid slice [{start}, {stop}) for length {self.num_frames}")
        orig_lo = int(self.time.frame_indices[s.start])
        orig_hi = int(self.time.frame_indices[s.stop - 1])

        derivs = (
            {k: v[s] for k, v in self.kinematics.diagnostic_derivatives.items()}
            if self.kinematics.diagnostic_derivatives is not None
            else None
        )
        m_flags = {
            k: (v[s] if isinstance(v, np.ndarray) else v)
            for k, v in self.quality.marker_anomaly_flags.items()
        }
        k_flags = {
            k: (v[s] if isinstance(v, np.ndarray) else v)
            for k, v in self.quality.kinematic_anomaly_flags.items()
        }
        events = tuple(
            e for e in self.quality.anomaly_events if e.end_frame >= orig_lo and e.start_frame <= orig_hi
        )
        return ReferenceMotion(
            metadata=self.metadata,
            time=TimeSection(
                frame_indices=self.time.frame_indices[s],
                timestamps=self.time.timestamps[s],
                relative_time_s=self.time.relative_time_s[s],
                sample_rate_hz=self.time.sample_rate_hz,
            ),
            kinematics=KinematicsSection(
                coordinate_names=self.kinematics.coordinate_names,
                coordinate_types=self.kinematics.coordinate_types,
                coordinate_values_si=self.kinematics.coordinate_values_si[s],
                coordinate_values_raw=self.kinematics.coordinate_values_raw[s],
                body_names=self.kinematics.body_names,
                body_parents=self.kinematics.body_parents,
                body_positions=self.kinematics.body_positions[s],
                body_rotations=self.kinematics.body_rotations[s],
                body_quaternions=self.kinematics.body_quaternions[s],
                pelvis_position=self.kinematics.pelvis_position[s],
                pelvis_rotation=self.kinematics.pelvis_rotation[s],
                foot_body_names=self.kinematics.foot_body_names,
                joint_center_names=self.kinematics.joint_center_names,
                joint_center_positions=self.kinematics.joint_center_positions[s],
                joint_parent_positions=self.kinematics.joint_parent_positions[s],
                diagnostic_derivatives=derivs,
                derivatives_metadata=self.kinematics.derivatives_metadata,
            ),
            observations=ObservationsSection(
                marker_names=self.observations.marker_names,
                marker_bodies=self.observations.marker_bodies,
                marker_offsets_m=self.observations.marker_offsets_m,
                measured_markers_m=self.observations.measured_markers_m[s],
                virtual_markers_m=self.observations.virtual_markers_m[s],
                marker_source_indices=self.observations.marker_source_indices[s],
                marker_timestamps=self.observations.marker_timestamps[s],
                extra_unlabeled_markers=self.observations.extra_unlabeled_markers,
            ),
            quality=QualitySection(
                marker_valid_mask=self.quality.marker_valid_mask[s],
                marker_residuals_mm=self.quality.marker_residuals_mm[s],
                frame_rmse_mm=self.quality.frame_rmse_mm[s],
                frame_max_error_mm=self.quality.frame_max_error_mm[s],
                overall_stats=self.quality.overall_stats,
                marker_anomaly_flags=m_flags,
                kinematic_anomaly_flags=k_flags,
                anomaly_events=events,
            ),
            conditions=ConditionsSection(
                condition_kind=self.conditions.condition_kind,
                labels=self.conditions.labels[s] if self.conditions.labels is not None else None,
                speed_m_s=self.conditions.speed_m_s[s] if self.conditions.speed_m_s is not None else None,
                matched_frames=int(s.stop - s.start),
                max_time_diff_s=self.conditions.max_time_diff_s,
                experiment_metadata=self.conditions.experiment_metadata,
                terrain=self.conditions.terrain,
                gait_events=self.conditions.gait_events,
                ground_reaction_forces=self.conditions.ground_reaction_forces,
                foot_contacts=self.conditions.foot_contacts,
            ),
        )

    def slice_time(self, start_s: float, end_s: float, *, relative: bool = False) -> "ReferenceMotion":
        """Slice inclusive [start_s, end_s] using original Header or relative time."""
        axis = self.time.relative_time_s if relative else self.time.timestamps
        lo = int(np.searchsorted(axis, float(start_s), side="left"))
        hi = int(np.searchsorted(axis, float(end_s), side="right"))
        if lo >= hi:
            raise ValueError(f"Empty time slice [{start_s}, {end_s}] (relative={relative})")
        return self.slice_frames(lo, hi)

    def get_body_pose(self, body_name: str) -> tuple[np.ndarray, np.ndarray]:
        i = self._body_idx[body_name]
        return self.kinematics.body_positions[:, i, :], self.kinematics.body_rotations[:, i, :, :]

    def get_body_transforms(self, body_name: str) -> np.ndarray:
        """Return [T, 4, 4] homogeneous transforms T_ground_from_body."""
        pos, rot = self.get_body_pose(body_name)
        T = np.zeros((self.num_frames, 4, 4), dtype=np.float64)
        T[:, :3, :3] = rot
        T[:, :3, 3] = pos
        T[:, 3, 3] = 1.0
        return T

    def get_foot_poses(self) -> dict[str, np.ndarray]:
        """Return original model world transforms [T, 4, 4] for all present foot bodies."""
        return {name: self.get_body_transforms(name) for name in self.kinematics.foot_body_names}

    def get_joint_center(self, joint_name: str) -> np.ndarray:
        return self.kinematics.joint_center_positions[:, self._joint_idx[joint_name], :]

    def get_coordinate(self, name: str, *, raw: bool = False) -> np.ndarray:
        i = self._coord_idx[name]
        arr = self.kinematics.coordinate_values_raw if raw else self.kinematics.coordinate_values_si
        return arr[:, i]

    def get_marker(self, name: str) -> dict:
        i = self._marker_idx[name]
        return {
            "name": name,
            "body": self.observations.marker_bodies[i],
            "offset_m": self.observations.marker_offsets_m[name],
            "measured_m": self.observations.measured_markers_m[:, i, :],
            "virtual_m": self.observations.virtual_markers_m[:, i, :],
            "valid_mask": self.quality.marker_valid_mask[:, i],
            "residual_mm": self.quality.marker_residuals_mm[:, i],
        }

    def get_condition(self, frame_pos: int | None = None) -> dict:
        c = self.conditions
        if frame_pos is None:
            return {
                "kind": c.condition_kind,
                "labels": c.labels,
                "speed_m_s": c.speed_m_s,
                "matched_frames": c.matched_frames,
                "max_time_diff_s": c.max_time_diff_s,
            }
        pos = self._resolve_pos(frame_pos, by_original_index=False)
        return {
            "kind": c.condition_kind,
            "label": str(c.labels[pos]) if c.labels is not None else None,
            "speed_m_s": float(c.speed_m_s[pos]) if c.speed_m_s is not None else None,
        }

    def query_anomalies(
        self,
        *,
        domain: str | None = None,
        marker: str | None = None,
        min_threshold_mm: float | None = None,
        frame_range: tuple[int, int] | None = None,
    ) -> list[AnomalyEvent]:
        out = []
        for ev in self.quality.anomaly_events:
            if domain is not None and ev.domain != domain:
                continue
            if marker is not None and marker not in ev.involved_markers:
                continue
            if min_threshold_mm is not None and (ev.threshold_mm is None or ev.threshold_mm < min_threshold_mm):
                continue
            if frame_range is not None:
                lo, hi = frame_range
                if ev.end_frame < lo or ev.start_frame > hi:
                    continue
            out.append(ev)
        return out

    def validate(self, *, verify_source_hashes: bool = False) -> dict:
        """Check shapes, monotonic time, SO(3) rotations, mask/residual agreement, and source hashes."""
        issues: list[str] = []
        T = self.num_frames
        B = len(self.kinematics.body_names)
        C = len(self.kinematics.coordinate_names)
        M = len(self.observations.marker_names)
        J = len(self.kinematics.joint_center_names)

        if self.time.timestamps.shape != (T,) or (T > 1 and not np.all(np.diff(self.time.timestamps) > 0)):
            issues.append("timestamps not strictly increasing 1D")
        if self.kinematics.coordinate_values_si.shape != (T, C):
            issues.append("coordinate_values_si shape mismatch")
        if self.kinematics.body_positions.shape != (T, B, 3):
            issues.append("body_positions shape mismatch")
        if self.kinematics.body_rotations.shape != (T, B, 3, 3):
            issues.append("body_rotations shape mismatch")
        if self.kinematics.joint_center_positions.shape != (T, J, 3):
            issues.append("joint_center_positions shape mismatch")
        if self.observations.measured_markers_m.shape != (T, M, 3):
            issues.append("measured_markers_m shape mismatch")
        if self.observations.virtual_markers_m.shape != (T, M, 3):
            issues.append("virtual_markers_m shape mismatch")
        if self.quality.marker_valid_mask.shape != (T, M):
            issues.append("marker_valid_mask shape mismatch")

        # SO(3) validation
        R = self.kinematics.body_rotations
        ortho_err = float(np.max(np.abs(R.swapaxes(-1, -2) @ R - np.eye(3))))
        det_err = float(np.max(np.abs(np.linalg.det(R) - 1.0)))
        if max(ortho_err, det_err) > 1e-6:
            issues.append(f"invalid rotation matrix ortho_err={ortho_err:.3e}, det_err={det_err:.3e}")

        # Valid mask vs residual finiteness consistency
        res_fin = np.isfinite(self.quality.marker_residuals_mm)
        if not np.array_equal(res_fin, self.quality.marker_valid_mask):
            issues.append("marker_valid_mask disagrees with finite marker_residuals_mm")

        # Condition consistency
        if self.conditions.condition_kind == "label" and self.conditions.labels is None:
            issues.append("condition_kind='label' but labels is None")
        if self.conditions.condition_kind == "speed" and self.conditions.speed_m_s is None:
            issues.append("condition_kind='speed' but speed_m_s is None")
        if self.conditions.condition_kind == "speed" and self.conditions.labels is not None:
            issues.append("treadmill speed must not be converted to labels")

        hash_check = {"checked": False}
        if verify_source_hashes:
            audit_json_path = self.metadata.run_dir / "source_audit.json"
            if audit_json_path.is_file():
                s_audit = json.loads(audit_json_path.read_text(encoding="utf-8"))
                ds_root = Path(s_audit["dataset_root"])
                mismatches, missing = [], []
                for key, info in s_audit.get("inputs", {}).items():
                    p = ds_root / info["path"]
                    if not p.is_file():
                        missing.append(str(p))
                    elif _sha256(p) != info["sha256"]:
                        mismatches.append(key)
                if missing or mismatches:
                    issues.append(f"source hash failure missing={missing} mismatches={mismatches}")
                hash_check = {
                    "checked": True,
                    "files_verified": len(s_audit.get("inputs", {})),
                    "missing": missing,
                    "mismatches": mismatches,
                    "valid": not missing and not mismatches,
                }
            else:
                issues.append("source_audit.json missing for hash verification")

        return {
            "passed": len(issues) == 0,
            "issues": issues,
            "frames": T,
            "max_orthogonality_error": ortho_err,
            "max_determinant_error": det_err,
            "source_hashes": hash_check,
        }


def _build_anomaly_events_and_kin_status(
    n_frames: int,
    timestamps: np.ndarray,
    marker_names: tuple[str, ...],
    marker_bodies: tuple[str, ...],
    trial_audit: dict | None,
    events_csv: Path | None,
) -> tuple[tuple[AnomalyEvent, ...], np.ndarray, np.ndarray, str]:
    """Build AnomalyEvent tuple and explicit frame-level kinematic diagnostic status array."""
    body_by_marker = dict(zip(marker_names, marker_bodies, strict=True))
    frame_status = np.full(n_frames, DiagnosticStatus.NOT_EVALUATED.value, dtype="<U16")
    evaluated_mask = np.zeros(n_frames, dtype=bool)
    events: list[AnomalyEvent] = []

    if trial_audit is None:
        return tuple(), frame_status, evaluated_mask, "No Stage 4.1 audit found; all frames not_evaluated."

    pk = trial_audit["peak_diagnosis"]
    pf = int(pk["peak_frame"])
    probe_frames = [f for f in range(max(0, pf - 1), min(n_frames, pf + 3))]
    for f in probe_frames:
        evaluated_mask[f] = True
        frame_status[f] = DiagnosticStatus.NORMAL.value

    gt_p99 = pk.get("kinematics_gt_p99_near_peak", [])
    anom_frames: set[int] = set()
    for item in gt_p99:
        for f in item.get("frames_gt_p99", []):
            fi = int(f)
            if 0 <= fi < n_frames:
                anom_frames.add(fi)
                evaluated_mask[fi] = True
                frame_status[fi] = DiagnosticStatus.ANOMALOUS.value

    t40 = pk.get("temporal_intervals", {}).get("40")
    s_frame = int(t40["start_frame"]) if t40 else pf
    e_frame = int(t40["end_frame"]) if t40 else pf
    conc = list(t40["concurrent_markers_at_peak"]) if t40 else []
    inv_markers = tuple([pk["peak_marker"], *conc])
    inv_bodies = tuple(sorted({body_by_marker.get(m, pk["peak_body"]) for m in inv_markers}))
    dt_ms = float(np.median(np.diff(timestamps)) * 1000.0)
    domain = "marker_and_kinematic" if anom_frames else "marker"
    events.append(
        AnomalyEvent(
            event_id=f"{trial_audit['mode']}_peak_{pk['peak_marker']}_{pf}",
            domain=domain,
            rule_id="stage4_1_peak_window_diagnosis",
            threshold_mm=40.0,
            rule_description=(
                "Stage 4.1 peak marker anomaly window (>40 mm temporal span) paired with "
                "unsmoothed kinematic derivative check vs trial-wide P99 on [peak-1, peak+2]."
            ),
            start_frame=s_frame,
            end_frame=e_frame,
            peak_frame=pf,
            start_time_s=float(timestamps[s_frame]),
            end_time_s=float(timestamps[e_frame]),
            peak_time_s=float(pk["peak_time_s"]),
            duration_ms=float((e_frame - s_frame + 1) * dt_ms),
            involved_markers=inv_markers,
            involved_bodies=inv_bodies,
            peak_error_mm=float(pk["peak_error_mm"]),
            scope=str(pk["scope_at_40mm"]),
            pattern=str(pk["pattern_at_40mm"]),
            kinematic_evidence={
                "kinematics_gt_p99_near_peak": gt_p99,
                "anomalous_kinematic_frames": sorted(anom_frames),
                "other_body_max_error_mm": float(pk["other_body_max_error_mm"]),
                "other_body_max_marker": str(pk["other_body_max_marker"]),
                "same_body_marker_errors_mm": pk["same_body_marker_errors_mm"],
                "peak_error_xyz_mm": pk["peak_error_xyz_mm"],
            },
        )
    )

    if events_csv is not None and events_csv.is_file():
        with events_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                thr = float(row["threshold_mm"])
                if thr < 40.0:
                    continue
                sf = int(row["start_frame"])
                ef = int(row["end_frame"])
                rf = int(row["peak_frame"])
                mk = str(row["marker"])
                conc_row = [x for x in row["concurrent_markers"].split("|") if x]
                inv_m = tuple([mk, *conc_row])
                inv_b = tuple(sorted({body_by_marker.get(m, "") for m in inv_m} - {""}))
                events.append(
                    AnomalyEvent(
                        event_id=f"{trial_audit['mode']}_gt{int(thr)}_{mk}_{sf}",
                        domain="marker",
                        rule_id=f"descriptive_threshold_gt_{int(thr)}mm",
                        threshold_mm=thr,
                        rule_description=f"Continuous interval where marker Euclidean error > {thr:g} mm (descriptive only).",
                        start_frame=sf,
                        end_frame=ef,
                        peak_frame=rf,
                        start_time_s=float(row["start_s"]),
                        end_time_s=float(row["end_s"]),
                        peak_time_s=float(row["peak_s"]),
                        duration_ms=float(row["sample_duration_ms"]),
                        involved_markers=inv_m,
                        involved_bodies=inv_b,
                        peak_error_mm=float(row["peak_mm"]),
                        scope="same_segment_multi_marker" if conc_row and len(inv_b) == 1 else ("multi_segment_simultaneous" if conc_row else "isolated_single_marker"),
                        pattern="single_frame_spike" if int(row["samples"]) == 1 else ("short_burst" if int(row["samples"]) <= 10 else "sustained_elevation"),
                        kinematic_evidence={"label_at_peak": row["label_at_peak"]},
                    )
                )

    scope_note = (
        f"Kinematic derivative status evaluated ONLY on Stage 4.1 peak probe frames {probe_frames} "
        f"(total {len(probe_frames)} / {n_frames} frames); remaining frames are explicitly 'not_evaluated'."
    )
    return tuple(events), frame_status, evaluated_mask, scope_note


def load_reference_motion(
    subject: str,
    mode: str,
    trial: str,
    *,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    audit_root: Path = DEFAULT_AUDIT_ROOT,
    load_derivatives: bool = True,
    verify_source_hashes: bool = False,
) -> ReferenceMotion:
    """Load an existing cached Camargo trial into a unified read-only ReferenceMotion."""
    trial_name = trial if trial.endswith(".mat") else f"{trial}.mat"
    trial_stem = Path(trial_name).stem
    run_dir = (Path(runs_root) / subject / mode / trial_stem).resolve(strict=True)
    npz_path = run_dir / "source_kinematics.npz"
    source_audit = json.loads((run_dir / "source_audit.json").read_text(encoding="utf-8"))
    model_audit = json.loads((run_dir / "model_audit.json").read_text(encoding="utf-8"))

    with np.load(npz_path, allow_pickle=False) as arch:
        d = {k: arch[k] for k in arch.files}

    # Optional Stage 4.1 audit linkage
    audit_dir: Path | None = None
    trial_audit: dict | None = None
    events_csv: Path | None = None
    s4_json = Path(audit_root) / subject / "stage4_1_audit.json"
    if s4_json.is_file():
        s4 = json.loads(s4_json.read_text(encoding="utf-8"))
        for entry in s4.get("trials", []):
            if entry.get("mode") == mode and entry.get("trial") == trial_name:
                trial_audit = entry
                audit_dir = Path(audit_root) / subject / mode
                events_csv = audit_dir / "threshold_events.csv"
                break

    ts = d["timestamps"].astype(np.float64)
    n_frames = len(ts)
    dt = np.diff(ts)
    dt_med = float(np.median(dt))
    sample_rate_hz = float(1.0 / np.mean(dt))

    # Build coordinate & joint center specifications from authoritative OpenSim model_audit.json
    coord_specs = []
    const_coords = []
    locked_coords = []
    indep_count = 0
    for cname in d["coordinate_names"].tolist():
        c = model_audit["coordinates"][cname]
        if c["independent"]:
            indep_count += 1
        if c.get("constant"):
            const_coords.append(cname)
        if c.get("locked"):
            locked_coords.append(cname)
        coord_specs.append(
            CoordinateSpec(
                name=cname,
                motion_type=c["type"],
                joint=c["joint"],
                unit_si="rad" if c["type"] == "rotational" else "m",
                unit_raw="deg" if c["type"] == "rotational" else "m",
                independent=bool(c["independent"]),
                locked=bool(c["locked"]),
                prescribed=bool(c["prescribed"]),
                dependent=bool(c["dependent"]),
                constrained=bool(c["constrained"]),
                clamped=bool(c["clamped"]),
                constant_in_trial=bool(c.get("constant", False)),
                range_si=(float(c["range_si"][0]), float(c["range_si"][1])),
                observed_si=(float(c["observed_si"][0]), float(c["observed_si"][1])) if "observed_si" in c else None,
            )
        )

    joint_specs = []
    coords_meta = model_audit["coordinates"]
    for jname in d["joint_center_names"].tolist():
        j = model_audit["joints"][jname]
        st_axes = j.get("spatial_transform", [])
        free_trans = False
        coupled_trans = False
        for ax in st_axes:
            if not ax["axis"].startswith("translation"):
                continue
            ref_coords = ax.get("coordinates") or []
            funcs = ax.get("functions") or []
            if not ref_coords or "Constant" in funcs:
                continue
            ref_types = {coords_meta[rc]["type"] for rc in ref_coords if rc in coords_meta}
            if "translational" in ref_types:
                free_trans = True
            if "rotational" in ref_types:
                coupled_trans = True
        sep = j.get("frame_separation_m")
        joint_specs.append(
            JointCenterSpec(
                name=jname,
                joint_type=j["type"],
                parent_body=j["parent"]["body"],
                child_body=j["child"]["body"],
                source_frame_path=j["child"]["path"],
                source_definition="Child joint frame origin in OpenSim Ground",
                is_coupled_translation=coupled_trans,
                is_free_translation=free_trans,
                frame_separation_range_m=(float(sep[0]), float(sep[1])) if sep else None,
            )
        )

    body_names = tuple(str(x) for x in d["body_names"].tolist())
    pelvis_idx = body_names.index("pelvis")
    present_foot_bodies = tuple(b for b in FOOT_BODY_NAMES if b in body_names)

    # Load optional diagnostic derivatives from Stage 1.1 continuity.npz (read-only)
    derivs: dict[str, np.ndarray] | None = None
    deriv_meta: dict[str, str] = {}
    cont_path = run_dir / "continuity.npz"
    if load_derivatives and cont_path.is_file():
        with np.load(cont_path, allow_pickle=False) as c_arch:
            derivs = {
                k: c_arch[k]
                for k in c_arch.files
                if k not in ("timestamps", "body_names", "coordinate_names", "marker_names", "marker_error_mm")
            }
        deriv_meta = {
            "status": "diagnostic_only_unsmoothed",
            "warning": "Unsmoothed finite differences; NOT validated as RL or MuJoCo qvel/qacc ground truth.",
            "method": "Backward step / midpoint-interval acceleration on actual Header dt, aligned to interval end; NaN at undefined endpoints; SO(3) R_i R_{i-1}^T rotvec for angular rates.",
            "source": str(cont_path),
        }

    marker_names = tuple(str(x) for x in d["marker_names"].tolist())
    marker_bodies = tuple(str(x) for x in d["marker_bodies"].tolist())
    marker_offsets = {
        m: tuple(float(v) for v in model_audit["markers"][m]["offset_m"]) for m in marker_names
    }
    extra_markers = (
        tuple(trial_audit["integrity"]["extra_unlabeled_markers"])
        if trial_audit is not None
        else tuple()
    )

    valid_mask = d["valid_mask"].astype(bool)
    residuals_mm = marker_errors(d["measured_markers"], d["predicted_markers"], valid_mask)
    n_valid_per_frame = valid_mask.sum(axis=1)
    frame_rmse_mm = np.sqrt(np.nansum(residuals_mm ** 2, axis=1) / np.where(n_valid_per_frame > 0, n_valid_per_frame, np.nan))
    frame_max_mm = np.where(n_valid_per_frame > 0, np.nanmax(np.where(valid_mask, residuals_mm, np.nan), axis=1), np.nan)

    overall_stats = dict(trial_audit["overall"]) if trial_audit is not None else {}
    if not overall_stats:
        fin_vals = residuals_mm[np.isfinite(residuals_mm)]
        overall_stats = {
            "n_valid": int(fin_vals.size),
            "n_total": int(residuals_mm.size),
            "rms_mm": float(np.sqrt(np.mean(fin_vals ** 2))) if fin_vals.size else None,
            "max_mm": float(np.max(fin_vals)) if fin_vals.size else None,
        }

    events, kin_status, kin_eval_mask, kin_scope_note = _build_anomaly_events_and_kin_status(
        n_frames, ts, marker_names, marker_bodies, trial_audit, events_csv
    )

    marker_flags = {
        "gt20_mm": valid_mask & (residuals_mm > 20.0),
        "gt40_mm": valid_mask & (residuals_mm > 40.0),
        "gt100_mm": valid_mask & (residuals_mm > 100.0),
        "evaluation_scope": "all_valid_observations",
        "rule_note": (
            "Descriptive diagnostic flags (20/40/100 mm Euclidean residual) computed on valid observations only. "
            "High residual does NOT mean marker is missing, and these thresholds are NOT training admission filters."
        ),
    }
    kin_flags = {
        "frame_status": kin_status,
        "evaluated_frames_mask": kin_eval_mask,
        "evaluation_scope": kin_scope_note,
        "rule_note": (
            "Diagnostic status from Stage 4.1 unsmoothed derivative check vs trial-wide P99. "
            "'not_evaluated' does NOT mean normal, and 'normal' does NOT prove anatomical ground-truth accuracy."
        ),
    }

    # Conditions: strictly preserve original Label vs Speed
    if "condition_labels" in d:
        cond_kind = "label"
        labels = d["condition_labels"]
        speed = None
        c_info = source_audit["tables"].get("conditions", {})
    elif "condition_speed" in d:
        cond_kind = "speed"
        labels = None
        speed = d["condition_speed"].astype(np.float64)
        c_info = source_audit["tables"].get("conditions", {})
    else:
        cond_kind = "unavailable"
        labels = None
        speed = None
        c_info = {}

    exp_meta = {
        k: source_audit["tables"].get("conditions", {}).get(k)
        for k in ("trialStarts", "trialEnds", "stairHeight", "rampIncline", "speed_unit_evidence")
        if k in source_audit["tables"].get("conditions", {})
    }

    session = Path(source_audit["inputs"]["ik"]["path"]).parts[1]
    source_hashes = {k: v["sha256"] for k, v in source_audit.get("inputs", {}).items()}

    metadata = MetadataSection(
        schema_version=SCHEMA_VERSION,
        subject=subject,
        mode=mode,
        trial=trial_name,
        trial_stem=trial_stem,
        session=session,
        model_name=model_audit["model"],
        model_xml_version=str(model_audit.get("xml_version", "")),
        opensim_version=str(model_audit.get("opensim", "")),
        sample_rate_hz=sample_rate_hz,
        dt_median_s=dt_med,
        units=dict(source_audit["units"]),
        world_frame="OpenSim Ground XYZ (right-handed, Y-up, meters; NOT converted to MuJoCo Z-up)",
        gravity_m_s2=tuple(float(v) for v in model_audit["gravity_m_s2"]),
        rotation_convention="R_ground_from_body (3x3 orthonormal, applied to column vectors: p_ground = R @ p_local + p_origin)",
        quaternion_convention="unit wxyz (scalar first), continuous sign across adjacent frames",
        transform_convention="T_ground_from_body [4,4]: p_ground_h = T @ p_body_h",
        joint_center_convention=str(model_audit.get("joint_center_convention", "")),
        coordinate_specs=tuple(coord_specs),
        joint_center_specs=tuple(joint_specs),
        independent_dof_count=indep_count,
        active_dof_count=indep_count - len(const_coords),
        constant_coordinates=tuple(const_coords),
        locked_coordinates=tuple(locked_coords),
        source_hashes=source_hashes,
        run_dir=run_dir,
        audit_dir=audit_dir,
    )

    ref = ReferenceMotion(
        metadata=metadata,
        time=TimeSection(
            frame_indices=np.arange(n_frames, dtype=np.int64),
            timestamps=ts,
            relative_time_s=ts - ts[0],
            sample_rate_hz=sample_rate_hz,
        ),
        kinematics=KinematicsSection(
            coordinate_names=tuple(str(x) for x in d["coordinate_names"].tolist()),
            coordinate_types=tuple(str(x) for x in d["coordinate_types"].tolist()),
            coordinate_values_si=d["coordinate_values"].astype(np.float64),
            coordinate_values_raw=d["coordinate_values_raw"].astype(np.float64),
            body_names=body_names,
            body_parents=tuple(str(x) for x in d["body_parents"].tolist()),
            body_positions=d["body_positions"].astype(np.float64),
            body_rotations=d["body_rotations"].astype(np.float64),
            body_quaternions=d["body_quaternions"].astype(np.float64),
            pelvis_position=d["body_positions"][:, pelvis_idx, :],
            pelvis_rotation=d["body_rotations"][:, pelvis_idx, :, :],
            foot_body_names=present_foot_bodies,
            joint_center_names=tuple(str(x) for x in d["joint_center_names"].tolist()),
            joint_center_positions=d["joint_center_positions"].astype(np.float64),
            joint_parent_positions=d["joint_parent_positions"].astype(np.float64),
            diagnostic_derivatives=derivs,
            derivatives_metadata=deriv_meta,
        ),
        observations=ObservationsSection(
            marker_names=marker_names,
            marker_bodies=marker_bodies,
            marker_offsets_m=marker_offsets,
            measured_markers_m=d["measured_markers"].astype(np.float64),
            virtual_markers_m=d["predicted_markers"].astype(np.float64),
            marker_source_indices=d["marker_source_indices"].astype(np.int64),
            marker_timestamps=d["marker_timestamps"].astype(np.float64),
            extra_unlabeled_markers=extra_markers,
        ),
        quality=QualitySection(
            marker_valid_mask=valid_mask,
            marker_residuals_mm=residuals_mm,
            frame_rmse_mm=frame_rmse_mm,
            frame_max_error_mm=frame_max_mm,
            overall_stats=overall_stats,
            marker_anomaly_flags=marker_flags,
            kinematic_anomaly_flags=kin_flags,
            anomaly_events=events,
        ),
        conditions=ConditionsSection(
            condition_kind=cond_kind,
            labels=labels,
            speed_m_s=speed,
            matched_frames=int(c_info.get("matched_to_ik", 0)),
            max_time_diff_s=c_info.get("max_time_difference_s"),
            experiment_metadata=exp_meta,
            terrain=PlaceholderSlot(
                DiagnosticStatus.UNAVAILABLE,
                note="Measured 3D terrain geometry not included in Camargo source data.",
            ),
            gait_events=PlaceholderSlot(
                DiagnosticStatus.NOT_EVALUATED,
                note="Raw gcLeft/gcRight MAT tables exist in dataset but are not yet integrated into ReferenceMotion.",
            ),
            ground_reaction_forces=PlaceholderSlot(
                DiagnosticStatus.NOT_EVALUATED,
                note="Force-plate GRF tables exist in dataset but have not been audited/loaded in Stage 4.2.",
            ),
            foot_contacts=PlaceholderSlot(
                DiagnosticStatus.UNAVAILABLE,
                note="Foot-ground contact states are not inferred from kinematics in Stage 4.2.",
            ),
        ),
    )
    if verify_source_hashes:
        check = ref.validate(verify_source_hashes=True)
        if not check["passed"]:
            raise ValueError(f"ReferenceMotion validation failed for {subject}/{mode}/{trial_name}: {check['issues']}")
    return ref


def to_motion_frame(ref: ReferenceMotion, pos: int):
    """Optional thin adapter converting a ReferenceMotion frame into viz.MotionFrame (lazy import)."""
    from camargo_stage1.viz.kinematics import MotionFrame, classify_marker_side

    rf = ref.get_frame(pos)
    body_transforms = {}
    for k, bname in enumerate(rf.body_names):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rf.body_rotations[k]
        T[:3, 3] = rf.body_positions[k]
        body_transforms[bname] = T
    joint_centers = {name: rf.joint_center_positions[k] for k, name in enumerate(rf.joint_center_names)}
    valid = rf.marker_valid_mask
    res = rf.marker_residuals_mm
    fin = valid & np.isfinite(res)
    if np.any(fin):
        max_idx = int(np.argmax(np.where(fin, res, -np.inf)))
        max_marker = rf.marker_names[max_idx]
    else:
        max_marker = None
    return MotionFrame(
        frame_index=rf.original_frame_index,
        timestamp=rf.timestamp,
        joint_coordinates=rf.coordinate_values_si,
        coordinate_names=rf.coordinate_names,
        body_transforms=body_transforms,
        joint_centers=joint_centers,
        pelvis_position=rf.pelvis_position,
        pelvis_rotation=rf.pelvis_rotation,
        measured_markers=rf.measured_markers_m,
        virtual_markers=rf.virtual_markers_m,
        marker_valid_mask=valid,
        marker_residuals=res,
        marker_names=rf.marker_names,
        marker_sides=tuple(classify_marker_side(n) for n in rf.marker_names),
        valid_marker_count=int(fin.sum()),
        total_marker_count=len(rf.marker_names),
        frame_rmse_mm=rf.frame_rmse_mm,
        frame_max_error_mm=rf.frame_max_error_mm,
        frame_max_marker=max_marker,
        condition_label=rf.condition_label or "",
        condition_speed_m_s=rf.condition_speed_m_s,
    )


def load_temporal_quality(
    ref_or_mode: "ReferenceMotion | str",
    *,
    subject: str = "AB06",
    temporal_root: Path = DEFAULT_TEMPORAL_ROOT,
) -> TemporalQualityView:
    """Load read-only Stage 4.3 temporal quality results linked to a ReferenceMotion or mode.

    Never modifies Stage 4.1 or Stage 4.2 artifacts. Returns ``DiagnosticStatus.NOT_EVALUATED``
    explicitly if Stage 4.3 outputs have not been generated yet.
    """
    if isinstance(ref_or_mode, ReferenceMotion):
        mode = ref_or_mode.metadata.mode
        subject = ref_or_mode.metadata.subject
        trial_name: str | None = ref_or_mode.metadata.trial
    else:
        mode = str(ref_or_mode)
        trial_name = None

    tdir = Path(temporal_root) / subject
    summary_path = tdir / "stage4_3_summary.json"
    if not summary_path.is_file():
        return TemporalQualityView(
            status=DiagnosticStatus.NOT_EVALUATED,
            subject=subject,
            mode=mode,
            trial=trial_name,
            temporal_dir=None,
            summary=None,
            events=(),
            frame_kinematic_status=None,
            frame_marker_status=None,
            frame_pelvis_acc_m_s2=None,
            frame_max_joint_acc_deg_s2=None,
            frame_max_marker_err_mm=None,
            diagnostic_config_version=None,
            note=f"Stage 4.3 summary not found at {summary_path}; status is explicitly not_evaluated.",
        )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cfg_ver = summary.get("diagnostic_config_version")
    trial_summary = None
    for entry in summary.get("trials", []):
        if entry.get("mode") == mode and (trial_name is None or entry.get("trial") == trial_name):
            trial_summary = entry
            trial_name = entry.get("trial")
            break
    if trial_summary is None:
        return TemporalQualityView(
            status=DiagnosticStatus.NOT_EVALUATED,
            subject=subject,
            mode=mode,
            trial=trial_name,
            temporal_dir=tdir,
            summary=summary,
            events=(),
            frame_kinematic_status=None,
            frame_marker_status=None,
            frame_pelvis_acc_m_s2=None,
            frame_max_joint_acc_deg_s2=None,
            frame_max_marker_err_mm=None,
            diagnostic_config_version=cfg_ver,
            note=f"Trial {mode}/{trial_name} not present in Stage 4.3 summary; status is not_evaluated.",
        )

    events_list: list[dict] = []
    ev_csv = tdir / "anomaly_events.csv"
    if ev_csv.is_file():
        with ev_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("mode") == mode and (trial_name is None or row.get("trial") == trial_name):
                    events_list.append(dict(row))

    fs_path = tdir / "frame_status" / f"{mode}_frame_status.npz"
    fk_stat = fm_stat = p_acc = mj_acc = mm_err = None
    if fs_path.is_file():
        with np.load(fs_path, allow_pickle=False) as arch:
            fk_stat = arch["kinematic_status"]
            fm_stat = arch["marker_status"]
            p_acc = arch["pelvis_acc_m_s2"]
            mj_acc = arch["max_joint_acc_deg_s2"]
            mm_err = arch["max_marker_err_mm"]

    overall_status = (
        DiagnosticStatus.ANOMALOUS
        if any(e.get("diagnostic_class") != "likely_rapid_physiological_motion" for e in events_list)
        else DiagnosticStatus.NORMAL
    )
    return TemporalQualityView(
        status=overall_status,
        subject=subject,
        mode=mode,
        trial=trial_name,
        temporal_dir=tdir,
        summary=trial_summary,
        events=tuple(events_list),
        frame_kinematic_status=fk_stat,
        frame_marker_status=fm_stat,
        frame_pelvis_acc_m_s2=p_acc,
        frame_max_joint_acc_deg_s2=mj_acc,
        frame_max_marker_err_mm=mm_err,
        diagnostic_config_version=cfg_ver,
        note="Read-only view of Stage 4.3 full-sequence temporal quality assessment.",
    )
