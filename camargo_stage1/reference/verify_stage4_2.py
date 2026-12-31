"""Stage 4.2 verification script across all 4 fixed AB06 trials (38,837 frames)."""

import json
from pathlib import Path

import numpy as np

from camargo_stage1.metrics import marker_errors
from .motion import WORKSPACE_ROOT, load_reference_motion, to_motion_frame
from .schema import DiagnosticStatus

TRIALS = (
    ("stair", "stair_1_l_01_01.mat"),
    ("levelground", "levelground_ccw_normal_01_01.mat"),
    ("ramp", "ramp_1_l_01_01.mat"),
    ("treadmill", "treadmill_01_01.mat"),
)

EXPECTED_PEAKS = {
    "stair": (2237, "R_PSIS", 1),
    "ramp": (201, "L_Toe_Lat", 1),
    "levelground": (431, "L_PSIS", 4),
    "treadmill": (21478, "R_PSIS", 1),
}


def main() -> None:
    out_dir = WORKSPACE_ROOT / "runs" / "camargo_stage4_2" / "AB06"
    out_dir.mkdir(parents=True, exist_ok=True)

    total_frames = 0
    results = {}
    all_passed = True

    for mode, trial in TRIALS:
        ref = load_reference_motion("AB06", mode, trial, verify_source_hashes=True)
        val = ref.validate(verify_source_hashes=True)
        total_frames += ref.num_frames

        # Cross-check exact equality against Stage 1.1 source_kinematics.npz
        with np.load(ref.metadata.run_dir / "source_kinematics.npz", allow_pickle=False) as base:
            errs_base = marker_errors(base["measured_markers"], base["predicted_markers"], base["valid_mask"])
            pelvis_idx = base["body_names"].tolist().index("pelvis")
            diffs = {
                "timestamps_s": float(np.max(np.abs(ref.time.timestamps - base["timestamps"]))),
                "coordinate_values_si": float(np.max(np.abs(ref.kinematics.coordinate_values_si - base["coordinate_values"]))),
                "coordinate_values_raw": float(np.max(np.abs(ref.kinematics.coordinate_values_raw - base["coordinate_values_raw"]))),
                "body_positions_m": float(np.max(np.abs(ref.kinematics.body_positions - base["body_positions"]))),
                "body_rotations": float(np.max(np.abs(ref.kinematics.body_rotations - base["body_rotations"]))),
                "pelvis_position_m": float(np.max(np.abs(ref.kinematics.pelvis_position - base["body_positions"][:, pelvis_idx]))),
                "pelvis_rotation": float(np.max(np.abs(ref.kinematics.pelvis_rotation - base["body_rotations"][:, pelvis_idx]))),
                "joint_centers_m": float(np.max(np.abs(ref.kinematics.joint_center_positions - base["joint_center_positions"]))),
                "measured_markers_m": float(np.max(np.abs(ref.observations.measured_markers_m - base["measured_markers"]))),
                "virtual_markers_m": float(np.max(np.abs(ref.observations.virtual_markers_m - base["predicted_markers"]))),
                "marker_valid_mask_exact": bool(np.array_equal(ref.quality.marker_valid_mask, base["valid_mask"])),
                "marker_residuals_mm": float(np.nanmax(np.abs(ref.quality.marker_residuals_mm - errs_base))),
            }
            if mode == "treadmill":
                diffs["condition_speed_m_s"] = float(np.max(np.abs(ref.conditions.speed_m_s - base["condition_speed"])))
                diffs["condition_labels_none"] = ref.conditions.labels is None
            else:
                diffs["condition_labels_exact"] = bool(np.array_equal(ref.conditions.labels, base["condition_labels"]))

        # Verify known peak anomaly event preserved with exact metadata
        pk_frame, pk_marker, pk_span40 = EXPECTED_PEAKS[mode]
        pk_events = ref.query_anomalies(marker=pk_marker, frame_range=(pk_frame, pk_frame))
        diag_ev = [e for e in pk_events if e.rule_id == "stage4_1_peak_window_diagnosis"]
        assert len(diag_ev) == 1, f"Missing peak diagnosis event for {mode}"
        ev = diag_ev[0]
        span = ev.end_frame - ev.start_frame + 1
        assert ev.peak_frame == pk_frame and span == pk_span40

        # Verify kinematic status counts distinguish anomalous / normal / not_evaluated
        ks = ref.quality.kinematic_anomaly_flags["frame_status"]
        status_counts = {
            st.value: int((ks == st.value).sum())
            for st in (DiagnosticStatus.ANOMALOUS, DiagnosticStatus.NORMAL, DiagnosticStatus.NOT_EVALUATED)
        }

        # Smoke-test time slicing, name indexing, and optional MotionFrame bridge
        mid_t = 0.5 * (ref.time.timestamps[0] + ref.time.timestamps[-1])
        sub = ref.slice_time(mid_t, mid_t + 0.5)
        mf = to_motion_frame(ref, pk_frame)
        foot_poses = ref.get_foot_poses()

        max_num_diff = max(v for v in diffs.values() if isinstance(v, float))
        ok = val["passed"] and max_num_diff == 0.0
        all_passed = all_passed and ok
        results[mode] = {
            "trial": trial,
            "frames": ref.num_frames,
            "sample_rate_hz": ref.sample_rate_hz,
            "independent_dofs": ref.metadata.independent_dof_count,
            "active_dofs": ref.metadata.active_dof_count,
            "constant_coordinates": list(ref.metadata.constant_coordinates),
            "coupled_translation_joints": [j.name for j in ref.metadata.joint_center_specs if j.is_coupled_translation],
            "foot_bodies": list(foot_poses.keys()),
            "condition_kind": ref.conditions.condition_kind,
            "placeholders": {
                "terrain": ref.conditions.terrain.status.value,
                "gait_events": ref.conditions.gait_events.status.value,
                "ground_reaction_forces": ref.conditions.ground_reaction_forces.status.value,
                "foot_contacts": ref.conditions.foot_contacts.status.value,
            },
            "validation": val,
            "diffs_vs_stage1": diffs,
            "kinematic_status_counts": status_counts,
            "peak_event": {
                "event_id": ev.event_id,
                "domain": ev.domain,
                "start_frame": ev.start_frame,
                "end_frame": ev.end_frame,
                "peak_frame": ev.peak_frame,
                "duration_ms": ev.duration_ms,
                "involved_markers": list(ev.involved_markers),
                "scope": ev.scope,
                "pattern": ev.pattern,
                "peak_error_mm": ev.peak_error_mm,
            },
            "slice_time_smoke_frames": sub.num_frames,
            "motion_frame_bridge_ok": mf.frame_index == pk_frame,
            "passed": bool(ok),
        }
        print(
            f"  {mode:11s} | frames={ref.num_frames:5d} | max_diff={max_num_diff:.1e} | "
            f"kin_status={status_counts} | peak={ev.event_id} ({ev.domain}) | pass={ok}"
        )

    out_json = out_dir / "stage4_2_verification.json"
    out_json.write_text(
        json.dumps(
            {"passed": all_passed, "total_frames": total_frames, "trials": results},
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nDONE Stage 4.2 | passed={all_passed} | total_frames={total_frames} | saved={out_json}")


if __name__ == "__main__":
    main()
