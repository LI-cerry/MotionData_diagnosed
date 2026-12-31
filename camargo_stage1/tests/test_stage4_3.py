"""Stage 4.3 unit, synthetic-signal, and ReferenceMotion semantic regression tests.

Covers all 14 required test scenarios:
1. Constant position & orientation
2. Constant-velocity translation & constant-angular-velocity SO(3) rotation
3. Normal smooth continuous periodic sinusoidal motion
4. Single-frame position impulse (core vs stencil span separated)
5. Single-frame SO(3) rotation impulse
6. Multi-frame burst anomaly (merged into single event)
7. Euler / joint angle wrapping across ±180°
8. Quaternion sign flip (q -> -q)
9. Non-contiguous timestamp gap (no cross-gap differencing, NOT_EVALUABLE boundaries)
10. MAD == 0 & constant coordinate (no NaN/Inf/ZeroDivisionError)
11. Marker anomaly with clean FK (marker_only_anomaly)
12. FK anomaly with small marker residual (kinematic_only_anomaly)
13. Boundary frame status distinction (not_evaluable / normal / anomalous / not_evaluated)
14. Event merging, index consistency & Task 6 ReferenceMotion semantic refinements
"""

import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from camargo_stage1.reference import (
    DiagnosticStatus,
    load_reference_motion,
    load_temporal_quality,
)
from camargo_stage1.temporal import (
    audit_time_axis,
    compare_with_continuity_npz,
    compute_temporal_metrics,
    default_config,
)
from camargo_stage1.temporal.detector import detect_anomalies


def _synth_base(
    n_frames: int = 400,
    dt: float = 0.005,
    timestamps: np.ndarray | None = None,
    frame_indices: np.ndarray | None = None,
) -> dict:
    ts = timestamps if timestamps is not None else np.arange(n_frames, dtype=np.float64) * dt
    T = len(ts)
    return {
        "subject": "SYNTH",
        "mode": "synthetic",
        "trial": "synth.mat",
        "timestamps": ts,
        "frame_indices": frame_indices if frame_indices is not None else np.arange(T, dtype=np.int64),
        "coordinate_names": ("hip_flexion_r", "knee_angle_r", "subtalar_angle_r"),
        "coordinate_types": ("rotational", "rotational", "rotational"),
        "coordinate_values_si": np.zeros((T, 3), dtype=np.float64),
        "body_names": ("pelvis",),
        "body_positions": np.zeros((T, 1, 3), dtype=np.float64),
        "body_rotations": np.broadcast_to(np.eye(3), (T, 1, 3, 3)).copy(),
        "joint_center_names": ("hip_r",),
        "joint_center_positions": np.zeros((T, 1, 3), dtype=np.float64),
        "foot_marker_names": ("R_Heel",),
        "foot_marker_positions": np.zeros((T, 1, 3), dtype=np.float64),
        "marker_names": ("R_PSIS",),
        "marker_bodies": ("pelvis",),
        "marker_valid_mask": np.ones((T, 1), dtype=bool),
        "marker_residuals_mm": np.full((T, 1), 5.0, dtype=np.float64),
        "condition_kind": "label",
        "labels": np.full(T, "walk", dtype="<U16"),
    }


class TestStage43Synthetic(unittest.TestCase):
    def test_01_constant_position_and_orientation(self):
        d = _synth_base(300)
        d["body_positions"][:, 0, :] = [1.2, 0.95, -0.3]
        R0 = Rotation.from_euler("xyz", [15.0, -30.0, 10.0], degrees=True).as_matrix()
        d["body_rotations"][:, 0, :, :] = R0
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertTrue(np.allclose(np.nan_to_num(bundle.body_lin_speed_m_s), 0.0, atol=1e-12))
        self.assertTrue(np.allclose(np.nan_to_num(bundle.body_lin_accel_m_s2), 0.0, atol=1e-12))
        self.assertTrue(np.allclose(np.nan_to_num(bundle.body_cubic_pos_res_mm), 0.0, atol=1e-10))
        self.assertTrue(np.allclose(np.nan_to_num(bundle.body_ang_speed_deg_s), 0.0, atol=1e-12))
        self.assertTrue(np.allclose(np.nan_to_num(bundle.body_ang_accel_deg_s2), 0.0, atol=1e-10))
        self.assertTrue(np.allclose(np.nan_to_num(bundle.body_cubic_rot_res_deg), 0.0, atol=1e-10))
        self.assertEqual(len(det.events), 0)

    def test_02_constant_velocity_and_angular_velocity(self):
        d = _synth_base(300)
        t = d["timestamps"]
        d["body_positions"][:, 0, :] = np.column_stack([1.2 * t, np.full_like(t, 0.95), -0.4 * t])
        omega = np.array([0.0, 0.8, 0.3])  # rad/s
        d["body_rotations"][:, 0, :, :] = Rotation.from_rotvec(np.outer(t, omega)).as_matrix()
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertTrue(np.allclose(bundle.body_lin_accel_m_s2[1:-1, 0], 0.0, atol=1e-10))
        self.assertTrue(np.allclose(bundle.body_cubic_pos_res_mm[2:-2, 0], 0.0, atol=1e-9))
        self.assertTrue(np.allclose(bundle.body_ang_accel_deg_s2[1:-1, 0], 0.0, atol=1e-8))
        self.assertTrue(np.allclose(bundle.body_cubic_rot_res_deg[2:-2, 0], 0.0, atol=1e-9))
        self.assertEqual(len(det.events), 0)

    def test_03_smooth_periodic_sinusoidal_motion_no_false_alarms(self):
        d = _synth_base(1000, dt=0.005)  # 5 s @ 200 Hz
        t = d["timestamps"]
        w = 2.0 * np.pi * 1.0  # 1 Hz gait
        d["body_positions"][:, 0, 0] = 1.2 * t
        d["body_positions"][:, 0, 1] = 0.95 + 0.03 * np.sin(2.0 * w * t)
        d["body_positions"][:, 0, 2] = 0.04 * np.sin(w * t)
        # Smooth SO(3) pelvis sway/rotation
        rv = np.column_stack([0.08 * np.sin(w * t), 0.12 * np.cos(w * t), 0.06 * np.sin(2.0 * w * t)])
        d["body_rotations"][:, 0, :, :] = Rotation.from_rotvec(rv).as_matrix()
        # Realistic gait joint excursions
        d["coordinate_values_si"][:, 0] = np.deg2rad(25.0 * np.sin(w * t))
        d["coordinate_values_si"][:, 1] = np.deg2rad(30.0 + 30.0 * np.sin(w * t))
        d["coordinate_values_si"][:, 2] = np.deg2rad(10.0 * np.sin(w * t))
        d["marker_residuals_mm"][:, 0] = 8.0 + 2.0 * np.sin(w * t)

        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)
        self.assertEqual(len(det.events), 0, f"Unexpected false positives: {[e.event_id for e in det.events]}")

    def test_04_single_frame_position_impulse(self):
        d = _synth_base(400)
        d["body_positions"][:, 0, 0] = 1.0 * d["timestamps"]
        # +15 mm impulse at frame 200
        d["body_positions"][200, 0, 1] += 0.015
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertEqual(len(det.events), 1)
        ev = det.events[0]
        self.assertEqual(ev.peak_frame, 200)
        # 4-pt Lagrange cubic weights [-1/6, 4/6, 4/6, -1/6] symmetrically excite [199..201]
        self.assertTrue(ev.core_start_frame <= 200 <= ev.core_end_frame)
        self.assertLessEqual(ev.stencil_affected_start_frame, 198)
        self.assertGreaterEqual(ev.stencil_affected_end_frame, 202)
        self.assertEqual(ev.diagnostic_class, "kinematic_only_anomaly")

    def test_05_single_frame_so3_rotation_impulse(self):
        d = _synth_base(400)
        d["body_rotations"][200, 0, :, :] = Rotation.from_euler("y", 5.0, degrees=True).as_matrix()
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertEqual(len(det.events), 1)
        ev = det.events[0]
        self.assertEqual(ev.peak_frame, 200)
        self.assertGreater(ev.peak_values["body_cubic_rot_deg"], 4.0)
        self.assertEqual(ev.diagnostic_class, "kinematic_only_anomaly")

    def test_06_multi_frame_burst_merged(self):
        d = _synth_base(400)
        # 6-frame bump (frames 150..155)
        bump = np.array([0.004, 0.010, 0.018, 0.016, 0.009, 0.003])
        d["body_positions"][150:156, 0, 1] += bump
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertEqual(len(det.events), 1)
        ev = det.events[0]
        self.assertLessEqual(ev.start_frame, 150)
        self.assertGreaterEqual(ev.end_frame, 153)
        self.assertTrue(150 <= ev.peak_frame <= 155)
        self.assertAlmostEqual(ev.duration, (ev.end_frame - ev.start_frame + 1) * 0.005, places=9)
        self.assertAlmostEqual(ev.duration_span_s, ev.end_time - ev.start_time, places=9)

    def test_07_euler_angle_wrap_plus_minus_180(self):
        d = _synth_base(400)
        t = d["timestamps"]
        # Continuous rotation crossing ±180° repeatedly
        unwrapped = np.deg2rad(160.0 + 40.0 * t)  # crosses 180° at t=0.5 s
        wrapped = np.arctan2(np.sin(unwrapped), np.cos(unwrapped))
        d["coordinate_values_si"][:, 0] = wrapped
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertTrue(np.allclose(bundle.joint_accel_deg_s2[1:-1, 0], 0.0, atol=1e-8))
        self.assertTrue(np.allclose(bundle.joint_cubic_res_deg[2:-2, 0], 0.0, atol=1e-9))
        self.assertEqual(len(det.events), 0)

    def test_08_quaternion_sign_flip(self):
        d = _synth_base(300)
        t = d["timestamps"]
        R = Rotation.from_rotvec(np.outer(t, [0.0, 0.5, 0.0]))
        xyzw = R.as_quat()
        wxyz = np.concatenate([xyzw[:, 3:4], xyzw[:, 0:3]], axis=-1)
        # Flip sign halfway through sequence
        wxyz[150:] *= -1.0
        d.pop("body_rotations")
        d["body_quaternions_wxyz"] = wxyz[:, None, :]
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertTrue(np.allclose(bundle.body_ang_accel_deg_s2[1:-1, 0], 0.0, atol=1e-9))
        self.assertTrue(np.allclose(bundle.body_cubic_rot_res_deg[2:-2, 0], 0.0, atol=1e-9))
        self.assertEqual(len(det.events), 0)

    def test_09_timestamp_gap_no_cross_gap_diff(self):
        ts1 = np.arange(100, dtype=np.float64) * 0.005
        ts2 = 1.0 + np.arange(100, dtype=np.float64) * 0.005  # 0.5 s gap
        ts = np.concatenate([ts1, ts2])
        d = _synth_base(timestamps=ts)
        # Large position jump strictly across the gap — must NOT trigger!
        d["body_positions"][100:, 0, 0] = 5.0
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertEqual(bundle.time_audit.n_missing_gaps, 1)
        self.assertEqual(len(bundle.time_audit.segments), 2)
        self.assertEqual(bundle.time_audit.segments[0], (0, 100))
        self.assertEqual(bundle.time_audit.segments[1], (100, 200))
        # Boundary frames around gap must be NaN & not_evaluable
        for b_idx in (0, 99, 100, 199):
            self.assertFalse(bundle.time_audit.evaluable_order2[b_idx])
            self.assertTrue(np.isnan(bundle.body_lin_accel_m_s2[b_idx, 0]))
            self.assertEqual(det.kinematic_status[b_idx], DiagnosticStatus.NOT_EVALUABLE.value)
        self.assertEqual(len(det.events), 0)

    def test_10_mad_zero_and_constant_coordinate(self):
        d = _synth_base(300)
        d["coord_constant"] = (True, True, False)
        d["coord_locked"] = (False, True, False)
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertIn("hip_flexion_r", bundle.constant_coordinate_report)
        self.assertFalse(bundle.constant_coordinate_report["hip_flexion_r"]["is_locked_mechanically"])
        self.assertTrue(bundle.constant_coordinate_report["knee_angle_r"]["is_locked_mechanically"])
        # No NaN/Inf in score matrices
        self.assertTrue(np.all(np.isfinite(det.joint_score_matrix)))
        self.assertTrue(np.all(np.isfinite(det.body_score_matrix)))
        self.assertEqual(len(det.events), 0)

    def test_11_marker_only_anomaly(self):
        d = _synth_base(400)
        d["marker_residuals_mm"][200, 0] = 120.0
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertEqual(len(det.events), 1)
        self.assertEqual(det.events[0].diagnostic_class, "marker_only_anomaly")
        self.assertEqual(det.events[0].peak_frame, 200)
        self.assertEqual(det.kinematic_status[200], DiagnosticStatus.NORMAL.value)
        self.assertEqual(det.marker_status[200], DiagnosticStatus.ANOMALOUS.value)

    def test_12_kinematic_only_with_small_marker_residual(self):
        d = _synth_base(400)
        # Smoothly peaking ~25 m/s^2 bump at frame 200 with marker residual only 5 mm
        k = np.arange(-3, 4)
        d["body_positions"][197:204, 0, 1] += 0.0006 * np.exp(-0.5 * (k / 1.2) ** 2)
        d["marker_residuals_mm"][:, 0] = 5.0
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertEqual(len(det.events), 1)
        self.assertEqual(det.events[0].diagnostic_class, "kinematic_only_anomaly")
        self.assertEqual(det.marker_status[200], DiagnosticStatus.NORMAL.value)
        self.assertEqual(det.kinematic_status[200], DiagnosticStatus.ANOMALOUS.value)

    def test_13_boundary_frame_statuses(self):
        d = _synth_base(200)
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)

        self.assertEqual(det.kinematic_status[0], DiagnosticStatus.NOT_EVALUABLE.value)
        self.assertEqual(det.kinematic_status[-1], DiagnosticStatus.NOT_EVALUABLE.value)
        self.assertEqual(det.kinematic_status[100], DiagnosticStatus.NORMAL.value)
        # Distinct from NOT_EVALUATED and UNAVAILABLE
        self.assertNotEqual(DiagnosticStatus.NOT_EVALUABLE.value, DiagnosticStatus.NOT_EVALUATED.value)
        self.assertNotEqual(DiagnosticStatus.NOT_EVALUABLE.value, DiagnosticStatus.NORMAL.value)

    def test_14_event_original_frame_indices_and_reference_semantics(self):
        # Test non-zero starting original frame index preservation
        d = _synth_base(300, frame_indices=np.arange(1000, 1300, dtype=np.int64))
        d["marker_residuals_mm"][50, 0] = 95.0
        d["marker_residuals_mm"][52, 0] = 110.0  # gap=1 -> must merge into one event
        bundle = compute_temporal_metrics(d)
        det = detect_anomalies(bundle, d)
        self.assertEqual(len(det.events), 1)
        ev = det.events[0]
        self.assertEqual(ev.start_frame, 1050)
        self.assertEqual(ev.end_frame, 1052)
        self.assertEqual(ev.peak_frame, 1052)

        # Task 6 ReferenceMotion semantic checks on real AB06 stair trial
        ref = load_reference_motion("AB06", "stair", "stair_1_l_01_01.mat")
        self.assertEqual(ref.metadata.varying_coordinate_count, 18)
        self.assertEqual(ref.metadata.active_dof_count, 18)
        self.assertEqual(ref.metadata.locked_coordinates, ())
        self.assertEqual(len(ref.metadata.constant_coordinates), 5)

        jc_map = {s.name: s for s in ref.metadata.joint_center_specs}
        self.assertTrue(jc_map["ground_pelvis"].is_free_translation)
        self.assertFalse(jc_map["ground_pelvis"].is_coupled_translation)
        self.assertTrue(jc_map["knee_r"].is_coupled_translation)
        self.assertFalse(jc_map["knee_r"].is_free_translation)
        self.assertTrue(jc_map["knee_l"].is_coupled_translation)
        self.assertFalse(jc_map["knee_l"].is_free_translation)
        self.assertFalse(jc_map["hip_r"].is_coupled_translation)
        self.assertFalse(jc_map["hip_r"].is_free_translation)

        # Continuity cross-check matches Stage 1.1 NPZ exactly (< 1e-6)
        bundle_real = compute_temporal_metrics(ref)
        cc = compare_with_continuity_npz(bundle_real, ref)
        self.assertTrue(cc["checked"])
        self.assertTrue(cc["all_below_1e_6"], cc["max_abs_diffs"])

        # Missing temporal dir returns explicit NOT_EVALUATED
        missing_view = load_temporal_quality(ref, temporal_root=Path("/tmp/nonexistent_stage4_3_dir"))
        self.assertEqual(missing_view.status, DiagnosticStatus.NOT_EVALUATED)

        # Real Stage 4.3 temporal view (if generated) loads cleanly without altering Stage 4.1
        real_view = load_temporal_quality(ref)
        if real_view.temporal_dir is not None:
            self.assertEqual(real_view.status, DiagnosticStatus.ANOMALOUS)
            self.assertEqual(real_view.frame_kinematic_status.shape, (3045,))
            self.assertGreater(len(real_view.events), 0)


if __name__ == "__main__":
    unittest.main()
