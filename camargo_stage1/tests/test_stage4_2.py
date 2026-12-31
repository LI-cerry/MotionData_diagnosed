"""Stage 4.2 unit and regression tests for unified ReferenceMotion interface."""

import subprocess
import sys
import unittest

import numpy as np

from camargo_stage1.reference import DiagnosticStatus, load_reference_motion, to_motion_frame
from camargo_stage1.viz.config import WORKSPACE_ROOT

TRIALS = (
    ("stair", "stair_1_l_01_01.mat", 3045),
    ("levelground", "levelground_ccw_normal_01_01.mat", 3954),
    ("ramp", "ramp_1_l_01_01.mat", 3226),
    ("treadmill", "treadmill_01_01.mat", 28612),
)


class TestReferenceMotion(unittest.TestCase):
    def test_decoupled_from_rendering_and_sim(self):
        code = (
            "import sys; import camargo_stage1.reference; "
            "bad = [m for m in ('OpenGL', 'glfw', 'mujoco', 'myo_sim', 'matplotlib') if m in sys.modules]; "
            "assert not bad, bad"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_load_all_four_trials_38837_frames(self):
        total = 0
        for mode, trial, expected_n in TRIALS:
            ref = load_reference_motion("AB06", mode, trial, verify_source_hashes=True)
            self.assertEqual(ref.num_frames, expected_n)
            val = ref.validate(verify_source_hashes=True)
            self.assertTrue(val["passed"], val["issues"])
            self.assertEqual(ref.metadata.independent_dof_count, 23)
            self.assertEqual(ref.metadata.active_dof_count, 18)
            self.assertEqual(ref.conditions.terrain.status, DiagnosticStatus.UNAVAILABLE)
            self.assertEqual(ref.conditions.foot_contacts.status, DiagnosticStatus.UNAVAILABLE)
            self.assertEqual(ref.conditions.gait_events.status, DiagnosticStatus.NOT_EVALUATED)
            self.assertEqual(ref.conditions.ground_reaction_forces.status, DiagnosticStatus.NOT_EVALUATED)
            if mode == "treadmill":
                self.assertEqual(ref.conditions.condition_kind, "speed")
                self.assertIsNone(ref.conditions.labels)
                self.assertIsNotNone(ref.conditions.speed_m_s)
            else:
                self.assertEqual(ref.conditions.condition_kind, "label")
                self.assertIsNotNone(ref.conditions.labels)
                self.assertIsNone(ref.conditions.speed_m_s)
            total += ref.num_frames
        self.assertEqual(total, 38837)

    def test_status_semantics_and_known_anomalies(self):
        stair = load_reference_motion("AB06", "stair", "stair_1_l_01_01.mat")
        # High error R_PSIS #2237 is VALID (not missing) AND flagged >100 mm
        m_idx = stair.observations.marker_names.index("R_PSIS")
        self.assertTrue(stair.quality.marker_valid_mask[2237, m_idx])
        self.assertTrue(stair.quality.marker_anomaly_flags["gt100_mm"][2237, m_idx])
        self.assertAlmostEqual(stair.quality.marker_residuals_mm[2237, m_idx], 167.74826104929593, places=6)
        # Stair #2237 probe evaluated as normal kinematically; distant frames are not_evaluated
        ks = stair.quality.kinematic_anomaly_flags["frame_status"]
        self.assertEqual(ks[2237], DiagnosticStatus.NORMAL.value)
        self.assertEqual(ks[0], DiagnosticStatus.NOT_EVALUATED.value)

        lg = load_reference_motion("AB06", "levelground", "levelground_ccw_normal_01_01.mat")
        self.assertEqual(lg.quality.kinematic_anomaly_flags["frame_status"][431], DiagnosticStatus.ANOMALOUS.value)
        lg_ev = [e for e in lg.query_anomalies(domain="marker_and_kinematic", frame_range=(431, 431))]
        self.assertEqual(len(lg_ev), 1)
        self.assertIn("L_PSIS", lg_ev[0].involved_markers)
        self.assertIn("R_PSIS", lg_ev[0].involved_markers)
        self.assertEqual(lg_ev[0].end_frame - lg_ev[0].start_frame + 1, 4)

        tm = load_reference_motion("AB06", "treadmill", "treadmill_01_01.mat")
        tm_ev = [e for e in tm.query_anomalies(domain="marker_and_kinematic", frame_range=(21478, 21478))]
        self.assertEqual(len(tm_ev), 1)
        self.assertIn("R_PSIS", tm_ev[0].involved_markers)
        self.assertIn("L_PSIS", tm_ev[0].involved_markers)
        self.assertEqual(tm.quality.kinematic_anomaly_flags["frame_status"][21479], DiagnosticStatus.ANOMALOUS.value)

        rp = load_reference_motion("AB06", "ramp", "ramp_1_l_01_01.mat")
        rp_ev = [e for e in rp.query_anomalies(marker="L_Toe_Lat", frame_range=(201, 201)) if e.rule_id == "stage4_1_peak_window_diagnosis"]
        self.assertEqual(len(rp_ev), 1)
        self.assertEqual(rp_ev[0].pattern, "single_frame_spike")

    def test_queries_slicing_and_motion_frame_bridge(self):
        ref = load_reference_motion("AB06", "stair", "stair_1_l_01_01.mat")
        pos, rot = ref.get_body_pose("femur_r")
        T = ref.get_body_transforms("femur_r")
        np.testing.assert_array_equal(T[:, :3, 3], pos)
        np.testing.assert_array_equal(T[:, :3, :3], rot)
        self.assertEqual(set(ref.get_foot_poses().keys()), {"talus_r", "calcn_r", "toes_r", "talus_l", "calcn_l", "toes_l"})
        self.assertEqual(ref.get_coordinate("knee_angle_r").shape, (3045,))
        np.testing.assert_allclose(np.rad2deg(ref.get_coordinate("knee_angle_r")), ref.get_coordinate("knee_angle_r", raw=True), atol=1e-12)
        mk = ref.get_marker("R_PSIS")
        self.assertEqual(mk["body"], "pelvis")
        self.assertEqual(mk["residual_mm"].shape, (3045,))

        sub = ref.slice_frames(2230, 2245)
        self.assertEqual(sub.num_frames, 15)
        rf = sub.get_frame(2237, by_original_index=True)
        self.assertEqual(rf.original_frame_index, 2237)
        self.assertEqual(rf.position_in_sequence, 7)

        sub_t = ref.slice_time(1.0, 2.0, relative=True)
        self.assertGreaterEqual(sub_t.time.relative_time_s[0], 1.0)
        self.assertLessEqual(sub_t.time.relative_time_s[-1], 2.0)

        mf = to_motion_frame(ref, 657)
        self.assertEqual(mf.frame_index, 657)
        np.testing.assert_array_equal(mf.pelvis_position, ref.kinematics.pelvis_position[657])
