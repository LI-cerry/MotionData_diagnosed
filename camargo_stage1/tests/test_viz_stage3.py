"""Stage 3 unit and integration tests: MotionFrame, PlaybackController, DualCameraRig, and safety."""

import unittest
from pathlib import Path

import numpy as np

from camargo_stage1.viz.config import DEFAULT_GEOMETRY_DIR, WORKSPACE_ROOT
from camargo_stage1.viz.dual_viewer import DualCameraRig, DualViewRenderer
from camargo_stage1.viz.geometry import inspect_and_load_model_geometries
from camargo_stage1.viz.kinematics import KinematicsProvider, MotionFrame
from camargo_stage1.viz.playback import PlaybackController, export_frame_indices
from camargo_stage1.viz.renderer import RenderOptions

MODEL_PATH = WORKSPACE_ROOT / "data/Camargo_Dataset/AB06/osimxml/AB06.osim"
RUN_DIR = WORKSPACE_ROOT / "runs/camargo_stage1/AB06/stair/stair_1_l_01_01"
NPZ_PATH = RUN_DIR / "source_kinematics.npz"


class TestPlaybackController(unittest.TestCase):
    def test_200hz_source_with_60fps_ticks_and_speeds(self):
        t = 10.0 + np.arange(401) * 0.005  # 200 Hz, 2.0 s
        ctrl = PlaybackController(t, speed=1.0, loop=False, playing=True)
        self.assertAlmostEqual(ctrl.source_sample_rate_hz, 200.0, places=6)
        self.assertEqual(ctrl.num_frames, 401)
        # Advance 1 second at 60 FPS
        for _ in range(60):
            ctrl.advance(1.0 / 60.0)
        self.assertAlmostEqual(ctrl.current_timestamp_s, 11.0, delta=0.005)
        self.assertEqual(ctrl.current_frame_index, 200)
        # Pause prevents advancement
        ctrl.pause()
        self.assertEqual(ctrl.advance(0.5), 200)
        # Step prev/next
        self.assertEqual(ctrl.step(1), 201)
        self.assertEqual(ctrl.step(-3), 198)
        # Speed 2.0x over 0.5 s advances 1.0 s -> frame 398
        ctrl.set_speed(2.0)
        ctrl.play()
        ctrl.advance(0.5)
        self.assertEqual(ctrl.current_frame_index, 398)
        # Non-loop stops cleanly at end
        ctrl.advance(0.5)
        self.assertEqual(ctrl.current_frame_index, 400)
        self.assertFalse(ctrl.playing)

    def test_loop_wrap_and_random_seek(self):
        t = np.arange(100) * 0.01  # 100 Hz
        ctrl = PlaybackController(t, speed=1.0, loop=True, playing=True)
        ctrl.seek_frame(95)
        ctrl.advance(0.10)  # wraps past 0.99 s
        self.assertLess(ctrl.current_frame_index, 10)
        ctrl.seek_fraction(0.5)
        self.assertIn(ctrl.current_frame_index, (49, 50))

    def test_export_frame_indices_preserves_peak(self):
        t = np.arange(1000) * 0.005
        e = np.zeros((1000, 3))
        e[417, 1] = 200.0
        idx = export_frame_indices(t, 40.0, e)
        self.assertEqual(len(idx), 200)
        self.assertIn(417, idx)


@unittest.skipUnless(NPZ_PATH.is_file() and DEFAULT_GEOMETRY_DIR.is_dir(), "Stage 1.1 run & geometry required")
class TestStage3MotionAndSync(unittest.TestCase):
    def setUp(self):
        self.provider = KinematicsProvider(NPZ_PATH)

    def test_motion_frame_fields_and_timing_audit(self):
        audit = self.provider.timing_audit()
        self.assertEqual(audit["frames"], 3045)
        self.assertAlmostEqual(audit["sample_rate_hz"], 200.0, places=3)
        self.assertEqual(audit["unmatched_ik_frames"], 0)
        self.assertEqual(audit["invalid_marker_observations"], 0)

        mf = self.provider.get_frame(657)
        self.assertIsInstance(mf, MotionFrame)
        self.assertEqual(mf.frame_index, 657)
        self.assertAlmostEqual(mf.timestamp, 17.075, places=6)
        self.assertEqual(mf.pelvis_position.shape, (3,))
        self.assertEqual(mf.pelvis_rotation.shape, (3, 3))
        self.assertEqual(mf.valid_marker_count, 28)
        self.assertEqual(mf.total_marker_count, 28)
        self.assertEqual(mf.measured_markers.shape, (28, 3))
        self.assertEqual(mf.virtual_markers.shape, (28, 3))
        self.assertEqual(mf.marker_valid_mask.shape, (28,))
        self.assertEqual(mf.marker_residuals.shape, (28,))

        prov = self.provider.verify_provenance(RUN_DIR)
        self.assertTrue(prov["checked"])
        self.assertTrue(prov["valid"])

    def test_dual_camera_rig_sync_and_presets(self):
        rig = DualCameraRig(self.provider.pelvis_trajectory)
        f0 = self.provider.get_frame(0)
        f657 = self.provider.get_frame(657)
        p657_before = f657.pelvis_position.copy()

        # World camera is strictly fixed across frames
        cw0 = rig.world_camera()
        cw1 = rig.world_camera()
        np.testing.assert_array_equal(cw0.view_matrix, cw1.view_matrix)
        np.testing.assert_array_equal(cw0.eye, cw1.eye)

        # Translation-only follow camera shifts target exactly by pelvis displacement
        cf0 = rig.follow_camera(f0)
        cf1 = rig.follow_camera(f657)
        np.testing.assert_allclose(cf1.target - cf0.target, f657.pelvis_position - f0.pelvis_position, atol=1e-12)
        np.testing.assert_allclose(cf1.eye - cf0.eye, f657.pelvis_position - f0.pelvis_position, atol=1e-12)
        # MotionFrame coordinates are never mutated
        np.testing.assert_array_equal(f657.pelvis_position, p657_before)

        for preset in ("front", "back", "left", "right", "three_quarter"):
            rig.set_follow_preset(preset)
            c = rig.follow_camera(f657)
            self.assertEqual(c.view_matrix.shape, (4, 4))
            self.assertTrue(np.all(np.isfinite(c.view_matrix)))
        rig.set_projection("perspective")
        cp = rig.follow_camera(f657)
        self.assertTrue(np.all(np.isfinite(cp.proj_matrix)))
        rig.follow_pelvis_heading = True
        ch = rig.follow_camera(f657)
        self.assertTrue(np.all(np.isfinite(ch.view_matrix)))
        rig.reset()
        self.assertEqual(rig.follow_preset, "three_quarter")

    def test_invalid_marker_is_skipped_not_origin(self):
        geoms = inspect_and_load_model_geometries(MODEL_PATH, DEFAULT_GEOMETRY_DIR)
        mf = self.provider.get_frame(657)
        bad_meas = mf.measured_markers.copy()
        bad_mask = mf.marker_valid_mask.copy()
        bad_res = mf.marker_residuals.copy()
        bad_meas[0] = np.nan
        bad_mask[0] = False
        bad_res[0] = np.nan
        mf_bad = MotionFrame(
            **{
                **{k: getattr(mf, k) for k in mf.__dataclass_fields__},
                "measured_markers": bad_meas,
                "marker_valid_mask": bad_mask,
                "marker_residuals": bad_res,
                "valid_marker_count": int(bad_mask.sum()),
            }
        )
        with DualViewRenderer(geoms, self.provider, options=RenderOptions(show_bones=True, show_markers=True, show_residuals=True)) as dv:
            img = dv.render_frame(mf_bad)
            self.assertEqual(img.size, (1440, 810))
            self.assertGreater(float(np.asarray(img).std()), 5.0)
