"""Stage 4.1 unit and regression tests: treadmill Speed conditions, metrics, FK, and video audit."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from camargo_stage1.audit.independent_fk import cross_validate_trial
from camargo_stage1.audit.quality import audit_video_time_mapping, pooled_and_frame_rmse
from camargo_stage1.metrics import evaluate
from camargo_stage1.source import discover, reconstruct
from camargo_stage1.viz.config import WORKSPACE_ROOT

DATASET = WORKSPACE_ROOT / "data/Camargo_Dataset"
MODEL_PATH = DATASET / "AB06/osimxml/AB06.osim"
STAIR_RUN = WORKSPACE_ROOT / "runs/camargo_stage1/AB06/stair/stair_1_l_01_01"


class TestStage41QualityMetrics(unittest.TestCase):
    def test_pooled_rmse_differs_from_mean_of_frame_rmse(self):
        # Frame 0: 1 valid point with error 10 mm; Frame 1: 4 valid points with error 0 mm
        e = np.array([[10.0, np.nan, np.nan, np.nan], [0.0, 0.0, 0.0, 0.0]])
        res = pooled_and_frame_rmse(e)
        # Pooled RMSE = sqrt(100 / 5) = sqrt(20)
        self.assertAlmostEqual(res["global_pooled_rmse_mm"], np.sqrt(20.0), places=12)
        # Arithmetic mean of frame RMSEs = (10 + 0) / 2 = 5.0
        self.assertAlmostEqual(res["mean_of_frame_rmse_mm"], 5.0, places=12)
        self.assertNotAlmostEqual(res["global_pooled_rmse_mm"], res["mean_of_frame_rmse_mm"])

    @unittest.skipUnless((DATASET / "AB06/10_09_18/treadmill/conditions/treadmill_01_01.mat").is_file(), "Camargo AB06 required")
    def test_treadmill_speed_conditions_reconstruct(self):
        files = discover(DATASET, "AB06", "treadmill", "treadmill_01_01.mat", "AB06.osim")
        with TemporaryDirectory() as tmp:
            data, audit, _ = reconstruct(DATASET, files, Path(tmp))
            self.assertIn("condition_speed", data)
            self.assertNotIn("condition_labels", data)
            self.assertEqual(data["condition_speed"].shape, data["timestamps"].shape)
            self.assertTrue(np.all(np.isfinite(data["condition_speed"])))
            cinfo = audit["tables"]["conditions"]
            self.assertEqual(cinfo["condition_kind"], "speed")
            self.assertEqual(cinfo["matched_to_ik"], len(data["timestamps"]))
            self.assertEqual(cinfo["max_time_difference_s"], 0.0)
            self.assertAlmostEqual(cinfo["sample_rate_hz"], 1000.0, places=3)
            self.assertIn("condition_speed", audit["units"])

    @unittest.skipUnless((STAIR_RUN / "source_kinematics.npz").is_file(), "Stage 1.1 stair baseline required")
    def test_stair_regression_unchanged_after_source_update(self):
        files = discover(DATASET, "AB06", "stair", "stair_1_l_01_01.mat", "AB06.osim")
        with np.load(STAIR_RUN / "source_kinematics.npz", allow_pickle=False) as base_arch:
            base = {k: base_arch[k] for k in base_arch.files}
        with TemporaryDirectory() as tmp:
            fresh, audit, _ = reconstruct(DATASET, files, Path(tmp))
            scores = evaluate(fresh, Path(tmp))
        self.assertIn("condition_labels", fresh)
        self.assertNotIn("condition_speed", fresh)
        self.assertEqual(audit["tables"]["conditions"]["condition_kind"], "label")
        for key in ("body_positions", "body_rotations", "joint_center_positions", "measured_markers", "predicted_markers"):
            np.testing.assert_allclose(fresh[key], base[key], atol=0.0, rtol=0.0)
        np.testing.assert_array_equal(fresh["valid_mask"], base["valid_mask"])
        with (STAIR_RUN / "overall_metrics.csv").open(encoding="utf-8") as f:
            ov = next(csv.DictReader(f))
        self.assertAlmostEqual(scores["overall"]["rms_mm"], float(ov["rms_mm"]), places=12)

    @unittest.skipUnless((STAIR_RUN / "source_kinematics.npz").is_file(), "Stage 1.1 stair baseline required")
    def test_independent_fk_matches_npz(self):
        ik_path = DATASET / "AB06/10_09_18/stair/ik/stair_1_l_01_01.mat"
        res = cross_validate_trial(MODEL_PATH, ik_path, STAIR_RUN / "source_kinematics.npz", [0, 657, 2237, 3044])
        self.assertTrue(res["passed"])
        self.assertLessEqual(res["body_positions_max_abs_diff_m"], 1e-12)
        self.assertLessEqual(res["virtual_markers_max_abs_diff_m"], 1e-12)

    @unittest.skipUnless((STAIR_RUN / "stage3_motion/stair_dual_view_frames.csv").is_file(), "Stage 3 frame map required")
    def test_video_time_mapping_audit_stair(self):
        with np.load(STAIR_RUN / "source_kinematics.npz", allow_pickle=False) as d:
            ts = d["timestamps"]
            e = np.linalg.norm(d["measured_markers"] - d["predicted_markers"], axis=2) * 1000.0
        audit = audit_video_time_mapping(STAIR_RUN / "stage3_motion/stair_dual_view_frames.csv", ts, e, export_fps=40.0)
        self.assertEqual(audit["duplicate_source_frames"], 0)
        self.assertEqual(audit["peak_frame_in_source"], 2237)
        self.assertTrue(audit["peak_frame_in_exported_video"])
        self.assertAlmostEqual(audit["max_local_time_offset_ms"], 10.0, places=3)
