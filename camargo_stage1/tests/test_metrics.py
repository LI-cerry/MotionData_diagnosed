"""Regression tests for unregistered world-space errors and physical differences."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from camargo_stage1.metrics import continuity, evaluate, marker_errors, rotation_steps


def _example():
    ts = np.array([1.0, 1.01, 1.03, 1.04])
    # Cross the signed 180-degree boundary at a constant 100 deg/s.
    angle = np.deg2rad([179.0, 180.0, -178.0, -177.0])
    rotations = Rotation.from_euler("z", angle[:, None]).as_matrix()
    bodies = np.array(["pelvis", "femur_l", "tibia_r", "toes_l"])
    measured = np.zeros((len(ts), 3, 3))
    measured[:, :, 1] = [
        [0.005, 0.003, 0.0],
        [0.010, 0.004, 0.0],
        [0.002, 0.999, 0.020],
        [np.nan, np.nan, np.nan],
    ]
    predicted = np.zeros_like(measured)
    predicted[0, 1, 0] = 0.004
    valid = np.isfinite(measured).all(axis=2)
    valid[2, 1] = False
    return {
        "timestamps": ts,
        "body_names": bodies,
        "body_positions": np.zeros((len(ts), len(bodies), 3)),
        "body_rotations": np.repeat(rotations[:, None], len(bodies), axis=1),
        "marker_names": np.array(["center", "left", "right"]),
        "marker_bodies": bodies[:3],
        "measured_markers": measured,
        "predicted_markers": predicted,
        "valid_mask": valid,
        "coordinate_types": np.array(["rotational", "translational"]),
        "coordinate_names": np.array(["hip_flexion_l", "pelvis_tx"]),
        "coordinate_values": np.column_stack([angle, ts]),
    }


class TestMetrics(unittest.TestCase):
    def test_native_error_and_missing_samples(self):
        data = _example()
        data["predicted_markers"][0, 0, :] = np.nan
        result = marker_errors(data["measured_markers"], data["predicted_markers"], data["valid_mask"])
        np.testing.assert_allclose(result, [[np.nan, 5, 0], [10, 4, 0], [2, np.nan, 20], [np.nan] * 3])

    def test_pooled_statistics_and_saved_alignment(self):
        data = _example()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = evaluate(data, folder)
            json.dumps(report, allow_nan=False)
            totals = report["overall"]
            self.assertEqual(totals["n_total"], 12)
            self.assertEqual(totals["n_valid"], 8)
            self.assertAlmostEqual(totals["valid_ratio"], 8 / 12)
            values = np.array([5, 5, 0, 10, 4, 0, 2, 20])
            self.assertAlmostEqual(totals["rms_mm"], np.sqrt((values**2).mean()))
            self.assertAlmostEqual(totals["median_mm"], np.median(values))
            for p in (95, 99):
                self.assertAlmostEqual(totals[f"p{p}_mm"], np.percentile(values, p))
            self.assertEqual(totals["max_marker"], "right")
            self.assertEqual(totals["max_frame"], 2)
            self.assertAlmostEqual(totals["max_time_s"], 1.03)
            self.assertIsNone(report["segments"]["toes_l"]["rms_mm"])
            self.assertEqual(report["sides"]["left"]["n_valid"], 2)
            self.assertEqual(report["sides"]["right"]["n_valid"], 3)
            self.assertEqual(report["segments"]["femur_l"], report["markers"]["left"])
            with (folder / "frame_metrics.csv").open() as stream:
                frames = list(csv.DictReader(stream))
            self.assertEqual(frames[2]["max_frame"], "2")
            self.assertEqual(frames[3]["max_marker"], "")
            self.assertEqual(frames[3]["n_valid"], "0")
            with np.load(folder / "continuity.npz") as arrays:
                self.assertTrue(np.isnan(arrays["marker_error_mm"][2, 1]))
                self.assertTrue(np.isnan(arrays["measured_speed_mm_s"][2, 1]))
                self.assertTrue(np.isfinite(arrays["predicted_speed_mm_s"][2, 1]))

    def test_velocity_wrap_and_nonuniform_steps(self):
        result = continuity(_example())
        for metric in ("joint_speed_deg_s", "body_angular_speed_deg_s"):
            self.assertTrue(np.isnan(result[metric][0]).all())
            np.testing.assert_allclose(result[metric][1:, 0], 100)
        self.assertTrue(np.isnan(result["joint_speed_deg_s"][:, 1]).all())
        np.testing.assert_allclose(result["body_rotation_step_deg"][1:, 0], [1, 2, 1])
        np.testing.assert_allclose(result["joint_acceleration_deg_s2"][2:, 0], 0, atol=1e-8)
        np.testing.assert_allclose(result["body_angular_acceleration_deg_s2"][2:, 0], 0, atol=1e-8)

    def test_vector_acceleration_direction(self):
        data = _example()
        data["body_positions"][:, 0, 0] = [0.0, 0.01, -0.01, 0.0]
        result = continuity(data)
        np.testing.assert_allclose(result["body_speed_mm_s"][1:, 0], 1000)
        np.testing.assert_allclose(result["body_acceleration_mm_s2"][2:, 0], 2000 / 0.015)
        self.assertTrue(np.isnan(result["body_acceleration_mm_s2"][:2, 0]).all())

    def test_world_frame_rotation_and_input_validation(self):
        basis = Rotation.from_euler("x", 0.9)
        rotations = Rotation.from_euler("z", [[0.0], [0.2], [0.3]]) * basis
        vec = rotation_steps(rotations.as_matrix()[:, None])
        np.testing.assert_allclose(vec[:, 0, 2], np.rad2deg([0.2, 0.1]))
        with self.assertRaises(ValueError):
            rotation_steps(np.zeros((3, 1, 3, 3)))
        data = _example()
        data["timestamps"][1] = data["timestamps"][0]
        with self.assertRaises(ValueError):
            continuity(data)
