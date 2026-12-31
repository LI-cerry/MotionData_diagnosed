"""Numerical invariants and an integration test of the actual native FK call."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from camargo_stage1.anomalies import analyze, screen
from camargo_stage1.fk import continuous_quaternions, forward
from camargo_stage1.mat import read_table
from camargo_stage1.metrics import evaluate
from camargo_stage1.native_fk import convert_coordinates
from camargo_stage1.source import (
    attach_measurements,
    discover,
    fingerprint,
    reconstruct,
)
from camargo_stage1.video import _sample_indices

ROOT = Path(__file__).resolve().parents[2] / "data/Camargo_Dataset"


class TestMappings(unittest.TestCase):
    def test_angular_only(self):
        raw = np.array([[180.0, -4.0, -270.0]])
        converted = convert_coordinates(raw, ["rotational", "translational", "rotational"])
        np.testing.assert_allclose(converted, [[np.pi, -4.0, -1.5 * np.pi]])
        self.assertEqual(raw[0, 0], 180.0)
        with self.assertRaises(ValueError):
            convert_coordinates([[1.0]], ["unclassified"])

    def test_exact_names_and_missing_samples(self):
        data = {
            "timestamps": np.array([0.0, 1.0, 2.0]),
            "marker_names": np.array(["left", "right"]),
            "predicted_markers": np.zeros((3, 2, 3)),
        }
        markers = {"Header": np.array([0.0, 2.0])}
        for name, offset in [("right", 3000.0), ("left", 1000.0)]:
            for idx, axis in enumerate("xyz"):
                markers[name + "_" + axis] = np.array([offset + idx, offset - idx])
        markers["right_y"][1] = np.nan
        info = attach_measurements(data, markers)
        self.assertEqual(info["matched_frames"], 2)
        np.testing.assert_allclose(data["measured_markers"][0, 0], [1.0, 1.001, 1.002])
        np.testing.assert_array_equal(data["valid_mask"], [[True, True], [False, False], [True, False]])
        del markers["left_x"]
        with self.assertRaisesRegex(ValueError, "left_x"):
            attach_measurements(data, markers)

    def test_quaternion_round_trip(self):
        angles = np.linspace(-4 * np.pi, 4 * np.pi, 119)
        matrices = Rotation.from_rotvec(np.outer(angles, [0, 1, 0])).as_matrix()[:, None]
        q = continuous_quaternions(matrices)
        self.assertTrue(np.all((q[1:] * q[:-1]).sum(-1) > 0))
        back = Rotation.from_quat(q[:, 0], scalar_first=True).as_matrix()
        np.testing.assert_allclose(back, matrices[:, 0], atol=1e-12)

    def test_strict_threshold_and_duration(self):
        errors = np.array([[40.0, 41.0], [100.0, 101.0], [100.0, 40.0], [np.nan, 0.0]])
        time = np.arange(4) * 0.005
        stats, events = screen(errors, time, np.array(["A", "B"]), [""] * 4, 40)
        self.assertEqual(stats["observations"], 4)
        self.assertEqual(stats["simultaneous_frames"], 1)
        self.assertEqual(stats["events"], 2)
        self.assertAlmostEqual(events[0]["sample_duration_ms"], 10)
        self.assertAlmostEqual(events[0]["first_to_last_ms"], 5)
        self.assertEqual(screen(errors, time, np.array(["A", "B"]), [""] * 4, 100)[0]["observations"], 1)

    def test_time_preserving_video_and_peak(self):
        t = 10.0 + np.arange(1000) / 200
        e = np.zeros((len(t), 2))
        e[273, 0] = 1.0
        frames = _sample_indices(t, 40, e)
        self.assertEqual(len(frames), 200)
        self.assertIn(273, frames)
        self.assertLessEqual(abs(t[frames] - 10.0 - np.arange(len(frames)) / 40).max(), 0.0125)


@unittest.skipUnless((ROOT / "AB06/osimxml/AB06.osim").is_file(), "Local Camargo trial needed")
class TestNativeTrial(unittest.TestCase):
    def setUp(self):
        self.files = discover(ROOT, "AB06", "stair", "stair_1_l_01_01.mat", "AB06.osim")

    def test_missing_coordinate_rejected(self):
        ik = read_table(self.files["ik"])
        del ik["hip_flexion_r"]
        with (
            TemporaryDirectory() as tmp,
            self.assertRaisesRegex(RuntimeError, "Missing independent coordinates"),
        ):
            forward(self.files["model"], ik, Path(tmp))

    def test_full_trial(self):
        before = {k: fingerprint(p) for k, p in self.files.items()}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            d, a, m = reconstruct(ROOT, self.files, folder)
            stats = evaluate(d, folder)
            diag = analyze(d, folder)
            self.assertEqual(a["matching"]["unmatched_ik_frames"], 0)
            self.assertEqual(a["matching"]["unmatched_marker_frames"], 0)
            self.assertEqual(set(m["independent"]), set(a["tables"]["ik"]["fields"]) - {"Header"})
            self.assertEqual(set(m["ik_setup"]["enabled"]), set(d["marker_names"]))
            self.assertEqual(set(d["marker_names"]), set(m["markers"]))
            with np.load(folder / "source_kinematics.npz", allow_pickle=False) as archive:
                for name in archive.files:
                    np.testing.assert_array_equal(archive[name], d[name])
            # Independent cross-check: transform each local attachment by its body's FK pose.
            bodies = list(d["body_names"])
            for j, name in enumerate(d["marker_names"]):
                marker = m["markers"][name]
                b = bodies.index(marker["body"])
                world = d["body_positions"][:, b] + d["body_rotations"][:, b] @ marker["offset_m"]
                np.testing.assert_allclose(world, d["predicted_markers"][:, j], atol=1e-11, rtol=0)
            for j, name in enumerate(d["joint_center_names"]):
                child = m["joints"][name]["child"]
                b = bodies.index(child["body"])
                world = (
                    d["body_positions"][:, b] + d["body_rotations"][:, b] @ child["local_translation_m"]
                )
                np.testing.assert_allclose(world, d["joint_center_positions"][:, j], atol=1e-11, rtol=0)
            delta = d["predicted_markers"] - d["measured_markers"]
            expected = np.sqrt(np.mean(np.sum(delta[d["valid_mask"]] ** 2, axis=-1))) * 1000
            self.assertAlmostEqual(stats["overall"]["rms_mm"], expected)
            self.assertEqual(diag["peak_frame"], stats["overall"]["max_frame"])
            with (folder / "frame_metrics.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), len(d["timestamps"]))
        self.assertEqual(before, {k: fingerprint(p) for k, p in self.files.items()})
