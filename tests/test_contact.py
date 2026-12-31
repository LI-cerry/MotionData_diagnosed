"""Regression tests for contact correction and serialized KIT outputs."""

import hashlib
import json
import shutil
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from myolegs80.contact import foot_centers, refine, velocities
from myolegs80.model import export_model
from myolegs80.runtime import ROOT
from myolegs80.terrain import EXAMPLES
from myolegs80.terrain_metrics import measure
from terrain_reconstruction import Terrain

OUTPUTS = ROOT / "outputs/MyoLegs80"


class TestContact(unittest.TestCase):
    def test_sliding_motion_keeps_input_and_model_unchanged(self) -> None:
        with TemporaryDirectory() as tmp:
            model = export_model(Path(tmp) / "base.xml")
        margin, pairs = model.geom_margin.copy(), model.pair_margin.copy()
        q = np.tile(model.qpos0, (12, 1))
        q[:, 0] += np.linspace(0, 0.018, len(q))
        q[:, 2] -= 0.03
        stance = np.ones((len(q), 2), dtype=bool)
        original = q.copy()
        result = refine(model, Terrain("flat", (1, 0), 0, 1, 0, 0), q, stance)
        np.testing.assert_array_equal(q, original)
        np.testing.assert_array_equal(model.geom_margin, margin)
        np.testing.assert_array_equal(model.pair_margin, pairs)
        np.testing.assert_array_equal(result[:, 3:7], q[:, 3:7])
        centers = foot_centers(model, result)
        self.assertTrue(np.all(centers[:, 0, 0] < centers[:, 1, 0]))
        before, _ = measure(model, q, velocities(model, q, 30), stance, 30)
        after, _ = measure(model, result, velocities(model, result, 30), stance, 30)
        self.assertEqual(after["terrain_penetration_frames"], 0)
        self.assertEqual(after["joint_limit_frames"], 0)
        self.assertEqual(after["stance_contact_ratio"], 1)
        self.assertLess(after["mean_stance_speed_m_s"], before["mean_stance_speed_m_s"] / 10)
        self.assertLess(after["max_coupling_residual_rad"], 0.0003)

    def test_tangent_velocity(self) -> None:
        with TemporaryDirectory() as tmp:
            model = export_model(Path(tmp) / "base.xml")
        q = np.tile(model.qpos0, (3, 1))
        q[:, 0] = [0, 0.1, 0.3]
        q[1, 3:7] *= -1  # Same rotation, opposite sign.
        vel = velocities(model, q, 10)
        np.testing.assert_allclose(vel[:, 0], [1, 1.5, 2])
        np.testing.assert_allclose(vel[:, 1:], 0, atol=1e-12)

    @unittest.skipUnless((OUTPUTS / "terrain/five_clips.csv").exists(), "Generate KIT terrain clips first")
    def test_exported_examples(self) -> None:
        for motion, kind in EXAMPLES.items():
            with self.subTest(motion=motion):
                raw = OUTPUTS / "gmr" / (motion + ".npz")
                output = OUTPUTS / "terrain" / (motion + ".npz")
                report = json.loads(output.with_suffix(".json").read_text())
                self.assertEqual(report["profile"]["kind"], kind)
                self.assertEqual(report["gmr_npz_sha256"], hashlib.sha256(raw.read_bytes()).hexdigest())
                self.assertTrue(all(report["checks"].values()))
                for filename, expected in report["sha256"].items():
                    self.assertEqual(
                        hashlib.sha256((output.parent / filename).read_bytes()).hexdigest(), expected
                    )
                model = mj.MjModel.from_xml_path(str(output.with_suffix(".xml")))
                with np.load(raw) as src, np.load(output) as data:
                    fps = data["frequency"].item()
                    video = output.with_suffix(".mp4")
                    if video.is_file() and (probe := shutil.which("ffprobe")):
                        info = subprocess.check_output(
                            [
                                probe,
                                "-v",
                                "error",
                                "-count_frames",
                                "-show_streams",
                                "-of",
                                "json",
                                str(video),
                            ]
                        )
                        (stream,) = json.loads(info)["streams"]
                        self.assertEqual(stream["codec_type"], "video")
                        self.assertEqual(int(stream["nb_read_frames"]), len(data["qpos"]))
                        self.assertAlmostEqual(float(Fraction(stream["avg_frame_rate"])), fps, places=5)
                    np.testing.assert_array_equal(data["time"], src["time"])
                    np.testing.assert_array_equal(data["qpos"][:, 3:7], src["qpos"][:, 3:7])
                    np.testing.assert_allclose(data["qvel"], velocities(model, data["qpos"], fps))
                    stats, arrays = measure(model, data["qpos"], data["qvel"], data["stance"], fps)
                    for key, value in arrays.items():
                        np.testing.assert_allclose(data[key], value, atol=1e-7)
                    self.assertEqual(stats["self_collision_frames"], 0)
                    self.assertEqual(stats["joint_limit_frames"], 0)
                    self.assertEqual(stats["terrain_penetration_frames"], 0)
                    self.assertGreater(stats["min_stance_normal_z"], 0.5)
                    self.assertLess(stats["max_stance_gap_m"], 0.005)
                    self.assertLess(
                        stats["mean_stance_speed_m_s"], report["original"]["mean_stance_speed_m_s"]
                    )
