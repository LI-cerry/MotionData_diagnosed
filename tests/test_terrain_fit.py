"""Support extraction, terrain inference and registration with optional target feet."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from terrain_reconstruction.fit import _Event, _stance, fit_terrain
from terrain_reconstruction.scene import Terrain

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "data/AMASS/KIT/3"
MODELS = ROOT / "models"
CLIPS = {
    "walk_6m_straight_line04": ("flat", 0),
    "slope_up01": ("slope", 1),
    "slope_down01": ("slope", -1),
    "upstairs04": ("stairs", 1),
    "downstairs04": ("stairs", -1),
}


def _probes(s: np.ndarray, z: np.ndarray) -> np.ndarray:
    # Synthetic motion along world +Y. Each level has a one-second double stance.
    probes = np.zeros((len(s), 4, 3))
    probes[..., 0] = [0.1, -0.1, 0.1, -0.1]
    probes[..., 1] = s[:, None]
    probes[..., 2] = z[:, None] + [0.08, 0.08, 0.025, 0.025]
    return np.repeat(probes, 100, axis=0)


class TestTerrainFit(unittest.TestCase):
    def test_ankle_or_toe_and_nearest_fill(self) -> None:
        events = [_Event(2, 0, 2, np.zeros(3)), _Event(1, 4, 6, np.zeros(3))]
        stance, filled = _stance(events, np.arange(6))
        self.assertEqual(filled, 2)
        np.testing.assert_array_equal(stance, [[True, False]] * 3 + [[False, True]] * 3)

    def test_measured_bypasses_profile_fit(self) -> None:
        probes = _probes(np.zeros(1), np.zeros(1))
        # Move just the left ankle and toe. Only the right foot can be in stance.
        probes[:, 1::2, 1] = np.arange(len(probes))[:, None] / 100
        measured = Terrain("stairs", (0.0, 1.0), -1.0, 1.0, 0.8, 0.0, 4)
        with patch("terrain_reconstruction.fit._smplh_probes", return_value=(probes, 100.0)):
            terrain, stance, info = fit_terrain(KIT, MODELS, "stairs", measured=measured)
        self.assertIs(terrain, measured)
        self.assertEqual(info["method"], "measured")
        np.testing.assert_array_equal(stance, [[True, False]] * 100)

    def test_clipped_ramp_with_landing_offsets(self) -> None:
        s = np.arange(-1.0, 3.1, 0.5)
        for sign in (1, -1):
            probes = _probes(s, 0.6 + sign * 0.1 * np.clip(s, 0, 2))
            with patch("terrain_reconstruction.fit._smplh_probes", return_value=(probes, 100.0)):
                terrain, _, info = fit_terrain(KIT, MODELS, "slope")
            np.testing.assert_allclose(terrain.axis, [0, 1], atol=1e-8)
            self.assertAlmostEqual(terrain.start, 0.0)
            self.assertAlmostEqual(terrain.end, 2.0)
            self.assertAlmostEqual(info["grade"], sign * 0.1)
            self.assertAlmostEqual(info["fit_rms_m"], 0.0)

    def test_stair_height_from_source_and_depth_from_target(self) -> None:
        for sign in (1, -1):
            probes = _probes(np.arange(5) * 0.25, sign * np.arange(5) * 0.19)
            centers = probes[1:-1:3, :2].copy()
            centers[..., 1] = centers[..., 1] * 1.2 + 0.4
            centers[..., 2] = 0.0
            with patch("terrain_reconstruction.fit._smplh_probes", return_value=(probes, 100.0)):
                terrain, stance, info = fit_terrain(KIT, MODELS, "stairs", centers)
            self.assertEqual(stance.shape, (len(centers), 2))
            self.assertEqual(terrain.steps, 4)
            self.assertAlmostEqual(info["step_height_m"], 0.19)
            self.assertAlmostEqual(info["tread_depth_m"], 0.30)
            self.assertAlmostEqual(terrain.start, 0.55 + sign * 0.02)
            self.assertAlmostEqual(terrain.end, 1.45 + sign * 0.02)
            self.assertAlmostEqual(terrain.z1 - terrain.z0, sign * 0.76)
            json.dumps(info, allow_nan=False)

    def test_no_observed_support(self) -> None:
        probes = np.broadcast_to(np.arange(100)[:, None, None], (100, 4, 3))
        with (
            patch("terrain_reconstruction.fit._smplh_probes", return_value=(probes, 100.0)),
            self.assertRaisesRegex(ValueError, "No SMPL-H"),
        ):
            fit_terrain(KIT, MODELS, "flat")

    @unittest.skipUnless(
        (MODELS / "smplh/male/model.npz").exists()
        and all((KIT / f"{name}_poses.npz").exists() for name in CLIPS),
        "Local SMPL-H and KIT assets required",
    )
    def test_kit_profiles(self) -> None:
        for name, (kind, direction) in CLIPS.items():
            with self.subTest(name=name):
                source = KIT / f"{name}_poses.npz"
                terrain, stance, info = fit_terrain(source, MODELS, kind)
                with np.load(source) as source_data:
                    path = source_data["trans"][:, :2]
                self.assertEqual(stance.shape, (len(path), 2))
                self.assertEqual(stance.dtype, bool)
                self.assertTrue(stance.any(axis=1).all())
                self.assertLess(info["filled_frames"], 5)
                self.assertGreater((path[-1] - path[0]) @ terrain.axis, 0)
                self.assertEqual(np.sign(terrain.z1 - terrain.z0), direction)
                self.assertLess(info["fit_rms_m"], 0.02 if kind == "flat" else 0.01)
                if kind == "stairs":
                    self.assertEqual(terrain.steps, 4)
                    self.assertAlmostEqual(info["step_height_m"], 0.20, delta=0.01)
                    self.assertAlmostEqual(info["tread_depth_m"], 0.25, delta=0.01)
                if kind == "slope":
                    self.assertAlmostEqual(info["slope_deg"], direction * 5.3, delta=0.3)
                    self.assertAlmostEqual(terrain.end - terrain.start, 1.9, delta=0.2)
                json.dumps(info, allow_nan=False)
