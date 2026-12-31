"""Terrain distances, contact coverage and rigid-material motion checks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from myolegs80.model import export_model
from myolegs80.terrain_metrics import measure


class TestTerrainMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "myolegs80.xml"
            cls.flat = export_model(path)
            spec = mujoco.MjSpec.from_file(str(path))
            # A low step under the right foot only.
            spec.worldbody.add_geom(
                name="terrain_step",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[-0.09, 0, 0.03],
                size=[0.06, 0.5, 0.03],
                contype=1,
                conaffinity=1,
            )
            spec.worldbody.add_geom(
                name="terrain_bar",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[1.2, 0, 1.35],
                size=[0.1, 0.3, 0.05],
                contype=1,
                conaffinity=1,
            )
            cls.step = spec.compile()

    def setUp(self) -> None:
        self.q = np.tile(self.flat.qpos0, (4, 1))
        self.v = np.zeros((4, self.flat.nv))
        self.stance = np.ones((4, 2), dtype=bool)

    def test_step_penetration_and_side_order(self) -> None:
        self.q[1:, 2] += 0.01
        flat, baseline = measure(self.flat, self.q, self.v, self.stance, 30)
        step, data = measure(self.step, self.q, self.v, self.stance, 30)
        json.dumps(step, allow_nan=False)
        self.assertEqual(flat["terrain_penetration_frames"], 0)
        self.assertEqual(step["ground_penetration_frames"], 0)
        self.assertEqual(step["terrain_penetration_frames"], 1)
        np.testing.assert_allclose(
            data["foot_distance_m"], baseline["foot_distance_m"] - [0.06, 0], atol=1e-9
        )
        penetration = -data["foot_distance_m"][0, 0]
        self.assertGreater(penetration, 0)
        self.assertAlmostEqual(step["max_terrain_penetration_m"], penetration)
        np.testing.assert_allclose(data["terrain_penetration_m"], [penetration, 0, 0, 0], atol=1e-9)
        self.assertAlmostEqual(step["mean_stance_gap_m"], np.abs(data["foot_distance_m"]).mean())
        self.assertAlmostEqual(step["max_stance_gap_m"], np.abs(data["foot_distance_m"]).max())
        self.assertEqual(step["stance_contact_ratio"], 3 / 8)

    def test_whole_body_collision_above_the_feet(self) -> None:
        self.q[:, 0] = 1.2
        summary, data = measure(self.step, self.q, self.v, self.stance, 30)
        self.assertGreater(data["foot_distance_m"].min(), 0)
        self.assertGreater(summary["max_terrain_penetration_m"], 0)
        self.assertEqual(summary["terrain_penetration_frames"], len(self.q))
        self.assertEqual(summary["self_collision_frames"], 0)

    def test_support_runs_and_self_contact(self) -> None:
        self.q[:, 0] = [0, 0.01, 0.2, 0.23]
        self.stance[:] = [[True, False], [True, False], [False, False], [False, True]]
        for side in ("r", "l"):
            self.q[2, self.flat.joint(f"hip_adduction_{side}").qposadr[0]] = 0.1
        summary, data = measure(self.flat, self.q, self.v, self.stance, 30)
        self.assertEqual(summary["stance_coverage"], 0.75)
        self.assertEqual(summary["stance_samples"], 3)
        self.assertEqual(summary["stance_speed_samples"], 1)
        self.assertAlmostEqual(summary["mean_stance_speed_m_s"], 0.3)
        np.testing.assert_allclose(data["stance_speed_m_s"][:, 0], [0, 0.3, 0, 0], atol=1e-12)
        np.testing.assert_array_equal(data["stance_speed_m_s"][:, 1], 0)
        self.assertEqual(summary["self_collision_frames"], 1)
        self.assertGreater(data["self_penetration_m"][2], 0)
        self.assertEqual(data["self_penetration_m"][2], summary["max_self_penetration_m"])

    def test_no_false_speed_when_nearest_foot_region_changes(self) -> None:
        model = self.flat
        data = mujoco.MjData(model)
        floor = model.geom("floor").id

        def nearest(q: np.ndarray) -> np.ndarray:
            data.qpos[:] = q
            mujoco.mj_fwdPosition(model, data)
            witnesses = []
            for name in ("foot_col1_r", "foot_col3_r", "foot_col4_r", "bofoot_col1_r", "bofoot_col2_r"):
                segment = np.zeros(6)
                dist = mujoco.mj_geomDistance(model, data, model.geom(name).id, floor, 2.0, segment)
                witnesses.append((dist, segment[:3]))
            return min(witnesses, key=lambda pair: pair[0])[1]

        # Tilt the body backwards. Pivot about the final heel witness point so
        # its material velocity is zero even though the old witness was on the toe.
        self.q[1, 3:7] = [np.cos(0.08), -np.sin(0.08), 0, 0]
        point = nearest(self.q[1])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.q[1, 3:7])
        local = rotation.reshape(3, 3).T @ (point - self.q[1, :3])
        self.q[1, :3] += self.q[0, :3] + local - point
        self.assertGreater(np.linalg.norm(nearest(self.q[1]) - nearest(self.q[0])), 0.1)
        _, arrays = measure(self.flat, self.q[:2], self.v[:2], self.stance[:2], 30)
        self.assertAlmostEqual(arrays["stance_speed_m_s"][1, 0], 0, places=11)

    def test_empty_stance_and_invalid_input(self) -> None:
        self.stance[:] = False
        summary, _ = measure(self.flat, self.q, self.v, self.stance, 30)
        self.assertIsNone(summary["mean_stance_gap_m"])
        self.assertIsNone(summary["mean_stance_speed_m_s"])
        self.assertIsNone(summary["stance_contact_ratio"])
        self.assertEqual(summary["stance_coverage"], 0)
        with self.assertRaises(ValueError):
            measure(self.flat, self.q, self.v, self.stance[:, 0], 30)
        with self.assertRaises(ValueError):
            measure(self.flat, self.q, self.v, self.stance, 0)


if __name__ == "__main__":
    unittest.main()
