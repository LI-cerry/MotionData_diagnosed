"""Exercise the diagnostics with known MyoLegs80 pose errors."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from myolegs80.diagnostics import evaluate
from myolegs80.model import export_model


class TestDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with TemporaryDirectory() as directory:
            cls.model = export_model(Path(directory) / "myolegs80.xml")

    def setUp(self) -> None:
        m = self.model
        self.q = np.tile(m.qpos0, (3, 1))
        # A straight knee has nonzero dependent coordinates at rest.
        self.q[:, m.jnt_qposadr[m.eq_obj1id]] = m.eq_data[:, 0]
        self.v = np.zeros((3, m.nv))

    def test_invalid_trajectories(self) -> None:
        for q, v in (
            (self.q[0], self.v),
            (self.q[:0], self.v[:0]),
            (self.q[:, :-1], self.v),
            (self.q, self.v[:-1]),
            (self.q, self.v[:, :-1]),
        ):
            with self.assertRaises(ValueError):
                evaluate(self.model, q, v)
        for values, name in ((self.q, "qpos"), (self.v, "qvel")):
            values[1, -1] = np.nan
            with self.assertRaisesRegex(ValueError, f"{name} at frame 1"):
                evaluate(self.model, self.q, self.v)
            values[1, -1] = 0

    def test_raw_residuals_and_limits(self) -> None:
        m = self.model
        self.q[0, 3] = 1.05
        slide = m.joint("knee_angle_translation1_r").id
        hinge = m.joint("knee_angle_rotation2_l").id
        ds, dh = m.jnt_qposadr[[slide, hinge]]
        self.q[1, ds] = m.jnt_range[slide, 0] - 0.003
        self.q[1, dh] = m.jnt_range[hinge, 1] + 0.02
        original = self.q.copy()
        result = evaluate(m, self.q, self.v)
        json.dumps(result, allow_nan=False)
        np.testing.assert_array_equal(self.q, original)
        np.testing.assert_array_equal(self.v, 0)
        self.assertEqual(result["frames"], 3)
        self.assertAlmostEqual(result["max_root_quat_norm_error"], 0.05)
        self.assertEqual(result["joint_limit_frames"], 1)
        self.assertAlmostEqual(result["max_joint_limit_m"], 0.003)
        self.assertAlmostEqual(result["max_joint_limit_rad"], 0.02)
        self.assertAlmostEqual(result["max_coupling_residual_m"], 0.003)
        self.assertAlmostEqual(result["max_coupling_residual_rad"], self.q[1, dh] - self.q[0, dh])

    def test_coupled_knees(self) -> None:
        m = self.model
        self.q[:, m.joint("knee_angle_r").qposadr[0]] = [0.2, 0.7, 1.4]
        driver = self.q[:, m.jnt_qposadr[m.eq_obj2id]]
        self.q[:, m.jnt_qposadr[m.eq_obj1id]] = np.polynomial.polynomial.polyval(
            driver, m.eq_data[:, :5].T, tensor=False
        )
        result = evaluate(m, self.q, self.v)
        # MuJoCo and NumPy evaluate the same polynomials in different orders.
        self.assertLess(result["max_coupling_residual_m"], 1e-14)
        self.assertLess(result["max_coupling_residual_rad"], 1e-14)

    def test_foot_height_and_collision_counts(self) -> None:
        m = self.model
        initial = evaluate(m, self.q, self.v)
        self.assertGreater(initial["min_foot_height_m"], 0)
        self.assertEqual(initial["ground_penetration_frames"], 0)
        self.assertEqual(initial["joint_limit_frames"], 0)
        self.q[1, 2] -= initial["min_foot_height_m"] + 0.01
        for side in ("r", "l"):
            self.q[2, m.joint(f"hip_adduction_{side}").qposadr[0]] = 0.1
        result = evaluate(m, self.q, self.v)
        self.assertEqual(result["ground_penetration_frames"], 1)
        self.assertEqual(result["self_collision_frames"], 1)
        self.assertAlmostEqual(result["min_foot_height_m"], -0.01)
        self.assertAlmostEqual(result["max_ground_penetration_m"], 0.01)


if __name__ == "__main__":
    unittest.main()
