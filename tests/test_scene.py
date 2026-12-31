"""Verify the analytic support surfaces against MuJoCo rays and contacts."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from myolegs80.model import export_model
from terrain_reconstruction.scene import Terrain, export_scene


class TestScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.base = Path(directory.name) / "base.xml"
        cls.output = Path(directory.name) / "scene.xml"
        cls.original = export_model(cls.base)

    def test_terrain_profiles(self) -> None:
        axis = (0.6, 0.8)
        lateral = -1.5
        scenes = [Terrain("flat", axis, 0, 1, 0, 0)]
        for low, high in [(0, 0.16), (0.16, 0)]:
            scenes.extend(
                [
                    Terrain("slope", axis, 0.5, 2, low, high, lateral=lateral),
                    Terrain("stairs", axis, 0.5, 2, low * 5, high * 5, steps=4, lateral=lateral),
                ]
            )
        for terrain in scenes:
            with self.subTest(terrain=terrain):
                model = export_scene(self.base, terrain, self.output)
                data = mujoco.MjData(model)
                data.qpos[:2] = 10  # Keep the human away from the ray samples.
                mujoco.mj_forward(model, data)
                self.assertEqual((model.nq, model.nv, model.nu), (35, 34, 80))
                self.assertEqual(
                    [model.joint(i).name for i in range(model.njnt)],
                    [self.original.joint(i).name for i in range(self.original.njnt)],
                )
                for field in ("eq_data", "actuator_trnid", "jnt_range", "qpos0"):
                    np.testing.assert_array_equal(getattr(model, field), getattr(self.original, field))
                # Probe both sides of every boundary, including the ramp-to-landing seam.
                edges = np.linspace(0.5, 2, 4)
                samples = np.r_[edges - 1e-5, edges + 1e-5, 0.75, 1.25, 1.75, -0.5, 3]
                heights = []
                for s in samples:
                    origin = [s * axis[0] - lateral * axis[1], s * axis[1] + lateral * axis[0], 3.0]
                    depth = mujoco.mj_ray(model, data, origin, [0, 0, -1], None, True, -1, None)
                    heights.append(origin[2] - depth)
                # MuJoCo stores mesh vertices as float32.
                np.testing.assert_allclose(heights, terrain.height(samples), rtol=0, atol=1e-7)

    def test_solid_terrain_contacts(self) -> None:
        for kind, steps, height, expected in (
            ("slope", 0, 0.18, "terrain_slope"),
            ("stairs", 4, 0.8, "terrain_step_2"),
        ):
            with self.subTest(kind=kind):
                terrain = Terrain(kind, (1, 0), 0, 1.6, 0, height, steps)
                export_scene(self.base, terrain, self.output)
                spec = mujoco.MjSpec.from_file(str(self.output))
                probe = spec.worldbody.add_body(name="probe", pos=[0.8, 0, height / 2 + 0.019])
                probe.add_freejoint()
                # Match the foot masks and radius. The sphere penetrates the surface by at least 1 mm.
                probe.add_geom(
                    name="tip",
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[0.02, 0, 0],
                    contype=1,
                    conaffinity=0,
                )
                model = spec.compile()
                data = mujoco.MjData(model)
                data.qpos[:2] = 10
                mujoco.mj_fwdPosition(model, data)
                pair = {model.geom("tip").id, model.geom(expected).id}
                self.assertTrue(any(set(c.geom) == pair and c.dist < -0.0009 for c in data.contact))

    def test_minimal_mjcf_without_mesh_assets(self) -> None:
        simple = self.base.parent / "empty.xml"
        simple.write_text(
            '<mujoco><worldbody><geom type="plane" name="floor" size="0 0 .1"/></worldbody></mujoco>'
        )
        model = export_scene(simple, Terrain("slope", (1, 0), 0, 1, 0, 0.1), self.output)
        self.assertEqual(model.ngeom, 3)
        self.assertEqual(model.nmesh, 1)

    def test_invalid_terrain(self) -> None:
        for args in (
            ("slope", (2, 0), 0, 1, 0, 0.16),
            ("stairs", (1, 0), 0, 1, 0, 0.8, 0),
            ("slope", (1, 0), 1, 1, 0, 0.16),
            ("flat", (1, 0), 0, 1, 0, 0.1),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Terrain(*args)
        with self.assertRaises(ValueError):
            export_scene(self.base, Terrain("flat", (1, 0), 0, 1, 0, 0), self.base)
