"""Check the MyoLegs80 MJCF against the installed myo_sim model."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import myo_sim
import numpy as np

from myolegs80.model import export_model


class TestModelExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model" / "myolegs80.xml"
            cls.model = export_model(path)
            cls.reloaded = mujoco.MjModel.from_xml_path(str(path))

    def test_anatomy_and_actuators(self) -> None:
        source = myo_sim.load_spec("myolegs").compile()
        model = self.reloaded
        self.assertEqual(self.model.names, model.names)
        for kind, count in (
            ("body", source.nbody),
            ("joint", source.njnt),
            ("site", source.nsite),
            ("tendon", source.ntendon),
            ("actuator", source.nu),
        ):
            with self.subTest(kind=kind):
                self.assertEqual(
                    [getattr(source, kind)(i).name for i in range(count)],
                    [getattr(model, kind)(i).name for i in range(count)],
                )
        self.assertEqual((model.nbody, model.nsite), (source.nbody, source.nsite))
        for field in (
            "qpos0",
            "jnt_range",
            "jnt_axis",
            "eq_obj1id",
            "eq_obj2id",
            "eq_data",
            "actuator_trnid",
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_dynprm",
        ):
            with self.subTest(field=field):
                np.testing.assert_array_equal(getattr(source, field), getattr(model, field))

        original, exported = mujoco.MjData(source), mujoco.MjData(model)
        for spec, data in ((source, original), (model, exported)):
            data.joint("hip_flexion_r").qpos[0] = 0.6
            data.joint("hip_adduction_l").qpos[0] = -0.1
            mujoco.mj_kinematics(spec, data)
        # MuJoCo rounds body quaternions to six significant digits in XML.
        np.testing.assert_allclose(original.xpos, exported.xpos, atol=1e-6, rtol=0)

    def test_ground_contacts(self) -> None:
        model = self.model
        floor = model.geom("floor").id
        self.assertEqual(np.flatnonzero(model.geom_bodyid == 0).tolist(), [floor])
        self.assertEqual(model.geom_type[floor], mujoco.mjtGeom.mjGEOM_PLANE)
        self.assertEqual(model.geom_pos[floor, 2], 0)
        data = mujoco.MjData(model)
        # Lower the neutral pose through the floor to exercise both collision masks.
        data.qpos[2] -= 0.08
        mujoco.mj_forward(model, data)
        touching = {
            model.geom(int(geom)).name
            for contact in data.contact
            if floor in contact.geom
            for geom in contact.geom
            if geom != floor
        }
        expected = {
            f"{name}_{side}"
            for side in ("r", "l")
            for name in ("foot_col1", "foot_col3", "foot_col4", "bofoot_col1", "bofoot_col2")
        }
        self.assertEqual(touching, expected)


if __name__ == "__main__":
    unittest.main()
