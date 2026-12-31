"""Offline tests for motion selection and the native GMR-Fit integration."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from myolegs80.__main__ import EXAMPLE, select_motions
from myolegs80.mapping import BODY_MAP, REFERENCE, export_mapping
from myolegs80.model import export_model
from myolegs80.runtime import ROOT, prepare_imports


class TestInputs(unittest.TestCase):
    def test_motion_ids_and_directory(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "KIT/3"
            folder.mkdir(parents=True)
            for name in ("walk_poses.npz", "run_poses.npz", "other.npz"):
                (folder / name).touch()
            names = select_motions(root, ["KIT/3/walk_poses", "KIT", str(folder / "walk_poses.npz")])
            self.assertEqual(names, [Path("KIT/3/walk_poses.npz"), Path("KIT/3/run_poses.npz")])
            with self.assertRaises(ValueError):
                select_motions(root, [str(root.parent)])
            with self.assertRaises(FileNotFoundError):
                select_motions(root, ["KIT/missing"])

    def test_preserve_both_musclemimic_tables(self) -> None:
        reference = json.loads(REFERENCE.read_text())
        with TemporaryDirectory() as directory:
            mapping = Path(directory) / "ik.json"
            export_mapping(export_model(Path(directory) / "model.xml"), mapping)
            config = json.loads(mapping.read_text())
        self.assertEqual(len(BODY_MAP), 9)
        self.assertEqual(list(config["human_scale_table"]), list(BODY_MAP.values()))
        for i in (1, 2):
            key = f"ik_match_table{i}"
            self.assertTrue(config[f"use_{key}"])
            self.assertEqual(next(iter(config[key])), "pelvis")
            self.assertEqual(config[key], {body: reference[key][body] for body in BODY_MAP})

    def test_validate_before_loading_gmr(self) -> None:
        prepare_imports()
        from myolegs80.pipeline import inspect_amass

        with TemporaryDirectory() as directory:
            path = Path(directory) / "motion.npz"
            fields = {
                "trans": np.zeros((20, 3)),
                "poses": np.zeros((20, 156)),
                "gender": "neutral",
                "mocap_framerate": 100,
            }
            np.savez(path, **fields)
            self.assertEqual(inspect_amass(path, 30)["frames"], 20)
            for fps in (0, 101, 10):
                with self.assertRaises(ValueError):
                    inspect_amass(path, fps)
            fields["poses"][1, 3] = np.nan
            np.savez(path, **fields)
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                inspect_amass(path, 30)
            np.savez(path, **fields, extra=np.array([None]))
            with self.assertRaisesRegex(ValueError, "Object arrays"):
                inspect_amass(path, 30)


@unittest.skipUnless(
    (ROOT / "models/SMPLH_NEUTRAL.pkl").is_file() and (ROOT / "data/AMASS" / (EXAMPLE + ".npz")).is_file(),
    "Local SMPL-H and KIT assets required",
)
class TestGMRFitIntegration(unittest.TestCase):
    def test_native_fit_ik_velocities_and_cache(self) -> None:
        prepare_imports()
        import mujoco
        import torch
        from loco_mujoco.smpl import retargeting as native

        from myolegs80.pipeline import Pipeline

        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        models = ROOT / "models"
        name = Path(EXAMPLE + ".npz")
        amass = ROOT / "data/AMASS"
        gmr = native.GeneralMotionRetargeting
        with (
            TemporaryDirectory() as directory,
            patch.dict(
                os.environ,
                {
                    "SMPL_MODEL_PATH": str(models),
                    "CONVERTED_AMASS_PATH": directory,
                },
            ),
        ):
            pipeline = Pipeline(models, Path(directory), 30, False)
            # Wrap the real functions so a shortcut through cached motion or plain IK fails this test.
            with (
                patch.object(native, "fit_smpl_shape_to_robot", wraps=native.fit_smpl_shape_to_robot) as fit,
                patch.object(native, "load_smplh_file", wraps=native.load_smplh_file) as load,
                patch.object(gmr, "retarget", autospec=True, side_effect=gmr.retarget) as solve,
            ):
                result = pipeline.convert(amass, name)
                self.assertEqual(pipeline.convert(amass, name), result)
                fit.assert_called_once()
                self.assertEqual(fit.call_args.kwargs["iterations"], 500)
                self.assertEqual(fit.call_args.kwargs["robot_type"], "myolegs80")
                load.assert_called_once()
                self.assertEqual(load.call_args.kwargs["fitted_shape_path"], str(pipeline.shape))
                self.assertEqual(solve.call_count, 247)
                self.assertFalse(solve.call_args.kwargs["offset_to_ground"])
            report = json.loads(result.with_suffix(".json").read_text())
            self.assertTrue(report["shape_converged"])
            with np.load(result, allow_pickle=False) as data:
                qpos, qvel = data["qpos"], data["qvel"]
                self.assertEqual(qpos.shape, (245, 35))
                self.assertEqual(qvel.shape, (245, 34))
                self.assertEqual(data["ik_pos_error_m"].shape, (245, 9))
                self.assertEqual(data["ik_body_names"].tolist(), list(BODY_MAP))
                self.assertEqual(data["split_points"].tolist(), [0, 245])
                self.assertAlmostEqual(float(data["frequency"]), 100 * 247 / 742)
                self.assertTrue(np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-12, rtol=0))
                self.assertGreater(np.linalg.norm(qpos[-1, :2] - qpos[0, :2]), 5.0)
                velocity = np.empty((244, 34))
                for i, v in enumerate(velocity):
                    mujoco.mj_differentiatePos(
                        pipeline.model, v, 1 / float(data["frequency"]), qpos[i], qpos[i + 1]
                    )
                np.testing.assert_allclose(qvel[1:-1], 0.5 * (velocity[:-1] + velocity[1:]), atol=1e-12)
            with patch.object(
                native, "fit_smpl_shape_to_robot", side_effect=AssertionError("unexpected refit")
            ):
                pipeline.convert(amass, name, overwrite=True)
            with np.load(result, allow_pickle=False) as data:
                np.testing.assert_allclose(data["qpos"], qpos, rtol=0, atol=1e-12)
            pipeline.config["target_fps"] = 25
            with self.assertRaises(FileExistsError):
                pipeline.convert(amass, name)
            pipeline.fit_info.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Fitted shape changed"):
                Pipeline(models, Path(directory), 30, False)


if __name__ == "__main__":
    unittest.main()
