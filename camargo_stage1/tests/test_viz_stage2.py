"""Stage 2 unit and integration tests for OpenSim VTP loading, transforms, and consistency."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from camargo_stage1.viz.config import DEFAULT_GEOMETRY_DIR, WORKSPACE_ROOT
from camargo_stage1.viz.geometry import inspect_and_load_model_geometries, load_vtp
from camargo_stage1.viz.kinematics import KinematicsProvider
from camargo_stage1.viz.renderer import look_at, ortho_matrix, perspective_matrix

MODEL_PATH = WORKSPACE_ROOT / "data/Camargo_Dataset/AB06/osimxml/AB06.osim"
RUN_DIR = WORKSPACE_ROOT / "runs/camargo_stage1/AB06/stair/stair_1_l_01_01"


@unittest.skipUnless(DEFAULT_GEOMETRY_DIR.is_dir() and MODEL_PATH.is_file(), "OpenSim geometry assets required")
class TestStage2Geometry(unittest.TestCase):
    def test_manifest_sha256_and_vtp_format(self):
        manifest = json.loads((DEFAULT_GEOMETRY_DIR / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["files"]), 19)
        self.assertEqual(manifest["excluded_hidden_meshes"], ["treadmill.vtp"])
        self.assertEqual(len(manifest["commit_sha"]), 40)
        for item in manifest["files"]:
            p = DEFAULT_GEOMETRY_DIR / item["filename"]
            self.assertTrue(p.is_file(), f"Missing {p}")
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(sha, item["sha256"], f"SHA mismatch for {item['filename']}")
            mesh = load_vtp(p)
            self.assertEqual(mesh.vertices.shape, (item["n_points"], 3))
            self.assertEqual(mesh.n_polys_raw, item["n_polys"])
            self.assertEqual(mesh.normals.shape, mesh.vertices.shape)
            self.assertTrue(np.all(np.isfinite(mesh.vertices)))
            self.assertTrue(np.all(np.isfinite(mesh.normals)))
            norms = np.linalg.norm(mesh.normals, axis=1)
            np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_opensim_api_cross_validation_and_transforms(self):
        loaded = inspect_and_load_model_geometries(MODEL_PATH, DEFAULT_GEOMETRY_DIR)
        self.assertEqual(len(loaded.assets), 19)
        self.assertEqual([e["mesh_file"] for e in loaded.excluded_hidden], ["treadmill.vtp"])
        self.assertLessEqual(loaded.max_transform_chain_err_m, 1e-12)
        self.assertLessEqual(loaded.max_vertex_world_err_m, 1e-12)
        self.assertLessEqual(loaded.max_osim_bounds_err_m, 1e-6)
        torso_assets = [a for a in loaded.assets if a.is_torso]
        lower_assets = [a for a in loaded.assets if not a.is_torso]
        self.assertEqual(len(torso_assets), 4)
        self.assertEqual(len(lower_assets), 15)

        # Verify tibia length roughly matches AB06 ankle offset (0.46548 m)
        tibia_r = next(a for a in loaded.assets if a.mesh_file == "tibia_r.vtp")
        tibia_y_len = float(tibia_r.body_bounds_max_m[1] - tibia_r.body_bounds_min_m[1])
        self.assertGreater(tibia_y_len, 0.38)
        self.assertLess(tibia_y_len, 0.48)

        # Verify left/right pelvis symmetry across Z=0 plane
        pr = next(a for a in loaded.assets if a.mesh_file == "pelvis.vtp")
        pl = next(a for a in loaded.assets if a.mesh_file == "l_pelvis.vtp")
        np.testing.assert_allclose(pr.body_bounds_max_m[2], -pl.body_bounds_min_m[2], atol=1e-3)

    def test_missing_mesh_raises_without_fallback(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises((FileNotFoundError, RuntimeError)):
                inspect_and_load_model_geometries(MODEL_PATH, Path(tmp), verify_manifest=False)

    def test_projection_and_view_matrix_conventions(self):
        eye = np.array([2.0, 1.0, 0.0])
        target = np.array([0.0, 1.0, 0.0])
        up = np.array([0.0, 1.0, 0.0])
        V = look_at(eye, target, up)
        # Camera looks along -X: target should land at (0, 0, -2) in camera space
        t_cam = V @ np.array([0.0, 1.0, 0.0, 1.0])
        np.testing.assert_allclose(t_cam, [0.0, 0.0, -2.0, 1.0], atol=1e-12)
        # World +Y stays +Y in camera space
        up_cam = V @ np.array([0.0, 2.0, 0.0, 1.0])
        np.testing.assert_allclose(up_cam, [0.0, 1.0, -2.0, 1.0], atol=1e-12)

        P_ortho = ortho_matrix(1.0, 1.0, 1.0, 5.0)
        ndc = P_ortho @ t_cam
        np.testing.assert_allclose(ndc[:2], [0.0, 0.0], atol=1e-12)
        self.assertGreaterEqual(ndc[2], -1.0)
        self.assertLessEqual(ndc[2], 1.0)

        P_persp = perspective_matrix(45.0, 1.0, 0.5, 10.0)
        clip = P_persp @ t_cam
        ndc_p = clip[:3] / clip[3]
        np.testing.assert_allclose(ndc_p[:2], [0.0, 0.0], atol=1e-12)
        self.assertGreaterEqual(ndc_p[2], -1.0)
        self.assertLessEqual(ndc_p[2], 1.0)

    def test_kinematics_provider_matches_stage1_metrics(self):
        npz = RUN_DIR / "source_kinematics.npz"
        if not npz.is_file():
            self.skipTest("Stage 1.1 run archive missing")
        provider = KinematicsProvider(npz)
        kf = provider.select_stage2_keyframes()
        self.assertEqual(kf["start"], 0)
        st = provider.get_frame(kf["flexion"])
        self.assertEqual(st.condition_label, "stairascent")
        self.assertIsNotNone(st.frame_rmse_mm)
        self.assertEqual(len(st.body_transforms), 12)
        self.assertEqual(len(st.joint_centers), 12)
        self.assertEqual(len(st.marker_names), 28)
