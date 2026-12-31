"""Measured profile discovery, selection, and independent command-line exports."""

import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from terrain_reconstruction import Terrain, reconstruct
from terrain_reconstruction.__main__ import main
from terrain_reconstruction.measured import read_measured


class TestMeasured(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.motion = self.root / "slope_up01_poses.npz"
        np.savez(self.motion, trans=np.zeros((3, 3)))
        self.long = self.root / "slope_up01_poses.terrain.json"
        self.short = self.root / "slope_up01.terrain.json"
        self.profile = Terrain("slope", (1.0, 0.0), 0.0, 2.0, 0.0, 0.3)
        self.text = json.dumps(asdict(self.profile))
        self.stance = np.array([[1, 0], [1, 1], [0, 1]], dtype=bool)

    def test_no_measurement_records_search_and_estimates(self) -> None:
        centers = np.zeros((3, 2, 3))
        result = self.profile, self.stance, {"method": "support_clipped_line"}
        with patch("terrain_reconstruction.fit.fit_terrain", return_value=result) as fit:
            _, _, report = reconstruct(self.motion, self.root, "slope", centers)
        fit.assert_called_once_with(self.motion, self.root, "slope", centers, None)
        self.assertEqual(report["source"], "estimated")
        evidence = report["evidence"]
        self.assertEqual(evidence["checked_files"], [str(self.long), str(self.short)])
        self.assertEqual(evidence["npz_fields"], ["trans"])
        self.assertEqual(evidence["motion_sha256"], hashlib.sha256(self.motion.read_bytes()).hexdigest())

    def test_both_sidecar_names(self) -> None:
        for path in [self.short, self.long]:
            with self.subTest(path=path):
                path.write_text(self.text)
                terrain, evidence = read_measured(self.motion)
                self.assertEqual(terrain, self.profile)
                self.assertEqual(evidence["measured_sources"], [str(path)])
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(evidence["measured_sha256"][str(path)], digest)
                path.unlink()

    def test_embedded_json_preserves_geometry(self) -> None:
        for value in [self.text, self.text.encode()]:
            np.savez(self.motion, terrain_json=value)
            result = self.profile, self.stance, {"method": "measured"}
            with patch("terrain_reconstruction.fit.fit_terrain", return_value=result) as fit:
                terrain, stance, report = reconstruct(self.motion, self.root, "slope")
            fit.assert_called_once_with(self.motion, self.root, "slope", None, self.profile)
            self.assertEqual(terrain, self.profile)
            np.testing.assert_array_equal(stance, self.stance)
            self.assertEqual(report["source"], "measured")
            self.assertEqual(report["evidence"]["measured_sources"], ["terrain_json"])
            with self.assertRaisesRegex(ValueError, "requested 'flat'"):
                reconstruct(self.motion, self.root, "flat")

    def test_conflict_requires_explicit_selection(self) -> None:
        self.short.write_text(self.text)
        np.savez(self.motion, terrain_json=json.dumps({**asdict(self.profile), "z1": 0.4}))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            read_measured(self.motion)
        self.long.write_text("not json")
        self.assertEqual(read_measured(self.motion, self.short)[0], self.profile)
        with self.assertRaises(FileNotFoundError):
            read_measured(self.motion, self.root / "missing.json")

    def test_invalid_or_unsupported_metadata_never_triggers_estimation(self) -> None:
        invalid = [{"axis": [2, 1]}, {"axis": [[1], [0]]}, {"z0": False}, {"steps": 1.1}]
        for data in [
            "{}",
            "[1]",
            "bad json",
            *(json.dumps({**asdict(self.profile), **p}) for p in invalid),
        ]:
            self.short.write_text(data)
            with self.assertRaisesRegex(ValueError, "Invalid measured terrain"):
                read_measured(self.motion)
        self.short.unlink()
        for value in ["not json", [self.text, self.text], np.array({}, dtype=object)]:
            np.savez(self.motion, terrain_json=value)
            with self.assertRaisesRegex(ValueError, "terrain_json"):
                read_measured(self.motion)
        np.savez(self.motion, terrain_heights=[1.0])
        with self.assertRaisesRegex(ValueError, "terrain_heights"):
            read_measured(self.motion)
        np.savez(self.motion, poses=[0])
        self.short.with_suffix(".yaml").write_text("invalid")
        with self.assertRaisesRegex(ValueError, "terrain.yaml"):
            read_measured(self.motion)

    def test_cli_writes_reusable_profile_and_protects_inputs(self) -> None:
        target = self.root / "out" / "profile.json"
        self.short.write_text(self.text)
        argv = ["terrain_reconstruction", str(self.motion), "--kind", "slope", "--output"]
        result = self.profile, self.stance, {"source_fps": 100.0, "method": "measured"}
        with (
            patch("terrain_reconstruction.fit.fit_terrain", return_value=result),
            patch.object(sys, "argv", [*argv, str(target)]),
            redirect_stdout(io.StringIO()),
        ):
            main()
        self.assertEqual(read_measured(self.motion, target)[0], self.profile)
        with np.load(target.with_suffix(".stance.npz")) as data:
            np.testing.assert_array_equal(data["stance"], self.stance)
            self.assertEqual(data["frequency"], 100)
            self.assertEqual(data["side_order"].tolist(), ["r", "l"])
        report = json.loads(target.with_suffix(".diagnostics.json").read_text())
        self.assertEqual(report["source"], "measured")
        for args in [[str(target)], [str(self.short), "--overwrite"]]:
            with (
                patch.object(sys, "argv", [*argv, *args]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                main()
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.short.read_text(), self.text)


if __name__ == "__main__":
    unittest.main()
