"""Check replay scene selection before opening a graphics context."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from myolegs80.replay import render, resolve_scene


class TestReplayScene(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.clip = Path(directory.name) / "KIT/3/upstairs04_poses.npz"
        self.clip.parent.mkdir(parents=True)
        self.shared = Path(directory.name) / "myolegs80.xml"
        self.shared.write_bytes(b"shared")
        self.scene = self.clip.with_suffix(".xml")
        self.movie = self.clip.with_suffix(".mp4")

    def test_original_clip_and_sibling_precedence(self) -> None:
        self.assertEqual(resolve_scene(self.clip), self.shared)
        self.scene.write_bytes(b"stairs")
        self.assertEqual(resolve_scene(self.clip), self.scene)
        self.assertEqual(resolve_scene(self.clip, hashlib.sha256(b"stairs").hexdigest()), self.scene)

    def test_required_scene_must_be_present_and_match(self) -> None:
        # Even a shared model with the same hash must not replace the recorded scene.
        np.savez(self.clip, scene_sha256=hashlib.sha256(b"shared").hexdigest())
        with self.assertRaisesRegex(FileNotFoundError, "Missing terrain scene"):
            render(self.clip, self.movie)
        self.scene.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            render(self.clip, self.movie)
        self.assertFalse(self.movie.exists())

    def test_invalid_digest_metadata(self) -> None:
        np.savez(self.clip, scene_sha256=np.array(["not a scalar"]))
        with self.assertRaisesRegex(ValueError, "string scalar"):
            render(self.clip, self.movie)
