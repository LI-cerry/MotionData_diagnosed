"""MCOS ingestion, table naming and one-to-one time alignment tests."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from scipy.io import savemat

from camargo_stage1.mat import match_times, read_table

SUBJECT = Path(__file__).resolve().parents[2] / "data/Camargo_Dataset/AB06"
SESSION = SUBJECT / "10_09_18"
TRIAL = "stair_1_l_01_01.mat"


class TestHeaderMatch(unittest.TestCase):
    def test_match_subsets_in_original_order(self):
        ik = [5, 5.005, 5.01, 5.015]
        markers = [4.995, 5.000000001, 5.01, 5.015, 5.02]
        np.testing.assert_array_equal(match_times(ik, markers), [1, -1, 2, 3])
        np.testing.assert_array_equal(match_times(ik, markers, 0), [-1, -1, 2, 3])
        np.testing.assert_array_equal(match_times(ik, []), [-1, -1, -1, -1])

    def test_reject_duplicates_nonfinite_and_unsorted(self):
        for times in ([1, 1], [1, 0], [np.nan], [np.inf], [[1, 2]]):
            with self.subTest(times=times):
                with self.assertRaises(ValueError):
                    match_times(times, [1])
                with self.assertRaises(ValueError):
                    match_times([1], times)
        for bad in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                match_times([0], [0], bad)

    def test_reject_ambiguous_and_reused_marker_rows(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            match_times([1], [0.95, 1.05], 0.1)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            match_times([0.95, 1.05], [1], 0.1)


class TestCamargoTable(unittest.TestCase):
    def test_ordinary_mat_is_not_misread_as_table(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "plain.mat"
            savemat(path, {"Header": np.arange(4)})
            with self.assertRaisesRegex(ValueError, "Camargo table"):
                read_table(path)

    @unittest.skipUnless((SESSION / "stair/ik" / TRIAL).is_file(), "Local Camargo trial needed")
    def test_trial_tables_match_xml_and_auxiliary_headers(self):
        model = ElementTree.parse(SUBJECT / "osimxml/AB06.osim")
        ik = read_table(SESSION / "stair/ik" / TRIAL)
        markers = read_table(SESSION / "stair/markers" / TRIAL)
        coords = {node.attrib["name"] for node in model.findall(".//JointSet//Coordinate")}
        axes = {
            f"{node.attrib['name']}_{axis}"
            for node in model.findall(".//MarkerSet//Marker")
            for axis in "xyz"
        }
        self.assertEqual(set(ik), coords | {"Header"})
        self.assertEqual(set(markers), axes | {"Header"})
        header = ik["Header"]
        np.testing.assert_array_equal(match_times(header, markers["Header"]), np.arange(len(header)))
        for sensor in ("gcLeft", "gcRight", "conditions"):
            table = read_table(SESSION / "stair" / sensor / TRIAL)
            np.testing.assert_allclose(header, table["Header"], rtol=0, atol=1e-7)
            if sensor == "conditions":
                self.assertEqual(table["Label"].dtype.kind, "U")
                self.assertGreater(len(np.unique(table["Label"])), 1)
        for sensor, names in (("ik", coords), ("markers", axes)):
            static = read_table(SESSION / "static" / sensor / "static_01.mat")
            self.assertEqual(set(static), names | {"Header"})
            self.assertTrue(np.all(np.diff(static["Header"]) > 0))
