from fractions import Fraction
import importlib
from unittest import TestCase

from musetalk.utils.frame_clock import frame_count, frame_rate, feature_index


class ClockTest(TestCase):
    def test_exact_1001_second_rational_timelines(self):
        for rate, n in (("24000/1001", 24000), ("30000/1001", 30000)):
            self.assertEqual(frame_count(16000 * 1001, 16000, rate), n)
            self.assertEqual(feature_index(n, 50, rate), 50050)
        self.assertEqual(frame_rate(24), Fraction(24))
        self.assertEqual(frame_rate(25), Fraction(25))
        self.assertEqual(frame_rate(30), Fraction(30))

    def test_invalid_fps(self):
        for rate in (0, -1, 121, "0/0", "nan", None):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                frame_rate(rate)

    def test_detector_dependencies_are_not_loaded_on_import(self):
        p = importlib.import_module("musetalk.utils.preprocessing")
        self.assertEqual(p._detectors.cache_info().currsize, 0)
        self.assertEqual(p.coord_placeholder, (0, 0, 0, 0))
