from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from musetalk.utils.coord_cache import cache_key, read_coords, write_coords


class CacheTest(unittest.TestCase):
    def test_same_basename_change_and_settings_change_key(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "face.png"
            opts = dict(bbox_shift=0, version="v15", detector_fingerprint="a")
            p.write_bytes(b"first")
            a = cache_key([p], **opts)
            self.assertNotEqual(a, cache_key([p, p], **opts))
            self.assertNotEqual(a, cache_key([p], **dict(opts, bbox_shift=1)))
            self.assertNotEqual(a, cache_key([p], **dict(opts, detector_fingerprint="b")))
            p.write_bytes(b"other")
            self.assertNotEqual(a, cache_key([p], **opts))

    def test_corrupt_stale_or_mismatched_caches_are_misses(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "coords.json"
            f = SimpleNamespace(shape=(8, 10, 3))
            write_coords(p, "good", [(0, 0, 0, 0), (1, 1, 10, 8)], [f, f])
            self.assertEqual(read_coords(p, "good", [f, f]), [(0, 0, 0, 0), (1, 1, 10, 8)])
            self.assertIsNone(read_coords(p, "bad", [f, f]))
            self.assertIsNone(read_coords(p, "good", [f]))
            self.assertIsNone(read_coords(p, "good", [f, SimpleNamespace(shape=(4, 4, 3))]))
            p.write_bytes(b"broken legacy cache")
            self.assertIsNone(read_coords(p, "good", [f, f]))
