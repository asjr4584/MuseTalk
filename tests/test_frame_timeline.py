import unittest
from types import SimpleNamespace

from musetalk.utils.frame_timeline import iter_indexed_results, source_box


class TimelineTests(unittest.TestCase):
    def test_indexing_and_current_audio_across_both_cycles(self):
        for misses in (set(), {3}, {3, 4}, {0, 7}, set(range(8))):
            with self.subTest(misses=misses):
                first = [None if i in misses else i for i in range(8)]
                output = list(iter_indexed_results(
                    list(range(35)), first + first[::-1], 6,
                    lambda audio, latents: list(zip(audio, latents))))
                self.assertEqual([s.output_index for s, _ in output], list(range(35)))
                self.assertEqual([s.source_index for s, _ in output[:16]],
                                 [*range(8), *range(7, -1, -1)])
                for slot, pred in output:
                    self.assertEqual(pred, None if slot.source_index in misses
                                     else (slot.output_index, slot.source_index))

    def test_single_frame_and_partial_batch(self):
        got = list(iter_indexed_results([2, 3, 4], [9, 9], 2,
                                       lambda audio, latents: audio))
        self.assertEqual([x for _, x in got], [2, 3, 4])

    def test_fallback_never_calls_inference(self):
        def forbidden(*_):
            self.fail("Fallback must bypass inference")
        self.assertEqual([p for _, p in
                          iter_indexed_results([0, 1], [None, None], 3, forbidden)],
                         [None, None])

    def test_bad_input_or_failed_model_propagates(self):
        for audio, cycle, batch in (([], [0, 0], 2), ([0], [], 2),
                                   ([0], [0], 2), ([0], [0, 0], 0)):
            with self.assertRaises(ValueError):
                list(iter_indexed_results(audio, cycle, batch, lambda *_: []))
        with self.assertRaises(RuntimeError):
            list(iter_indexed_results([1], [9, 9], 3, lambda *_: []))
        def error(*_):
            raise OSError("decode failure")
        with self.assertRaisesRegex(OSError, "decode failure"):
            list(iter_indexed_results([1], [9, 9], 3, error))

    def test_box_validation_and_current_frame_clamp(self):
        frame = SimpleNamespace(shape=(15, 20, 3))
        self.assertEqual(source_box(frame, (1, 2, 19, 14), 8), (1, 2, 19, 15))
        self.assertIsNone(source_box(frame, (0, 0, 0, 0), 8))
        self.assertIsNone(source_box(frame, (float("nan"), 0, 8, 6)))
        with self.assertRaises(ValueError):
            source_box(None, (0, 0, 1, 1))


if __name__ == "__main__":
    unittest.main()
