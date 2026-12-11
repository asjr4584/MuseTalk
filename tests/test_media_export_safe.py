import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from musetalk.utils import media_export as m


class MediaExportTest(unittest.TestCase):
    def test_gap_does_not_call_encoder_or_replace_master(self):
        with TemporaryDirectory(prefix="test path ") as d:
            p = Path(d)
            frames = p / "frames"; frames.mkdir()
            (frames / "00000001.png").touch()
            dest = p / "master.mp4"; dest.write_bytes(b"approved")
            with patch.object(m, "run_media") as run:
                with self.assertRaisesRegex(ValueError, "sequence"):
                    m.export_frames(frames, 1, p / "audio.wav", 24, dest, p)
                run.assert_not_called()
            self.assertEqual(dest.read_bytes(), b"approved")

    def test_encoder_failure_preserves_frames_and_master(self):
        with TemporaryDirectory(prefix="test path ") as d:
            p = Path(d); frames = p / "frames"; frames.mkdir()
            f = frames / "00000000.png"; f.touch()
            dest = p / "master.mp4"; dest.write_bytes(b"approved")
            with patch.object(m, "run_media", side_effect=subprocess.CalledProcessError(1, "ffmpeg")):
                with self.assertRaises(subprocess.CalledProcessError):
                    m.export_frames(frames, 1, p / "voice over.wav", 24, dest, p)
            self.assertTrue(f.exists())
            self.assertEqual(dest.read_bytes(), b"approved")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools unavailable")
    def test_real_cpu_encode_paths_with_spaces(self):
        import wave
        with TemporaryDirectory(prefix="test path ") as d:
            p = Path(d)
            frames = p / "image sequence"; frames.mkdir()
            m.run_media(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                         "color=c=red:s=64x64:r=24", "-frames:v", "3", "-threads", "1",
                         "-start_number", "0", frames / "%08d.png"])
            wav = p / "voice over.wav"
            with wave.open(str(wav), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                w.writeframes(b"\0" * 4000)
            before = wav.read_bytes(); out = p / "final master.mp4"
            m.export_frames(frames, 3, wav, 24, out, p)
            self.assertTrue(out.is_file())
            self.assertEqual(wav.read_bytes(), before)
